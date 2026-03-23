"""
SASRec backbone for sequential recommendation.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from model_backbones.sequence_base import SequenceRecommenderBase


class SASRecModel(nn.Module):
    def __init__(self, n_movies: int, embedding_dim: int, num_heads: int, num_layers: int, dropout: float, max_seq_length: int):
        super().__init__()
        self.item_embedding = nn.Embedding(n_movies, embedding_dim)
        self.item_bias = nn.Embedding(n_movies, 1)
        self.position_embedding = nn.Embedding(max_seq_length, embedding_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=embedding_dim * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.final_embedding = nn.Linear(embedding_dim, embedding_dim)
        self.dropout = nn.Dropout(dropout)

        nn.init.zeros_(self.item_bias.weight)

    def encode_context(self, sequence: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(sequence.size(1), device=sequence.device).unsqueeze(0).expand_as(sequence)
        hidden = self.item_embedding(sequence) + self.position_embedding(positions)
        seq_len = sequence.size(1)
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=sequence.device), diagonal=1).bool()
        encoded = self.encoder(hidden, mask=causal_mask)
        return self.final_embedding(self.dropout(encoded[:, -1, :]))

    def score_items(self, context: torch.Tensor, item_indices: torch.Tensor) -> torch.Tensor:
        item_embedding = self.item_embedding(item_indices)
        item_bias = self.item_bias(item_indices).squeeze(-1)
        return torch.sum(context * item_embedding, dim=-1) + item_bias

    def score_all_items(self, context: torch.Tensor) -> torch.Tensor:
        item_embedding = self.item_embedding.weight
        item_bias = self.item_bias.weight.squeeze(-1)
        return context @ item_embedding.t() + item_bias.unsqueeze(0)

    def forward(self, batch):
        context = self.encode_context(batch['sequence'])
        positive_score = self.score_items(context, batch['target_movie_idx'])
        result = {
            'rating': SequenceRecommenderBase.scale_rating(positive_score.unsqueeze(-1)),
            'positive_score': positive_score,
        }
        if 'negative_movie_idx' in batch:
            result['negative_score'] = self.score_items(context, batch['negative_movie_idx'])
        return result


class SASRecRecommender(SequenceRecommenderBase):
    def __init__(self, embedding_dim: int = 128, num_heads: int = 4, num_layers: int = 2, dropout: float = 0.1, max_seq_length: int = 50):
        super().__init__(seq_length=max_seq_length)
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.dropout = dropout
        self.max_seq_length = max_seq_length

    def fit(
        self,
        train_dataset,
        n_movies: int,
        batch_size: int = 256,
        epochs: int = 10,
        learning_rate: float = 0.001,
        weight_decay: float = 0.0001,
        adaptive_stage_training: bool = False,
        fixed_epochs: int = None,
        stage_epochs: int = 5,
        adaptive_ratio: float = 0.9,
        min_delta: float = 0.001,
        max_epochs: int = None,
    ) -> Dict:
        self._ensure_non_empty_dataset(train_dataset, 'SASRec')
        self._set_dimensions(n_movies)
        self._prepare_dataset(train_dataset, 'SASRec')

        self.model = SASRecModel(
            n_movies=self.n_movies,
            embedding_dim=self.embedding_dim,
            num_heads=self.num_heads,
            num_layers=self.num_layers,
            dropout=self.dropout,
            max_seq_length=self.max_seq_length,
        ).to(self.device)
        self._log_device_usage('SASRec')

        total_batches = train_dataset.num_batches(batch_size)
        optimizer = self._create_optimizer(learning_rate, weight_decay)

        loss_history = []

        stage_epochs = max(int(stage_epochs), 1)
        initial_epochs = max(int(fixed_epochs if fixed_epochs is not None else epochs), stage_epochs)
        if adaptive_stage_training:
            upper_epochs = int(max_epochs) if max_epochs is not None else initial_epochs + stage_epochs * 20
            upper_epochs = max(upper_epochs, initial_epochs)
        else:
            upper_epochs = int(epochs)
            initial_epochs = upper_epochs

        epoch_index = 0
        last_stage_drop = 0.0
        initial_stage_drop = 0.0
        stopping_reason = 'fixed_epochs_completed'

        def run_one_epoch(current_epoch: int):
            nonlocal last_stage_drop
            self.model.train()
            total_loss = 0.0

            for batch in train_dataset.iter_batches(batch_size=batch_size, shuffle=True, target_device=self.device):
                outputs = self.model(batch)
                losses = self._compute_loss(batch, outputs)

                optimizer.zero_grad(set_to_none=True)
                losses['total'].backward()
                optimizer.step()

                total_loss += losses['total'].item()

            avg_loss = total_loss / total_batches
            loss_history.append(float(avg_loss))
            loss_delta = 0.0 if len(loss_history) == 1 else loss_history[-2] - loss_history[-1]
            print(f"Epoch {current_epoch}, Loss: {avg_loss:.6f}, Loss Delta: {loss_delta:.6f}")

        while epoch_index < initial_epochs:
            epoch_index += 1
            run_one_epoch(epoch_index)

        initial_stage_drop = self._compute_initial_stage_drop(
            loss_history=loss_history,
            initial_epochs=initial_epochs,
            stage_epochs=stage_epochs,
        )

        if adaptive_stage_training:
            if initial_stage_drop <= 0.0:
                stopping_reason = 'initial_stage_drop_non_positive'
            else:
                while epoch_index + stage_epochs <= upper_epochs:
                    stage_start_idx = len(loss_history) - stage_epochs
                    if stage_start_idx < 0:
                        break

                    last_stage_drop = float(loss_history[stage_start_idx] - loss_history[-1])
                    should_continue = (
                        last_stage_drop > adaptive_ratio * initial_stage_drop
                        and last_stage_drop > min_delta
                    )
                    if not should_continue:
                        stopping_reason = 'adaptive_stop_condition_met'
                        break

                    for _ in range(stage_epochs):
                        epoch_index += 1
                        run_one_epoch(epoch_index)
                    stopping_reason = 'adaptive_continued_until_next_check'

                if epoch_index >= upper_epochs and stopping_reason != 'adaptive_stop_condition_met':
                    stopping_reason = 'max_epochs_reached'

        avg_loss = loss_history[-1] if loss_history else 0.0

        return {
            'final_loss': float(avg_loss),
            'loss_history': loss_history,
            'epochs_trained': len(loss_history),
            'initial_stage_drop': float(initial_stage_drop),
            'last_stage_drop': float(last_stage_drop),
            'adaptive_used': bool(adaptive_stage_training),
            'stopping_reason': stopping_reason,
        }

    def save(self, filepath: str):
        checkpoint = self._checkpoint()
        checkpoint.update({
            'embedding_dim': self.embedding_dim,
            'num_heads': self.num_heads,
            'num_layers': self.num_layers,
            'dropout': self.dropout,
            'max_seq_length': self.max_seq_length,
        })
        torch.save(checkpoint, filepath)
        print(f"Model saved to: {filepath}")

    def load(self, filepath: str):
        try:
            checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(filepath, map_location=self.device)
        self.embedding_dim = checkpoint['embedding_dim']
        self.num_heads = checkpoint['num_heads']
        self.num_layers = checkpoint['num_layers']
        self.dropout = checkpoint['dropout']
        self.max_seq_length = checkpoint['max_seq_length']
        self._restore_metadata(checkpoint)

        self.model = SASRecModel(
            n_movies=self.n_movies,
            embedding_dim=self.embedding_dim,
            num_heads=self.num_heads,
            num_layers=self.num_layers,
            dropout=self.dropout,
            max_seq_length=self.max_seq_length,
        ).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        print(f"Model loaded from: {filepath}")
