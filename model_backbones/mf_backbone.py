"""
Matrix Factorization model backbone.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MIN_RATING = 0.5
MAX_RATING = 5.0


class MFModel(nn.Module):
    def __init__(
        self,
        n_users: int,
        n_movies: int,
        latent_dim: int,
        global_mean: float = 0.0,
    ):
        super().__init__()
        self.user_embedding = nn.Embedding(n_users, latent_dim)
        self.item_embedding = nn.Embedding(n_movies, latent_dim)
        self.user_bias = nn.Embedding(n_users, 1)
        self.item_bias = nn.Embedding(n_movies, 1)
        self.global_bias = nn.Parameter(torch.tensor([[float(global_mean)]], dtype=torch.float32))

        nn.init.normal_(self.user_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.item_embedding.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def score_items(self, user_idx: torch.Tensor, movie_idx: torch.Tensor):
        user_latent = self.user_embedding(user_idx)
        item_latent = self.item_embedding(movie_idx)
        user_bias = self.user_bias(user_idx).squeeze(-1)
        item_bias = self.item_bias(movie_idx).squeeze(-1)
        interaction = torch.sum(user_latent * item_latent, dim=-1)
        return self.global_bias.squeeze() + user_bias + item_bias + interaction

    def score_all_items(self, user_idx: torch.Tensor) -> torch.Tensor:
        user_latent = self.user_embedding(user_idx)
        user_bias = self.user_bias(user_idx).squeeze(-1, )
        item_latent = self.item_embedding.weight
        item_bias = self.item_bias.weight.squeeze(-1)
        return self.global_bias.squeeze() + user_bias.unsqueeze(1) + user_latent @ item_latent.t() + item_bias.unsqueeze(0)

    def forward(self, user_idx: torch.Tensor, movie_idx: torch.Tensor):
        score = self.score_items(user_idx, movie_idx)
        return score.unsqueeze(-1)


class MatrixFactorization:
    """
    Matrix Factorization model for collaborative filtering.
    """

    def __init__(self, latent_dim: int = 50):
        self.latent_dim = latent_dim
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.global_mean = 0.0
        self.n_users = 0
        self.n_movies = 0

    def _log_device_usage(self):
        if self.model is None:
            return

        parameter_device = next(self.model.parameters()).device
        if parameter_device.type == 'cuda':
            device_index = parameter_device.index if parameter_device.index is not None else torch.cuda.current_device()
            gpu_name = torch.cuda.get_device_name(device_index)
            print(f"MF training device: {parameter_device} ({gpu_name})")
        else:
            print(f"MF training device: {parameter_device}")

    def fit(
        self,
        train_dataset,
        n_users: int,
        n_movies: int,
        global_mean: float = 0.0,
        learning_rate: float = 0.01,
        regularization: float = 0.01,
        iterations: int = 100,
        batch_size: int = 1024,
        adaptive_stage_training: bool = False,
        fixed_epochs: int = None,
        stage_epochs: int = 5,
        adaptive_ratio: float = 0.9,
        min_delta: float = 0.001,
        max_epochs: int = None,
    ) -> Dict:
        self.n_users = int(n_users)
        self.n_movies = int(n_movies)
        self.global_mean = float(global_mean)

        if len(train_dataset) == 0:
            raise ValueError(
                "MF training produced zero valid positive-negative pairs. "
                "Regenerate the persisted train/test datasets."
            )
        total_batches = max(int(np.ceil(len(train_dataset) / max(int(batch_size), 1))), 1)
        dataset_memory_mb = train_dataset.estimated_size_bytes() / (1024 ** 2)

        self.model = MFModel(
            self.n_users,
            self.n_movies,
            self.latent_dim,
            global_mean=self.global_mean,
        ).to(self.device)
        self._log_device_usage()

        if self.device.type == 'cuda':
            cuda_index = self.device.index if self.device.index is not None else torch.cuda.current_device()
            total_memory = torch.cuda.get_device_properties(cuda_index).total_memory
            preload_threshold_bytes = int(total_memory * 0.25)
            if train_dataset.estimated_size_bytes() <= preload_threshold_bytes:
                train_dataset.preload_to_device(self.device)
                print(
                    f"MF training tensors preloaded to {self.device} "
                    f"({dataset_memory_mb:.1f} MiB resident data)."
                )
            else:
                train_dataset.pin_memory()
                print(
                    f"MF training tensors kept on host with pinned memory "
                    f"({dataset_memory_mb:.1f} MiB host data)."
                )
        else:
            print(f"MF training tensors kept on CPU ({dataset_memory_mb:.1f} MiB resident data).")

        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=regularization)

        loss_history = []

        stage_epochs = max(int(stage_epochs), 1)
        initial_epochs = max(int(fixed_epochs if fixed_epochs is not None else iterations), stage_epochs)
        if adaptive_stage_training:
            upper_epochs = int(max_epochs) if max_epochs is not None else initial_epochs + stage_epochs * 20
            upper_epochs = max(upper_epochs, initial_epochs)
        else:
            upper_epochs = int(iterations)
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
                positive_score = self.model.score_items(batch['user_idx'], batch['movie_idx'])
                negative_score = self.model.score_items(batch['user_idx'], batch['negative_movie_idx'])
                sample_weight = batch['sample_weight'].reshape(-1)

                per_pair_loss = -F.logsigmoid(positive_score - negative_score)
                loss = (per_pair_loss * sample_weight).sum() / sample_weight.sum().clamp_min(1e-8)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            avg_loss = total_loss / total_batches
            loss_history.append(float(avg_loss))
            loss_delta = 0.0 if len(loss_history) == 1 else loss_history[-2] - loss_history[-1]
            print(f"Epoch {current_epoch}, Loss: {avg_loss:.6f}, Loss Delta: {loss_delta:.6f}")

        while epoch_index < initial_epochs:
            epoch_index += 1
            run_one_epoch(epoch_index)

        if len(loss_history) >= 2:
            reference_end = min(max(int(initial_epochs), 1), len(loss_history))
            reference_start = max(reference_end - stage_epochs, 0)
            initial_stage_drop = float(loss_history[reference_start] - loss_history[reference_end - 1])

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

    def predict_indexed(self, user_idx: int, movie_idx: int) -> float:
        if user_idx < 0 or movie_idx < 0 or user_idx >= self.n_users or movie_idx >= self.n_movies:
            return self.global_mean

        self.model.eval()
        user_idx_tensor = torch.tensor([user_idx], dtype=torch.long, device=self.device)
        movie_idx_tensor = torch.tensor([movie_idx], dtype=torch.long, device=self.device)

        with torch.no_grad():
            prediction = self.model(user_idx_tensor, movie_idx_tensor)

        prediction_value = float(prediction.squeeze().cpu().item())
        return float(np.clip(prediction_value, MIN_RATING, MAX_RATING))

    def predict_batch_indexed(self, user_indices, movie_indices, batch_size: int = 65536) -> np.ndarray:
        if len(user_indices) != len(movie_indices):
            raise ValueError("user_indices and movie_indices must have the same length.")

        total = len(user_indices)
        if total == 0:
            return np.asarray([], dtype=np.float32)

        predictions = np.full(total, self.global_mean, dtype=np.float32)
        valid_positions = []
        valid_user_buffer = []
        valid_movie_buffer = []

        for idx, (user_idx, movie_idx) in enumerate(zip(user_indices, movie_indices)):
            if user_idx < 0 or movie_idx < 0 or user_idx >= self.n_users or movie_idx >= self.n_movies:
                continue
            valid_positions.append(idx)
            valid_user_buffer.append(int(user_idx))
            valid_movie_buffer.append(int(movie_idx))

        if not valid_positions:
            return predictions

        user_tensor = torch.tensor(valid_user_buffer, dtype=torch.long)
        movie_tensor = torch.tensor(valid_movie_buffer, dtype=torch.long)
        if self.device.type == 'cuda':
            user_tensor = user_tensor.pin_memory()
            movie_tensor = movie_tensor.pin_memory()

        self.model.eval()
        with torch.no_grad():
            for start in range(0, len(valid_positions), batch_size):
                end = start + batch_size
                batch_user = user_tensor[start:end].to(self.device, non_blocking=True)
                batch_movie = movie_tensor[start:end].to(self.device, non_blocking=True)

                batch_prediction = self.model(batch_user, batch_movie)
                predictions[valid_positions[start:end]] = torch.clamp(
                    batch_prediction.squeeze(-1),
                    MIN_RATING,
                    MAX_RATING,
                ).cpu().numpy()

        return predictions

    def save(self, filepath: str):
        torch.save({
            'latent_dim': self.latent_dim,
            'model_state_dict': self.model.state_dict(),
            'n_users': self.n_users,
            'n_movies': self.n_movies,
            'global_mean': self.global_mean,
        }, filepath)
        print(f"Model saved to: {filepath}")

    def load(self, filepath: str):
        try:
            checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(filepath, map_location=self.device)

        self.latent_dim = checkpoint['latent_dim']
        self.n_users = checkpoint['n_users']
        self.n_movies = checkpoint['n_movies']
        self.global_mean = checkpoint['global_mean']

        self.model = MFModel(
            n_users=self.n_users,
            n_movies=self.n_movies,
            latent_dim=self.latent_dim,
            global_mean=self.global_mean,
        ).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        print(f"Model loaded from: {filepath}")
