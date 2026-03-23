"""
Shared helpers for sequence recommendation backbones.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
import torch.optim as optim


class SequenceRecommenderBase:
    def __init__(self, seq_length: int = 10):
        self.seq_length = seq_length
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    @staticmethod
    def scale_rating(logits: torch.Tensor) -> torch.Tensor:
        return 0.5 + 4.5 * torch.sigmoid(logits)

    def _log_device_usage(self, model_name: str):
        if self.model is None:
            return

        parameter_device = next(self.model.parameters()).device
        if parameter_device.type == 'cuda':
            device_index = parameter_device.index if parameter_device.index is not None else torch.cuda.current_device()
            gpu_name = torch.cuda.get_device_name(device_index)
            print(f"{model_name} training device: {parameter_device} ({gpu_name})")
        else:
            print(f"{model_name} training device: {parameter_device}")

    def _prepare_dataset(self, dataset, model_name: str):
        dataset_memory_mb = dataset.estimated_size_bytes() / (1024 ** 2)
        print(f"{model_name} dataset samples: {len(dataset):,} ({dataset_memory_mb:.1f} MiB)")

        if self.device.type == 'cuda':
            cuda_index = self.device.index if self.device.index is not None else torch.cuda.current_device()
            total_memory = torch.cuda.get_device_properties(cuda_index).total_memory
            preload_threshold_bytes = int(total_memory * 0.35)
            if dataset.estimated_size_bytes() <= preload_threshold_bytes:
                dataset.preload_to_device(self.device)
                print(f"{model_name} dataset preloaded to {self.device}.")
            else:
                dataset.pin_memory()
                print(f"{model_name} dataset kept on host with pinned memory.")
        else:
            print(f"{model_name} dataset kept on CPU.")

    def _set_dimensions(self, n_movies: int):
        self.n_movies = int(n_movies)

    def _ensure_non_empty_dataset(self, dataset, model_name: str):
        if len(dataset) == 0:
            raise ValueError(
                f"{model_name} training produced zero valid sequences. "
                "Regenerate the persisted train/test datasets or reduce seq_length/max_seq_length."
            )

    def _compute_loss(self, batch: Dict[str, torch.Tensor], outputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if 'positive_score' not in outputs or 'negative_score' not in outputs:
            raise ValueError('BPR training requires positive_score and negative_score outputs.')

        sample_weight = batch.get('sample_weight')
        ranking_loss = -F.logsigmoid(outputs['positive_score'] - outputs['negative_score'])

        # The generated training CSV already stores inverse-frequency weights.
        # Applying them here keeps the backbone focused on model optimization only.
        if sample_weight is not None:
            sample_weight = sample_weight.reshape(-1)
            weight_sum = sample_weight.sum().clamp_min(1e-8)
            ranking_loss = (ranking_loss * sample_weight).sum() / weight_sum
        else:
            ranking_loss = ranking_loss.mean()

        return {
            'total': ranking_loss,
            'main': ranking_loss.detach(),
            'aux': torch.tensor(0.0, device=self.device),
        }

    def _create_optimizer(self, learning_rate: float, weight_decay: float):
        params = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        return optim.Adam(params, lr=learning_rate, weight_decay=weight_decay)

    @staticmethod
    def _compute_initial_stage_drop(loss_history, initial_epochs: int, stage_epochs: int) -> float:
        if len(loss_history) < 2:
            return 0.0

        reference_end = min(max(int(initial_epochs), 1), len(loss_history))
        reference_start = max(reference_end - max(int(stage_epochs), 1), 0)
        return float(loss_history[reference_start] - loss_history[reference_end - 1])

    def _checkpoint(self) -> Dict:
        return {
            'model_state_dict': self.model.state_dict(),
            'seq_length': self.seq_length,
            'n_movies': self.n_movies,
        }

    def _restore_metadata(self, checkpoint: Dict):
        self.seq_length = checkpoint['seq_length']
        self.n_movies = checkpoint['n_movies']
