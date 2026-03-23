"""
Utilities for loading pre-generated binary train/test datasets.
"""
from __future__ import annotations

import os
from typing import Dict

import numpy as np
import torch
from torch.utils.data import Dataset

from utils.binary_dataset_io import generated_dataset_pt_path, load_payload_pt


class GeneratedMFDataset(Dataset):
    def __init__(self, dataset_payload: Dict):
        self.user_indices = torch.from_numpy(np.asarray(dataset_payload['user_idx'], dtype=np.int64))
        self.movie_indices = torch.from_numpy(np.asarray(dataset_payload['pos_movie_idx'], dtype=np.int64))
        self.negative_movie_indices = torch.from_numpy(np.asarray(dataset_payload['negative_movie_idx'], dtype=np.int64))
        self.sample_weights = torch.from_numpy(np.asarray(dataset_payload['sample_weight'], dtype=np.float32))
        self.storage_device = torch.device('cpu')

    def __len__(self) -> int:
        return int(self.user_indices.shape[0])

    def estimated_size_bytes(self) -> int:
        return int(
            self.user_indices.numel() * self.user_indices.element_size()
            + self.movie_indices.numel() * self.movie_indices.element_size()
            + self.negative_movie_indices.numel() * self.negative_movie_indices.element_size()
            + self.sample_weights.numel() * self.sample_weights.element_size()
        )

    def pin_memory(self):
        self.user_indices = self.user_indices.pin_memory()
        self.movie_indices = self.movie_indices.pin_memory()
        self.negative_movie_indices = self.negative_movie_indices.pin_memory()
        self.sample_weights = self.sample_weights.pin_memory()
        return self

    def preload_to_device(self, device: torch.device):
        self.user_indices = self.user_indices.to(device, non_blocking=True)
        self.movie_indices = self.movie_indices.to(device, non_blocking=True)
        self.negative_movie_indices = self.negative_movie_indices.to(device, non_blocking=True)
        self.sample_weights = self.sample_weights.to(device, non_blocking=True)
        self.storage_device = device
        return self

    def iter_batches(self, batch_size: int, shuffle: bool, target_device: torch.device):
        total_samples = len(self)
        order = (
            torch.randperm(total_samples, device=self.storage_device)
            if shuffle else
            torch.arange(total_samples, device=self.storage_device)
        )
        for start in range(0, total_samples, batch_size):
            batch_indices = order[start:start + batch_size]
            batch = {
                'user_idx': self.user_indices[batch_indices],
                'movie_idx': self.movie_indices[batch_indices],
                'negative_movie_idx': self.negative_movie_indices[batch_indices],
                'sample_weight': self.sample_weights[batch_indices],
            }
            if self.storage_device != target_device:
                batch = {
                    key: value.to(target_device, non_blocking=True)
                    for key, value in batch.items()
                }
            yield batch


class GeneratedSequenceTrainDataset(Dataset):
    def __init__(self, dataset_payload: Dict):
        self.sequences = torch.from_numpy(np.asarray(dataset_payload['input_sequence_indices'], dtype=np.int64))
        self.ratings = torch.from_numpy(np.asarray(dataset_payload['target_rating'], dtype=np.float32).reshape(-1, 1))
        self.user_indices = torch.from_numpy(np.asarray(dataset_payload['user_idx'], dtype=np.int64))
        self.target_movie_indices = torch.from_numpy(np.asarray(dataset_payload['target_movie_idx'], dtype=np.int64))
        self.negative_movie_indices = torch.from_numpy(np.asarray(dataset_payload['negative_movie_idx'], dtype=np.int64))
        self.sample_weights = torch.from_numpy(np.asarray(dataset_payload['sample_weight'], dtype=np.float32))
        self.storage_device = torch.device('cpu')

    def __len__(self) -> int:
        return int(self.sequences.shape[0])

    def num_batches(self, batch_size: int) -> int:
        return max(int(np.ceil(len(self) / max(int(batch_size), 1))), 1)

    def estimated_size_bytes(self) -> int:
        return int(
            self.sequences.numel() * self.sequences.element_size()
            + self.ratings.numel() * self.ratings.element_size()
            + self.user_indices.numel() * self.user_indices.element_size()
            + self.target_movie_indices.numel() * self.target_movie_indices.element_size()
            + self.negative_movie_indices.numel() * self.negative_movie_indices.element_size()
            + self.sample_weights.numel() * self.sample_weights.element_size()
        )

    def pin_memory(self):
        self.sequences = self.sequences.pin_memory()
        self.ratings = self.ratings.pin_memory()
        self.user_indices = self.user_indices.pin_memory()
        self.target_movie_indices = self.target_movie_indices.pin_memory()
        self.negative_movie_indices = self.negative_movie_indices.pin_memory()
        self.sample_weights = self.sample_weights.pin_memory()
        return self

    def preload_to_device(self, device: torch.device):
        self.sequences = self.sequences.to(device, non_blocking=True)
        self.ratings = self.ratings.to(device, non_blocking=True)
        self.user_indices = self.user_indices.to(device, non_blocking=True)
        self.target_movie_indices = self.target_movie_indices.to(device, non_blocking=True)
        self.negative_movie_indices = self.negative_movie_indices.to(device, non_blocking=True)
        self.sample_weights = self.sample_weights.to(device, non_blocking=True)
        self.storage_device = device
        return self

    def iter_batches(self, batch_size: int, shuffle: bool, target_device: torch.device):
        total_samples = len(self)
        order = (
            torch.randperm(total_samples, device=self.storage_device)
            if shuffle else
            torch.arange(total_samples, device=self.storage_device)
        )
        for start in range(0, total_samples, batch_size):
            batch_indices = order[start:start + batch_size]
            batch = {
                'sequence': self.sequences[batch_indices],
                'rating': self.ratings[batch_indices],
                'user_id': self.user_indices[batch_indices],
                'target_movie_idx': self.target_movie_indices[batch_indices],
                'negative_movie_idx': self.negative_movie_indices[batch_indices],
                'sample_weight': self.sample_weights[batch_indices],
            }
            if self.storage_device != target_device:
                batch = {
                    key: value.to(target_device, non_blocking=True)
                    for key, value in batch.items()
                }
            yield batch


def load_generated_dataset_payload(model_name: str, split_name: str, dataset_dir: str) -> Dict:
    file_path = generated_dataset_pt_path(model_name, split_name, dataset_dir)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f'Generated dataset not found: {file_path}')
    return load_payload_pt(file_path)
