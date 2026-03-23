"""
Binary persistence helpers for cleaned and generated datasets.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_project_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return str((PROJECT_ROOT / path).resolve())


def save_dataframe_pt(dataframe: pd.DataFrame, file_path: str, metadata: Dict[str, Any] | None = None) -> str:
    payload = {
        'format': 'dataframe_pt_v1',
        'columns': list(dataframe.columns),
        'data': {
            column: dataframe[column].to_numpy(copy=True)
            for column in dataframe.columns
        },
        'metadata': dict(metadata or {}),
    }
    torch.save(payload, file_path)
    return file_path


def load_dataframe_pt(file_path: str) -> pd.DataFrame:
    payload = torch.load(file_path, map_location='cpu', weights_only=False)
    if payload.get('format') != 'dataframe_pt_v1':
        raise ValueError(f'Unsupported dataframe payload format in {file_path}')
    return pd.DataFrame({column: payload['data'][column] for column in payload['columns']})


def load_dataframe_pt_metadata(file_path: str) -> Dict[str, Any]:
    payload = torch.load(file_path, map_location='cpu', weights_only=False)
    if payload.get('format') != 'dataframe_pt_v1':
        raise ValueError(f'Unsupported dataframe payload format in {file_path}')
    return dict(payload.get('metadata', {}))


def save_payload_pt(payload: Dict[str, Any], file_path: str) -> str:
    torch.save(payload, file_path)
    return file_path


def load_payload_pt(file_path: str) -> Dict[str, Any]:
    return torch.load(file_path, map_location='cpu', weights_only=False)


def slice_payload(payload: Dict[str, Any], size: int) -> Dict[str, Any]:
    sliced = {}
    for key, value in payload.items():
        if key == 'metadata':
            sliced[key] = value
        elif isinstance(value, np.ndarray):
            sliced[key] = value[:size].copy()
        elif isinstance(value, list):
            sliced[key] = value[:size]
        else:
            sliced[key] = value
    return sliced


def cleaned_dataset_pt_path(model_name: str, dataset_cleaned_path: str = 'dataset_cleaned') -> str:
    return os.path.join(resolve_project_path(dataset_cleaned_path), f'{model_name}_dataset.pt')


def cleaned_dataset_csv_path(model_name: str, dataset_cleaned_path: str = 'dataset_cleaned') -> str:
    return os.path.join(resolve_project_path(dataset_cleaned_path), f'{model_name}_dataset.csv')


def generated_dataset_pt_path(model_name: str, split_name: str, dataset_dir: str) -> str:
    return os.path.join(resolve_project_path(dataset_dir), f'{model_name}_{split_name}.pt')


def unified_test_dataset_pt_path(dataset_dir: str = 'test_dataset') -> str:
    return os.path.join(resolve_project_path(dataset_dir), 'unified_test.pt')
