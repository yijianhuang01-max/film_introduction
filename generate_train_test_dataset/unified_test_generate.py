"""
Generate one unified sampled test dataset shared by MF, RNN, LSTM, SASRec, and BERT4Rec.

Generated PT payload fields:
- user_id: int64[M], original user identifiers shared across all models
- observed_history_movie_ids: list[int64[*]], original movie ids observed before the held-out target
- observed_history_ratings: list[float32[*]], ratings aligned with observed_history_movie_ids
- observed_history_timestamps: list[int64[*]], timestamps aligned with observed_history_movie_ids
- target_movie_id: int64[M], original held-out positive movie id
- target_rating: float32[M], original held-out target rating
- candidate_movie_ids: list[int64[C]], shared sampled candidate set containing one positive plus sampled negatives
- positive_candidate_index: int64[M], position of target_movie_id inside candidate_movie_ids

Metadata fields:
- evaluation_protocol: str, shared evaluation protocol identifier
- split_strategy: str, chronological train/test split rule used to build cases
- required_history_length: int, minimum observed history length enforced for every case
- sampled_negative_count: int, requested number of sampled negatives per case
- evaluation_source_model: str, cleaned dataset used as the canonical evaluation source
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

try:
    from generate_train_test_dataset.common import build_unified_test_rows, load_cleaned_model_data
    from utils.binary_dataset_io import resolve_project_path, save_payload_pt, unified_test_dataset_pt_path
except ModuleNotFoundError:
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from generate_train_test_dataset.common import build_unified_test_rows, load_cleaned_model_data
    from utils.binary_dataset_io import resolve_project_path, save_payload_pt, unified_test_dataset_pt_path


def generate_unified_test_dataset(
    required_history_length: int,
    dataset_cleaned_path: str = 'dataset_cleaned',
    test_dataset_path: str = 'test_dataset',
    source_model_name: str = 'RNN',
):
    print('Unified test dataset generation: loading canonical cleaned data...')
    cleaned_data = load_cleaned_model_data(source_model_name, dataset_cleaned_path=dataset_cleaned_path)
    print(f'Unified test dataset generation: cleaned rows={len(cleaned_data):,}')
    print(f'Unified test dataset generation: required history length={int(required_history_length)}')
    print('Unified test dataset generation: building shared evaluation cases...')
    payload = build_unified_test_rows(cleaned_data, required_history_length=int(required_history_length))
    payload['metadata']['evaluation_source_model'] = source_model_name

    resolved_test_dir = resolve_project_path(test_dataset_path)
    os.makedirs(resolved_test_dir, exist_ok=True)
    output_file = unified_test_dataset_pt_path(test_dataset_path)
    save_payload_pt(payload, output_file)
    print(f'Unified test dataset saved to: {output_file}')
    return output_file


if __name__ == '__main__':
    generate_unified_test_dataset(required_history_length=50)
