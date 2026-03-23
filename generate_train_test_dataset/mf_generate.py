"""
Generate persistent MF train dataset.

Generated train PT payload fields:
- user_idx: int64[N], mapped contiguous user indices used by the model
- pos_movie_idx: int64[N], mapped positive movie indices
- negative_movie_idx: int64[N], mapped sampled negative movie indices
- sample_weight: float32[N], inverse-frequency weight used in debiased BPR training

Metadata fields:
- user_id_map: dict[int, int], original user id to contiguous index
- movie_id_map: dict[int, int], original movie id to contiguous index
- reverse_movie_id_map: dict[int, int], contiguous movie index back to original movie id

Evaluation note:
- MF no longer writes `MF_test.pt`
- all five models now share `test_dataset/unified_test.pt`
"""
from __future__ import annotations
import sys
from pathlib import Path

try:
    from generate_train_test_dataset.common import (
        build_index_maps,
        build_payload_metadata,
        build_mf_train_rows,
        load_cleaned_model_data,
        save_train_dataframe,
        split_cleaned_data,
    )
except ModuleNotFoundError:
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from generate_train_test_dataset.common import (
        build_index_maps,
        build_payload_metadata,
        build_mf_train_rows,
        load_cleaned_model_data,
        save_train_dataframe,
        split_cleaned_data,
    )


def generate_mf_datasets(dataset_cleaned_path: str = 'dataset_cleaned', train_dataset_path: str = 'train_dataset', test_dataset_path: str = 'test_dataset'):
    print('MF dataset generation: loading cleaned data...')
    cleaned_data = load_cleaned_model_data('MF', dataset_cleaned_path=dataset_cleaned_path)
    print(f'MF dataset generation: cleaned rows={len(cleaned_data):,}')
    print('MF dataset generation: building id mappings...')
    mappings = build_index_maps(cleaned_data)
    print('MF dataset generation: splitting train/test...')
    train_data, test_data = split_cleaned_data(cleaned_data)
    print(f'MF dataset generation: train rows={len(train_data):,}, test rows={len(test_data):,}')
    print('MF dataset generation: building train rows...')
    train_df = build_mf_train_rows(train_data, mappings['user_id_map'], mappings['movie_id_map'])
    metadata = build_payload_metadata(
        'MF',
        mappings['user_id_map'],
        mappings['movie_id_map'],
        mappings['reverse_movie_id_map'],
        split_strategy='movie_global_coverage_split',
    )
    train_df['metadata'] = metadata
    print('MF dataset generation: writing train PT file...')
    return save_train_dataframe('MF', train_df, train_dataset_path)


if __name__ == '__main__':
    generate_mf_datasets()
