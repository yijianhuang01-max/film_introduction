"""
Generate persistent LSTM train dataset.

Generated train PT payload fields:
- user_idx: int64[N], mapped contiguous user indices used by the model
- input_sequence_indices: int64[N, L], mapped indices fed directly into the LSTM backbone
- target_movie_idx: int64[N], mapped positive target movie index
- negative_movie_idx: int64[N], mapped sampled negative movie index
- sample_weight: float32[N], debiasing weight for popularity-imbalanced BPR training
- target_rating: float32[N], original target rating kept for analysis/debugging

Evaluation note:
- LSTM no longer writes `LSTM_test.pt`
- all five models now share `test_dataset/unified_test.pt`
"""
from __future__ import annotations
import sys
from pathlib import Path

try:
    from generate_train_test_dataset.common import (
        build_index_maps,
        build_payload_metadata,
        build_sequence_train_rows,
        load_cleaned_model_data,
        save_train_dataframe,
        split_cleaned_sequence_data,
    )
except ModuleNotFoundError:
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from generate_train_test_dataset.common import (
        build_index_maps,
        build_payload_metadata,
        build_sequence_train_rows,
        load_cleaned_model_data,
        save_train_dataframe,
        split_cleaned_sequence_data,
    )


def generate_lstm_datasets(seq_length: int = 10, dataset_cleaned_path: str = 'dataset_cleaned', train_dataset_path: str = 'train_dataset', test_dataset_path: str = 'test_dataset'):
    print('LSTM dataset generation: loading cleaned data...')
    cleaned_data = load_cleaned_model_data('LSTM', dataset_cleaned_path=dataset_cleaned_path)
    print(f'LSTM dataset generation: cleaned rows={len(cleaned_data):,}')
    print('LSTM dataset generation: building id mappings...')
    mappings = build_index_maps(cleaned_data)
    print('LSTM dataset generation: splitting train/test...')
    train_data, test_data = split_cleaned_sequence_data(cleaned_data)
    print(f'LSTM dataset generation: train rows={len(train_data):,}, test rows={len(test_data):,}')
    print('LSTM dataset generation: building train rows...')
    train_df = build_sequence_train_rows(train_data, mappings['user_id_map'], mappings['movie_id_map'], seq_length=seq_length, append_mask_token=False)
    metadata = build_payload_metadata(
        'LSTM',
        mappings['user_id_map'],
        mappings['movie_id_map'],
        mappings['reverse_movie_id_map'],
        seq_length=seq_length,
        append_mask_token=False,
        split_strategy='user_chronological_ratio_split',
    )
    train_df['metadata'] = metadata
    print('LSTM dataset generation: writing train PT file...')
    return save_train_dataframe('LSTM', train_df, train_dataset_path)


if __name__ == '__main__':
    generate_lstm_datasets()
