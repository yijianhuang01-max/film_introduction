"""
Generate persistent RNN train dataset.

Generated train PT payload fields:
- user_idx: int64[N], mapped contiguous user indices used by the model
- input_sequence_indices: int64[N, L], mapped indices fed directly into the backbone
- target_movie_idx: int64[N], mapped positive target movie index
- negative_movie_idx: int64[N], mapped sampled negative movie index
- sample_weight: float32[N], debiasing weight for popularity-imbalanced BPR training
- target_rating: float32[N], original target rating

Metadata fields:
- user_id_map: dict[int, int], original user id to contiguous index
- movie_id_map: dict[int, int], original movie id to contiguous index
- reverse_movie_id_map: dict[int, int], contiguous movie index back to original movie id
- seq_length: int, history length used during generation
- input_sequence_length: int, actual backbone input length
- append_mask_token: bool, whether a mask token was appended to each input sequence

Evaluation note:
- RNN no longer writes `RNN_test.pt`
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


def generate_rnn_datasets(seq_length: int = 10, dataset_cleaned_path: str = 'dataset_cleaned', train_dataset_path: str = 'train_dataset', test_dataset_path: str = 'test_dataset'):
    print('RNN dataset generation: loading cleaned data...')
    cleaned_data = load_cleaned_model_data('RNN', dataset_cleaned_path=dataset_cleaned_path)
    print(f'RNN dataset generation: cleaned rows={len(cleaned_data):,}')
    print('RNN dataset generation: building id mappings...')
    mappings = build_index_maps(cleaned_data)
    print('RNN dataset generation: splitting train/test...')
    train_data, test_data = split_cleaned_sequence_data(cleaned_data)
    print(f'RNN dataset generation: train rows={len(train_data):,}, test rows={len(test_data):,}')
    print('RNN dataset generation: building train rows...')
    train_df = build_sequence_train_rows(train_data, mappings['user_id_map'], mappings['movie_id_map'], seq_length=seq_length, append_mask_token=False)
    metadata = build_payload_metadata(
        'RNN',
        mappings['user_id_map'],
        mappings['movie_id_map'],
        mappings['reverse_movie_id_map'],
        seq_length=seq_length,
        append_mask_token=False,
        split_strategy='user_chronological_ratio_split',
    )
    train_df['metadata'] = metadata
    print('RNN dataset generation: writing train PT file...')
    return save_train_dataframe('RNN', train_df, train_dataset_path)


if __name__ == '__main__':
    generate_rnn_datasets()
