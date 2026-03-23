"""
Training script for movie recommendation models.
Supports both direct execution and frontend execution.
"""
from __future__ import annotations

import importlib
import json
import os
import sys
import time
from typing import Dict

import numpy as np
import torch

from data_preprocessing.bert4rec_preprocessing import preprocess_bert4rec
from data_preprocessing.lstm_preprocessing import preprocess_lstm
from data_preprocessing.mf_preprocessing import preprocess_mf
from data_preprocessing.rnn_preprocessing import preprocess_rnn
from data_preprocessing.sasrec_preprocessing import preprocess_sasrec
from model_backbones.bert4rec_backbone import BERT4RecRecommender
from model_backbones.lstm_backbone import LSTMRecommender
from model_backbones.mf_backbone import MatrixFactorization
from model_backbones.rnn_backbone import RNNRecommender
from model_backbones.sasrec_backbone import SASRecRecommender
from utils.binary_dataset_io import (
    cleaned_dataset_csv_path,
    cleaned_dataset_pt_path,
    generated_dataset_pt_path,
    load_dataframe_pt_metadata,
    load_payload_pt,
    slice_payload,
    unified_test_dataset_pt_path,
)
from utils.data_loader import load_cleaned_data
from utils.generated_dataset_loader import (
    GeneratedMFDataset,
    GeneratedSequenceTrainDataset,
    load_generated_dataset_payload,
)

SAMPLED_EVAL_TOP_K = 10
SAMPLED_EVAL_PROTOCOL = 'sampled_explicit_low_head_mid_tail_v1'
CLEANED_DATASET_MOVIE_MIN_RATINGS = 21
CLEANED_DATASET_VERSION = 'movie_count_gt_20_v1'
UNIFIED_EVAL_SOURCE_MODEL = 'RNN'


def _cached_generated_train_dataset_is_fresh(cleaned_file: str, train_file: str) -> bool:
    if not os.path.exists(train_file):
        return False

    cleaned_mtime = os.path.getmtime(cleaned_file)
    if os.path.getmtime(train_file) < cleaned_mtime:
        print(f"Generated train dataset is older than {cleaned_file}. Regenerating binary train dataset.")
        return False
    return True


def _generated_payload_matches_config(model_name: str, config: Dict, payload: Dict) -> bool:
    metadata = payload.get('metadata', {})
    if metadata.get('storage_format') != 'pt_tensor_payload_v1':
        return False
    if metadata.get('evaluation_protocol') != SAMPLED_EVAL_PROTOCOL:
        return False
    if int(metadata.get('sampled_negative_count', -1)) <= 0:
        return False
    if model_name == 'MF':
        return metadata.get('split_strategy') == 'movie_global_coverage_split'

    if model_name in ['RNN', 'LSTM']:
        expected_seq_length = int(config[model_name].get('seq_length', 10))
        expected_append_mask = False
        expected_split_strategy = 'user_chronological_ratio_split'
    elif model_name == 'SASRec':
        expected_seq_length = int(config['SASRec'].get('max_seq_length', 50))
        expected_append_mask = False
        expected_split_strategy = 'user_chronological_ratio_split'
    elif model_name == 'BERT4Rec':
        expected_seq_length = int(config['BERT4Rec'].get('max_seq_length', 50))
        expected_append_mask = True
        expected_split_strategy = 'user_chronological_ratio_split'
    else:
        return True

    return (
        metadata.get('split_strategy') == expected_split_strategy
        and
        int(metadata.get('seq_length', -1)) == expected_seq_length
        and bool(metadata.get('append_mask_token', False)) == expected_append_mask
        and int(metadata.get('input_sequence_length', -1)) == expected_seq_length + (1 if expected_append_mask else 0)
    )


def _payload_length(payload: Dict) -> int:
    if 'user_idx' in payload:
        return int(len(payload['user_idx']))
    if 'user_id' in payload:
        return int(len(payload['user_id']))
    if 'input_sequence_indices' in payload:
        return int(len(payload['input_sequence_indices']))
    return 0


def _slice_test_payload(payload: Dict, size: int) -> Dict:
    return slice_payload(payload, size)


def _required_unified_history_length(config: Dict) -> int:
    return max(
        int(config['RNN'].get('seq_length', 10)),
        int(config['LSTM'].get('seq_length', 10)),
        int(config['SASRec'].get('max_seq_length', 50)),
        int(config['BERT4Rec'].get('max_seq_length', 50)),
    )


def load_config(config_path: str = 'model_config.json') -> Dict:
    with open(config_path, 'r') as f:
        return json.load(f)


def load_train_policy(policy_path: str = 'train_policy.json') -> Dict:
    with open(policy_path, 'r') as f:
        return json.load(f)


def _cleaned_dataset_matches_current_rules(cleaned_pt_path: str) -> bool:
    try:
        metadata = load_dataframe_pt_metadata(cleaned_pt_path)
    except Exception:
        return False

    return (
        metadata.get('cleaned_dataset_version') == CLEANED_DATASET_VERSION
        and int(metadata.get('movie_min_ratings', -1)) == CLEANED_DATASET_MOVIE_MIN_RATINGS
    )


def _unified_test_payload_matches_config(payload: Dict, required_history_length: int) -> bool:
    metadata = payload.get('metadata', {})
    return (
        metadata.get('storage_format') == 'pt_tensor_payload_v1'
        and metadata.get('evaluation_protocol') == SAMPLED_EVAL_PROTOCOL
        and metadata.get('split_strategy') == 'user_chronological_ratio_split'
        and metadata.get('evaluation_source_model') == UNIFIED_EVAL_SOURCE_MODEL
        and int(metadata.get('required_history_length', -1)) == int(required_history_length)
        and int(metadata.get('sampled_negative_count', -1)) > 0
    )


def check_and_preprocess(model_name: str, datasets_path: str = 'datasets', dataset_cleaned_path: str = 'dataset_cleaned') -> str:
    cleaned_pt = cleaned_dataset_pt_path(model_name, dataset_cleaned_path)
    cleaned_csv = cleaned_dataset_csv_path(model_name, dataset_cleaned_path)
    if os.path.exists(cleaned_pt):
        if _cleaned_dataset_matches_current_rules(cleaned_pt):
            print(f"Cleaned dataset found: {cleaned_pt}")
            return cleaned_pt
        print(f"Cleaned dataset found but is stale for current preprocessing rules. Rebuilding: {cleaned_pt}")
    if os.path.exists(cleaned_csv):
        print(f"Legacy cleaned CSV found but current preprocessing rules require regeneration: {cleaned_csv}")

    print(f"Cleaned dataset not found. Running preprocessing for {model_name}...")
    preprocessing_map = {
        'MF': preprocess_mf,
        'RNN': preprocess_rnn,
        'LSTM': preprocess_lstm,
        'SASRec': preprocess_sasrec,
        'BERT4Rec': preprocess_bert4rec,
    }

    if model_name not in preprocessing_map:
        raise ValueError(f"Unknown model: {model_name}")

    return preprocessing_map[model_name](datasets_path, dataset_cleaned_path)


def ensure_generated_train_dataset(
    model_name: str,
    config: Dict,
    cleaned_file: str,
    dataset_cleaned_path: str = 'dataset_cleaned',
    train_dataset_path: str = 'train_dataset',
    force_rebuild: bool = False,
):
    train_file = generated_dataset_pt_path(model_name, 'train', train_dataset_path)
    if not force_rebuild and _cached_generated_train_dataset_is_fresh(cleaned_file, train_file):
        print(f"Generated train dataset found: {train_file}")
        return train_file

    print(f"Generated train dataset not found for {model_name}. Building it now...")
    generator_specs = {
        'MF': ('generate_train_test_dataset.mf_generate', 'generate_mf_datasets', {}),
        'RNN': ('generate_train_test_dataset.rnn_generate', 'generate_rnn_datasets', {'seq_length': config['RNN'].get('seq_length', 10)}),
        'LSTM': ('generate_train_test_dataset.lstm_generate', 'generate_lstm_datasets', {'seq_length': config['LSTM'].get('seq_length', 10)}),
        'SASRec': ('generate_train_test_dataset.sasrec_generate', 'generate_sasrec_datasets', {'max_seq_length': config['SASRec'].get('max_seq_length', 50)}),
        'BERT4Rec': ('generate_train_test_dataset.bert4rec_generate', 'generate_bert4rec_datasets', {'max_seq_length': config['BERT4Rec'].get('max_seq_length', 50)}),
    }
    module_name, function_name, kwargs = generator_specs[model_name]
    module = importlib.import_module(module_name)
    generator = getattr(module, function_name)
    return generator(
        dataset_cleaned_path=dataset_cleaned_path,
        train_dataset_path=train_dataset_path,
        **kwargs,
    )


def ensure_unified_test_dataset(
    config: Dict,
    dataset_cleaned_path: str = 'dataset_cleaned',
    test_dataset_path: str = 'test_dataset',
    force_rebuild: bool = False,
) -> str:
    required_history_length = _required_unified_history_length(config)
    source_cleaned_file = check_and_preprocess(UNIFIED_EVAL_SOURCE_MODEL, dataset_cleaned_path=dataset_cleaned_path)
    unified_test_file = unified_test_dataset_pt_path(test_dataset_path)

    if not force_rebuild and os.path.exists(unified_test_file):
        if os.path.getmtime(unified_test_file) >= os.path.getmtime(source_cleaned_file):
            payload = load_payload_pt(unified_test_file)
            if _unified_test_payload_matches_config(payload, required_history_length):
                print(f"Unified test dataset found: {unified_test_file}")
                return unified_test_file
        print(f"Unified test dataset is stale or incompatible. Rebuilding: {unified_test_file}")

    module = importlib.import_module('generate_train_test_dataset.unified_test_generate')
    generator = getattr(module, 'generate_unified_test_dataset')
    return generator(
        required_history_length=required_history_length,
        dataset_cleaned_path=dataset_cleaned_path,
        test_dataset_path=test_dataset_path,
        source_model_name=UNIFIED_EVAL_SOURCE_MODEL,
    )


def get_model_filename(
    model_name: str,
    config: Dict,
    use_small_dataset: bool = False,
    model_suffix: str = '',
) -> str:
    if model_name == 'MF':
        filename = f"MF_{config['latent_dim']}"
    else:
        model_config = config[model_name]
        if model_name in ['RNN', 'LSTM']:
            filename = f"{model_name}_{model_config['hidden_size']}_{model_config['num_layers']}"
        else:
            filename = f"{model_name}_{model_config['embedding_dim']}_{model_config['num_heads']}"

    if use_small_dataset:
        filename += "_small_dataset"
    if model_suffix:
        filename += model_suffix
    return filename


def _prepare_mf_evaluation_payload(unified_test_payload: Dict, model_metadata: Dict) -> Dict:
    # The unified test file keeps original ids so every model can be evaluated
    # on the same cases even though each backbone trains with its own index map.
    user_id_map = model_metadata['user_id_map']
    movie_id_map = model_metadata['movie_id_map']

    user_indices = []
    candidate_movie_indices = []
    positive_candidate_indices = []

    for user_id, candidate_movie_ids, positive_index in zip(
        unified_test_payload['user_id'],
        unified_test_payload['candidate_movie_ids'],
        unified_test_payload['positive_candidate_index'],
    ):
        user_idx = user_id_map.get(int(user_id))
        if user_idx is None:
            continue

        mapped_candidates = np.asarray([movie_id_map[int(movie_id)] for movie_id in candidate_movie_ids], dtype=np.int64)
        user_indices.append(int(user_idx))
        candidate_movie_indices.append(mapped_candidates)
        positive_candidate_indices.append(int(positive_index))

    return {
        'user_idx': np.asarray(user_indices, dtype=np.int64),
        'candidate_movie_indices': candidate_movie_indices,
        'positive_candidate_index': np.asarray(positive_candidate_indices, dtype=np.int64),
        'metadata': {
            'storage_format': 'pt_tensor_payload_v1',
            'evaluation_protocol': SAMPLED_EVAL_PROTOCOL,
            'source': 'unified_test',
        },
    }


def _prepare_sequence_evaluation_payload(unified_test_payload: Dict, model_metadata: Dict) -> Dict:
    movie_id_map = model_metadata['movie_id_map']
    seq_length = int(model_metadata['seq_length'])
    append_mask_token = bool(model_metadata.get('append_mask_token', False))

    sequences = []
    candidate_movie_indices = []
    positive_candidate_indices = []

    for observed_history_movie_ids, candidate_movie_ids, positive_index in zip(
        unified_test_payload['observed_history_movie_ids'],
        unified_test_payload['candidate_movie_ids'],
        unified_test_payload['positive_candidate_index'],
    ):
        mapped_history = np.asarray([movie_id_map[int(movie_id)] for movie_id in observed_history_movie_ids], dtype=np.int64)
        if mapped_history.size < seq_length:
            continue

        # Every sequence backbone sees the same original history, then truncates
        # to its own maximum context length during remapping.
        history_tail = mapped_history[-seq_length:]
        if append_mask_token:
            sequence = np.empty(seq_length + 1, dtype=np.int64)
            sequence[:-1] = history_tail
            sequence[-1] = len(movie_id_map)
        else:
            sequence = history_tail.copy()

        mapped_candidates = np.asarray([movie_id_map[int(movie_id)] for movie_id in candidate_movie_ids], dtype=np.int64)
        sequences.append(sequence)
        candidate_movie_indices.append(mapped_candidates)
        positive_candidate_indices.append(int(positive_index))

    input_sequence_length = seq_length + (1 if append_mask_token else 0)
    return {
        'input_sequence_indices': (
            np.stack(sequences, axis=0).astype(np.int64, copy=False)
            if sequences else
            np.empty((0, input_sequence_length), dtype=np.int64)
        ),
        'candidate_movie_indices': candidate_movie_indices,
        'positive_candidate_index': np.asarray(positive_candidate_indices, dtype=np.int64),
        'metadata': {
            'storage_format': 'pt_tensor_payload_v1',
            'evaluation_protocol': SAMPLED_EVAL_PROTOCOL,
            'source': 'unified_test',
            'seq_length': seq_length,
            'append_mask_token': append_mask_token,
        },
    }


def prepare_evaluation_payload(model_name: str, unified_test_payload: Dict, model_metadata: Dict) -> Dict:
    if model_name == 'MF':
        return _prepare_mf_evaluation_payload(unified_test_payload, model_metadata)
    return _prepare_sequence_evaluation_payload(unified_test_payload, model_metadata)


def _gather_mf_candidate_scores(model, user_idx_batch: torch.Tensor, candidate_batch: torch.Tensor) -> torch.Tensor:
    expanded_user_indices = user_idx_batch.unsqueeze(1).expand(-1, candidate_batch.size(1))
    return model.model.score_items(expanded_user_indices, candidate_batch)


def _gather_sequence_candidate_scores(model, sequence_batch: torch.Tensor, candidate_batch: torch.Tensor) -> torch.Tensor:
    context = model.model.encode_context(sequence_batch)
    return model.model.score_items(context.unsqueeze(1), candidate_batch)


def _compute_sampled_ranking_metrics(score_vector: torch.Tensor, positive_index: int, top_k: int) -> Dict[str, float]:
    positive_index = int(positive_index)
    positive_score = score_vector[positive_index]
    ranking_order = torch.argsort(score_vector, descending=True)
    rank = int((ranking_order == positive_index).nonzero(as_tuple=False)[0].item()) + 1

    hit_rate = 1.0 if rank <= top_k else 0.0
    recall = hit_rate
    ndcg = (1.0 / np.log2(rank + 1.0)) if rank <= top_k else 0.0
    mrr = (1.0 / rank) if rank <= top_k else 0.0

    negative_mask = torch.ones(score_vector.size(0), dtype=torch.bool, device=score_vector.device)
    negative_mask[positive_index] = False
    negative_scores = score_vector[negative_mask]
    if negative_scores.numel() == 0:
        sampled_auc = 1.0
    else:
        sampled_auc = (
            (positive_score > negative_scores).float().mean()
            + 0.5 * (positive_score == negative_scores).float().mean()
        ).item()

    return {
        'hit_rate_at_10': float(hit_rate),
        'recall_at_10': float(recall),
        'ndcg_at_10': float(ndcg),
        'mrr_at_10': float(mrr),
        'sampled_auc': float(sampled_auc),
    }


def evaluate_model(model_name: str, model, test_payload, batch_size: int = 256) -> Dict:
    num_samples = _payload_length(test_payload)
    if num_samples == 0:
        return {
            'hit_rate_at_10': 0.0,
            'recall_at_10': 0.0,
            'ndcg_at_10': 0.0,
            'mrr_at_10': 0.0,
            'sampled_auc': 0.0,
            'evaluated_cases': 0,
            'num_test_samples': 0,
        }

    hit_rate_scores = []
    recall_scores = []
    ndcg_scores = []
    mrr_scores = []
    auc_scores = []

    print(f"Sampled evaluation cases: {num_samples} (top_k={SAMPLED_EVAL_TOP_K})")
    with torch.no_grad():
        for start in range(0, num_samples, batch_size):
            end = min(start + batch_size, num_samples)
            candidate_batch = torch.as_tensor(
                np.stack(test_payload['candidate_movie_indices'][start:end], axis=0),
                dtype=torch.long,
                device=model.device,
            )

            if model_name == 'MF':
                user_idx_batch = torch.as_tensor(test_payload['user_idx'][start:end], dtype=torch.long, device=model.device)
                score_matrix = _gather_mf_candidate_scores(model, user_idx_batch, candidate_batch)
            else:
                sequence_batch = torch.as_tensor(test_payload['input_sequence_indices'][start:end], dtype=torch.long, device=model.device)
                score_matrix = _gather_sequence_candidate_scores(model, sequence_batch, candidate_batch)

            for row_idx in range(end - start):
                payload_idx = start + row_idx
                metrics = _compute_sampled_ranking_metrics(
                    score_vector=score_matrix[row_idx],
                    positive_index=test_payload['positive_candidate_index'][payload_idx],
                    top_k=SAMPLED_EVAL_TOP_K,
                )
                hit_rate_scores.append(metrics['hit_rate_at_10'])
                recall_scores.append(metrics['recall_at_10'])
                ndcg_scores.append(metrics['ndcg_at_10'])
                mrr_scores.append(metrics['mrr_at_10'])
                auc_scores.append(metrics['sampled_auc'])

    return {
        'hit_rate_at_10': float(np.mean(hit_rate_scores)) if hit_rate_scores else 0.0,
        'recall_at_10': float(np.mean(recall_scores)) if recall_scores else 0.0,
        'ndcg_at_10': float(np.mean(ndcg_scores)) if ndcg_scores else 0.0,
        'mrr_at_10': float(np.mean(mrr_scores)) if mrr_scores else 0.0,
        'sampled_auc': float(np.mean(auc_scores)) if auc_scores else 0.0,
        'evaluated_cases': int(len(hit_rate_scores)),
        'num_test_samples': int(num_samples),
    }


def _build_model(model_name: str, config: Dict):
    if model_name == 'MF':
        return MatrixFactorization(latent_dim=config.get('latent_dim', 50))
    if model_name == 'RNN':
        model_config = config['RNN']
        return RNNRecommender(
            embedding_dim=model_config.get('embedding_dim', 64),
            hidden_size=model_config.get('hidden_size', 128),
            num_layers=model_config.get('num_layers', 2),
            dropout=model_config.get('dropout', 0.2),
            seq_length=model_config.get('seq_length', 10),
        )
    if model_name == 'LSTM':
        model_config = config['LSTM']
        return LSTMRecommender(
            embedding_dim=model_config.get('embedding_dim', 64),
            hidden_size=model_config.get('hidden_size', 128),
            num_layers=model_config.get('num_layers', 2),
            dropout=model_config.get('dropout', 0.2),
            seq_length=model_config.get('seq_length', 10),
        )
    if model_name == 'SASRec':
        model_config = config['SASRec']
        return SASRecRecommender(
            embedding_dim=model_config.get('embedding_dim', 128),
            num_heads=model_config.get('num_heads', 4),
            num_layers=model_config.get('num_layers', 2),
            dropout=model_config.get('dropout', 0.1),
            max_seq_length=model_config.get('max_seq_length', 50),
        )
    if model_name == 'BERT4Rec':
        model_config = config['BERT4Rec']
        return BERT4RecRecommender(
            embedding_dim=model_config.get('embedding_dim', 128),
            num_heads=model_config.get('num_heads', 4),
            num_layers=model_config.get('num_layers', 2),
            dropout=model_config.get('dropout', 0.1),
            max_seq_length=model_config.get('max_seq_length', 50),
        )
    raise ValueError(f"Unknown model: {model_name}")


def train_model(
    model_name: str = None,
    config_path: str = 'model_config.json',
    policy_path: str = 'train_policy.json',
    custom_config: Dict = None,
    custom_policy: Dict = None,
    model_suffix: str = '',
    model_filename_override: str = None,
) -> Dict:
    start_time = time.perf_counter()
    config = custom_config if custom_config is not None else load_config(config_path)
    policy = custom_policy if custom_policy is not None else load_train_policy(policy_path)
    model_name = model_name or config.get('model_name', 'MF')

    print(f"\n{'=' * 50}")
    print(f"Training {model_name} model")
    print(f"{'=' * 50}\n")

    cleaned_file = check_and_preprocess(model_name)
    generated_train_file = ensure_generated_train_dataset(model_name, config, cleaned_file)
    unified_test_file = ensure_unified_test_dataset(config)

    print("Loading generated train dataset and unified test dataset...")
    train_payload = load_generated_dataset_payload(model_name, 'train', 'train_dataset')
    unified_test_payload = load_payload_pt(unified_test_file)
    if not _generated_payload_matches_config(model_name, config, train_payload):
        print(f"Cached binary datasets are incompatible with current {model_name} settings. Regenerating.")
        generated_train_file = ensure_generated_train_dataset(
            model_name,
            config,
            cleaned_file,
            dataset_cleaned_path='dataset_cleaned',
            train_dataset_path='train_dataset',
            force_rebuild=True,
        )
        train_payload = load_generated_dataset_payload(model_name, 'train', 'train_dataset')
    if not _unified_test_payload_matches_config(unified_test_payload, _required_unified_history_length(config)):
        print("Cached unified test dataset is incompatible with current settings. Regenerating.")
        unified_test_file = ensure_unified_test_dataset(config, force_rebuild=True)
        unified_test_payload = load_payload_pt(unified_test_file)

    use_small_dataset = policy.get('small_dataset', False)
    if use_small_dataset:
        small_size = max(int(_payload_length(train_payload) * 0.01), 100)
        train_payload = slice_payload(train_payload, small_size)
        unified_test_payload = _slice_test_payload(unified_test_payload, max(int(_payload_length(unified_test_payload) * 0.01), 20))
        print(f"Using small dataset mode: train={_payload_length(train_payload)}, unified_test={_payload_length(unified_test_payload)}")

    mappings = train_payload['metadata']
    model = _build_model(model_name, config)
    evaluation_payload = prepare_evaluation_payload(model_name, unified_test_payload, mappings)

    print(f"Train rows: {_payload_length(train_payload)}, Unified test cases: {_payload_length(evaluation_payload)}")
    print(f"Mapped users: {mappings['n_users']}, mapped movies: {mappings['n_movies']}")

    if model_name == 'MF':
        train_dataset = GeneratedMFDataset(train_payload)
        global_mean = float(load_cleaned_data(model_name)['rating'].mean())
        results = model.fit(
            train_dataset=train_dataset,
            n_users=mappings['n_users'],
            n_movies=mappings['n_movies'],
            global_mean=global_mean,
            learning_rate=policy.get('mf_learning_rate', 0.01),
            regularization=policy.get('mf_regularization', 0.01),
            iterations=policy.get('mf_iterations', 100),
            batch_size=policy.get('batch_size', 1024),
            adaptive_stage_training=policy.get('adaptive_stage_training', False),
            fixed_epochs=policy.get('fixed_epochs'),
            stage_epochs=policy.get('stage_epochs', 5),
            adaptive_ratio=policy.get('adaptive_ratio', 0.9),
            min_delta=policy.get('min_delta', 0.001),
            max_epochs=policy.get('max_epochs'),
        )
    else:
        train_dataset = GeneratedSequenceTrainDataset(train_payload)
        results = model.fit(
            train_dataset=train_dataset,
            n_movies=mappings['n_movies'],
            batch_size=policy.get('batch_size', 256),
            epochs=policy.get('epochs', 10),
            learning_rate=policy.get('learning_rate', 0.001),
            weight_decay=policy.get('weight_decay', 0.0001),
            adaptive_stage_training=policy.get('adaptive_stage_training', False),
            fixed_epochs=policy.get('fixed_epochs'),
            stage_epochs=policy.get('stage_epochs', 5),
            adaptive_ratio=policy.get('adaptive_ratio', 0.9),
            min_delta=policy.get('min_delta', 0.001),
            max_epochs=policy.get('max_epochs'),
        )

    evaluation = evaluate_model(model_name, model, evaluation_payload, batch_size=policy.get('batch_size', 256))

    os.makedirs('models', exist_ok=True)
    model_filename = model_filename_override or get_model_filename(
        model_name=model_name,
        config=config,
        use_small_dataset=use_small_dataset,
        model_suffix=model_suffix,
    )
    model_path = os.path.join('models', model_filename + ('.pkl' if model_name == 'MF' else '.pth'))
    model.save(model_path)
    elapsed_seconds = time.perf_counter() - start_time

    print(f"\n{'=' * 50}")
    print("Training completed!")
    print(f"Cleaned source: {cleaned_file}")
    print(f"Generated train dataset: {generated_train_file}")
    print(f"Unified test dataset: {unified_test_file}")
    if use_small_dataset:
        print("Note: Model trained on small dataset subset")
    print(f"Model saved to: {model_path}")
    print(
        f"Training summary: epochs={results.get('epochs_trained')}, "
        f"final_loss={results.get('final_loss', 0.0):.4f}, "
        f"stopping_reason={results.get('stopping_reason', 'n/a')}"
    )
    print(
        "Test metrics: "
        f"HitRate@10={evaluation['hit_rate_at_10']:.4f}, "
        f"Recall@10={evaluation['recall_at_10']:.4f}, "
        f"NDCG@10={evaluation['ndcg_at_10']:.4f}, "
        f"MRR@10={evaluation['mrr_at_10']:.4f}, "
        f"SampledAUC={evaluation['sampled_auc']:.4f}"
    )
    print(f"Elapsed time: {elapsed_seconds:.2f}s")
    print(f"{'=' * 50}\n")

    return {
        'model_name': model_name,
        'model_filename': model_filename,
        'model_path': model_path,
        'results': results,
        'evaluation': evaluation,
        'use_small_dataset': bool(use_small_dataset),
        'train_size': int(_payload_length(train_payload)),
        'test_size': int(_payload_length(evaluation_payload)),
        'training_time_seconds': float(elapsed_seconds),
    }


if __name__ == '__main__':
    selected_model = sys.argv[1] if len(sys.argv) > 1 else None
    train_model(model_name=selected_model)
