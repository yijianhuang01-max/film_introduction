"""
Shared helpers for persistent train/test dataset generation.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

try:
    from utils.binary_dataset_io import generated_dataset_pt_path, save_payload_pt
    from utils.data_loader import load_cleaned_data, split_train_test, split_train_test_by_user_time
except ModuleNotFoundError:
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from utils.binary_dataset_io import generated_dataset_pt_path, save_payload_pt
    from utils.data_loader import load_cleaned_data, split_train_test, split_train_test_by_user_time


POSITIVE_RATING_THRESHOLD = 4.0
LOW_RATING_THRESHOLD = 2.0
PROGRESS_EVERY_USERS = 20_000 
SAMPLED_EVAL_NEGATIVE_COUNT = 200
SAMPLED_EVAL_PROTOCOL = 'sampled_explicit_low_head_mid_tail_v1'


def load_cleaned_model_data(model_name: str, dataset_cleaned_path: str = 'dataset_cleaned') -> pd.DataFrame:
    data = load_cleaned_data(model_name, dataset_cleaned_path=dataset_cleaned_path)
    return data.sort_values(['userId', 'timestamp', 'movieId'], kind='mergesort').reset_index(drop=True)


def _make_progress_logger(stage_name: str, total_users: int, every_users: int = PROGRESS_EVERY_USERS):
    start_time = time.perf_counter()

    def log(current_users: int):
        if current_users <= 0:
            return
        if current_users == total_users or current_users % every_users == 0:
            elapsed = time.perf_counter() - start_time
            print(f"{stage_name}: processed {current_users:,}/{total_users:,} users in {elapsed:.1f}s")

    return log


def build_index_maps(data: pd.DataFrame) -> Dict[str, Dict[int, int]]:
    user_ids = sorted(data['userId'].unique().tolist())
    movie_ids = sorted(data['movieId'].unique().tolist())
    user_id_map = {int(user_id): idx for idx, user_id in enumerate(user_ids)}
    movie_id_map = {int(movie_id): idx for idx, movie_id in enumerate(movie_ids)}
    reverse_movie_id_map = {idx: movie_id for movie_id, idx in movie_id_map.items()}
    return {
        'user_id_map': user_id_map,
        'movie_id_map': movie_id_map,
        'reverse_movie_id_map': reverse_movie_id_map,
    }


def build_payload_metadata(
    model_name: str,
    user_id_map: Dict[int, int],
    movie_id_map: Dict[int, int],
    reverse_movie_id_map: Dict[int, int],
    seq_length: int | None = None,
    append_mask_token: bool = False,
    split_strategy: str = 'movie_global_coverage_split',
) -> Dict:
    metadata = {
        'model_name': model_name,
        'user_id_map': user_id_map,
        'movie_id_map': movie_id_map,
        'reverse_movie_id_map': reverse_movie_id_map,
        'n_users': int(len(user_id_map)),
        'n_movies': int(len(movie_id_map)),
        'storage_format': 'pt_tensor_payload_v1',
        'split_strategy': split_strategy,
        'evaluation_protocol': SAMPLED_EVAL_PROTOCOL,
        'sampled_negative_count': int(SAMPLED_EVAL_NEGATIVE_COUNT),
    }
    if seq_length is not None:
        metadata['seq_length'] = int(seq_length)
        metadata['append_mask_token'] = bool(append_mask_token)
        metadata['input_sequence_length'] = int(seq_length + (1 if append_mask_token else 0))
    return metadata


def build_popularity_pools_from_counts(movie_counts: np.ndarray) -> Dict[str, np.ndarray]:
    n_movies = int(len(movie_counts))
    if n_movies == 0:
        empty = np.empty(0, dtype=np.int64)
        return {'head': empty, 'mid': empty, 'tail': empty}

    ranked_desc = np.argsort(movie_counts)[::-1].astype(np.int64, copy=False)
    ranked_asc = ranked_desc[::-1]

    head_size = max(1, min(5_000, int(np.ceil(n_movies * 0.10))))
    mid_start = head_size
    mid_size = max(1, min(10_000, int(np.ceil(n_movies * 0.30))))
    mid_end = min(n_movies, mid_start + mid_size)
    tail_size = max(1, min(5_000, int(np.ceil(n_movies * 0.20))))

    head_pool = ranked_desc[:head_size]
    mid_pool = ranked_desc[mid_start:mid_end]
    tail_pool = ranked_asc[:tail_size]

    if mid_pool.size == 0:
        mid_pool = head_pool[:1].copy()
    return {
        'head': head_pool.astype(np.int64, copy=False),
        'mid': mid_pool.astype(np.int64, copy=False),
        'tail': tail_pool.astype(np.int64, copy=False),
    }


def _sample_unique_from_pool(
    rng,
    pool: np.ndarray,
    target_count: int,
    collected: list[int],
    used: set[int],
    blocked: set[int],
):
    if target_count <= 0 or pool.size == 0:
        return

    for _ in range(target_count * 32):
        if len(collected) >= target_count:
            break
        candidate = int(pool[rng.integers(0, len(pool))])
        if candidate in used or candidate in blocked:
            continue
        used.add(candidate)
        collected.append(candidate)


def build_sampled_eval_candidate_row(
    rng,
    positive_movie_idx: int,
    explicit_negative_candidates: list[int],
    blocked_unseen_indices: set[int],
    head_pool: np.ndarray,
    mid_pool: np.ndarray,
    tail_pool: np.ndarray,
    n_movies: int,
    negative_count: int = SAMPLED_EVAL_NEGATIVE_COUNT,
) -> Dict:
    negatives = []
    used_negative_indices = set()
    blocked_negative_indices = {int(positive_movie_idx)}

    explicit_pool = np.asarray(sorted(set(int(value) for value in explicit_negative_candidates if int(value) != positive_movie_idx)), dtype=np.int64)
    explicit_unique = set(explicit_pool.tolist())
    explicit_outside_blocked = sum(1 for value in explicit_unique if value not in blocked_unseen_indices)
    available_unseen_count = max(n_movies - len(blocked_unseen_indices.union(blocked_negative_indices)), 0)
    available_negative_count = len(explicit_unique) + max(available_unseen_count - explicit_outside_blocked, 0)
    effective_negative_count = min(int(negative_count), int(available_negative_count))

    explicit_target = min(40, effective_negative_count)
    _sample_unique_from_pool(
        rng,
        explicit_pool,
        explicit_target,
        negatives,
        used_negative_indices,
        blocked_negative_indices,
    )

    component_plan = [
        (head_pool, 80),
        (mid_pool, 50),
        (tail_pool, 30),
    ]
    for pool, target in component_plan:
        current_target = min(len(negatives) + target, int(effective_negative_count))
        _sample_unique_from_pool(
            rng,
            pool,
            current_target,
            negatives,
            used_negative_indices,
            blocked_negative_indices.union(blocked_unseen_indices),
        )

    max_random_attempts = max(int(effective_negative_count) * 64, 64)
    random_attempts = 0
    while len(negatives) < int(effective_negative_count) and random_attempts < max_random_attempts:
        random_attempts += 1
        candidate = int(rng.integers(0, n_movies))
        if candidate in used_negative_indices or candidate in blocked_negative_indices or candidate in blocked_unseen_indices:
            continue
        used_negative_indices.add(candidate)
        negatives.append(candidate)

    candidates = np.empty(len(negatives) + 1, dtype=np.int64)
    candidates[0] = int(positive_movie_idx)
    candidates[1:] = np.asarray(negatives[:negative_count], dtype=np.int64)
    permutation = rng.permutation(len(candidates))
    candidates = candidates[permutation]
    positive_position = int(np.flatnonzero(candidates == int(positive_movie_idx))[0])
    return {
        'candidate_movie_indices': candidates,
        'positive_candidate_index': positive_position,
    }


def build_mf_train_rows(train_data: pd.DataFrame, user_id_map: Dict[int, int], movie_id_map: Dict[int, int], random_state: int = 42) -> Dict:
    rng = np.random.default_rng(random_state)
    reverse_movie_id_map = {idx: movie_id for movie_id, idx in movie_id_map.items()}

    movie_counts_series = train_data['movieId'].value_counts()
    movie_counts = np.zeros(len(movie_id_map), dtype=np.int64)
    for movie_id, count in movie_counts_series.items():
        if int(movie_id) in movie_id_map:
            movie_counts[movie_id_map[int(movie_id)]] = int(count)

    ranked_movies = np.argsort(movie_counts)
    top_k = max(1, min(5000, len(ranked_movies)))
    popular_movie_indices = ranked_movies[::-1][:top_k].astype(np.int64, copy=False)
    tail_movie_indices = ranked_movies[:top_k].astype(np.int64, copy=False)

    total_users = int(train_data['userId'].nunique())
    log_progress = _make_progress_logger('MF train dataset generation', total_users)

    user_indices = []
    pos_movie_indices = []
    negative_movie_indices = []
    sample_weights = []

    for processed_users, (user_id, group) in enumerate(train_data.groupby('userId', sort=False), start=1):
        interacted_movies = {int(movie_id) for movie_id in group['movieId'].tolist() if int(movie_id) in movie_id_map}
        if not interacted_movies:
            continue

        positive_candidates = [
            movie_id_map[int(movie_id)]
            for movie_id, rating in zip(group['movieId'].tolist(), group['rating'].tolist())
            if int(movie_id) in movie_id_map and float(rating) >= POSITIVE_RATING_THRESHOLD
        ]
        low_rated_candidates = [
            movie_id_map[int(movie_id)]
            for movie_id, rating in zip(group['movieId'].tolist(), group['rating'].tolist())
            if int(movie_id) in movie_id_map and float(rating) <= LOW_RATING_THRESHOLD
        ]
        if not positive_candidates:
            log_progress(processed_users)
            continue

        user_idx = int(user_id_map[int(user_id)])
        for positive_movie_idx in positive_candidates:
            negative_movie_idx = _sample_mf_negative(
                rng=rng,
                interacted_movies=interacted_movies,
                low_rated_movie_indices=low_rated_candidates,
                positive_movie_idx=positive_movie_idx,
                reverse_movie_id_map=reverse_movie_id_map,
                popular_movie_indices=popular_movie_indices,
                tail_movie_indices=tail_movie_indices,
                n_movies=len(movie_id_map),
            )
            user_indices.append(user_idx)
            pos_movie_indices.append(int(positive_movie_idx))
            negative_movie_indices.append(int(negative_movie_idx))
            sample_weights.append(float(max(int(movie_counts[positive_movie_idx]), 1) ** (-0.35)))
        log_progress(processed_users)

    sample_weights_array = np.asarray(sample_weights, dtype=np.float32)
    if sample_weights_array.size > 0:
        sample_weights_array = sample_weights_array / max(float(sample_weights_array.mean()), 1e-8)

    return {
        'user_idx': np.asarray(user_indices, dtype=np.int64),
        'pos_movie_idx': np.asarray(pos_movie_indices, dtype=np.int64),
        'negative_movie_idx': np.asarray(negative_movie_indices, dtype=np.int64),
        'sample_weight': sample_weights_array,
    }


def build_mf_test_rows(train_data: pd.DataFrame, test_data: pd.DataFrame, user_id_map: Dict[int, int], movie_id_map: Dict[int, int]) -> Dict:
    rng = np.random.default_rng(42)
    movie_counts = np.zeros(len(movie_id_map), dtype=np.int64)
    for movie_id, count in train_data['movieId'].value_counts().items():
        mapped_idx = movie_id_map.get(int(movie_id))
        if mapped_idx is not None:
            movie_counts[int(mapped_idx)] = int(count)
    popularity_pools = build_popularity_pools_from_counts(movie_counts)

    total_users = min(int(train_data['userId'].nunique()), int(test_data['userId'].nunique()))
    log_progress = _make_progress_logger('MF test dataset generation', total_users)

    user_ids = []
    user_indices = []
    seen_movie_indices = []
    target_movie_indices = []
    target_ratings = []
    candidate_movie_indices = []
    positive_candidate_indices = []

    train_iter = iter(train_data.groupby('userId', sort=False))
    test_iter = iter(test_data.groupby('userId', sort=False))
    train_current = next(train_iter, None)
    test_current = next(test_iter, None)
    processed_users = 0

    while train_current is not None and test_current is not None:
        train_user_id, train_group = train_current
        test_user_id, test_group = test_current
        train_user_id = int(train_user_id)
        test_user_id = int(test_user_id)

        if train_user_id < test_user_id:
            train_current = next(train_iter, None)
            continue
        if test_user_id < train_user_id:
            test_current = next(test_iter, None)
            continue

        test_pairs = [
            (int(movie_id_map[int(movie_id)]), float(rating))
            for movie_id, rating in zip(test_group['movieId'].tolist(), test_group['rating'].tolist())
            if int(movie_id) in movie_id_map
        ]
        selected_positive = next(((movie_idx, rating) for movie_idx, rating in test_pairs if rating >= POSITIVE_RATING_THRESHOLD), None)
        if selected_positive is not None:
            seen = np.asarray([
                int(movie_id_map[int(movie_id)])
                for movie_id in train_group['movieId'].tolist()
                if int(movie_id) in movie_id_map
            ], dtype=np.int64)
            explicit_low_rated = [
                int(movie_id_map[int(movie_id)])
                for movie_id, rating in zip(train_group['movieId'].tolist(), train_group['rating'].tolist())
                if int(movie_id) in movie_id_map and float(rating) <= LOW_RATING_THRESHOLD
            ]
            sampled_row = build_sampled_eval_candidate_row(
                rng=rng,
                positive_movie_idx=int(selected_positive[0]),
                explicit_negative_candidates=explicit_low_rated,
                blocked_unseen_indices=set(seen.tolist()),
                head_pool=popularity_pools['head'],
                mid_pool=popularity_pools['mid'],
                tail_pool=popularity_pools['tail'],
                n_movies=len(movie_id_map),
            )
            user_ids.append(train_user_id)
            user_indices.append(int(user_id_map[train_user_id]))
            seen_movie_indices.append(seen)
            target_movie_indices.append(int(selected_positive[0]))
            target_ratings.append(float(selected_positive[1]))
            candidate_movie_indices.append(sampled_row['candidate_movie_indices'])
            positive_candidate_indices.append(int(sampled_row['positive_candidate_index']))

        processed_users += 1
        log_progress(processed_users)
        train_current = next(train_iter, None)
        test_current = next(test_iter, None)

    return {
        'user_id': np.asarray(user_ids, dtype=np.int64),
        'user_idx': np.asarray(user_indices, dtype=np.int64),
        'seen_movie_indices': seen_movie_indices,
        'target_movie_idx': np.asarray(target_movie_indices, dtype=np.int64),
        'target_rating': np.asarray(target_ratings, dtype=np.float32),
        'candidate_movie_indices': candidate_movie_indices,
        'positive_candidate_index': np.asarray(positive_candidate_indices, dtype=np.int64),
    }


def build_sequence_train_rows(
    train_data: pd.DataFrame,
    user_id_map: Dict[int, int],
    movie_id_map: Dict[int, int],
    seq_length: int,
    append_mask_token: bool,
    random_state: int = 42,
) -> Dict:
    rng = np.random.default_rng(random_state)
    movie_indices = train_data['movieId'].map(movie_id_map).to_numpy(dtype=np.int64, copy=False)
    timestamps = train_data['timestamp'].to_numpy(dtype=np.int64, copy=False)
    time_buckets = build_time_buckets(timestamps)

    global_movie_counts = np.bincount(movie_indices, minlength=len(movie_id_map)).astype(np.int64, copy=False)
    global_pool = top_pool(global_movie_counts)
    tail_pool = tail_pool_from_counts(global_movie_counts)
    bucket_counts = build_bucket_movie_counts(movie_indices, time_buckets, len(movie_id_map))
    bucket_pools = [top_pool(bucket_counts[idx]) for idx in range(bucket_counts.shape[0])]

    total_users = int(train_data['userId'].nunique())
    log_progress = _make_progress_logger('Sequence train dataset generation', total_users)

    user_indices = []
    sequences = []
    target_movie_indices = []
    negative_movie_indices = []
    sample_weights = []
    target_ratings = []

    for processed_users, (user_id, group) in enumerate(train_data.groupby('userId', sort=False), start=1):
        user_movies = group['movieId'].map(movie_id_map).to_numpy(dtype=np.int64, copy=False)
        user_ratings = group['rating'].to_numpy(dtype=np.float32, copy=False)
        user_buckets = build_time_buckets(group['timestamp'].to_numpy(dtype=np.int64, copy=False))
        if len(user_movies) <= seq_length:
            log_progress(processed_users)
            continue

        user_full_item_set = set(user_movies.tolist())
        low_rated_history = []
        history_windows = np.lib.stride_tricks.sliding_window_view(user_movies, seq_length)[:len(user_movies) - seq_length]

        user_idx = int(user_id_map[int(user_id)])
        for relative_position in range(seq_length, len(user_movies)):
            current_rating = float(user_ratings[relative_position])
            current_movie_idx = int(user_movies[relative_position])
            if current_rating < POSITIVE_RATING_THRESHOLD:
                if current_rating <= LOW_RATING_THRESHOLD:
                    low_rated_history.append(current_movie_idx)
                continue

            window_idx = relative_position - seq_length
            history_indices = history_windows[window_idx].astype(np.int64, copy=False)
            target_bucket = int(user_buckets[relative_position])
            negative_movie_idx = _sample_sequence_negative(
                rng=rng,
                user_full_item_set=user_full_item_set,
                low_rated_history=low_rated_history,
                positive_movie_idx=current_movie_idx,
                target_bucket=target_bucket,
                bucket_pool=bucket_pools[target_bucket],
                global_pool=global_pool,
                tail_pool=tail_pool,
                n_movies=len(movie_id_map),
            )

            if append_mask_token:
                input_sequence = np.empty(seq_length + 1, dtype=np.int64)
                input_sequence[:-1] = history_indices
                input_sequence[-1] = len(movie_id_map)
            else:
                input_sequence = history_indices.copy()

            sample_weight = float(
                (max(int(global_movie_counts[current_movie_idx]), 1) ** (-0.35))
                * (max(int(bucket_counts[target_bucket, current_movie_idx]), 1) ** (-0.20))
            )
            user_indices.append(user_idx)
            sequences.append(input_sequence)
            target_movie_indices.append(current_movie_idx)
            negative_movie_indices.append(int(negative_movie_idx))
            sample_weights.append(sample_weight)
            target_ratings.append(current_rating)

        log_progress(processed_users)

    sample_weights_array = np.asarray(sample_weights, dtype=np.float32)
    if sample_weights_array.size > 0:
        sample_weights_array = sample_weights_array / max(float(sample_weights_array.mean()), 1e-8)

    input_sequence_length = seq_length + (1 if append_mask_token else 0)
    sequence_array = (
        np.stack(sequences, axis=0).astype(np.int64, copy=False)
        if sequences else
        np.empty((0, input_sequence_length), dtype=np.int64)
    )

    return {
        'user_idx': np.asarray(user_indices, dtype=np.int64),
        'input_sequence_indices': sequence_array,
        'target_movie_idx': np.asarray(target_movie_indices, dtype=np.int64),
        'negative_movie_idx': np.asarray(negative_movie_indices, dtype=np.int64),
        'sample_weight': sample_weights_array,
        'target_rating': np.asarray(target_ratings, dtype=np.float32),
    }


def build_sequence_test_rows(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    user_id_map: Dict[int, int],
    movie_id_map: Dict[int, int],
    seq_length: int,
    append_mask_token: bool,
) -> Dict:
    rng = np.random.default_rng(42)
    train_movie_indices = train_data['movieId'].map(movie_id_map).to_numpy(dtype=np.int64, copy=False)
    movie_counts = np.bincount(train_movie_indices, minlength=len(movie_id_map)).astype(np.int64, copy=False)
    popularity_pools = build_popularity_pools_from_counts(movie_counts)

    total_users = min(int(train_data['userId'].nunique()), int(test_data['userId'].nunique()))
    log_progress = _make_progress_logger('Sequence test dataset generation', total_users)

    user_ids = []
    user_indices = []
    sequences = []
    seen_movie_indices = []
    target_movie_indices = []
    target_ratings = []
    candidate_movie_indices = []
    positive_candidate_indices = []

    train_iter = iter(train_data.groupby('userId', sort=False))
    test_iter = iter(test_data.groupby('userId', sort=False))
    train_current = next(train_iter, None)
    test_current = next(test_iter, None)
    processed_users = 0

    while train_current is not None and test_current is not None:
        train_user_id, train_group = train_current
        test_user_id, test_group = test_current
        train_user_id = int(train_user_id)
        test_user_id = int(test_user_id)

        if train_user_id < test_user_id:
            train_current = next(train_iter, None)
            continue
        if test_user_id < train_user_id:
            test_current = next(test_iter, None)
            continue

        mapped_train_history = np.asarray([
            int(movie_id_map[int(movie_id)])
            for movie_id in train_group['movieId'].tolist()
            if int(movie_id) in movie_id_map
        ], dtype=np.int64)
        if mapped_train_history.size >= seq_length:
            test_movies = [
                int(movie_id_map[int(movie_id)])
                for movie_id in test_group['movieId'].tolist()
                if int(movie_id) in movie_id_map
            ]
            test_ratings = [
                float(rating)
                for movie_id, rating in zip(test_group['movieId'].tolist(), test_group['rating'].tolist())
                if int(movie_id) in movie_id_map
            ]
            selected_position = None
            for position, rating in enumerate(test_ratings):
                observed_prefix_length = mapped_train_history.size + position
                if rating >= POSITIVE_RATING_THRESHOLD and observed_prefix_length >= seq_length:
                    selected_position = position
                    break

            if selected_position is not None:
                observed_history = np.concatenate([
                    mapped_train_history,
                    np.asarray(test_movies[:selected_position], dtype=np.int64),
                ]).astype(np.int64, copy=False)
                history_tail = observed_history[-seq_length:]
                if append_mask_token:
                    input_sequence = np.empty(seq_length + 1, dtype=np.int64)
                    input_sequence[:-1] = history_tail
                    input_sequence[-1] = len(movie_id_map)
                else:
                    input_sequence = history_tail.copy()

                explicit_low_rated = [
                    int(movie_idx)
                    for movie_idx, rating in zip(observed_history.tolist(), list(train_group['rating'].to_numpy(dtype=np.float32, copy=False)) + test_ratings[:selected_position])
                    if float(rating) <= LOW_RATING_THRESHOLD
                ]
                sampled_row = build_sampled_eval_candidate_row(
                    rng=rng,
                    positive_movie_idx=int(test_movies[selected_position]),
                    explicit_negative_candidates=explicit_low_rated,
                    blocked_unseen_indices=set(observed_history.tolist()),
                    head_pool=popularity_pools['head'],
                    mid_pool=popularity_pools['mid'],
                    tail_pool=popularity_pools['tail'],
                    n_movies=len(movie_id_map),
                )
                user_ids.append(train_user_id)
                user_indices.append(int(user_id_map[train_user_id]))
                sequences.append(input_sequence)
                seen_movie_indices.append(observed_history)
                target_movie_indices.append(int(test_movies[selected_position]))
                target_ratings.append(float(test_ratings[selected_position]))
                candidate_movie_indices.append(sampled_row['candidate_movie_indices'])
                positive_candidate_indices.append(int(sampled_row['positive_candidate_index']))

        processed_users += 1
        log_progress(processed_users)
        train_current = next(train_iter, None)
        test_current = next(test_iter, None)

    input_sequence_length = seq_length + (1 if append_mask_token else 0)
    sequence_array = (
        np.stack(sequences, axis=0).astype(np.int64, copy=False)
        if sequences else
        np.empty((0, input_sequence_length), dtype=np.int64)
    )
    return {
        'user_id': np.asarray(user_ids, dtype=np.int64),
        'user_idx': np.asarray(user_indices, dtype=np.int64),
        'input_sequence_indices': sequence_array,
        'seen_movie_indices': seen_movie_indices,
        'target_movie_idx': np.asarray(target_movie_indices, dtype=np.int64),
        'target_rating': np.asarray(target_ratings, dtype=np.float32),
        'candidate_movie_indices': candidate_movie_indices,
        'positive_candidate_index': np.asarray(positive_candidate_indices, dtype=np.int64),
    }


def split_cleaned_data(cleaned_data: pd.DataFrame, random_state: int = 42):
    return split_train_test(cleaned_data, split_ratio=0.8, random_state=random_state, assume_sorted=True)


def split_cleaned_sequence_data(cleaned_data: pd.DataFrame):
    return split_train_test_by_user_time(cleaned_data, split_ratio=0.8, assume_sorted=True)


def save_train_dataframe(model_name: str, train_df: Dict, train_dataset_path: str):
    os.makedirs(train_dataset_path, exist_ok=True)
    train_file = generated_dataset_pt_path(model_name, 'train', train_dataset_path)
    save_payload_pt(train_df, train_file)
    return train_file


def build_unified_test_rows(
    cleaned_data: pd.DataFrame,
    required_history_length: int,
    random_state: int = 42,
) -> Dict:
    """
    Build one shared chronological sampled-evaluation set for all models.

    The returned payload keeps original user/movie identifiers so each model can
    remap the same evaluation cases into its own contiguous index space.
    """
    rng = np.random.default_rng(random_state)
    source_mappings = build_index_maps(cleaned_data)
    train_data, test_data = split_cleaned_sequence_data(cleaned_data)

    train_movie_indices = train_data['movieId'].map(source_mappings['movie_id_map']).to_numpy(dtype=np.int64, copy=False)
    movie_counts = np.bincount(train_movie_indices, minlength=len(source_mappings['movie_id_map'])).astype(np.int64, copy=False)
    popularity_pools = build_popularity_pools_from_counts(movie_counts)

    total_users = min(int(train_data['userId'].nunique()), int(test_data['userId'].nunique()))
    log_progress = _make_progress_logger('Unified test dataset generation', total_users)

    user_ids = []
    observed_history_movie_ids = []
    observed_history_ratings = []
    observed_history_timestamps = []
    target_movie_ids = []
    target_ratings = []
    candidate_movie_ids = []
    positive_candidate_indices = []

    train_iter = iter(train_data.groupby('userId', sort=False))
    test_iter = iter(test_data.groupby('userId', sort=False))
    train_current = next(train_iter, None)
    test_current = next(test_iter, None)
    processed_users = 0

    while train_current is not None and test_current is not None:
        train_user_id, train_group = train_current
        test_user_id, test_group = test_current
        train_user_id = int(train_user_id)
        test_user_id = int(test_user_id)

        if train_user_id < test_user_id:
            train_current = next(train_iter, None)
            continue
        if test_user_id < train_user_id:
            test_current = next(test_iter, None)
            continue

        train_history_movies = [int(movie_id) for movie_id in train_group['movieId'].tolist() if int(movie_id) in source_mappings['movie_id_map']]
        train_history_ratings = [float(rating) for movie_id, rating in zip(train_group['movieId'].tolist(), train_group['rating'].tolist()) if int(movie_id) in source_mappings['movie_id_map']]
        train_history_timestamps = [int(timestamp) for movie_id, timestamp in zip(train_group['movieId'].tolist(), train_group['timestamp'].tolist()) if int(movie_id) in source_mappings['movie_id_map']]

        if len(train_history_movies) >= required_history_length:
            test_movies = [int(movie_id) for movie_id in test_group['movieId'].tolist() if int(movie_id) in source_mappings['movie_id_map']]
            test_ratings = [float(rating) for movie_id, rating in zip(test_group['movieId'].tolist(), test_group['rating'].tolist()) if int(movie_id) in source_mappings['movie_id_map']]
            test_timestamps = [int(timestamp) for movie_id, timestamp in zip(test_group['movieId'].tolist(), test_group['timestamp'].tolist()) if int(movie_id) in source_mappings['movie_id_map']]

            selected_position = None
            for position, rating in enumerate(test_ratings):
                observed_prefix_length = len(train_history_movies) + position
                if rating >= POSITIVE_RATING_THRESHOLD and observed_prefix_length >= required_history_length:
                    selected_position = position
                    break

            if selected_position is not None:
                observed_movies = train_history_movies + test_movies[:selected_position]
                observed_ratings = train_history_ratings + test_ratings[:selected_position]
                observed_timestamps = train_history_timestamps + test_timestamps[:selected_position]

                source_observed_indices = [
                    int(source_mappings['movie_id_map'][movie_id])
                    for movie_id in observed_movies
                ]
                explicit_low_rated_indices = [
                    int(source_mappings['movie_id_map'][movie_id])
                    for movie_id, rating in zip(observed_movies, observed_ratings)
                    if float(rating) <= LOW_RATING_THRESHOLD
                ]
                sampled_row = build_sampled_eval_candidate_row(
                    rng=rng,
                    positive_movie_idx=int(source_mappings['movie_id_map'][test_movies[selected_position]]),
                    explicit_negative_candidates=explicit_low_rated_indices,
                    blocked_unseen_indices=set(source_observed_indices),
                    head_pool=popularity_pools['head'],
                    mid_pool=popularity_pools['mid'],
                    tail_pool=popularity_pools['tail'],
                    n_movies=len(source_mappings['movie_id_map']),
                )

                user_ids.append(train_user_id)
                observed_history_movie_ids.append(np.asarray(observed_movies, dtype=np.int64))
                observed_history_ratings.append(np.asarray(observed_ratings, dtype=np.float32))
                observed_history_timestamps.append(np.asarray(observed_timestamps, dtype=np.int64))
                target_movie_ids.append(int(test_movies[selected_position]))
                target_ratings.append(float(test_ratings[selected_position]))
                candidate_movie_ids.append(np.asarray([
                    int(source_mappings['reverse_movie_id_map'][int(movie_idx)])
                    for movie_idx in sampled_row['candidate_movie_indices']
                ], dtype=np.int64))
                positive_candidate_indices.append(int(sampled_row['positive_candidate_index']))

        processed_users += 1
        log_progress(processed_users)
        train_current = next(train_iter, None)
        test_current = next(test_iter, None)

    return {
        'user_id': np.asarray(user_ids, dtype=np.int64),
        'observed_history_movie_ids': observed_history_movie_ids,
        'observed_history_ratings': observed_history_ratings,
        'observed_history_timestamps': observed_history_timestamps,
        'target_movie_id': np.asarray(target_movie_ids, dtype=np.int64),
        'target_rating': np.asarray(target_ratings, dtype=np.float32),
        'candidate_movie_ids': candidate_movie_ids,
        'positive_candidate_index': np.asarray(positive_candidate_indices, dtype=np.int64),
        'metadata': {
            'storage_format': 'pt_tensor_payload_v1',
            'evaluation_protocol': SAMPLED_EVAL_PROTOCOL,
            'split_strategy': 'user_chronological_ratio_split',
            'required_history_length': int(required_history_length),
            'sampled_negative_count': int(SAMPLED_EVAL_NEGATIVE_COUNT),
            'evaluation_source_model': 'RNN',
            'n_cases': int(len(user_ids)),
        },
    }


def build_time_buckets(timestamps: np.ndarray, bucket_count: int = 64) -> np.ndarray:
    if len(timestamps) == 0 or np.all(timestamps == timestamps[0]):
        return np.zeros(len(timestamps), dtype=np.int64)
    quantiles = np.linspace(0.0, 1.0, bucket_count + 1)
    edges = np.quantile(timestamps, quantiles)
    unique_edges = np.unique(edges)
    if unique_edges.size <= 1:
        return np.zeros(len(timestamps), dtype=np.int64)
    return np.searchsorted(unique_edges[1:-1], timestamps, side='right').astype(np.int64, copy=False)


def build_bucket_movie_counts(movie_indices: np.ndarray, time_buckets: np.ndarray, n_movies: int) -> np.ndarray:
    bucket_count = int(time_buckets.max()) + 1 if len(time_buckets) > 0 else 1
    counts = np.zeros((bucket_count, n_movies), dtype=np.int32)
    np.add.at(counts, (time_buckets, movie_indices), 1)
    return counts


def top_pool(counts: np.ndarray, top_k: int = 5000) -> np.ndarray:
    ranked = np.argsort(counts)[::-1]
    return ranked[:max(1, min(top_k, len(ranked)))].astype(np.int64, copy=False)


def tail_pool_from_counts(counts: np.ndarray, top_k: int = 5000) -> np.ndarray:
    ranked = np.argsort(counts)
    return ranked[:max(1, min(top_k, len(ranked)))].astype(np.int64, copy=False)


def _sample_mf_negative(
    rng,
    interacted_movies: set[int],
    low_rated_movie_indices: list[int],
    positive_movie_idx: int,
    reverse_movie_id_map: Dict[int, int],
    popular_movie_indices: np.ndarray,
    tail_movie_indices: np.ndarray,
    n_movies: int,
) -> int:
    if low_rated_movie_indices and rng.random() < 0.20:
        for _ in range(8):
            candidate = int(low_rated_movie_indices[rng.integers(0, len(low_rated_movie_indices))])
            if candidate != positive_movie_idx:
                return candidate

    pool = popular_movie_indices if rng.random() < 0.50 else tail_movie_indices
    for _ in range(128):
        candidate = int(pool[rng.integers(0, len(pool))])
        if candidate != positive_movie_idx and reverse_movie_id_map[candidate] not in interacted_movies:
            return candidate

    for _ in range(256):
        candidate = int(rng.integers(0, n_movies))
        if candidate != positive_movie_idx and reverse_movie_id_map[candidate] not in interacted_movies:
            return candidate

    return int((positive_movie_idx + 1) % n_movies)


def _sample_sequence_negative(
    rng,
    user_full_item_set: set[int],
    low_rated_history: list[int],
    positive_movie_idx: int,
    target_bucket: int,
    bucket_pool: np.ndarray,
    global_pool: np.ndarray,
    tail_pool: np.ndarray,
    n_movies: int,
) -> int:
    if low_rated_history and rng.random() < 0.20:
        for _ in range(8):
            candidate = int(low_rated_history[rng.integers(0, len(low_rated_history))])
            if candidate != positive_movie_idx:
                return candidate

    draw = float(rng.random())
    if draw < 0.45:
        pool = bucket_pool
    elif draw < 0.70:
        pool = global_pool
    else:
        pool = tail_pool

    for _ in range(128):
        candidate = int(pool[rng.integers(0, len(pool))])
        if candidate != positive_movie_idx and candidate not in user_full_item_set:
            return candidate

    for _ in range(256):
        candidate = int(rng.integers(0, n_movies))
        if candidate != positive_movie_idx and candidate not in user_full_item_set:
            return candidate

    return int((positive_movie_idx + 1) % n_movies)
