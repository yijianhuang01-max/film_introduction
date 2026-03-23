"""
Evaluation metrics for recommendation systems.
"""
from typing import Dict, List

import numpy as np


def rmse(predictions: np.ndarray, targets: np.ndarray) -> float:
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if len(predictions) == 0:
        return 0.0
    return float(np.sqrt(np.mean((predictions - targets) ** 2)))


def mae(predictions: np.ndarray, targets: np.ndarray) -> float:
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if len(predictions) == 0:
        return 0.0
    return float(np.mean(np.abs(predictions - targets)))


def ranknet_logistic_loss(
    predictions: np.ndarray,
    targets: np.ndarray,
    user_ids: np.ndarray,
    max_pairs_per_user: int = 2048,
    random_state: int = 42,
) -> float:
    """
    Pairwise RankNet logistic loss computed inside each user group.
    For large user histories, sample a bounded number of pairs to keep runtime manageable.
    """
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    user_ids = np.asarray(user_ids)

    pair_losses = []
    rng = np.random.default_rng(random_state)

    order = np.argsort(user_ids, kind='mergesort')
    sorted_users = user_ids[order]
    sorted_predictions = predictions[order]
    sorted_targets = targets[order]

    _, start_indices, counts = np.unique(sorted_users, return_index=True, return_counts=True)

    for start_idx, count in zip(start_indices, counts):
        if count < 2:
            continue

        end_idx = start_idx + count
        user_predictions = sorted_predictions[start_idx:end_idx]
        user_targets = sorted_targets[start_idx:end_idx]
        total_pairs = count * (count - 1) // 2

        if total_pairs <= max_pairs_per_user:
            pair_i, pair_j = np.triu_indices(count, k=1)
        else:
            pair_i = rng.integers(0, count, size=max_pairs_per_user)
            pair_j = rng.integers(0, count - 1, size=max_pairs_per_user)
            pair_j = pair_j + (pair_j >= pair_i)

        target_i = user_targets[pair_i]
        target_j = user_targets[pair_j]
        valid_mask = target_i != target_j
        if not np.any(valid_mask):
            continue

        pair_i = pair_i[valid_mask]
        pair_j = pair_j[valid_mask]
        target_i = target_i[valid_mask]
        target_j = target_j[valid_mask]

        pred_i = user_predictions[pair_i]
        pred_j = user_predictions[pair_j]
        score_diff = np.where(target_i > target_j, pred_i - pred_j, pred_j - pred_i)
        pair_losses.extend(np.logaddexp(0.0, -score_diff).tolist())

    if not pair_losses:
        return 0.0

    return float(np.mean(pair_losses))


def precision_at_k(recommended_items: List[int], relevant_items: List[int], k: int) -> float:
    if k == 0:
        return 0.0
    recommended_at_k = recommended_items[:k]
    relevant_set = set(relevant_items)
    hits = sum(1 for item in recommended_at_k if item in relevant_set)
    return hits / k


def recall_at_k(recommended_items: List[int], relevant_items: List[int], k: int) -> float:
    if len(relevant_items) == 0:
        return 0.0
    recommended_at_k = recommended_items[:k]
    relevant_set = set(relevant_items)
    hits = sum(1 for item in recommended_at_k if item in relevant_set)
    return hits / len(relevant_items)


def ndcg_at_k(recommended_items: List[int], relevant_items: List[int], k: int) -> float:
    recommended_at_k = recommended_items[:k]
    relevant_set = set(relevant_items)
    dcg = sum((1 if item in relevant_set else 0) / np.log2(idx + 2) for idx, item in enumerate(recommended_at_k))
    ideal_length = min(len(relevant_items), k)
    idcg = sum(1 / np.log2(idx + 2) for idx in range(ideal_length))
    if idcg == 0:
        return 0.0
    return dcg / idcg


def ranking_summary_at_k(
    predictions: np.ndarray,
    targets: np.ndarray,
    user_ids: np.ndarray,
    item_ids: np.ndarray,
    k: int = 10,
    positive_rating_threshold: float = 4.0,
) -> Dict[str, float]:
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    user_ids = np.asarray(user_ids)
    item_ids = np.asarray(item_ids)

    if len(predictions) == 0:
        return {
            'precision_at_k': 0.0,
            'recall_at_k': 0.0,
            'ndcg_at_k': 0.0,
            'evaluated_users': 0,
        }

    order = np.argsort(user_ids, kind='mergesort')
    sorted_users = user_ids[order]
    sorted_predictions = predictions[order]
    sorted_targets = targets[order]
    sorted_item_ids = item_ids[order]

    precision_scores = []
    recall_scores = []
    ndcg_scores = []

    _, start_indices, counts = np.unique(sorted_users, return_index=True, return_counts=True)
    for start_idx, count in zip(start_indices, counts):
        end_idx = start_idx + count
        user_predictions = sorted_predictions[start_idx:end_idx]
        user_targets = sorted_targets[start_idx:end_idx]
        user_items = sorted_item_ids[start_idx:end_idx]

        relevant_mask = user_targets >= positive_rating_threshold
        if not np.any(relevant_mask):
            continue

        ranking_order = np.argsort(-user_predictions, kind='mergesort')
        recommended_items = user_items[ranking_order].tolist()
        relevant_items = user_items[relevant_mask].tolist()

        precision_scores.append(precision_at_k(recommended_items, relevant_items, k))
        recall_scores.append(recall_at_k(recommended_items, relevant_items, k))
        ndcg_scores.append(ndcg_at_k(recommended_items, relevant_items, k))

    if not precision_scores:
        return {
            'precision_at_k': 0.0,
            'recall_at_k': 0.0,
            'ndcg_at_k': 0.0,
            'evaluated_users': 0,
        }

    return {
        'precision_at_k': float(np.mean(precision_scores)),
        'recall_at_k': float(np.mean(recall_scores)),
        'ndcg_at_k': float(np.mean(ndcg_scores)),
        'evaluated_users': int(len(precision_scores)),
    }
