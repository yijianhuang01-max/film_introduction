"""
Testing script for movie recommendation models.
Supports both direct execution and frontend execution.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from model_backbones.bert4rec_backbone import BERT4RecRecommender
from model_backbones.lstm_backbone import LSTMRecommender
from model_backbones.mf_backbone import MatrixFactorization
from model_backbones.rnn_backbone import RNNRecommender
from model_backbones.sasrec_backbone import SASRecRecommender
from utils.binary_dataset_io import generated_dataset_pt_path, load_payload_pt
from utils.data_loader import load_movies_data

SUPPORTED_MODELS = ['MF', 'RNN', 'LSTM', 'SASRec', 'BERT4Rec']


def load_config(config_path: str = 'model_config.json') -> Dict:
    with open(config_path, 'r') as f:
        return json.load(f)


def load_user_input(input_path: str = 'user_input.py') -> Dict:
    user_input = {}
    with open(input_path, 'r') as f:
        exec(f.read(), user_input)
    return {
        'movie_ids': user_input.get('movie_ids', []),
        'ratings': user_input.get('ratings', []),
        'timestamps': user_input.get('timestamps', []),
        'num_predictions': user_input.get('num_predictions', 10),
    }


def get_model_path(model_name: str, config: Dict, use_small_dataset: bool = False) -> str:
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
    filename += '.pkl' if model_name == 'MF' else '.pth'
    return os.path.join('models', filename)


def _infer_model_name_from_artifact(artifact_name: str) -> Optional[str]:
    stem = os.path.splitext(os.path.basename(artifact_name))[0]
    for candidate in sorted(SUPPORTED_MODELS, key=len, reverse=True):
        if stem == candidate or stem.startswith(f'{candidate}_'):
            return candidate
    return None


def _resolve_explicit_artifact_path(model_arg: str) -> Optional[str]:
    if os.path.exists(model_arg):
        return model_arg
    candidates = [
        os.path.join('models', model_arg),
        os.path.join('models', f'{model_arg}.pkl'),
        os.path.join('models', f'{model_arg}.pth'),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return None


def _list_available_model_files(model_name: str) -> List[str]:
    if not os.path.isdir('models'):
        return []
    expected_extension = '.pkl' if model_name == 'MF' else '.pth'
    files = []
    for filename in os.listdir('models'):
        if not filename.endswith(expected_extension):
            continue
        if filename.startswith(f'{model_name}_') or filename == f'{model_name}{expected_extension}':
            files.append(os.path.join('models', filename))
    return files


def _pick_latest(candidates: List[str]) -> Optional[str]:
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)


def resolve_model_artifact(
    requested_model: Optional[str],
    config: Dict,
    use_small_dataset: bool,
) -> Tuple[str, str]:
    # Case 1: explicit artifact name in models folder (e.g. "RNN_128_2.pth").
    if requested_model:
        explicit_path = _resolve_explicit_artifact_path(requested_model)
        if explicit_path is not None:
            inferred_name = _infer_model_name_from_artifact(explicit_path)
            if inferred_name is None:
                raise ValueError(f"Cannot infer model type from artifact: {explicit_path}")
            return inferred_name, explicit_path

    # Case 2: architecture name (e.g. "RNN"), resolve using expected config name first.
    model_name = requested_model or config.get('model_name', 'MF')
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Supported values: {', '.join(SUPPORTED_MODELS)} or a full model filename in models/."
        )

    expected_path = get_model_path(model_name, config, use_small_dataset=use_small_dataset)
    if os.path.exists(expected_path):
        return model_name, expected_path

    candidates = _list_available_model_files(model_name)
    if use_small_dataset:
        small_candidates = [path for path in candidates if '_small_dataset' in os.path.basename(path)]
        chosen = _pick_latest(small_candidates)
        if chosen is not None:
            return model_name, chosen

        full_candidates = [path for path in candidates if '_small_dataset' not in os.path.basename(path)]
        fallback = _pick_latest(full_candidates)
        if fallback is not None:
            print("Warning: Small dataset model not found, using the latest full dataset model instead.")
            return model_name, fallback
    else:
        full_candidates = [path for path in candidates if '_small_dataset' not in os.path.basename(path)]
        chosen = _pick_latest(full_candidates)
        if chosen is not None:
            return model_name, chosen

    requested_suffix = "small dataset" if use_small_dataset else "full dataset"
    raise FileNotFoundError(
        f"No {requested_suffix} model artifact found for {model_name} in models/. "
        f"Expected path: {expected_path}"
    )


def _load_model(model_name: str, model_path: str):
    if model_name == 'MF':
        model = MatrixFactorization()
    elif model_name == 'RNN':
        model = RNNRecommender()
    elif model_name == 'LSTM':
        model = LSTMRecommender()
    elif model_name == 'SASRec':
        model = SASRecRecommender()
    elif model_name == 'BERT4Rec':
        model = BERT4RecRecommender()
    else:
        raise ValueError(f"Unknown model: {model_name}")
    model.load(model_path)
    return model


def _load_generated_metadata(model_name: str) -> Dict:
    candidate_paths = [
        generated_dataset_pt_path(model_name, 'train', 'train_dataset'),
        generated_dataset_pt_path(model_name, 'test', 'test_dataset'),
    ]
    for path in candidate_paths:
        if os.path.exists(path):
            return load_payload_pt(path)['metadata']
    raise FileNotFoundError(
        f"No generated dataset metadata found for {model_name}. "
        f"Expected one of: {candidate_paths[0]}, {candidate_paths[1]}"
    )


def _load_generated_train_payload(model_name: str) -> Dict:
    train_path = generated_dataset_pt_path(model_name, 'train', 'train_dataset')
    if not os.path.exists(train_path):
        raise FileNotFoundError(
            f"No generated train dataset found for {model_name}. Expected: {train_path}"
        )
    return load_payload_pt(train_path)


def _normalize_history(user_input: Dict) -> List[Tuple[int, float, int]]:
    history = list(zip(
        user_input.get('movie_ids', []),
        user_input.get('ratings', []),
        user_input.get('timestamps', []),
    ))
    history.sort(key=lambda row: row[2])
    return [(int(movie_id), float(rating), int(timestamp)) for movie_id, rating, timestamp in history]


def _movie_title_lookup() -> Dict[int, str]:
    movies_df = load_movies_data('datasets', usecols=['movieId', 'title'])
    return {
        int(movie_id): str(title)
        for movie_id, title in zip(movies_df['movieId'].tolist(), movies_df['title'].tolist())
    }


def _compute_popularity_scores(model_name: str, train_payload: Dict) -> np.ndarray:
    metadata = train_payload['metadata']
    n_movies = int(metadata['n_movies'])
    if model_name == 'MF':
        source = np.asarray(train_payload['pos_movie_idx'], dtype=np.int64)
    else:
        source = np.asarray(train_payload['target_movie_idx'], dtype=np.int64)
    return np.bincount(source, minlength=n_movies).astype(np.float32, copy=False)


def _top_k_from_scores(
    all_scores: torch.Tensor,
    reverse_movie_id_map: Dict[int, int],
    excluded_movie_indices: set[int],
    top_k: int,
) -> Tuple[List[int], List[float]]:
    score_vector = all_scores.reshape(-1)
    device = score_vector.device
    keep_mask = torch.ones(score_vector.size(0), dtype=torch.bool, device=device)
    if excluded_movie_indices:
        excluded_tensor = torch.as_tensor(sorted(excluded_movie_indices), dtype=torch.long, device=device)
        keep_mask[excluded_tensor] = False

    candidate_indices = torch.nonzero(keep_mask, as_tuple=False).reshape(-1)
    if candidate_indices.numel() == 0:
        return [], []

    candidate_scores = score_vector[candidate_indices]
    top_k = min(int(top_k), int(candidate_scores.numel()))
    top_scores, top_relative_indices = torch.topk(candidate_scores, k=top_k)
    top_movie_indices = candidate_indices[top_relative_indices].cpu().tolist()
    recommended_movie_ids = [
        int(reverse_movie_id_map[int(movie_idx)])
        for movie_idx in top_movie_indices
    ]
    return recommended_movie_ids, top_scores.cpu().tolist()


def _build_popularity_fallback(
    model_name: str,
    train_payload: Dict,
    excluded_movie_ids: set[int],
    top_k: int,
) -> Tuple[List[int], List[float], str]:
    metadata = train_payload['metadata']
    reverse_movie_id_map = metadata['reverse_movie_id_map']
    popularity_scores = _compute_popularity_scores(model_name, train_payload)
    ordered_movie_indices = np.argsort(-popularity_scores, kind='mergesort')

    recommended_movie_ids = []
    recommended_scores = []
    for movie_idx in ordered_movie_indices.tolist():
        movie_id = int(reverse_movie_id_map[int(movie_idx)])
        if movie_id in excluded_movie_ids:
            continue
        recommended_movie_ids.append(movie_id)
        recommended_scores.append(float(popularity_scores[movie_idx]))
        if len(recommended_movie_ids) >= int(top_k):
            break

    return recommended_movie_ids, recommended_scores, 'fallback_popularity'


def _rank_with_mf_model(
    model: MatrixFactorization,
    metadata: Dict,
    history: List[Tuple[int, float, int]],
    top_k: int,
    train_payload: Dict,
) -> Tuple[List[int], List[float], Dict]:
    movie_id_map = metadata['movie_id_map']
    reverse_movie_id_map = metadata['reverse_movie_id_map']
    excluded_movie_ids = {movie_id for movie_id, _, _ in history}

    known_history = [
        (movie_id_map[movie_id], rating)
        for movie_id, rating, _ in history
        if movie_id in movie_id_map
    ]
    ignored_movie_ids = [movie_id for movie_id, _, _ in history if movie_id not in movie_id_map]

    if not known_history:
        movie_ids, scores, ranking_mode = _build_popularity_fallback(
            model_name='MF',
            train_payload=train_payload,
            excluded_movie_ids=excluded_movie_ids,
            top_k=top_k,
        )
        return movie_ids, scores, {
            'ranking_mode': ranking_mode,
            'used_history_count': 0,
            'ignored_movie_ids': ignored_movie_ids,
        }

    # MF was trained with user embeddings, but frontend inference does not provide
    # a known training user id. For manual prediction we approximate a user vector
    # from the rated history so ranking uses learned item factors instead of a
    # placeholder movie-id slice.
    history_movie_indices = torch.as_tensor(
        [movie_idx for movie_idx, _ in known_history],
        dtype=torch.long,
        device=model.device,
    )
    history_ratings = torch.as_tensor(
        [rating for _, rating in known_history],
        dtype=torch.float32,
        device=model.device,
    )

    with torch.no_grad():
        item_embeddings = model.model.item_embedding(history_movie_indices)
        centered_weights = history_ratings - 3.0
        if torch.all(centered_weights.abs() < 1e-6):
            centered_weights = history_ratings / 5.0
        weight_norm = centered_weights.abs().sum().clamp_min(1e-6)
        pseudo_user_embedding = (centered_weights.unsqueeze(1) * item_embeddings).sum(dim=0, keepdim=True) / weight_norm
        all_item_embeddings = model.model.item_embedding.weight
        all_item_bias = model.model.item_bias.weight.squeeze(-1)
        all_scores = model.model.global_bias.squeeze() + pseudo_user_embedding @ all_item_embeddings.t() + all_item_bias.unsqueeze(0)

    excluded_movie_indices = {
        movie_id_map[movie_id]
        for movie_id in excluded_movie_ids
        if movie_id in movie_id_map
    }
    movie_ids, scores = _top_k_from_scores(all_scores, reverse_movie_id_map, excluded_movie_indices, top_k)
    return movie_ids, scores, {
        'ranking_mode': 'mf_history_projection',
        'used_history_count': len(known_history),
        'ignored_movie_ids': ignored_movie_ids,
    }


def _rank_with_sequence_model(
    model_name: str,
    model,
    metadata: Dict,
    history: List[Tuple[int, float, int]],
    top_k: int,
    train_payload: Dict,
) -> Tuple[List[int], List[float], Dict]:
    movie_id_map = metadata['movie_id_map']
    reverse_movie_id_map = metadata['reverse_movie_id_map']
    seq_length = int(metadata.get('seq_length', getattr(model, 'seq_length', 10)))
    append_mask_token = bool(metadata.get('append_mask_token', False))
    excluded_movie_ids = {movie_id for movie_id, _, _ in history}

    mapped_history = [
        movie_id_map[movie_id]
        for movie_id, _, _ in history
        if movie_id in movie_id_map
    ]
    ignored_movie_ids = [movie_id for movie_id, _, _ in history if movie_id not in movie_id_map]

    if not mapped_history:
        movie_ids, scores, ranking_mode = _build_popularity_fallback(
            model_name=model_name,
            train_payload=train_payload,
            excluded_movie_ids=excluded_movie_ids,
            top_k=top_k,
        )
        return movie_ids, scores, {
            'ranking_mode': ranking_mode,
            'used_history_count': 0,
            'ignored_movie_ids': ignored_movie_ids,
        }

    history_tail = mapped_history[-seq_length:]
    if append_mask_token:
        sequence = history_tail + [len(movie_id_map)]
    else:
        sequence = history_tail

    sequence_tensor = torch.as_tensor([sequence], dtype=torch.long, device=model.device)
    with torch.no_grad():
        context = model.model.encode_context(sequence_tensor)
        all_scores = model.model.score_all_items(context)

    excluded_movie_indices = {
        movie_id_map[movie_id]
        for movie_id in excluded_movie_ids
        if movie_id in movie_id_map
    }
    movie_ids, scores = _top_k_from_scores(all_scores, reverse_movie_id_map, excluded_movie_indices, top_k)
    return movie_ids, scores, {
        'ranking_mode': 'sequence_context_ranking',
        'used_history_count': len(mapped_history),
        'ignored_movie_ids': ignored_movie_ids,
    }


def test_model(
    model_name: str = None,
    config_path: str = 'model_config.json',
    input_path: str = 'user_input.py',
    custom_config: Dict = None,
    custom_input: Dict = None,
    use_small_dataset: bool = False,
) -> Dict:
    config = custom_config if custom_config is not None else load_config(config_path)
    user_input = custom_input if custom_input is not None else load_user_input(input_path)

    print(f"\n{'=' * 50}")
    print(f"Testing model")
    if use_small_dataset:
        print("(Using small dataset model)")
    print(f"{'=' * 50}\n")

    resolved_model_name, model_path = resolve_model_artifact(
        requested_model=model_name,
        config=config,
        use_small_dataset=use_small_dataset,
    )

    print(f"Resolved model type: {resolved_model_name}")
    print(f"Loading model from: {model_path}")
    model = _load_model(resolved_model_name, model_path)
    train_payload = _load_generated_train_payload(resolved_model_name)
    metadata = _load_generated_metadata(resolved_model_name)
    history = _normalize_history(user_input)
    requested_top_k = max(int(user_input.get('num_predictions', 10)), 1)

    print("Generating recommendations based on input history...")
    if resolved_model_name == 'MF':
        recommendations, recommendation_scores, inference_details = _rank_with_mf_model(
            model=model,
            metadata=metadata,
            history=history,
            top_k=requested_top_k,
            train_payload=train_payload,
        )
    else:
        recommendations, recommendation_scores, inference_details = _rank_with_sequence_model(
            model_name=resolved_model_name,
            model=model,
            metadata=metadata,
            history=history,
            top_k=requested_top_k,
            train_payload=train_payload,
        )

    print("Loading movie metadata...")
    movie_titles = _movie_title_lookup()
    results = []
    for movie_id, score in zip(recommendations, recommendation_scores):
        title = movie_titles.get(int(movie_id), f'Unknown Movie {movie_id}')
        results.append({
            'movieId': int(movie_id),
            'title': title,
            'score': float(score),
        })

    print(f"Inference mode: {inference_details['ranking_mode']}")
    print(f"Usable history items: {inference_details['used_history_count']}")
    if inference_details['ignored_movie_ids']:
        print(
            "Ignored history movie IDs not present in the trained model mapping: "
            f"{inference_details['ignored_movie_ids']}"
        )

    print(f"\n{'=' * 50}")
    print("Recommendations:")
    for index, movie in enumerate(results, start=1):
        print(f"{index}. {movie['title']} (ID: {movie['movieId']}, Score: {movie['score']:.4f})")
    print(f"{'=' * 50}\n")

    return {
        'requested_model': model_name,
        'model_name': resolved_model_name,
        'model_path': model_path,
        'recommendations': results,
        'inference_details': inference_details,
    }


if __name__ == '__main__':
    selected_model = sys.argv[1] if len(sys.argv) > 1 else None
    trailing_args = [arg.lower() for arg in sys.argv[2:]]
    use_small_dataset = any(arg in {'--small', 'small', 'small_dataset'} for arg in trailing_args)
    if selected_model and selected_model.lower().endswith('_small_dataset'):
        use_small_dataset = True
    test_model(model_name=selected_model, use_small_dataset=use_small_dataset)
