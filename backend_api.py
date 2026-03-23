"""
Flask backend API for the movie recommendation system.
Handles requests from the React frontend.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

from test import test_model
from train import train_model

app = Flask(__name__)
CORS(app)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / 'models'
DATASETS_DIR = BASE_DIR / 'datasets'
SUPPORTED_MODEL_FAMILIES = ['MF', 'RNN', 'LSTM', 'SASRec', 'BERT4Rec']
MIN_TIMESTAMP = 789652004
MAX_TIMESTAMP = 1697164147


def _infer_model_family(name: str) -> str | None:
    stem = Path(name).stem
    for family in sorted(SUPPORTED_MODEL_FAMILIES, key=len, reverse=True):
        if stem == family or stem.startswith(f'{family}_'):
            return family
    return None


def _list_model_artifacts():
    if not MODELS_DIR.exists():
        return []

    artifacts = []
    for path in sorted(MODELS_DIR.iterdir(), key=lambda item: item.stat().st_mtime, reverse=True):
        if path.suffix.lower() not in {'.pkl', '.pth'}:
            continue
        family = _infer_model_family(path.name)
        if family is None:
            continue
        artifacts.append({
            'name': path.name,
            'family': family,
            'modified_at': path.stat().st_mtime,
        })
    return artifacts


@lru_cache(maxsize=1)
def _input_hints():
    movie_range = {'min': 1, 'max': None}
    movies_path = DATASETS_DIR / 'movies.csv'
    if movies_path.exists():
        movie_ids = pd.read_csv(movies_path, usecols=['movieId'])['movieId']
        movie_range = {
            'min': int(movie_ids.min()),
            'max': int(movie_ids.max()),
        }

    return {
        'movie_id': {
            **movie_range,
            'tip': 'Use MovieLens movie IDs from the local catalog. Enter positive integers only.',
        },
        'time': {
            'format': 'YYYY-MM-DD HH:MM:SS',
            'min': '1995-01-09 11:46:44',
            'max': '2023-10-13 02:29:07',
            'min_timestamp': MIN_TIMESTAMP,
            'max_timestamp': MAX_TIMESTAMP,
            'tip': 'Enter a full local datetime with second precision. Values outside the allowed range are rejected.',
        },
        'rating': {
            'min': 0.5,
            'max': 5.0,
            'step': 0.5,
            'tip': 'Ratings must be between 0.5 and 5.0 in 0.5-star increments.',
        },
    }


def _load_model_config():
    with open(BASE_DIR / 'model_config.json', 'r', encoding='utf-8') as handle:
        return json.load(handle)


def _load_train_policy():
    with open(BASE_DIR / 'train_policy.json', 'r', encoding='utf-8') as handle:
        return json.load(handle)


@app.route('/api/train', methods=['POST'])
def train():
    try:
        data = request.json
        model_config = data.get('model_config')
        train_policy = data.get('train_policy')

        if not model_config or not train_policy:
            return jsonify({'error': 'Missing model_config or train_policy'}), 400

        model_name = model_config.get('model_name')
        inferred_family = _infer_model_family(model_name or '')
        if inferred_family is not None:
            model_name = inferred_family
            model_config['model_name'] = inferred_family
        if not model_name:
            return jsonify({'error': 'model_name not specified in model_config'}), 400

        results = train_model(model_name=model_name, custom_config=model_config, custom_policy=train_policy)
        return jsonify({'success': True, 'results': results})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        model_config = data.get('model_config')
        user_input = data.get('user_input')
        use_small_dataset = data.get('use_small_dataset', False)

        if not model_config or not user_input:
            return jsonify({'error': 'Missing model_config or user_input'}), 400

        model_name = model_config.get('model_name')
        if not model_name:
            return jsonify({'error': 'model_name not specified in model_config'}), 400

        hints = _input_hints()
        movie_min = hints['movie_id']['min']
        movie_max = hints['movie_id']['max']
        time_min = hints['time']['min_timestamp']
        time_max = hints['time']['max_timestamp']
        rating_min = hints['rating']['min']
        rating_max = hints['rating']['max']

        movie_ids = user_input.get('movie_ids', [])
        timestamps = user_input.get('timestamps', [])
        ratings = user_input.get('ratings', [])
        if not (len(movie_ids) == len(timestamps) == len(ratings)):
            return jsonify({'error': 'movie_ids, timestamps, and ratings must have the same length'}), 400

        for index, movie_id in enumerate(movie_ids, start=1):
            if not isinstance(movie_id, int):
                return jsonify({'error': f'Row {index}: movie_id must be an integer'}), 400
            if movie_id < movie_min or (movie_max is not None and movie_id > movie_max):
                return jsonify({'error': f'Row {index}: movie_id must be between {movie_min} and {movie_max}'}), 400

        for index, timestamp in enumerate(timestamps, start=1):
            if not isinstance(timestamp, int):
                return jsonify({'error': f'Row {index}: timestamp must be an integer Unix timestamp'}), 400
            if timestamp < time_min or timestamp > time_max:
                return jsonify({
                    'error': (
                        f'Row {index}: time must be between '
                        f"{hints['time']['min']} and {hints['time']['max']}"
                    )
                }), 400

        for index, rating in enumerate(ratings, start=1):
            if not isinstance(rating, (int, float)):
                return jsonify({'error': f'Row {index}: rating must be numeric'}), 400
            if rating < rating_min or rating > rating_max:
                return jsonify({'error': f'Row {index}: rating must be between {rating_min} and {rating_max}'}), 400

        results = test_model(
            model_name=model_name,
            custom_config=model_config,
            custom_input=user_input,
            use_small_dataset=use_small_dataset,
        )
        return jsonify({'success': True, 'results': results})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/models', methods=['GET'])
def get_models():
    try:
        config = _load_model_config()
        artifacts = _list_model_artifacts()
        training_families = []
        seen_families = set()
        for artifact in artifacts:
            if artifact['family'] in seen_families:
                continue
            seen_families.add(artifact['family'])
            training_families.append(artifact['family'])
        if not training_families:
            training_families = SUPPORTED_MODEL_FAMILIES

        return jsonify({
            'success': True,
            'prediction_models': artifacts,
            'training_models': training_families,
            'config': config,
            'hints': _input_hints(),
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/train-policy', methods=['GET'])
def get_train_policy():
    try:
        policy = _load_train_policy()
        return jsonify({'success': True, 'policy': policy})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


if __name__ == '__main__':
    app.run(host='localhost', port=5000, debug=True)
