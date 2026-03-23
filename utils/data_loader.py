"""
Data loading utilities for movie recommendation system.
"""
import os
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from utils.binary_dataset_io import (
    cleaned_dataset_csv_path,
    cleaned_dataset_pt_path,
    load_dataframe_pt,
    resolve_project_path,
    save_dataframe_pt,
)


def load_movies_data(
    datasets_path: str = 'datasets',
    usecols: Optional[list[str]] = None,
) -> pd.DataFrame:
    return pd.read_csv(os.path.join(resolve_project_path(datasets_path), 'movies.csv'), usecols=usecols)


def load_ratings_data(
    datasets_path: str = 'datasets',
    usecols: Optional[list[str]] = None,
) -> pd.DataFrame:
    return pd.read_csv(os.path.join(resolve_project_path(datasets_path), 'ratings.csv'), usecols=usecols)


def load_tags_data(
    datasets_path: str = 'datasets',
    usecols: Optional[list[str]] = None,
) -> pd.DataFrame:
    return pd.read_csv(os.path.join(resolve_project_path(datasets_path), 'tags.csv'), usecols=usecols)


def load_raw_data(
    datasets_path: str = 'datasets',
    include_movies: bool = True,
    include_ratings: bool = True,
    include_tags: bool = True,
    movies_usecols: Optional[list[str]] = None,
    ratings_usecols: Optional[list[str]] = None,
    tags_usecols: Optional[list[str]] = None,
) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """
    Load raw datasets from CSV files. Callers can request only the subsets they need.
    """
    movies_df = load_movies_data(datasets_path, usecols=movies_usecols) if include_movies else None
    ratings_df = load_ratings_data(datasets_path, usecols=ratings_usecols) if include_ratings else None
    tags_df = load_tags_data(datasets_path, usecols=tags_usecols) if include_tags else None
    return movies_df, ratings_df, tags_df


def load_cleaned_data(model_name: str, dataset_cleaned_path: str = 'dataset_cleaned') -> pd.DataFrame:
    """
    Load cleaned dataset for a specific model.
    """
    pt_path = cleaned_dataset_pt_path(model_name, dataset_cleaned_path)
    if os.path.exists(pt_path):
        return load_dataframe_pt(pt_path)

    csv_path = cleaned_dataset_csv_path(model_name, dataset_cleaned_path)
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Cleaned dataset not found: {pt_path} or {csv_path}")

    dataframe = pd.read_csv(csv_path)
    save_dataframe_pt(dataframe, pt_path)
    print(f"Converted legacy cleaned CSV to binary dataset: {pt_path}")
    return dataframe


def _stable_sort_columns(data: pd.DataFrame) -> list:
    preferred = ['userId', 'timestamp', 'movieId', 'rating']
    columns = [column for column in preferred if column in data.columns]
    return columns if columns else list(data.columns)


def split_train_test(
    data: pd.DataFrame, 
    split_ratio: float = 0.8,
    random_state: int = 42,
    assume_sorted: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Deterministically split data into train and test sets while guaranteeing that
    every movie item appears in the training set at least once.
    """
    if data.empty:
        return data.copy(), data.copy()

    if 'movieId' not in data.columns:
        split_idx = int(len(data) * split_ratio)
        ordered = data if assume_sorted else data.sort_values(_stable_sort_columns(data), kind='mergesort')
        return ordered.iloc[:split_idx].copy(), ordered.iloc[split_idx:].copy()

    ordered = data if assume_sorted else data.sort_values(_stable_sort_columns(data), kind='mergesort')
    rng = np.random.default_rng(random_state)

    train_indices = []
    test_indices = []

    for _, group in ordered.groupby('movieId', sort=True):
        indices = group.index.to_numpy()
        if len(indices) == 1:
            train_indices.extend(indices.tolist())
            continue

        shuffled_positions = rng.permutation(len(indices))
        desired_train = max(1, int(np.floor(len(indices) * split_ratio)))
        desired_train = min(desired_train, len(indices) - 1)
        selected = set(indices[shuffled_positions[:desired_train]].tolist())

        for index in indices:
            if index in selected:
                train_indices.append(index)
            else:
                test_indices.append(index)

    source_df = ordered if assume_sorted else data
    train_df = source_df.loc[sorted(train_indices)].copy()
    test_df = source_df.loc[sorted(test_indices)].copy()

    if test_df.empty and len(train_df) > 1:
        moved_index = train_df.index[-1]
        test_df = data.loc[[moved_index]].copy()
        train_df = train_df.drop(index=moved_index)

    if not assume_sorted:
        train_df = train_df.sort_values(_stable_sort_columns(train_df), kind='mergesort')
        test_df = test_df.sort_values(_stable_sort_columns(test_df), kind='mergesort')
    return train_df, test_df


def split_train_test_by_user_time(
    data: pd.DataFrame,
    split_ratio: float = 0.8,
    assume_sorted: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split each user's interactions chronologically:
    - train: earliest `split_ratio`
    - test: latest `1 - split_ratio`

    This is the correct default for sequence models because evaluation should
    predict future interactions from past history, not reconstruct a user's past
    from future events.
    """
    if data.empty:
        return data.copy(), data.copy()

    ordered = data if assume_sorted else data.sort_values(_stable_sort_columns(data), kind='mergesort')

    train_parts = []
    test_parts = []
    for _, group in ordered.groupby('userId', sort=False):
        group = group if assume_sorted else group.sort_values(_stable_sort_columns(group), kind='mergesort')
        n_rows = len(group)
        if n_rows <= 1:
            train_parts.append(group)
            continue

        split_idx = int(np.floor(n_rows * split_ratio))
        split_idx = max(1, min(split_idx, n_rows - 1))
        train_parts.append(group.iloc[:split_idx])
        test_parts.append(group.iloc[split_idx:])

    train_df = pd.concat(train_parts, axis=0, copy=False) if train_parts else ordered.iloc[0:0].copy()
    test_df = pd.concat(test_parts, axis=0, copy=False) if test_parts else ordered.iloc[0:0].copy()
    if not assume_sorted:
        train_df = train_df.sort_values(_stable_sort_columns(train_df), kind='mergesort')
        test_df = test_df.sort_values(_stable_sort_columns(test_df), kind='mergesort')
    return train_df.copy(), test_df.copy()


def create_user_item_matrix(ratings_df: pd.DataFrame) -> Tuple[np.ndarray, Dict, Dict]:
    """
    Create user-item rating matrix for collaborative filtering.
    """
    unique_users = sorted(ratings_df['userId'].unique())
    unique_movies = sorted(ratings_df['movieId'].unique())

    user_id_map = {user_id: idx for idx, user_id in enumerate(unique_users)}
    movie_id_map = {movie_id: idx for idx, movie_id in enumerate(unique_movies)}

    rating_matrix = np.zeros((len(unique_users), len(unique_movies)))
    for _, row in ratings_df.iterrows():
        user_idx = user_id_map[row['userId']]
        movie_idx = movie_id_map[row['movieId']]
        rating_matrix[user_idx, movie_idx] = row['rating']

    return rating_matrix, user_id_map, movie_id_map
