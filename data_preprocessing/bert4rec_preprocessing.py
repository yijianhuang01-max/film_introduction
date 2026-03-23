"""
Data preprocessing for BERT4Rec model.
"""
import os
import sys
from pathlib import Path

try:
    from utils.data_loader import load_ratings_data
    from utils.binary_dataset_io import resolve_project_path, save_dataframe_pt
except ModuleNotFoundError:
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from utils.data_loader import load_ratings_data
    from utils.binary_dataset_io import resolve_project_path, save_dataframe_pt


def preprocess_bert4rec(datasets_path: str = 'datasets', output_path: str = 'dataset_cleaned') -> str:
    min_user_ratings = 10
    min_movie_ratings = 21
    cleaned_dataset_version = 'movie_count_gt_20_v1'
    print("Loading raw data...")
    ratings_df = load_ratings_data(
        datasets_path,
        usecols=['userId', 'movieId', 'rating', 'timestamp'],
    )
    print(f"Original ratings shape: {ratings_df.shape}")

    ratings_df = ratings_df.drop_duplicates(subset=['userId', 'movieId', 'timestamp'])
    ratings_df = ratings_df.sort_values(['userId', 'timestamp']).reset_index(drop=True)

    user_counts = ratings_df['userId'].value_counts()
    valid_users = user_counts[user_counts >= min_user_ratings].index
    ratings_df = ratings_df[ratings_df['userId'].isin(valid_users)]

    movie_counts = ratings_df['movieId'].value_counts()
    valid_movies = movie_counts[movie_counts >= min_movie_ratings].index
    ratings_df = ratings_df[ratings_df['movieId'].isin(valid_movies)]

    print(f"Cleaned ratings shape: {ratings_df.shape}")
    resolved_output_path = resolve_project_path(output_path)
    os.makedirs(resolved_output_path, exist_ok=True)
    output_file = os.path.join(resolved_output_path, 'BERT4Rec_dataset.pt')
    save_dataframe_pt(
        ratings_df,
        output_file,
        metadata={
            'cleaned_dataset_version': cleaned_dataset_version,
            'movie_min_ratings': min_movie_ratings,
            'user_min_ratings': min_user_ratings,
            'movie_filter_rule': 'movie_count_gt_20',
        },
    )
    print(f"Cleaned dataset saved to: {output_file}")
    return output_file


if __name__ == '__main__':
    preprocess_bert4rec()
