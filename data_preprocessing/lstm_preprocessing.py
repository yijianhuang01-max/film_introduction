"""
Data preprocessing for LSTM model.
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


MIN_USER_RATINGS = 10
MIN_MOVIE_RATINGS = 21
CLEANED_DATASET_VERSION = 'movie_count_gt_20_v1'


def preprocess_lstm(datasets_path: str = 'datasets', output_path: str = 'dataset_cleaned') -> str:
    """
    Preprocess data for LSTM model.

    LSTM requires:
    - Sequential data: userId, movieId, rating, timestamp
    - Sort by userId and timestamp
    - Create sequences of user interactions

    Args:
        datasets_path: Path to raw datasets
        output_path: Path to save cleaned dataset

    Returns:
        Path to the saved cleaned dataset
    """
    print("Loading raw data...")
    ratings_df = load_ratings_data(
        datasets_path,
        usecols=['userId', 'movieId', 'rating', 'timestamp'],
    )

    print(f"Original ratings shape: {ratings_df.shape}")

    # Remove duplicates
    ratings_df = ratings_df.drop_duplicates(subset=['userId', 'movieId', 'timestamp'])

    # Sort by userId and timestamp
    ratings_df = ratings_df.sort_values(['userId', 'timestamp']).reset_index(drop=True)

    # Filter users with at least 10 ratings (for meaningful sequences)
    user_counts = ratings_df['userId'].value_counts()
    valid_users = user_counts[user_counts >= MIN_USER_RATINGS].index
    ratings_df = ratings_df[ratings_df['userId'].isin(valid_users)]

    # Filter movies with more than 20 ratings
    movie_counts = ratings_df['movieId'].value_counts()
    valid_movies = movie_counts[movie_counts >= MIN_MOVIE_RATINGS].index
    ratings_df = ratings_df[ratings_df['movieId'].isin(valid_movies)]

    print(f"Cleaned ratings shape: {ratings_df.shape}")

    # Save cleaned dataset
    resolved_output_path = resolve_project_path(output_path)
    os.makedirs(resolved_output_path, exist_ok=True)
    output_file = os.path.join(resolved_output_path, 'LSTM_dataset.pt')
    save_dataframe_pt(
        ratings_df,
        output_file,
        metadata={
            'cleaned_dataset_version': CLEANED_DATASET_VERSION,
            'movie_min_ratings': MIN_MOVIE_RATINGS,
            'user_min_ratings': MIN_USER_RATINGS,
            'movie_filter_rule': 'movie_count_gt_20',
        },
    )

    print(f"Cleaned dataset saved to: {output_file}")
    return output_file


if __name__ == '__main__':
    preprocess_lstm()
