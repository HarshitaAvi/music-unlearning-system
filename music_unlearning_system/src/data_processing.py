"""
Data Processing Module
Handles loading, cleaning, and normalizing the Spotify dataset.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import os


# Numerical features used for recommendation
NUMERICAL_FEATURES = ["danceability", "energy", "tempo", "valence", "popularity"]

# Required columns after renaming
REQUIRED_COLUMNS = ["song_name", "artist", "genre", "danceability", "energy", "tempo", "valence", "popularity"]

# Column rename mapping
COLUMN_RENAME_MAP = {
    "track_name": "song_name",
    "track_artist": "artist",
    "playlist_genre": "genre",
    "track_popularity": "popularity",
}


def load_dataset(filepath: str) -> pd.DataFrame:
    """Load the Spotify CSV dataset from the given filepath."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at: {filepath}")
    df = pd.read_csv(filepath)
    return df


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename raw dataset columns to standardized names."""
    df = df.rename(columns=COLUMN_RENAME_MAP)
    return df


def select_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Select only the required columns for the project."""
    available = [col for col in REQUIRED_COLUMNS if col in df.columns]
    return df[available].copy()


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values: drop rows with missing numerical values,
    fill missing categorical values with 'Unknown'."""
    # Fill missing categorical columns
    for col in ["song_name", "artist", "genre"]:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")

    # Drop rows with missing numerical values
    df = df.dropna(subset=NUMERICAL_FEATURES)
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate songs based on song_name and artist."""
    df = df.drop_duplicates(subset=["song_name", "artist"], keep="first")
    return df


def normalize_features(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize numerical features to [0, 1] range using MinMaxScaler."""
    scaler = MinMaxScaler()
    df[NUMERICAL_FEATURES] = scaler.fit_transform(df[NUMERICAL_FEATURES])
    return df


def sample_dataset(df: pd.DataFrame, n: int = 2500, random_state: int = 42) -> pd.DataFrame:
    """Sample a subset of the dataset for performance."""
    if len(df) > n:
        df = df.sample(n=n, random_state=random_state)
    return df.reset_index(drop=True)


def get_processed_data(filepath: str, sample_size: int = 2500) -> pd.DataFrame:
    """
    Full data processing pipeline:
    1. Load dataset
    2. Rename columns
    3. Select required columns
    4. Handle missing values
    5. Remove duplicates
    6. Sample dataset
    7. Normalize features
    Returns a clean, ready-to-use DataFrame.
    """
    df = load_dataset(filepath)
    df = rename_columns(df)
    df = select_columns(df)
    df = handle_missing_values(df)
    df = remove_duplicates(df)
    df = sample_dataset(df, n=sample_size)
    df = normalize_features(df)
    return df
