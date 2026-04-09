"""
Recommender Module
Content-based filtering using cosine similarity on normalized numerical features.
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from src.data_processing import NUMERICAL_FEATURES


def build_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Extract the numerical feature matrix from the DataFrame."""
    return df[NUMERICAL_FEATURES].values


def compute_similarity_matrix(feature_matrix: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine similarity between all songs."""
    return cosine_similarity(feature_matrix)


def get_user_profile(df: pd.DataFrame, selected_songs: list) -> np.ndarray:
    """
    Build a user profile vector by averaging the feature vectors
    of the selected songs.
    """
    mask = df["song_name"].isin(selected_songs)
    if mask.sum() == 0:
        raise ValueError("None of the selected songs were found in the dataset.")
    user_features = df.loc[mask, NUMERICAL_FEATURES].values
    profile = np.mean(user_features, axis=0).reshape(1, -1)
    return profile


def get_recommendations(df: pd.DataFrame, selected_songs: list, top_n: int = 10,
                        weights: dict = None) -> pd.DataFrame:
    """
    Generate top-N song recommendations based on content-based filtering.

    Parameters:
        df: Processed DataFrame with normalized features.
        selected_songs: List of song names the user has selected.
        top_n: Number of recommendations to return.
        weights: Optional dict mapping song_name -> weight (0 to 1).
                 Used by the improved unlearning method to reduce influence
                 of certain songs instead of removing them entirely.

    Returns:
        DataFrame of recommended songs sorted by similarity score.
    """
    if not selected_songs:
        return pd.DataFrame(columns=df.columns.tolist() + ["similarity_score"])

    # Build the user profile (weighted or unweighted)
    mask = df["song_name"].isin(selected_songs)
    if mask.sum() == 0:
        return pd.DataFrame(columns=df.columns.tolist() + ["similarity_score"])

    selected_df = df.loc[mask].copy()
    feature_vectors = selected_df[NUMERICAL_FEATURES].values

    if weights is not None:
        # Apply per-song weights
        w = np.array([weights.get(name, 1.0) for name in selected_df["song_name"]])
        w = w.reshape(-1, 1)
        weighted_features = feature_vectors * w
        total_weight = w.sum()
        if total_weight == 0:
            # All weights are zero — return empty
            return pd.DataFrame(columns=df.columns.tolist() + ["similarity_score"])
        user_profile = np.sum(weighted_features, axis=0) / total_weight
    else:
        user_profile = np.mean(feature_vectors, axis=0)

    user_profile = user_profile.reshape(1, -1)

    # Compute similarity between user profile and all songs
    all_features = df[NUMERICAL_FEATURES].values
    similarities = cosine_similarity(user_profile, all_features).flatten()

    # Create result DataFrame
    result = df.copy()
    result["similarity_score"] = similarities

    # Exclude songs already in user's selection
    result = result[~result["song_name"].isin(selected_songs)]

    # Sort by similarity and return top N
    result = result.sort_values("similarity_score", ascending=False).head(top_n)
    result = result.reset_index(drop=True)
    return result
