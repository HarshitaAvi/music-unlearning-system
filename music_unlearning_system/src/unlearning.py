"""
Machine Unlearning Module
Implements two approaches for removing the influence of songs from recommendations.

Method 1 (Basic): Complete removal of songs from user preferences.
Method 2 (Improved): Reduce the weight/influence of songs instead of full removal.
"""

import pandas as pd
from src.recommender import get_recommendations


def remove_songs(selected_songs: list, songs_to_remove: list) -> list:
    """
    Method 1 — Basic Unlearning:
    Completely remove specified songs from the user's preference list.

    Parameters:
        selected_songs: Original list of user-selected song names.
        songs_to_remove: Songs to unlearn / remove.

    Returns:
        Updated preference list with removed songs excluded.
    """
    updated = [s for s in selected_songs if s not in songs_to_remove]
    return updated


def reduce_song_weight(selected_songs: list, songs_to_reduce: list,
                       reduction_factor: float = 0.1) -> dict:
    """
    Method 2 — Improved Unlearning:
    Instead of fully removing songs, reduce their weight/influence
    in the user profile computation.

    Parameters:
        selected_songs: Original list of user-selected song names.
        songs_to_reduce: Songs whose influence should be reduced.
        reduction_factor: Weight to assign to reduced songs (0 = full removal, 1 = no change).
                          Default 0.1 means 10% influence retained.

    Returns:
        Dictionary mapping song_name -> weight for all selected songs.
    """
    weights = {}
    for song in selected_songs:
        if song in songs_to_reduce:
            weights[song] = reduction_factor
        else:
            weights[song] = 1.0
    return weights


def unlearn_basic(df: pd.DataFrame, selected_songs: list,
                  songs_to_remove: list, top_n: int = 10) -> pd.DataFrame:
    """
    Apply Method 1 (Basic) unlearning and return new recommendations.
    Songs are fully removed from the preference list before recomputing.
    """
    updated_preferences = remove_songs(selected_songs, songs_to_remove)
    if not updated_preferences:
        return pd.DataFrame()
    recommendations = get_recommendations(df, updated_preferences, top_n=top_n)
    return recommendations


def unlearn_improved(df: pd.DataFrame, selected_songs: list,
                     songs_to_reduce: list, top_n: int = 10,
                     reduction_factor: float = 0.1) -> pd.DataFrame:
    """
    Apply Method 2 (Improved) unlearning and return new recommendations.
    Songs have their influence reduced via weighted profile computation.
    """
    weights = reduce_song_weight(selected_songs, songs_to_reduce, reduction_factor)
    recommendations = get_recommendations(df, selected_songs, top_n=top_n, weights=weights)
    return recommendations


def compare_recommendations(before_df: pd.DataFrame, after_df: pd.DataFrame) -> dict:
    """
    Compare recommendations before and after unlearning.

    Returns:
        Dictionary with:
        - 'retained': songs present in both lists
        - 'removed': songs in before but not in after
        - 'new': songs in after but not in before
    """
    before_songs = set(before_df["song_name"].tolist()) if not before_df.empty else set()
    after_songs = set(after_df["song_name"].tolist()) if not after_df.empty else set()

    return {
        "retained": list(before_songs & after_songs),
        "removed": list(before_songs - after_songs),
        "new": list(after_songs - before_songs),
    }
