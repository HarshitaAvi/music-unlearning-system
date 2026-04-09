"""
Utility / Helper Functions
Provides formatting, filtering, and display utilities used across the project.
"""

import pandas as pd


def format_song_display(song_name: str, artist: str, genre: str = "") -> str:
    """Format a song entry for display as a readable string."""
    display = f"🎵 {song_name} — {artist}"
    if genre:
        display += f" [{genre}]"
    return display


def filter_by_genre(df: pd.DataFrame, genre: str) -> pd.DataFrame:
    """Filter the dataset to only include songs of a specific genre."""
    if genre and genre != "All":
        return df[df["genre"].str.lower() == genre.lower()].copy()
    return df.copy()


def get_unique_genres(df: pd.DataFrame) -> list:
    """Return a sorted list of unique genres in the dataset."""
    return sorted(df["genre"].dropna().unique().tolist())


def get_song_list(df: pd.DataFrame) -> list:
    """Return a list of all song names for UI dropdowns."""
    return sorted(df["song_name"].dropna().unique().tolist())


def get_song_details(df: pd.DataFrame, song_name: str) -> dict:
    """Get full details for a specific song as a dictionary."""
    row = df[df["song_name"] == song_name]
    if row.empty:
        return {}
    return row.iloc[0].to_dict()


def truncate_name(name: str, max_length: int = 30) -> str:
    """Truncate a song or artist name if it exceeds max_length."""
    if len(name) > max_length:
        return name[: max_length - 3] + "..."
    return name


def highlight_changes(before_list: list, after_list: list) -> dict:
    """
    Compare two recommendation lists and categorize changes.
    Returns dict with 'retained', 'removed', 'new' song lists.
    """
    before_set = set(before_list)
    after_set = set(after_list)
    return {
        "retained": [s for s in after_list if s in before_set],
        "removed": [s for s in before_list if s not in after_set],
        "new": [s for s in after_list if s not in before_set],
    }
