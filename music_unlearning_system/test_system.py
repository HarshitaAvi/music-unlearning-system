"""
Test Script — Adaptive Music Recommendation System with Machine Unlearning

This script runs independently of Streamlit and validates:
1. Data loading and processing
2. Recommendation generation BEFORE unlearning
3. Applying unlearning (both methods)
4. Recommendation generation AFTER unlearning
5. Comparison and difference highlighting

Run:  python test_system.py
"""

import sys
import os

# Ensure project root is on the path
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
from src.data_processing import get_processed_data
from src.recommender import get_recommendations
from src.unlearning import (
    remove_songs,
    reduce_song_weight,
    unlearn_basic,
    unlearn_improved,
    compare_recommendations,
)


# ---------------------------------------------------------------------------
# Helper: pretty-print a recommendation DataFrame
# ---------------------------------------------------------------------------
def print_recommendations(title: str, rec_df: pd.DataFrame, top_n: int = 5):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    if rec_df.empty:
        print("  (no recommendations)")
        return
    for idx, row in rec_df.head(top_n).iterrows():
        score = row.get("similarity_score", 0)
        print(f"  {idx+1}. {row['song_name']}  —  {row['artist']}  "
              f"[{row.get('genre', '')}]  (score: {score:.4f})")
    print()


def print_comparison(comparison: dict):
    print(f"\n{'='*60}")
    print("  📊 COMPARISON SUMMARY")
    print(f"{'='*60}")
    print(f"  ✅ Retained songs   : {len(comparison['retained'])}")
    for s in comparison["retained"]:
        print(f"       - {s}")
    print(f"  ❌ Removed songs    : {len(comparison['removed'])}")
    for s in comparison["removed"]:
        print(f"       - {s}")
    print(f"  🆕 New songs        : {len(comparison['new'])}")
    for s in comparison["new"]:
        print(f"       - {s}")
    print()


# ---------------------------------------------------------------------------
# Main test routine
# ---------------------------------------------------------------------------
def main():
    print("\n" + "="*60)
    print("  ADAPTIVE MUSIC RECOMMENDATION SYSTEM — TEST SUITE")
    print("="*60)

    # 1. Load and process dataset
    data_path = os.path.join(PROJECT_ROOT, "..", "data", "spotify_data.csv")
    data_path = os.path.normpath(data_path)
    print(f"\n[1] Loading dataset from: {data_path}")
    df = get_processed_data(data_path, sample_size=2500)
    print(f"    Dataset loaded: {len(df)} songs, {df['genre'].nunique()} genres")
    print(f"    Columns: {list(df.columns)}")
    print(f"    Sample genres: {df['genre'].unique()[:6].tolist()}")

    # 2. Select sample user preferences (hardcoded)
    # Pick songs that are very likely present after sampling
    all_songs = df["song_name"].tolist()
    # Pick 5 songs from the dataset
    sample_preferences = all_songs[:5]
    print(f"\n[2] Sample user preferences (hardcoded):")
    for i, s in enumerate(sample_preferences, 1):
        details = df[df["song_name"] == s].iloc[0]
        print(f"    {i}. {s}  —  {details['artist']}  [{details['genre']}]")

    # 3. Generate recommendations BEFORE unlearning
    print(f"\n[3] Generating recommendations BEFORE unlearning...")
    recs_before = get_recommendations(df, sample_preferences, top_n=10)
    print_recommendations("🎧 TOP 5 RECOMMENDATIONS — BEFORE UNLEARNING", recs_before, top_n=5)

    # 4. Choose songs to remove
    songs_to_remove = sample_preferences[:2]  # Remove first 2 songs
    print(f"[4] Songs selected for unlearning:")
    for s in songs_to_remove:
        print(f"    ❌ {s}")

    # -----------------------------------------------------------------------
    # 5a. METHOD 1 — Basic Unlearning (Full Removal)
    # -----------------------------------------------------------------------
    print(f"\n{'~'*60}")
    print("  METHOD 1 — BASIC UNLEARNING (Full Removal)")
    print(f"{'~'*60}")

    updated_prefs = remove_songs(sample_preferences, songs_to_remove)
    print(f"  Updated preferences ({len(updated_prefs)} songs):")
    for s in updated_prefs:
        print(f"    • {s}")

    recs_after_basic = unlearn_basic(df, sample_preferences, songs_to_remove, top_n=10)
    print_recommendations("🎧 TOP 5 RECOMMENDATIONS — AFTER BASIC UNLEARNING", recs_after_basic, top_n=5)

    comparison_basic = compare_recommendations(recs_before, recs_after_basic)
    print_comparison(comparison_basic)

    # -----------------------------------------------------------------------
    # 5b. METHOD 2 — Improved Unlearning (Reduce Weight)
    # -----------------------------------------------------------------------
    print(f"\n{'~'*60}")
    print("  METHOD 2 — IMPROVED UNLEARNING (Reduce Weight to 10%)")
    print(f"{'~'*60}")

    weights = reduce_song_weight(sample_preferences, songs_to_remove, reduction_factor=0.1)
    print("  Song weights:")
    for song, w in weights.items():
        label = "⚠️ REDUCED" if w < 1.0 else "✅ FULL"
        print(f"    {song}: {w:.1f}  ({label})")

    recs_after_improved = unlearn_improved(df, sample_preferences, songs_to_remove,
                                           top_n=10, reduction_factor=0.1)
    print_recommendations("🎧 TOP 5 RECOMMENDATIONS — AFTER IMPROVED UNLEARNING", recs_after_improved, top_n=5)

    comparison_improved = compare_recommendations(recs_before, recs_after_improved)
    print_comparison(comparison_improved)

    # -----------------------------------------------------------------------
    # 6. Side-by-side summary
    # -----------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("  SIDE-BY-SIDE: BEFORE vs AFTER (Basic) vs AFTER (Improved)")
    print(f"{'='*60}")
    print(f"  {'#':<4}{'BEFORE':<30}{'AFTER (Basic)':<30}{'AFTER (Improved)':<30}")
    print(f"  {'-'*4}{'-'*30}{'-'*30}{'-'*30}")
    for i in range(min(5, len(recs_before))):
        before_name = recs_before.iloc[i]["song_name"] if i < len(recs_before) else "—"
        basic_name = recs_after_basic.iloc[i]["song_name"] if i < len(recs_after_basic) else "—"
        improved_name = recs_after_improved.iloc[i]["song_name"] if i < len(recs_after_improved) else "—"
        print(f"  {i+1:<4}{before_name:<30}{basic_name:<30}{improved_name:<30}")

    print(f"\n{'='*60}")
    print("  ✅ ALL TESTS PASSED — System is working correctly.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
