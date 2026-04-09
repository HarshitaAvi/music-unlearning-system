"""
Streamlit UI for the Adaptive Music Recommendation System with Machine Unlearning.
Dark-themed, card-style layout inspired by modern music apps.
"""

import sys
import os

# Add project root to path so imports work when running via streamlit
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import pandas as pd
from src.data_processing import get_processed_data
from src.recommender import get_recommendations
from src.unlearning import unlearn_basic, unlearn_improved, compare_recommendations
from utils.helpers import get_song_list, get_unique_genres, filter_by_genre, get_song_details

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Adaptive Music Recommendation System",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Custom CSS — Dark Theme + Card Styling
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Global dark theme overrides */
    .stApp {
        background-color: #0e0e0e;
        color: #e0e0e0;
    }

    /* Header styling */
    .main-title {
        text-align: center;
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(90deg, #1DB954, #1ed760);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .sub-title {
        text-align: center;
        color: #a0a0a0;
        font-size: 1.05rem;
        margin-top: 0;
        margin-bottom: 2rem;
    }

    /* Section headers */
    .section-header {
        font-size: 1.4rem;
        font-weight: 700;
        color: #ffffff;
        border-bottom: 2px solid #1DB954;
        padding-bottom: 6px;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }

    /* Song card */
    .song-card {
        background: linear-gradient(145deg, #1a1a2e, #16213e);
        border-radius: 14px;
        padding: 18px 16px;
        margin-bottom: 12px;
        border: 1px solid #2a2a4a;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        min-height: 120px;
    }
    .song-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 6px 20px rgba(29, 185, 84, 0.25);
    }
    .song-card .song-name {
        font-size: 1.05rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 4px;
    }
    .song-card .artist-name {
        font-size: 0.9rem;
        color: #1DB954;
        margin-bottom: 4px;
    }
    .song-card .genre-tag {
        display: inline-block;
        background: #1DB95422;
        color: #1ed760;
        border-radius: 20px;
        padding: 2px 10px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-top: 4px;
    }
    .song-card .score-tag {
        float: right;
        background: #ffffff11;
        color: #a0a0a0;
        border-radius: 8px;
        padding: 2px 8px;
        font-size: 0.72rem;
        margin-top: 4px;
    }

    /* New song highlight */
    .song-card-new {
        border: 1px solid #1DB954;
        box-shadow: 0 0 12px rgba(29, 185, 84, 0.15);
    }

    /* Removed song card */
    .song-card-removed {
        border: 1px solid #e74c3c;
        opacity: 0.7;
    }
    .song-card-removed .song-name {
        text-decoration: line-through;
        color: #e74c3c;
    }

    /* Now Playing card */
    .now-playing {
        background: linear-gradient(135deg, #1DB954, #191414);
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    .now-playing .np-label {
        font-size: 0.8rem;
        color: #ffffffaa;
        text-transform: uppercase;
        letter-spacing: 2px;
    }
    .now-playing .np-song {
        font-size: 1.5rem;
        font-weight: 800;
        color: #ffffff;
        margin: 6px 0 2px;
    }
    .now-playing .np-artist {
        font-size: 1rem;
        color: #ffffffcc;
    }

    /* Divider */
    .custom-divider {
        border: 0;
        height: 1px;
        background: linear-gradient(90deg, transparent, #1DB95466, transparent);
        margin: 2rem 0;
    }

    /* Badge */
    .badge-new {
        display: inline-block;
        background: #1DB954;
        color: #000;
        border-radius: 4px;
        padding: 1px 6px;
        font-size: 0.65rem;
        font-weight: 700;
        margin-left: 6px;
        vertical-align: middle;
    }
    .badge-removed {
        display: inline-block;
        background: #e74c3c;
        color: #fff;
        border-radius: 4px;
        padding: 1px 6px;
        font-size: 0.65rem;
        font-weight: 700;
        margin-left: 6px;
        vertical-align: middle;
    }

    /* Hide default Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helper: Render a song card
# ---------------------------------------------------------------------------
def render_song_card(song_name, artist, genre="", score=None, card_class=""):
    extra_cls = f" {card_class}" if card_class else ""
    score_html = ""
    if score is not None:
        score_html = f'<span class="score-tag">Score: {score:.3f}</span>'
    genre_html = f'<span class="genre-tag">{genre}</span>' if genre else ""
    st.markdown(f"""
    <div class="song-card{extra_cls}">
        <div class="song-name">{song_name}</div>
        <div class="artist-name">🎤 {artist}</div>
        {genre_html} {score_html}
    </div>
    """, unsafe_allow_html=True)


def render_now_playing(song_name, artist):
    st.markdown(f"""
    <div class="now-playing">
        <div class="np-label">🎧 Now Playing</div>
        <div class="np-song">{song_name}</div>
        <div class="np-artist">{artist}</div>
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data Loading (cached)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading and processing dataset...")
def load_data():
    data_path = os.path.join(PROJECT_ROOT, "..", "data", "spotify_data.csv")
    data_path = os.path.normpath(data_path)
    return get_processed_data(data_path, sample_size=2500)


# ---------------------------------------------------------------------------
# Main App
# ---------------------------------------------------------------------------
def main():
    # ---- Header ----
    st.markdown('<h1 class="main-title">🎶 Adaptive Music Recommendation System</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Content-based recommendations with <b>Machine Unlearning</b> — '
                'see how removing songs changes what gets recommended to you.</p>', unsafe_allow_html=True)
    st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)

    # Load data
    df = load_data()
    song_list = get_song_list(df)
    genres = get_unique_genres(df)

    # ---- Sidebar for filtering ----
    with st.sidebar:
        st.markdown("### 🎛️ Filters")
        genre_filter = st.selectbox("Filter by genre", ["All"] + genres)

    if genre_filter != "All":
        df_filtered = filter_by_genre(df, genre_filter)
        song_list = get_song_list(df_filtered)
    else:
        df_filtered = df

    # ---- Section 1: User Selection ----
    st.markdown('<div class="section-header">💿 Select Your Favorite Songs</div>', unsafe_allow_html=True)
    selected_songs = st.multiselect(
        "Search and choose songs you like",
        options=song_list,
        default=[],
        max_selections=15,
        help="Pick up to 15 songs that you enjoy.",
    )

    if selected_songs:
        # Now Playing — show the first selected song
        first_details = get_song_details(df, selected_songs[0])
        if first_details:
            render_now_playing(first_details.get("song_name", ""), first_details.get("artist", ""))

        # Show selected songs as cards
        st.markdown(f"**Selected {len(selected_songs)} song(s):**")
        cols = st.columns(min(len(selected_songs), 4))
        for idx, song in enumerate(selected_songs):
            details = get_song_details(df, song)
            with cols[idx % 4]:
                render_song_card(
                    details.get("song_name", song),
                    details.get("artist", "Unknown"),
                    details.get("genre", ""),
                )

    st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)

    # ---- Section 2: Recommendations BEFORE Unlearning ----
    st.markdown('<div class="section-header">🎧 Recommendations (Before Unlearning)</div>', unsafe_allow_html=True)

    if selected_songs:
        recs_before = get_recommendations(df, selected_songs, top_n=10)
        st.session_state["recs_before"] = recs_before

        if recs_before.empty:
            st.info("No recommendations could be generated. Try selecting different songs.")
        else:
            cols = st.columns(5)
            for idx, row in recs_before.iterrows():
                with cols[idx % 5]:
                    render_song_card(row["song_name"], row["artist"], row.get("genre", ""),
                                     score=row.get("similarity_score"))
    else:
        st.info("👆 Select some songs above to get recommendations.")
        recs_before = pd.DataFrame()

    st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)

    # ---- Section 3: Machine Unlearning ----
    st.markdown('<div class="section-header">🧹 Machine Unlearning</div>', unsafe_allow_html=True)

    if selected_songs:
        songs_to_remove = st.multiselect(
            "Select songs to unlearn / remove from your history",
            options=selected_songs,
            default=[],
            help="Choose songs you want the system to forget.",
        )

        col_method, col_factor = st.columns([2, 1])
        with col_method:
            method = st.radio(
                "Unlearning Method",
                ["Method 1 — Full Removal (Basic)", "Method 2 — Reduce Influence (Improved)"],
                horizontal=True,
            )
        with col_factor:
            if "Method 2" in method:
                reduction = st.slider("Remaining influence (%)", 0, 50, 10, step=5,
                                      help="How much influence the removed songs retain (0% = full removal).")
            else:
                reduction = 0

        apply_btn = st.button("🚀 Apply Unlearning", type="primary", use_container_width=True)

        if apply_btn and songs_to_remove:
            st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
            st.markdown('<div class="section-header">✨ Recommendations (After Unlearning)</div>',
                        unsafe_allow_html=True)

            if "Method 1" in method:
                recs_after = unlearn_basic(df, selected_songs, songs_to_remove, top_n=10)
            else:
                recs_after = unlearn_improved(df, selected_songs, songs_to_remove,
                                              top_n=10, reduction_factor=reduction / 100.0)

            if recs_after.empty:
                st.warning("After unlearning, no preferences remain. Please keep at least one song.")
            else:
                # Show updated recommendations
                cols = st.columns(5)
                comparison = compare_recommendations(recs_before, recs_after)
                new_songs = set(comparison.get("new", []))

                for idx, row in recs_after.iterrows():
                    card_cls = "song-card-new" if row["song_name"] in new_songs else ""
                    badge = ""
                    if row["song_name"] in new_songs:
                        badge = " 🆕"
                    with cols[idx % 5]:
                        render_song_card(
                            row["song_name"] + badge,
                            row["artist"],
                            row.get("genre", ""),
                            score=row.get("similarity_score"),
                            card_class=card_cls,
                        )

                # ---- Comparison Summary ----
                st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
                st.markdown('<div class="section-header">📊 Comparison Summary</div>', unsafe_allow_html=True)

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Retained Songs", len(comparison["retained"]))
                    for s in comparison["retained"]:
                        st.markdown(f"- ✅ {s}")
                with col2:
                    st.metric("Removed from List", len(comparison["removed"]))
                    for s in comparison["removed"]:
                        st.markdown(f"- ❌ {s}")
                with col3:
                    st.metric("New Recommendations", len(comparison["new"]))
                    for s in comparison["new"]:
                        st.markdown(f"- 🆕 {s}")

        elif apply_btn and not songs_to_remove:
            st.warning("Please select at least one song to unlearn.")
    else:
        st.info("Select songs above first, then choose which ones to unlearn.")

    # Footer
    st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
    st.markdown(
        '<p style="text-align:center; color:#555; font-size:0.8rem;">'
        'Adaptive Music Recommendation System with Machine Unlearning — Final Year Project</p>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
