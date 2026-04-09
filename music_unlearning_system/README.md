# 🎶 Adaptive Music Recommendation System with Machine Unlearning

A content-based music recommendation system that demonstrates **machine unlearning** — the ability to remove or reduce the influence of specific data points from a trained model's behavior.

## 📋 Overview

This project:
1. **Recommends songs** based on user preferences using cosine similarity on audio features
2. **Allows users to remove songs** from their history
3. **Updates recommendations** by removing the influence of deleted data (machine unlearning)
4. **Shows recommendations BEFORE and AFTER** unlearning for clear comparison

## 🛠️ Tech Stack

- **Python** — Core language
- **Pandas / NumPy** — Data manipulation
- **Scikit-learn** — Feature normalization & cosine similarity
- **Streamlit** — Interactive web UI

## 📁 Project Structure

```
music_unlearning_system/
├── data/                        # (symlinked) Spotify dataset
│   └── spotify_data.csv
├── src/
│   ├── __init__.py
│   ├── data_processing.py       # Load, clean, normalize data
│   ├── recommender.py           # Content-based recommendation engine
│   └── unlearning.py            # Machine unlearning methods
├── app/
│   └── streamlit_app.py         # Streamlit UI
├── utils/
│   ├── __init__.py
│   └── helpers.py               # Utility functions
├── test_system.py               # Standalone test & validation script
├── requirements.txt
└── README.md
```

## 🚀 Setup & Installation

### 1. Clone / Download the project

### 2. Install dependencies

```bash
cd music_unlearning_system
pip install -r requirements.txt
```

### 3. Ensure the dataset is in place

The dataset should be at `../data/spotify_data.csv` relative to the `music_unlearning_system` folder (i.e., `H_Proj/data/spotify_data.csv`).

## ▶️ How to Run

### Run the Streamlit App

```bash
cd music_unlearning_system
streamlit run app/streamlit_app.py
```

The app will open in your browser at `http://localhost:8501`.

### Run the Test Script (Console)

```bash
cd music_unlearning_system
python test_system.py
```

This prints recommendations before/after unlearning with a detailed comparison.

## 🎯 Features

### Content-Based Recommendation
- Uses audio features: **danceability, energy, tempo, valence, popularity**
- Builds a user profile by averaging selected song features
- Ranks all other songs by **cosine similarity** to the user profile

### Machine Unlearning — Two Methods

| Method | Approach | Effect |
|--------|----------|--------|
| **Method 1 (Basic)** | Fully removes songs from preferences | Complete erasure — songs have zero influence |
| **Method 2 (Improved)** | Reduces song weight (e.g., to 10%) | Partial forgetting — songs retain minimal influence |

### Comparison Dashboard
- Side-by-side view of recommendations before and after unlearning
- Highlights **retained**, **removed**, and **new** recommendations
- Metric cards for quick summary

## 📊 Dataset

Uses the **Spotify Tracks** dataset with columns:
- `track_name`, `track_artist`, `playlist_genre`
- `danceability`, `energy`, `tempo`, `valence`, `track_popularity`

Preprocessing: rename columns, handle missing values, remove duplicates, normalize features, sample 2500 rows.

## 📝 License

This project is for educational purposes (Final Year Project).
