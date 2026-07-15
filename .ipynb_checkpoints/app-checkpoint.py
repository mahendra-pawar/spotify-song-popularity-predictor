import streamlit as st
import pandas as pd
import joblib

# -------------------------------
# Load Model
# -------------------------------
model = joblib.load("spotify_popularity_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")

st.set_page_config(
    page_title="Spotify Song Popularity Predictor",
    page_icon="🎵",
    layout="wide"
)

st.title("🎵 Spotify Song Popularity Predictor")
st.write(
    "Predict the popularity score of a song using its audio features."
)

st.divider()

st.header("Enter Song Features")

col1, col2 = st.columns(2)

with col1:
    duration_ms = st.number_input("Duration (ms)", value=210000)
    explicit = st.selectbox("Explicit", [False, True])
    year = st.number_input("Release Year", min_value=2000, max_value=2025, value=2019)
    danceability = st.slider("Danceability", 0.0, 1.0, 0.5)
    energy = st.slider("Energy", 0.0, 1.0, 0.5)
    key = st.slider("Key", 0, 11, 5)
    loudness = st.slider("Loudness (dB)", -60.0, 5.0, -8.0)

with col2:
    mode = st.selectbox("Mode", [0, 1])
    speechiness = st.slider("Speechiness", 0.0, 1.0, 0.05)
    acousticness = st.slider("Acousticness", 0.0, 1.0, 0.2)
    instrumentalness = st.slider("Instrumentalness", 0.0, 1.0, 0.0)
    liveness = st.slider("Liveness", 0.0, 1.0, 0.15)
    valence = st.slider("Valence", 0.0, 1.0, 0.5)
    tempo = st.number_input("Tempo (BPM)", value=120.0)


# Feature Engineering
duration_min = duration_ms / 60000
dance_energy_score = danceability * energy
mood_score = (valence + energy) / 2
tempo_energy_score = tempo * energy

# Default value
artist_song_count = 1

# Predict Button
if st.button("🎯 Predict Popularity"):

    input_data = pd.DataFrame([{
        "duration_ms": duration_ms,
        "explicit": explicit,
        "year": year,
        "danceability": danceability,
        "energy": energy,
        "key": key,
        "loudness": loudness,
        "mode": mode,
        "speechiness": speechiness,
        "acousticness": acousticness,
        "instrumentalness": instrumentalness,
        "liveness": liveness,
        "valence": valence,
        "tempo": tempo,
        "duration_min": duration_min,
        "dance_energy_score": dance_energy_score,
        "mood_score": mood_score,
        "tempo_energy_score": tempo_energy_score,
        "artist_song_count": artist_song_count
    }])

    # Match training feature order
    input_data = input_data[feature_columns]

    prediction = model.predict(input_data)[0]

    st.success(f"🎵 Predicted Popularity Score: {prediction:.2f}/100")

    st.caption(
    "This prediction is an estimate based on the available audio features."
)

  