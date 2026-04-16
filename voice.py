import streamlit as st
import librosa
import numpy as np
import tempfile

st.title("🎤 Voice Emotion Detection")

uploaded_file = st.file_uploader("Upload Audio", type=["wav"])

def extract_features(file_path):
    audio, sr = librosa.load(file_path, duration=3, offset=0.5)
    mfcc = np.mean(librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40).T, axis=0)
    return mfcc

def detect_emotion(features):
    avg = np.mean(features)

    if avg > 0:
        return "Happy 😊"
    elif avg < -5:
        return "Angry 😠"
    else:
        return "Sad 😢"

def is_female_voice(file_path):
    audio, sr = librosa.load(file_path)
    pitch = np.mean(librosa.yin(audio, fmin=50, fmax=300))

    return pitch > 160

if uploaded_file is not None:
    st.audio(uploaded_file)

    # Save file temporarily (IMPORTANT FIX)
    with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
        tmp_file.write(uploaded_file.read())
        temp_path = tmp_file.name

    try:
        if not is_female_voice(temp_path):
            st.error("❌ Please upload a female voice!")
        else:
            features = extract_features(temp_path)
            emotion = detect_emotion(features)

            st.success(f"Detected Emotion: {emotion}")

    except Exception as e:
        st.error(f"Error: {e}")