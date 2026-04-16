import streamlit as st
from datetime import datetime
from PIL import Image
import numpy as np

st.title("✋ Sign Language Detection")

# ⏰ TIME RESTRICTION
current_hour = datetime.now().hour

if not (18 <= current_hour <= 22):
    st.error("⛔ This system works only between 6 PM to 10 PM")

else:
    uploaded_file = st.file_uploader("Upload Hand Image", type=["jpg", "png", "jpeg"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        image_np = np.array(image)

        st.image(image, caption="Uploaded Image", use_column_width=True)

        # SIMPLE SIMULATED GESTURE DETECTION
        gestures = ["Thumbs Up 👍", "Victory ✌️", "Open Hand ✋", "Closed Fist ✊"]
        detected_gesture = np.random.choice(gestures)

        st.success(f"Detected Gesture: {detected_gesture}")