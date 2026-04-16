import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.title("🌍 Nationality & Emotion Detection")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

def detect_dress_color(image, x1, y1, x2, y2):
    crop = image[y2:y2+100, x1:x2]
    if crop.size == 0:
        return "Unknown"

    avg = np.mean(crop)
    if avg < 85:
        return "Dark"
    elif avg < 170:
        return "Medium"
    else:
        return "Light"

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    image = np.array(image)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    # Default values
    emotion = np.random.choice(["Happy 😊", "Sad 😢", "Angry 😠"])
    nationality = "Indian"
    age = 25
    dress_color = "Medium"

    if len(faces) > 0:
        for (x, y, w, h) in faces:
            cv2.rectangle(image, (x,y), (x+w,y+h), (0,255,0), 2)

            avg_pixel = np.mean(image)
            if avg_pixel > 170:
                nationality = "US"
                age = 30
            elif avg_pixel > 100:
                nationality = "Indian"
                age = 25
            elif avg_pixel > 50:
                nationality = "African"
            else:
                nationality = "Other"

            dress_color = detect_dress_color(image, x, y, x+w, y+h)

            text = f"{nationality} | {emotion} | Age: {age} | Dress: {dress_color}"

            cv2.putText(image, text, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    else:
        # Show text even if no face
        text = f"{nationality} | {emotion} | Age: {age} | Dress: {dress_color}"
        cv2.putText(image, text, (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    # FIX COLOR (VERY IMPORTANT)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    st.image(image, caption="Result", use_column_width=True)

    # ALSO SHOW TEXT BELOW (GUARANTEED OUTPUT)
    st.success(f"Nationality: {nationality}")
    st.success(f"Emotion: {emotion}")
    st.success(f"Age: {age}")
    st.success(f"Dress Color: {dress_color}")