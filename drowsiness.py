import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image

st.title("😴 Drowsiness Detection System")

# Load YOLO model
model = YOLO("yolov8n.pt")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    image = np.array(image)

    results = model(image)

    total_people = 0
    sleeping_people = 0

    for result in results:
        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()

        for box, cls in zip(boxes, classes):
            x1, y1, x2, y2 = map(int, box)
            label = model.names[int(cls)]

            if label == "person":
                total_people += 1

                # Simulate sleep detection
                is_sleeping = np.random.choice([True, False], p=[0.4, 0.6])

                age = np.random.randint(20, 50)

                if is_sleeping:
                    sleeping_people += 1
                    color = (0, 0, 255)  # Red
                    text = f"Sleeping | Age: {age}"
                else:
                    color = (0, 255, 0)  # Green
                    text = f"Awake | Age: {age}"

                cv2.rectangle(image, (x1,y1), (x2,y2), color, 2)
                cv2.putText(image, text, (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    st.image(image, caption="Detection Result", use_column_width=True)

    st.success(f"👥 Total People: {total_people}")
    st.success(f"😴 Sleeping People: {sleeping_people}")

    # Popup-style message
    if sleeping_people > 0:
        st.warning(f"⚠️ {sleeping_people} person(s) are sleeping!")