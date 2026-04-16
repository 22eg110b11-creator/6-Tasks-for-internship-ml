import cv2
import numpy as np
from ultralytics import YOLO
import streamlit as st
from PIL import Image

# Load YOLO model
model = YOLO("yolov8n.pt")

st.title("🚗 Car Color Detection & People Counter")

uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "png", "jpeg"])

def detect_color(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Blue color range
    lower_blue = np.array([90, 50, 50])
    upper_blue = np.array([130, 255, 255])
    
    mask = cv2.inRange(hsv, lower_blue, upper_blue)
    blue_ratio = np.sum(mask) / (image.size)

    return blue_ratio > 0.1

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    image = np.array(image)

    results = model(image)

    person_count = 0

    for result in results:
        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()

        for box, cls in zip(boxes, classes):
            x1, y1, x2, y2 = map(int, box)

            label = model.names[int(cls)]

            
            if label == "person":
                person_count += 1
                cv2.rectangle(image, (x1, y1), (x2, y2), (0,255,0), 2)

            
            if label == "car":
                car_crop = image[y1:y2, x1:x2]

                if car_crop.size == 0:
                    continue

                is_blue = detect_color(car_crop)

                if is_blue:
                    color = (0, 0, 255) 
                else:
                    color = (255, 0, 0)  

                cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

    st.image(image, caption="Processed Image", use_column_width=True)
    st.write(f"👥 Number of People: {person_count}")