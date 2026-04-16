import cv2
from ultralytics import YOLO
import streamlit as st
from PIL import Image
import numpy as np
import tkinter as tk
from tkinter import messagebox

# Load model
model = YOLO("yolov8n.pt")

st.title("🐅 Animal Detection System")

uploaded_file = st.file_uploader("Upload Animal Image", type=["jpg", "png", "jpeg"])

# Define animal classes (COCO dataset)
animal_classes = ["dog", "cat", "horse", "cow", "sheep", "elephant", "bear", "zebra", "giraffe"]

# Define carnivores
carnivores = ["dog", "cat", "bear"]

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    image = np.array(image)

    results = model(image)

    carnivore_count = 0

    for result in results:
        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()

        for box, cls in zip(boxes, classes):
            x1, y1, x2, y2 = map(int, box)
            label = model.names[int(cls)]

            if label in animal_classes:

                if label in carnivores:
                    color = (0, 0, 255)  # Red
                    carnivore_count += 1
                else:
                    color = (255, 0, 0)  # Blue

                cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                cv2.putText(image, label, (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    st.image(image, caption="Detected Animals", use_column_width=True)
    st.write(f"🐾 Carnivorous Animals Count: {carnivore_count}")

    # Popup message
    if carnivore_count > 0:
        root = tk.Tk()
        root.withdraw()
        messagebox.showinfo("Alert", f"{carnivore_count} Carnivorous animal(s) detected!")