import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

model = load_model("emotion_model.h5")
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

emotions = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

st.title("Emotion Detection Web App")
st.write("Upload an image to detect facial emotion")

uploaded_file = st.file_uploader("Choose an image", type=["jpg","png","jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file).convert('L')
    img = np.array(image)

    faces = face_cascade.detectMultiScale(img, 1.3, 5)

    for (x,y,w,h) in faces:
        roi = img[y:y+h, x:x+w]
        roi = cv2.resize(roi, (48,48))
        roi = roi / 255.0
        roi = roi.reshape(1,48,48,1)

        pred = model.predict(roi)
        emotion = emotions[np.argmax(pred)]

        st.success(f"Detected Emotion: {emotion}")
