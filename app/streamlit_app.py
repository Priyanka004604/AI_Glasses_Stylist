# app/streamlit_app.py
import sys
import os

# Add parent directory (project root) to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import cv2
import numpy as np
import os
from PIL import Image

from src.landmarks import get_face_landmarks_from_image, get_eye_centers
from src.face_shape import classify_face_shape
from src.recommend import recommend_for_shape
from src.virtual_tryon import overlay_transparent

st.set_page_config(page_title="AI Glasses Stylist", layout="centered")
st.title("AI Glasses Stylist — Face Shape & Virtual Try-On")
st.markdown("Upload a photo or take one with your camera. The app will guess face shape and recommend frames.")

input_mode = st.radio("Input mode", ["Upload image", "Camera"])

img = None
if input_mode == "Upload image":
    uploaded = st.file_uploader("Upload a face photo (jpg/png)", type=["jpg","jpeg","png"])
    if uploaded is not None:
        img_pil = Image.open(uploaded).convert("RGB")
        img = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
else:
    cam_file = st.camera_input("Take a photo with your camera")
    if cam_file is not None:
        img_pil = Image.open(cam_file).convert("RGB")
        img = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

if img is None:
    st.info("Upload a picture or take one with the camera to start.")
    st.stop()

faces = get_face_landmarks_from_image(img, max_num_faces=1, refine_landmarks=True)
if not faces:
    st.error("No face detected. Try a clearer frontal photo.")
    st.stop()

face = faces[0]
landmarks = face['landmarks']

shape = classify_face_shape(landmarks)
st.subheader(f"Detected face shape: {shape.capitalize()}")
recs = recommend_for_shape(shape)
st.markdown("**Recommended frame styles:** " + ", ".join(recs))

drawn = img.copy()
for (x,y) in landmarks[0:468:5]:
    cv2.circle(drawn, (int(x), int(y)), 1, (0,255,0), -1)
x1,y1,x2,y2 = face['rect']
cv2.rectangle(drawn, (x1,y1), (x2,y2), (255,0,0), 1)
st.image(cv2.cvtColor(drawn, cv2.COLOR_BGR2RGB), caption="Detected landmarks & bounding box", use_column_width=True)

glasses_folder = os.path.join("data","glasses_styles")
if not os.path.isdir(glasses_folder):
    st.warning("Put some transparent PNG glasses images in data/glasses_styles (e.g., aviator.png).")
    st.stop()

glasses_list = [f for f in os.listdir(glasses_folder) if f.lower().endswith(".png")]
if not glasses_list:
    st.warning("No PNGs found in data/glasses_styles. Add some transparent PNGs.")
    st.stop()

selected = st.selectbox("Choose glasses to try on", glasses_list)

if selected:
    left_eye, right_eye = get_eye_centers(landmarks)
    overlay_path = os.path.join(glasses_folder, selected)
    tryon = overlay_transparent(img, overlay_path, left_eye, right_eye)
    st.image(cv2.cvtColor(tryon, cv2.COLOR_BGR2RGB), caption=f"Try-on: {selected}", use_column_width=True)
