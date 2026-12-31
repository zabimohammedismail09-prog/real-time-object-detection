from collections import Counter

import av
import cv2
import streamlit as st
from streamlit_webrtc import webrtc_streamer
from ultralytics import YOLO

st.title("Real-Time Object Detection")
conf = st.slider("Confidence", 0.1, 0.9, 0.5)


@st.cache_resource
def load_model():
    return YOLO("yolo11n.pt")


model = load_model()


def enhance(img):
    # better contrast
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    img = cv2.cvtColor(cv2.merge((l, a, b)),
