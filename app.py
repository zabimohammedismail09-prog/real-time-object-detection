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
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # sharpen
    blur = cv2.GaussianBlur(img, (0, 0), 3)
    return cv2.addWeighted(img, 1.4, blur, -0.4, 0)


def process(frame):
    img = frame.to_ndarray(format="bgr24")
    img = enhance(img)

    results = model(img, conf=conf, imgsz=320, verbose=False)
    out = results[0].plot()

    # object counts at top left
    counts = Counter(model.names[int(c)] for c in results[0].boxes.cls)
    y = 30
    for name, total in counts.items():
        text = f"{name}: {total}"
        cv2.putText(out, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 255), 2)
        y += 35

    return av.VideoFrame.from_ndarray(out, format="bgr24")


video = {"width": {"ideal": 1280}, "height": {"ideal": 720}}
stun = {"urls": ["stun:stun.l.google.com:19302"]}

webrtc_streamer(
    key="detect",
    video_frame_callback=process,
    media_stream_constraints={"video": video, "audio": False},
    rtc_configuration={"iceServers": [stun]},
)
