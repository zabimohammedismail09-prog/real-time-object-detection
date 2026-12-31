# Real-Time Object Detection

A web app that detects and counts objects live from your webcam using YOLO11 nano and Streamlit.

**Live demo:** https://real-time-object-detection-mwn5buurwdbtsdbetjeaaz.streamlit.app/

## Features
- Live object detection in the browser
- Count of each detected object on screen
- Adjustable confidence slider
- Contrast and sharpness enhancement
- Camera resolution display

## Tech Stack
Python, Ultralytics YOLO11, OpenCV, Streamlit, streamlit-webrtc, PyAV

## How It Works
1. The browser sends webcam frames to the app.
2. OpenCV enhances each frame.
3. YOLO11n detects objects.
4. Boxes and counts are drawn and streamed back.

## Run Locally
```bash
git clone https://github.com/zabimohammedismail09-prog/real-time-object-detection.git
cd real-time-object-detection
pip install -r requirements.txt
streamlit run app.py
```

## Project Files
- `app.py`: web app
- `detect.py`: desktop webcam version
- `requirements.txt` and `packages.txt`: dependencies
- `yolo11n.pt`: pretrained model

## Limitations
- Detects only the 80 object classes of the COCO dataset
- Speed depends on the server CPU and network

## Author
Mohammed Ismail Zabi
