import time
from collections import Counter

import cv2
from ultralytics import YOLO

CONF = 0.5
IMG_SIZE = 320     # smaller = faster, but may miss small objects
SAVE_FPS = 10      # set this close to the FPS you see on screen

model = YOLO("yolo11n.pt")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

writer = None
prev = time.time()

while True:
    ok, frame = cap.read()
    if not ok:
        break

    results = model(frame, conf=CONF, imgsz=IMG_SIZE, verbose=False)
    annotated = results[0].plot()

    now = time.time()
    fps = 1 / max(now - prev, 1e-6)
    prev = now

    cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    counts = Counter(model.names[int(c)] for c in results[0].boxes.cls)
    y = 70
    for name, total in counts.items():
        cv2.putText(annotated, f"{name}: {total}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        y += 35

    # create the video file using the first frame's size
    if writer is None:
        h, w = annotated.shape[:2]
        writer = cv2.VideoWriter("output.mp4",
                                 cv2.VideoWriter_fourcc(*"mp4v"),
                                 SAVE_FPS, (w, h))
    writer.write(annotated)

    cv2.imshow("Real-Time Detection", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
if writer:
    writer.release()
cv2.destroyAllWindows()