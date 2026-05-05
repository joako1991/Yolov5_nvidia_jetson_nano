import os
import urllib.request
from pathlib import Path

import cv2
import torch


YOLOV5_DIR = "/home/jrodriguez/test/yolo/yolov5"   # must contain hubconf.py
WEIGHTS = "yolov5s.pt"
CAMERA_ID = 0

WEIGHTS_URL = "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5s.pt"


def download_if_missing(weights_path: str, url: str):
    weights_path = Path(weights_path)

    if weights_path.exists():
        print(f"Using existing weights: {weights_path}")
        return

    print(f"Weights not found. Downloading to: {weights_path}")
    weights_path.parent.mkdir(parents=True, exist_ok=True)

    urllib.request.urlretrieve(url, weights_path)

    print("Download finished.")


def main():
    download_if_missing(WEIGHTS, WEIGHTS_URL)

    model = torch.hub.load(
        YOLOV5_DIR,
        "custom",
        path=WEIGHTS,
        source="local"
    )

    model.conf = 0.25
    model.iou = 0.45

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    cap = cv2.VideoCapture(CAMERA_ID)

    if not cap.isOpened():
        raise RuntimeError("Could not open camera")

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = model(img_rgb, size=640)

        detections = results.xyxy[0].cpu().numpy()

        for *box, conf, cls_id in detections:
            x1, y1, x2, y2 = map(int, box)
            cls_id = int(cls_id)

            label = model.names[cls_id]
            text = f"{label} {conf:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                text,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        cv2.imshow("YOLOv5 Camera Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

