import cv2
import math
import json
import numpy as np
from ultralytics import YOLO
import time

# load camera params computed from calibration
with open("camera_params.json","r") as fh:
    cam = json.load(fh)
f_pixels = cam["f"]

# per-class assumed real heights (meters)
CLASS_HEIGHT = {
    "cone": 0.70,
    "barrier": 0.90,
    "stop_sign": 0.76
}

model = YOLO("C:/Users/shard/OneDrive/Desktop/ERICR Robotics/runs/detect/train4/weights/best.pt")  # path to your fine-tuned weights

def distance_from_height(real_h, f_px, bbox_h_px):
    # guard: avoid division by zero
    if bbox_h_px <= 0.0:
        return float("inf")
    return (real_h * f_px) / bbox_h_px

def annotate_image(img, detections, conf_thresh=0.25):
    h, w = img.shape[:2]
    for det in detections:
        # det: [x1,y1,x2,y2,score,class_id] depending on model output
        x1, y1, x2, y2 = map(int, det.boxes.xyxy[0].cpu().numpy()) if hasattr(det, 'boxes') else None

def run_on_image(image_path, out_path=None):
    img = cv2.imread(image_path)
    results = model(image_path)  # returns list of Results
    res = results[0]
    img_out = img.copy()

    if res.boxes is None or len(res.boxes) == 0:
        if out_path:
            cv2.imwrite(out_path, img_out)
        return img_out

    for box in res.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
        conf = float(box.conf[0].cpu().numpy())
        cls_id = int(box.cls[0].cpu().numpy())
        label = model.names[cls_id]
        if conf < 0.25:
            continue

        bbox_h = y2 - y1
        real_h = CLASS_HEIGHT.get(label, 0.8)  # fallback to 0.8m
        dist_m = distance_from_height(real_h, f_pixels, bbox_h)
        # Round to one decimal
        dist_text = f"{dist_m:.1f}m"

        # Draw box and label
        cv2.rectangle(img_out, (x1,y1), (x2,y2), (0,255,0), 2)
        text = f"{label}, {dist_text}"
        cv2.putText(img_out, text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    if out_path:
        cv2.imwrite(out_path, img_out)
    return img_out

# Example usage
if __name__ == "__main__":
    out = run_on_image("test.jpg", out_path="annotated.jpg")
    print("saved annotated.jpg")