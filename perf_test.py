import time
import torch
from ultralytics import YOLO

model = YOLO("C:/Users/shard/OneDrive/Desktop/ERICR Robotics/runs/detect/train4/weights/best.pt")
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

def measure_fps(image_path, n_warmup=10, n_iter=100):
    import cv2
    img = cv2.imread(image_path)
    # warmup
    for _ in range(n_warmup):
        _ = model.predict(source=img, imgsz=640, conf=0.25)

    t0 = time.perf_counter()
    for _ in range(n_iter):
        _ = model.predict(source=img, imgsz=640, conf=0.25)
    if device == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    total = t1 - t0
    fps = n_iter / total
    print(f"Device: {device}, FPS: {fps:.2f}")

if __name__ == "__main__":
    measure_fps("test.jpg")