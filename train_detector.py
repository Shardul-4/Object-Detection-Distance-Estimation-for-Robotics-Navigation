from ultralytics import YOLO

def train(cfg_path="data.yaml", epochs=50, imgsz=640, batch=8, lr=0.001, weights="yolov8n.pt"):
    model = YOLO(weights)  # yolov8n (nano) as example
    model.train(data=cfg_path, epochs=epochs, imgsz=imgsz, batch=batch, lr=lr)
    # After training, saved weights appear in runs/detect/...
if __name__ == "__main__":
    train()