# Object-Detection-Distance-Estimation-for-Robotics-Navigation

A computer vision project that uses **YOLOv8** for object detection along with **camera calibration** and distance estimation. The project also includes model optimization and performance testing for efficient inference.

## 🚀 Features

- Object detection using **YOLOv8**
- Custom object detector training
- Camera calibration
- Camera parameter storage and reuse
- Distance estimation from detected objects
- Image annotation with detected objects
- ONNX model conversion and quantization
- Inference performance testing
- Test image-based detection

## 🛠️ Technologies Used

- **Python**
- **YOLOv8 / Ultralytics**
- **OpenCV**
- **PyTorch**
- **ONNX**
- **NumPy**

## 📂 Project Structure

```text
├── annotated.jpg          # Annotated output image
├── calibrate.py           # Camera calibration
├── camera_params.json     # Saved camera calibration parameters
├── data.yaml              # YOLO dataset configuration
├── infer_and_estimate.py  # Object detection and distance estimation
├── main.py                # Main program
├── perf_test.py           # Inference performance testing
├── quantize_onnx.py       # ONNX model optimization/quantization
├── test.jpg               # Test image
├── train_detector.py      # Model training
└── yolov8n.pt             # YOLOv8 Nano model weights
```

## 🔄 Project Workflow

```text
Input Image / Camera
        ↓
Camera Calibration
        ↓
YOLOv8 Object Detection
        ↓
Detected Objects
        ↓
Distance Estimation
        ↓
Annotated Output
```

## 📌 File Description

### `train_detector.py`
Used to train the YOLO-based object detection model using the dataset configuration provided in `data.yaml`.

### `infer_and_estimate.py`
Runs inference on an image/camera input and performs distance estimation using the detected objects and camera parameters.

### `calibrate.py`
Used for camera calibration to obtain the required camera parameters.

### `camera_params.json`
Stores the camera calibration parameters so they can be reused during inference.

### `data.yaml`
Contains the configuration required by the YOLO training process, such as dataset paths and class information.

### `quantize_onnx.py`
Used to convert/optimize the trained model for ONNX-based inference, which can help improve deployment performance.

### `perf_test.py`
Used to evaluate inference performance such as processing speed and execution time.

### `main.py`
Main entry point for running the project.

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/your-username/your-repository-name.git
cd your-repository-name
```

Install the required Python packages:

```bash
pip install ultralytics opencv-python numpy torch onnx
```

## ▶️ Running the Project

For training:

```bash
python train_detector.py
```

For inference and distance estimation:

```bash
python infer_and_estimate.py
```

For camera calibration:

```bash
python calibrate.py
```

For performance testing:

```bash
python perf_test.py
```

## 📊 Output

The detection process produces an annotated image containing the detected objects and their corresponding detection information.

Example output:

```text
Input Image
     ↓
YOLOv8 Detection
     ↓
Bounding Boxes
     ↓
Distance Estimation
     ↓
Annotated Image
```

## 🎯 Applications

This type of system can be used for:

- Autonomous robotics
- Intelligent surveillance
- Computer vision systems
- Object-aware navigation
- Smart cameras
- Robotics perception
- Real-time distance-aware object detection

## 🔮 Future Improvements

- Real-time webcam/video detection
- Improved distance estimation accuracy
- Support for multiple camera configurations
- GPU-accelerated inference
- Deployment on edge devices
- Real-time FPS and distance display
- Integration with robotic systems

## 👨‍💻 Author

**Shardul Belgamwar**

B.Tech — Automation & Robotics

Interested in **Data Analytics, Python, Computer Vision and Robotics**.
