# 👁️ Vision Studio - AI Object Detector & ALPR

A state-of-the-art **Computer Vision & Automatic License Plate Recognition (ALPR) Workbench** powered by **Ultralytics YOLOv8**, **PyTorch**, and **EasyOCR**.

Features an interactive dark-mode SaaS Web Dashboard for real-time object detection across images, video files, and live webcam streams with license plate text recognition.

---

## ✨ Features

- 🎯 **Object Detection & Tracking**: Real-time bounding boxes and class confidence scores across 80+ object categories using YOLOv8.
- 🚗 **Automatic License Plate Recognition (ALPR)**: Automatic vehicle detection (`car`, `bus`, `truck`, `motorcycle`) with neural OCR plate reading using EasyOCR.
- 📹 **Multi-Source Support**:
  - 📷 **Image Upload** (JPG, PNG, WEBP) + Sample gallery.
  - 🎬 **Video File Processing** (MP4, WEBM, MOV) frame-by-frame.
  - 🎥 **Live Webcam Camera Stream** (Real-time browser stream at 15+ FPS).
- 📊 **Telemetry Analytics**: Real-time metrics breakdown, latency statistics, confidence sliders, and bounding box coordinate tables.
- 💻 **Developer API Payload**: Live JSON response output tab and python integration code export.

---

## 🚀 Quick Start

### 1. Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/Amal043/Object_Detector-.git
cd Object_Detector-

# Install requirements
pip install -r requirements.txt
```

### 2. Run Local Web Studio

Launch the local web server:

```bash
python app_server.py
```

Open your browser and navigate to:
👉 **`http://localhost:5000`**

---

## 🛠️ CLI & Python Usage

### Python API

```python
from ultralytics import YOLO

# Load model
model = YOLO("yolov8n.pt")

# Predict on image or video
results = model.predict(source="input.jpg", conf=0.25)
results[0].show()
```

### Command Line (CLI)

```bash
# Image Object Detection
yolo predict model=yolov8n.pt source='input.jpg'

# Live Webcam Stream Detection
yolo predict model=yolov8n.pt source=0
```

---

## 📁 Repository Structure

```
├── app_server.py       # Flask Web Application & ALPR Engine
├── ultralytics/        # Core YOLOv8 Neural Architecture
├── requirements.txt    # Python dependencies
├── vercel.json         # Vercel deployment manifest
└── README.md           # Documentation
```

---

## 📄 License

Released under the MIT License.
