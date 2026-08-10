# 👁️ Vision Studio - AI Object Detector & ALPR Web Workbench

A modern **Computer Vision Web Application & API** built on top of the **YOLOv8** model from [Ultralytics](https://github.com/ultralytics/ultralytics) and **EasyOCR** for Automatic License Plate Recognition (ALPR).

---

## 📌 Project Overview & Attribution

This repository houses a custom full-stack web application, API service, and detection pipeline powered by open-source computer vision models:
* **Object Detection Backbone**: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (`yolov8n.pt`) for real-time bounding box detection, classification, and confidence scoring.
* **Optical Character Recognition (OCR)**: [EasyOCR](https://github.com/JaidedAI/EasyOCR) for extracting alphanumeric text from detected vehicle license plates.

> **Note**: This project is an independent application built *on top of* Ultralytics YOLOv8. It imports `ultralytics` and `easyocr` as standard pip package dependencies.

---

## 🚀 Application Components

The custom application components built in this project include:

1. **Flask Backend Server (`app_server.py`)**:
   * Production-ready Flask application serving RESTful backend endpoints (`/predict`, `/predict_video`, `/video_stream`).
   * Clean separation of concerns using Flask Jinja2 templating.

2. **Front-end UI Dashboard (`templates/index.html`)**:
   * Modern, responsive dark-mode workbench with live confidence/IoU sliders, real-time webcam feed, sample gallery, and ALPR toggles.

3. **Multi-Source Detection Pipeline**:
   * **Image Upload**: Support for standard image formats (JPG, PNG, WEBP) with bounding box overlays and telemetry metrics.
   * **Video File Processing**: Frame-by-frame video detection and annotation supporting MP4, WEBM, and MOV formats.
   * **Live Webcam Stream**: Real-time browser webcam feed integration.

4. **Automatic License Plate Recognition (ALPR) Engine**:
   * Automatic vehicle detection (`car`, `bus`, `truck`, `motorcycle`).
   * Lower-third vehicle crop isolation, contrast enhancement (CLAHE + bilateral filtering), and character extraction via EasyOCR.

5. **Interactive Telemetry Dashboard**:
   * Real-time metrics breakdown: frame latency (ms), detection counts, unique class breakdowns, confidence sliders, and bounding box tables.

6. **Docker Packaging**:
   * Custom `Dockerfile` and `.dockerignore` configured with OpenCV system runtime dependencies and Gunicorn WSGI server.

---

## 📁 Repository Structure

```
.
├── app_server.py       # Flask App Server & Inference Pipeline
├── templates/
│   └── index.html      # Workbench UI Dashboard
├── Dockerfile          # Production Docker Container Specification
├── .dockerignore       # Docker build exclusion rules
├── .gitignore          # Git exclusion rules
├── requirements.txt    # Python dependencies (ultralytics, easyocr, flask, opencv, etc.)
├── yolov8n.pt          # Pretrained YOLOv8 Nano weights file
├── LICENSE             # AGPL-3.0 License
└── README.md           # Application documentation
```

---

## ⚙️ Quick Start

### 1. Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/Amal043/Object_Detector-.git
cd Object_Detector-

# Install requirements via pip
pip install -r requirements.txt
```

### 2. Run Local Web App

Launch the Flask server:

```bash
python app_server.py
```

Open your browser and navigate to:
👉 **`http://localhost:5000`**

---

## 🐳 Docker Deployment

To build and run the web application in a Docker container:

```bash
# Build the Docker image
docker build -t object-detector-app .

# Run the container
docker run -p 5000:5000 object-detector-app
```

---

## 📄 License & Attribution

This project depends on [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), which is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. In accordance with Ultralytics' licensing requirements:
* The original [LICENSE](LICENSE) file is preserved intact in this repository.
* All original code written for this web application and API is distributed under the terms of the AGPL-3.0 license.
