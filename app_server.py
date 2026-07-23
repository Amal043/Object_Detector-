import base64
import os
import re
import tempfile
import time

import cv2
import numpy as np
import requests
from flask import Flask, jsonify, render_template_string, request, send_file

from ultralytics import YOLO

# Try importing EasyOCR for license plate reading
try:
    import easyocr

    ocr_reader = easyocr.Reader(["en"], gpu=False)
    HAS_EASYOCR = True
    print("EasyOCR Engine initialized successfully!")
except Exception as e:
    ocr_reader = None
    HAS_EASYOCR = False
    print(f"EasyOCR initialization warning: {e}")

app = Flask(__name__)

# Initialize YOLO model
print("Initializing Ultralytics YOLOv8 engine...")
model = YOLO("yolov8n.pt")
print("YOLOv8 engine ready!")

TEMP_DIR = os.path.join(tempfile.gettempdir(), "yolo_processed_videos")
os.makedirs(TEMP_DIR, exist_ok=True)

VEHICLE_CLASSES = {"car", "bus", "truck", "motorcycle"}


def extract_license_plate_text(img, box):
    """Extracts license plate region from vehicle crop and runs OCR text recognition."""
    if not HAS_EASYOCR or ocr_reader is None:
        return None

    try:
        x1, y1, x2, y2 = box
        h_img, w_img = img.shape[0], img.shape[1]

        # Clamp coordinates
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)

        if (x2 - x1) < 20 or (y2 - y1) < 20:
            return None

        vehicle_crop = img[y1:y2, x1:x2]
        vh, _vw = vehicle_crop.shape[:2]

        # Crop lower region of vehicle where plates are located
        plate_region_crop = vehicle_crop[int(vh * 0.3) :, :]

        # Preprocessing: Grayscale & Contrast Enhancement
        gray = cv2.cvtColor(plate_region_crop, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        contrast = clahe.apply(gray)
        blur = cv2.bilateralFilter(contrast, 9, 15, 15)

        # Run OCR on vehicle region
        results = ocr_reader.readtext(blur)

        best_text = ""
        highest_conf = 0.0

        for bbox, text, prob in results:
            clean_str = re.sub(r"[^A-Z0-9]", "", text.upper())
            # Plate strings are usually 3 to 10 alphanumeric characters
            if 3 <= len(clean_str) <= 10 and prob > 0.2:
                if prob > highest_conf:
                    best_text = clean_str
                    highest_conf = prob

        if best_text:
            return best_text

    except Exception as err:
        print(f"ALPR error: {err}")

    return None


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Ultralytics Vision Studio - Object Detection & ALPR Workbench</title>
    <!-- Fonts -->
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
    <!-- Font Awesome Icons -->
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
    
    <style>
        :root {
            --bg-body: #09090b;
            --bg-card: #141417;
            --bg-card-hover: #1c1c21;
            --bg-input: #18181b;
            --border-color: rgba(255, 255, 255, 0.08);
            --border-active: rgba(99, 102, 241, 0.5);
            
            --primary: #6366f1;
            --primary-hover: #4f46e5;
            --accent-cyan: #06b6d4;
            --accent-emerald: #10b981;
            --accent-amber: #f59e0b;
            --accent-rose: #f43f5e;
            
            --text-primary: #f4f4f5;
            --text-secondary: #a1a1aa;
            --text-muted: #71717a;
            
            --radius-lg: 12px;
            --radius-md: 8px;
            --shadow-subtle: 0 4px 20px rgba(0, 0, 0, 0.5);
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            -webkit-font-smoothing: antialiased;
        }

        body {
            background-color: var(--bg-body);
            color: var(--text-primary);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            overflow-x: hidden;
        }

        /* Top Navigation */
        nav.navbar {
            height: 60px;
            background: #0d0d10;
            border-bottom: 1px solid var(--border-color);
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0 1.5rem;
            position: sticky;
            top: 0;
            z-index: 100;
        }

        .brand {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            font-weight: 700;
            font-size: 1.1rem;
            letter-spacing: -0.02em;
        }

        .brand-icon {
            width: 32px;
            height: 32px;
            background: linear-gradient(135deg, var(--primary), var(--accent-cyan));
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            color: #fff;
            font-size: 0.9rem;
            box-shadow: 0 2px 10px rgba(99, 102, 241, 0.3);
        }

        .nav-meta {
            display: flex;
            align-items: center;
            gap: 1rem;
        }

        .status-chip {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            background: rgba(16, 185, 129, 0.1);
            color: var(--accent-emerald);
            padding: 0.35rem 0.75rem;
            border-radius: 9999px;
            font-size: 0.75rem;
            font-weight: 600;
            border: 1px solid rgba(16, 185, 129, 0.2);
        }

        .status-dot {
            width: 7px;
            height: 7px;
            background: var(--accent-emerald);
            border-radius: 50%;
            box-shadow: 0 0 8px var(--accent-emerald);
            animation: pulse-dot 2s infinite;
        }

        @keyframes pulse-dot {
            0%, 100% { opacity: 1; transform: scale(1); }
            50% { opacity: 0.4; transform: scale(0.85); }
        }

        .tab-switcher {
            display: flex;
            background: var(--bg-input);
            padding: 3px;
            border-radius: var(--radius-md);
            border: 1px solid var(--border-color);
        }

        .tab-btn {
            padding: 0.4rem 0.9rem;
            font-size: 0.8rem;
            font-weight: 600;
            color: var(--text-secondary);
            border: none;
            background: transparent;
            border-radius: 6px;
            cursor: pointer;
            transition: all 0.2s ease;
            display: flex;
            align-items: center;
            gap: 0.4rem;
        }

        .tab-btn.active {
            background: var(--bg-card);
            color: var(--text-primary);
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.4);
        }

        /* Workspace Grid */
        .workspace {
            flex: 1;
            display: grid;
            grid-template-columns: 340px 1fr;
            min-height: calc(100vh - 60px);
        }

        /* Sidebar Controls */
        .sidebar {
            background: var(--bg-card);
            border-right: 1px solid var(--border-color);
            padding: 1.5rem;
            display: flex;
            flex-direction: column;
            gap: 1.5rem;
            overflow-y: auto;
        }

        .section-header {
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-muted);
            margin-bottom: 0.75rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        /* Input Source Picker */
        .source-tabs {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 0.35rem;
            margin-bottom: 1rem;
        }

        .source-btn {
            background: var(--bg-input);
            border: 1px solid var(--border-color);
            color: var(--text-secondary);
            padding: 0.5rem 0.25rem;
            border-radius: var(--radius-md);
            font-size: 0.75rem;
            font-weight: 600;
            cursor: pointer;
            text-align: center;
            transition: all 0.2s;
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 0.35rem;
        }

        .source-btn.active, .source-btn:hover {
            border-color: var(--primary);
            color: var(--text-primary);
            background: rgba(99, 102, 241, 0.15);
        }

        /* Drop Zone */
        .dropzone {
            border: 1px dashed rgba(255, 255, 255, 0.2);
            border-radius: var(--radius-md);
            padding: 1.5rem 1rem;
            text-align: center;
            cursor: pointer;
            background: var(--bg-input);
            transition: all 0.2s ease;
        }

        .dropzone:hover {
            border-color: var(--primary);
            background: rgba(99, 102, 241, 0.05);
        }

        .dropzone i {
            font-size: 1.8rem;
            color: var(--text-secondary);
            margin-bottom: 0.5rem;
        }

        .dropzone p {
            font-size: 0.825rem;
            color: var(--text-secondary);
        }

        .dropzone span {
            color: var(--primary);
            font-weight: 600;
        }

        /* Sample Cards */
        .samples-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.65rem;
        }

        .sample-card {
            position: relative;
            border-radius: var(--radius-md);
            overflow: hidden;
            border: 1px solid var(--border-color);
            cursor: pointer;
            aspect-ratio: 16/10;
            transition: all 0.2s ease;
        }

        .sample-card img {
            width: 100%;
            height: 100%;
            object-fit: cover;
            transition: transform 0.3s ease;
        }

        .sample-card:hover img {
            transform: scale(1.08);
        }

        .sample-card .overlay {
            position: absolute;
            inset: 0;
            background: linear-gradient(to top, rgba(0,0,0,0.8), transparent);
            display: flex;
            align-items: flex-end;
            padding: 0.4rem 0.6rem;
            font-size: 0.725rem;
            font-weight: 600;
            color: #fff;
        }

        .sample-card.active {
            border-color: var(--primary);
            box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.4);
        }

        /* Controls */
        .control-block {
            display: flex;
            flex-direction: column;
            gap: 0.4rem;
        }

        .label-row {
            display: flex;
            justify-content: space-between;
            font-size: 0.8rem;
            font-weight: 500;
            color: var(--text-secondary);
        }

        .value-badge {
            font-family: 'JetBrains Mono', monospace;
            color: var(--primary);
            font-weight: 600;
        }

        input[type="range"] {
            -webkit-appearance: none;
            width: 100%;
            height: 5px;
            background: var(--bg-input);
            border-radius: 5px;
            outline: none;
        }

        input[type="range"]::-webkit-slider-thumb {
            -webkit-appearance: none;
            width: 16px;
            height: 16px;
            border-radius: 50%;
            background: var(--primary);
            cursor: pointer;
            box-shadow: 0 0 8px rgba(99, 102, 241, 0.5);
            transition: transform 0.1s;
        }

        input[type="range"]::-webkit-slider-thumb:hover {
            transform: scale(1.2);
        }

        /* Toggle Checkbox */
        .toggle-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            background: var(--bg-input);
            padding: 0.65rem 0.85rem;
            border-radius: var(--radius-md);
            border: 1px solid var(--border-color);
            cursor: pointer;
        }

        .toggle-row input[type="checkbox"] {
            accent-color: var(--primary);
            width: 16px;
            height: 16px;
            cursor: pointer;
        }

        /* Primary Action Buttons */
        .btn-primary {
            background: var(--primary);
            color: #fff;
            border: none;
            padding: 0.75rem 1rem;
            border-radius: var(--radius-md);
            font-weight: 600;
            font-size: 0.875rem;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 0.5rem;
            transition: all 0.2s ease;
            margin-top: 0.5rem;
        }

        .btn-primary:hover {
            background: var(--primary-hover);
            box-shadow: 0 4px 12px rgba(99, 102, 241, 0.3);
        }

        .btn-danger {
            background: var(--accent-rose);
            color: #fff;
            border: none;
            padding: 0.75rem 1rem;
            border-radius: var(--radius-md);
            font-weight: 600;
            font-size: 0.875rem;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 0.5rem;
            transition: all 0.2s ease;
            margin-top: 0.5rem;
        }

        .btn-danger:hover {
            background: #e11d48;
            box-shadow: 0 4px 12px rgba(244, 63, 94, 0.3);
        }

        /* Main Viewport & Content */
        .main-stage {
            padding: 1.5rem;
            display: flex;
            flex-direction: column;
            gap: 1.5rem;
            overflow-y: auto;
            background: #0e0e11;
        }

        /* Canvas Viewport Box */
        .viewport-box {
            background: #121215;
            border: 1px solid var(--border-color);
            border-radius: var(--radius-lg);
            min-height: 480px;
            display: flex;
            align-items: center;
            justify-content: center;
            position: relative;
            overflow: hidden;
            box-shadow: var(--shadow-subtle);
        }

        .viewport-box img, .viewport-box video, .viewport-box canvas {
            max-width: 100%;
            max-height: 520px;
            object-fit: contain;
            border-radius: 6px;
            transition: opacity 0.2s;
        }

        .empty-state {
            text-align: center;
            color: var(--text-muted);
            max-width: 320px;
        }

        .empty-state i {
            font-size: 2.5rem;
            margin-bottom: 0.85rem;
            color: var(--text-secondary);
            opacity: 0.6;
        }

        .empty-state h4 {
            color: var(--text-primary);
            font-size: 0.95rem;
            margin-bottom: 0.35rem;
        }

        .empty-state p {
            font-size: 0.8rem;
            line-height: 1.4;
        }

        /* Stats Row */
        .metrics-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 1rem;
        }

        .stat-card {
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: var(--radius-md);
            padding: 1rem;
        }

        .stat-value {
            font-size: 1.35rem;
            font-weight: 700;
            font-family: 'JetBrains Mono', monospace;
            color: var(--text-primary);
        }

        .stat-label {
            font-size: 0.725rem;
            font-weight: 600;
            color: var(--text-muted);
            text-transform: uppercase;
            margin-top: 0.2rem;
        }

        /* Detections Data Table */
        .table-container {
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: var(--radius-lg);
            padding: 1.25rem;
        }

        .table-title {
            font-size: 0.9rem;
            font-weight: 600;
            margin-bottom: 1rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        table.data-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.825rem;
        }

        table.data-table th {
            text-align: left;
            padding: 0.65rem 0.8rem;
            color: var(--text-muted);
            font-weight: 600;
            border-bottom: 1px solid var(--border-color);
            font-size: 0.75rem;
            text-transform: uppercase;
        }

        table.data-table td {
            padding: 0.65rem 0.8rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.04);
            color: var(--text-secondary);
        }

        table.data-table tr:hover td {
            background: rgba(255, 255, 255, 0.02);
            color: var(--text-primary);
        }

        .class-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.2rem 0.55rem;
            border-radius: 6px;
            background: rgba(99, 102, 241, 0.12);
            color: #818cf8;
            font-weight: 600;
            font-size: 0.775rem;
            border: 1px solid rgba(99, 102, 241, 0.25);
        }

        .plate-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            background: rgba(245, 158, 11, 0.15);
            color: var(--accent-amber);
            padding: 0.2rem 0.55rem;
            border-radius: 6px;
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700;
            font-size: 0.8rem;
            border: 1px solid rgba(245, 158, 11, 0.4);
        }

        .mono-box {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.775rem;
            color: var(--text-muted);
        }

        .progress-bar-bg {
            width: 100%;
            height: 6px;
            background: var(--bg-input);
            border-radius: 3px;
            overflow: hidden;
            margin-top: 4px;
        }

        .progress-bar-fill {
            height: 100%;
            background: var(--accent-emerald);
            border-radius: 3px;
        }

        /* API View */
        .api-view {
            display: none;
            background: var(--bg-card);
            border: 1px solid var(--border-color);
            border-radius: var(--radius-lg);
            padding: 1.5rem;
        }

        pre {
            background: #09090b;
            padding: 1.25rem;
            border-radius: var(--radius-md);
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.8rem;
            color: #a7f3d0;
            overflow-x: auto;
            border: 1px solid var(--border-color);
        }

        /* Spinner Overlay */
        .loading-overlay {
            position: absolute;
            inset: 0;
            background: rgba(18, 18, 21, 0.75);
            backdrop-filter: blur(4px);
            display: none;
            align-items: center;
            justify-content: center;
            flex-direction: column;
            gap: 0.75rem;
            z-index: 10;
        }

        .loader-ring {
            width: 36px;
            height: 36px;
            border: 3px solid rgba(255,255,255,0.1);
            border-top-color: var(--primary);
            border-radius: 50%;
            animation: spin 0.8s linear infinite;
        }

        @keyframes spin {
            to { transform: rotate(360deg); }
        }

        /* Live Camera Overlay Badge */
        .camera-badge {
            position: absolute;
            top: 1rem;
            left: 1rem;
            background: rgba(244, 63, 94, 0.2);
            color: #f43f5e;
            padding: 0.35rem 0.75rem;
            border-radius: 9999px;
            font-size: 0.75rem;
            font-weight: 700;
            border: 1px solid rgba(244, 63, 94, 0.4);
            display: flex;
            align-items: center;
            gap: 0.4rem;
            z-index: 5;
        }

        .rec-dot {
            width: 8px;
            height: 8px;
            background: #f43f5e;
            border-radius: 50%;
            animation: blink 1s infinite;
        }

        @keyframes blink {
            50% { opacity: 0; }
        }

        @media (max-width: 1024px) {
            .workspace {
                grid-template-columns: 1fr;
            }
            .sidebar {
                border-right: none;
                border-bottom: 1px solid var(--border-color);
            }
        }
    </style>
</head>
<body>

    <!-- Header Navigation -->
    <nav class="navbar">
        <div class="brand">
            <div class="brand-icon">
                <i class="fa-solid fa-cube"></i>
            </div>
            <span>Ultralytics Vision Studio & ALPR</span>
        </div>

        <div class="tab-switcher">
            <button class="tab-btn active" id="tabInspector" onclick="switchMainTab('inspector')">
                <i class="fa-solid fa-crosshairs"></i> Visual Inspector
            </button>
            <button class="tab-btn" id="tabApi" onclick="switchMainTab('api')">
                <i class="fa-solid fa-code"></i> API Payload & Code
            </button>
        </div>

        <div class="nav-meta">
            <div class="status-chip">
                <div class="status-dot"></div>
                <span>Engine Ready</span>
            </div>
        </div>
    </nav>

    <!-- Main Workspace -->
    <div class="workspace">
        
        <!-- Sidebar Controls -->
        <aside class="sidebar">
            
            <div>
                <div class="section-header">
                    <span>Input Source</span>
                </div>
                
                <div class="source-tabs">
                    <button class="source-btn active" id="srcUpload" onclick="setSourceMode('upload')">
                        <i class="fa-solid fa-image"></i> Image
                    </button>
                    <button class="source-btn" id="srcVideo" onclick="setSourceMode('video')">
                        <i class="fa-solid fa-video"></i> Video
                    </button>
                    <button class="source-btn" id="srcCamera" onclick="setSourceMode('camera')">
                        <i class="fa-solid fa-camera"></i> Camera
                    </button>
                    <button class="source-btn" id="srcSamples" onclick="setSourceMode('samples')">
                        <i class="fa-solid fa-images"></i> Samples
                    </button>
                </div>

                <!-- Image Upload Dropzone -->
                <div id="uploadSection">
                    <div class="dropzone" onclick="document.getElementById('fileInput').click()">
                        <i class="fa-solid fa-cloud-arrow-up"></i>
                        <p>Click or drag <span>Image</span> file here</p>
                        <p style="font-size: 0.725rem; color: var(--text-muted); margin-top: 0.25rem;">Supports JPG, PNG, WEBP</p>
                        <input type="file" id="fileInput" accept="image/*" style="display:none" onchange="onFileSelected(event)">
                    </div>
                </div>

                <!-- Video Upload Dropzone -->
                <div id="videoSection" style="display: none;">
                    <div class="dropzone" onclick="document.getElementById('videoInput').click()">
                        <i class="fa-solid fa-file-video"></i>
                        <p>Click or drag <span>Video</span> file here</p>
                        <p style="font-size: 0.725rem; color: var(--text-muted); margin-top: 0.25rem;">Supports MP4, WEBM, MOV</p>
                        <input type="file" id="videoInput" accept="video/*" style="display:none" onchange="onVideoSelected(event)">
                    </div>
                </div>

                <!-- Camera Controls -->
                <div id="cameraSection" style="display: none;">
                    <div style="background: var(--bg-input); padding: 1rem; border-radius: var(--radius-md); border: 1px solid var(--border-color); text-align: center;">
                        <i class="fa-solid fa-video" style="font-size: 1.8rem; color: var(--accent-rose); margin-bottom: 0.5rem;"></i>
                        <p style="font-size: 0.8rem; color: var(--text-secondary); margin-bottom: 0.75rem;">Real-time AI object detection using your webcam</p>
                        <button class="btn-primary" id="btnCamStart" onclick="startWebcam()" style="width: 100%; margin-top:0;">
                            <i class="fa-solid fa-power-off"></i> Start Live Webcam
                        </button>
                        <button class="btn-danger" id="btnCamStop" onclick="stopWebcam()" style="display:none; width: 100%; margin-top:0;">
                            <i class="fa-solid fa-circle-stop"></i> Stop Live Webcam
                        </button>
                    </div>
                </div>

                <!-- Sample Gallery -->
                <div id="samplesSection" style="display: none;">
                    <div class="samples-grid">
                        <div class="sample-card active" id="sampleBus" onclick="selectSample('bus')">
                            <img src="https://ultralytics.com/images/bus.jpg" alt="Bus Sample">
                            <div class="overlay">Bus & Street</div>
                        </div>
                        <div class="sample-card" id="sampleZidane" onclick="selectSample('zidane')">
                            <img src="https://ultralytics.com/images/zidane.jpg" alt="Zidane Sample">
                            <div class="overlay">People & Sports</div>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Parameters Section -->
            <div>
                <div class="section-header">
                    <span>Inference Parameters</span>
                </div>

                <div style="display: flex; flex-direction: column; gap: 1.25rem;">
                    
                    <div class="control-block">
                        <div class="label-row">
                            <span>Confidence Threshold</span>
                            <span class="value-badge" id="confVal">0.25</span>
                        </div>
                        <input type="range" id="confSlider" min="0.05" max="0.95" step="0.05" value="0.25" oninput="document.getElementById('confVal').innerText = this.value">
                    </div>

                    <div class="control-block">
                        <div class="label-row">
                            <span>IoU NMS Threshold</span>
                            <span class="value-badge" id="iouVal">0.45</span>
                        </div>
                        <input type="range" id="iouSlider" min="0.10" max="0.90" step="0.05" value="0.45" oninput="document.getElementById('iouVal').innerText = this.value">
                    </div>

                    <!-- License Plate Recognition Toggle -->
                    <label class="toggle-row">
                        <span style="font-size: 0.8rem; font-weight: 600; color: var(--text-primary); display: flex; align-items: center; gap: 0.4rem;">
                            <i class="fa-solid fa-id-card" style="color: var(--accent-amber);"></i> License Plate OCR (ALPR)
                        </span>
                        <input type="checkbox" id="alprToggle" checked>
                    </label>

                </div>
            </div>

            <!-- Action Button -->
            <button class="btn-primary" id="btnRun" onclick="runDetection()">
                <i class="fa-solid fa-play"></i> Run Detection
            </button>

            <!-- Specs Info Card -->
            <div style="margin-top: auto; padding: 0.85rem; background: var(--bg-input); border-radius: var(--radius-md); border: 1px solid var(--border-color); font-size: 0.75rem; color: var(--text-muted);">
                <div style="display:flex; justify-content:space-between; margin-bottom: 0.25rem;">
                    <span>Architecture:</span>
                    <strong style="color: var(--text-primary);">YOLOv8 + EasyOCR</strong>
                </div>
                <div style="display:flex; justify-content:space-between;">
                    <span>ALPR Engine:</span>
                    <strong style="color: var(--accent-amber);">Active (Neural OCR)</strong>
                </div>
            </div>

        </aside>

        <!-- Main Display Canvas -->
        <main class="main-stage">

            <!-- Inspector Tab View -->
            <div id="inspectorView" style="display: flex; flex-direction: column; gap: 1.5rem;">
                
                <!-- Viewport Container -->
                <div class="viewport-box" id="viewport">
                    
                    <div class="camera-badge" id="cameraLiveBadge" style="display: none;">
                        <div class="rec-dot"></div>
                        <span>LIVE CAMERA STREAM</span>
                    </div>

                    <div class="loading-overlay" id="loadingOverlay">
                        <div class="loader-ring"></div>
                        <span id="loadingMsg" style="font-size: 0.8rem; font-weight: 600; color: var(--text-secondary);">Processing neural inference...</span>
                    </div>

                    <div class="empty-state" id="emptyState">
                        <i class="fa-solid fa-layer-group"></i>
                        <h4>No Source Selected</h4>
                        <p>Upload an image, video file, or enable your live camera to start detection.</p>
                    </div>

                    <img id="outputImage" style="display: none;" alt="YOLO Output Preview">
                    <video id="outputVideo" controls autoplay loop style="display: none; max-width:100%; max-height:520px;"></video>
                    <video id="webcamHidden" style="display: none;" playsinline></video>
                    <canvas id="cameraCanvas" style="display: none;"></canvas>
                </div>

                <!-- Metrics Grid -->
                <div class="metrics-grid">
                    <div class="stat-card">
                        <div class="stat-value" id="statDetections">0</div>
                        <div class="stat-label">Detections Count</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-value" id="statTime">0.0 ms</div>
                        <div class="stat-label">Inference Latency</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-value" id="statPlates">0</div>
                        <div class="stat-label">Plates Read</div>
                    </div>
                    <div class="stat-card">
                        <div class="stat-value" id="statClasses">0</div>
                        <div class="stat-label">Unique Classes</div>
                    </div>
                </div>

                <!-- Detections Table -->
                <div class="table-container">
                    <div class="table-title">
                        <span><i class="fa-solid fa-table-list" style="margin-right: 0.5rem; color: var(--primary);"></i> Detected Objects & License Telemetry</span>
                    </div>
                    <table class="data-table">
                        <thead>
                            <tr>
                                <th style="width: 40px;">#</th>
                                <th>Class Name</th>
                                <th style="width: 170px;">Confidence Score</th>
                                <th>Coordinates (x1, y1, x2, y2)</th>
                                <th>Detected License Plate</th>
                            </tr>
                        </thead>
                        <tbody id="tableBody">
                            <tr>
                                <td colspan="5" style="text-align: center; color: var(--text-muted); padding: 1.5rem;">
                                    Execute detection to view bounding box & ALPR telemetry
                                </td>
                            </tr>
                        </tbody>
                    </table>
                </div>

            </div>

            <!-- API Payload Tab View -->
            <div id="apiView" class="api-view">
                <div class="section-header" style="margin-bottom: 1rem;">
                    <span>cURL / Python Integration Example</span>
                </div>

                <div style="font-size: 0.8rem; color: var(--text-secondary); margin-bottom: 0.5rem;">Python Video & ALPR Execution Script:</div>
                <pre><code>from ultralytics import YOLO

# Load pretrained YOLO model
model = YOLO("yolov8n.pt")

# Predict on image or video file
results = model.predict(source="vehicle.jpg", conf=0.25)
</code></pre>

                <div style="font-size: 0.8rem; color: var(--text-secondary); margin-top: 1.5rem; margin-bottom: 0.5rem;">Latest JSON Output Payload:</div>
                <pre><code id="jsonPayload">{
  "status": "idle",
  "message": "Run detection to inspect response JSON payload"
}</code></pre>
            </div>

        </main>

    </div>

    <!-- Interactive Script -->
    <script>
        let selectedFile = null;
        let selectedVideoFile = null;
        let selectedSampleUrl = 'https://ultralytics.com/images/bus.jpg';
        let currentMode = 'upload';
        let webcamStream = null;
        let isCameraActive = false;
        let cameraInterval = null;

        function setSourceMode(mode) {
            stopWebcam();
            currentMode = mode;
            
            document.getElementById('srcUpload').classList.toggle('active', mode === 'upload');
            document.getElementById('srcVideo').classList.toggle('active', mode === 'video');
            document.getElementById('srcCamera').classList.toggle('active', mode === 'camera');
            document.getElementById('srcSamples').classList.toggle('active', mode === 'samples');

            document.getElementById('uploadSection').style.display = mode === 'upload' ? 'block' : 'none';
            document.getElementById('videoSection').style.display = mode === 'video' ? 'block' : 'none';
            document.getElementById('cameraSection').style.display = mode === 'camera' ? 'block' : 'none';
            document.getElementById('samplesSection').style.display = mode === 'samples' ? 'block' : 'none';
            document.getElementById('btnRun').style.display = mode === 'camera' ? 'none' : 'flex';

            hideAllDisplays();

            if (mode === 'samples') {
                selectSample('bus');
            } else {
                document.getElementById('emptyState').style.display = 'block';
            }
        }

        function hideAllDisplays() {
            document.getElementById('outputImage').style.display = 'none';
            document.getElementById('outputVideo').style.display = 'none';
            document.getElementById('cameraCanvas').style.display = 'none';
            document.getElementById('cameraLiveBadge').style.display = 'none';
        }

        function onFileSelected(e) {
            const file = e.target.files[0];
            if (file) {
                selectedFile = file;
                selectedSampleUrl = null;
                const reader = new FileReader();
                reader.onload = function(evt) {
                    hideAllDisplays();
                    document.getElementById('emptyState').style.display = 'none';
                    const img = document.getElementById('outputImage');
                    img.src = evt.target.result;
                    img.style.display = 'block';
                };
                reader.readAsDataURL(file);
            }
        }

        function onVideoSelected(e) {
            const file = e.target.files[0];
            if (file) {
                selectedVideoFile = file;
                hideAllDisplays();
                document.getElementById('emptyState').style.display = 'none';
                const video = document.getElementById('outputVideo');
                video.src = URL.createObjectURL(file);
                video.style.display = 'block';
            }
        }

        function selectSample(sampleKey) {
            selectedFile = null;
            document.getElementById('sampleBus').classList.toggle('active', sampleKey === 'bus');
            document.getElementById('sampleZidane').classList.toggle('active', sampleKey === 'zidane');

            if (sampleKey === 'bus') {
                selectedSampleUrl = 'https://ultralytics.com/images/bus.jpg';
            } else {
                selectedSampleUrl = 'https://ultralytics.com/images/zidane.jpg';
            }

            hideAllDisplays();
            document.getElementById('emptyState').style.display = 'none';
            const img = document.getElementById('outputImage');
            img.src = selectedSampleUrl;
            img.style.display = 'block';
            runDetection();
        }

        function switchMainTab(tab) {
            document.getElementById('tabInspector').classList.toggle('active', tab === 'inspector');
            document.getElementById('tabApi').classList.toggle('active', tab === 'api');
            document.getElementById('inspectorView').style.display = tab === 'inspector' ? 'flex' : 'none';
            document.getElementById('apiView').style.display = tab === 'api' ? 'block' : 'none';
        }

        /* Live Webcam Handler */
        async function startWebcam() {
            try {
                webcamStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
                const hiddenVideo = document.getElementById('webcamHidden');
                hiddenVideo.srcObject = webcamStream;
                await hiddenVideo.play();

                isCameraActive = true;
                document.getElementById('btnCamStart').style.display = 'none';
                document.getElementById('btnCamStop').style.display = 'flex';
                document.getElementById('cameraLiveBadge').style.display = 'flex';
                hideAllDisplays();
                document.getElementById('emptyState').style.display = 'none';
                document.getElementById('cameraLiveBadge').style.display = 'flex';

                const canvas = document.getElementById('cameraCanvas');
                canvas.style.display = 'block';
                canvas.width = hiddenVideo.videoWidth || 640;
                canvas.height = hiddenVideo.videoHeight || 480;

                processCameraFrames();
            } catch (err) {
                alert('Unable to access live webcam: ' + err.message);
            }
        }

        function stopWebcam() {
            isCameraActive = false;
            if (cameraInterval) clearTimeout(cameraInterval);
            if (webcamStream) {
                webcamStream.getTracks().forEach(track => track.stop());
                webcamStream = null;
            }
            document.getElementById('btnCamStart').style.display = 'flex';
            document.getElementById('btnCamStop').style.display = 'none';
            document.getElementById('cameraLiveBadge').style.display = 'none';
        }

        async function processCameraFrames() {
            if (!isCameraActive) return;

            const hiddenVideo = document.getElementById('webcamHidden');
            const canvas = document.getElementById('cameraCanvas');
            const ctx = canvas.getContext('2d');
            const conf = document.getElementById('confSlider').value;
            const iou = document.getElementById('iouSlider').value;
            const alpr = document.getElementById('alprToggle').checked ? '1' : '0';

            ctx.drawImage(hiddenVideo, 0, 0, canvas.width, canvas.height);
            
            canvas.toBlob(async (blob) => {
                if (!isCameraActive) return;
                const formData = new FormData();
                formData.append('image', blob, 'frame.jpg');
                formData.append('conf', conf);
                formData.append('iou', iou);
                formData.append('alpr', alpr);

                try {
                    const res = await fetch('/predict', { method: 'POST', body: formData });
                    const data = await res.json();

                    if (data.success && isCameraActive) {
                        const img = new Image();
                        img.onload = () => {
                            ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
                        };
                        img.src = 'data:image/jpeg;base64,' + data.image;

                        document.getElementById('statDetections').innerText = data.count;
                        document.getElementById('statTime').innerText = data.time_ms + ' ms';
                        document.getElementById('statPlates').innerText = data.detections.filter(d => d.license_plate).length;
                        document.getElementById('statClasses').innerText = new Set(data.detections.map(d => d.class)).size;
                        
                        updateDetectionsTable(data.detections);
                    }
                } catch (e) {
                    console.error("Camera frame error:", e);
                }

                if (isCameraActive) {
                    cameraInterval = setTimeout(processCameraFrames, 60);
                }
            }, 'image/jpeg', 0.8);
        }

        async function runDetection() {
            if (currentMode === 'video' && selectedVideoFile) {
                return processVideoFile();
            }

            const loadingOverlay = document.getElementById('loadingOverlay');
            const conf = document.getElementById('confSlider').value;
            const iou = document.getElementById('iouSlider').value;
            const alpr = document.getElementById('alprToggle').checked ? '1' : '0';

            document.getElementById('loadingMsg').innerText = 'Processing neural inference & ALPR...';
            loadingOverlay.style.display = 'flex';

            const formData = new FormData();
            formData.append('conf', conf);
            formData.append('iou', iou);
            formData.append('alpr', alpr);

            if (currentMode === 'upload' && selectedFile) {
                formData.append('image', selectedFile);
            } else {
                formData.append('url', selectedSampleUrl || 'https://ultralytics.com/images/bus.jpg');
            }

            try {
                const response = await fetch('/predict', { method: 'POST', body: formData });
                const data = await response.json();

                if (data.success) {
                    hideAllDisplays();
                    document.getElementById('emptyState').style.display = 'none';
                    const img = document.getElementById('outputImage');
                    img.src = 'data:image/jpeg;base64,' + data.image;
                    img.style.display = 'block';

                    document.getElementById('statDetections').innerText = data.count;
                    document.getElementById('statTime').innerText = data.time_ms + ' ms';
                    document.getElementById('statPlates').innerText = data.detections.filter(d => d.license_plate).length;
                    document.getElementById('statClasses').innerText = new Set(data.detections.map(d => d.class)).size;

                    updateDetectionsTable(data.detections);

                    const jsonCopy = { ...data };
                    delete jsonCopy.image;
                    document.getElementById('jsonPayload').innerText = JSON.stringify(jsonCopy, null, 2);
                } else {
                    alert('Detection Error: ' + data.error);
                }
            } catch (err) {
                alert('Connection error: ' + err.message);
            } finally {
                loadingOverlay.style.display = 'none';
            }
        }

        async function processVideoFile() {
            if (!selectedVideoFile) {
                alert("Please select a video file first.");
                return;
            }

            const loadingOverlay = document.getElementById('loadingOverlay');
            const conf = document.getElementById('confSlider').value;
            const iou = document.getElementById('iouSlider').value;

            document.getElementById('loadingMsg').innerText = 'Processing video & license plates...';
            loadingOverlay.style.display = 'flex';

            const formData = new FormData();
            formData.append('video', selectedVideoFile);
            formData.append('conf', conf);
            formData.append('iou', iou);

            try {
                const response = await fetch('/predict_video', { method: 'POST', body: formData });
                const data = await response.json();

                if (data.success) {
                    hideAllDisplays();
                    document.getElementById('emptyState').style.display = 'none';
                    const video = document.getElementById('outputVideo');
                    video.src = data.video_url;
                    video.style.display = 'block';
                    video.play();

                    document.getElementById('statDetections').innerText = data.total_detections;
                    document.getElementById('statTime').innerText = data.avg_time_ms + ' ms/frame';
                    document.getElementById('statPlates').innerText = data.sample_detections.filter(d => d.license_plate).length;
                    document.getElementById('statClasses').innerText = data.unique_classes;

                    updateDetectionsTable(data.sample_detections);
                } else {
                    alert('Video processing error: ' + data.error);
                }
            } catch (err) {
                alert('Connection error: ' + err.message);
            } finally {
                loadingOverlay.style.display = 'none';
            }
        }

        function updateDetectionsTable(detections) {
            const tbody = document.getElementById('tableBody');
            if (!detections || detections.length === 0) {
                tbody.innerHTML = '<tr><td colspan="5" style="text-align: center; color: var(--text-muted); padding: 1rem;">No detections matching confidence threshold</td></tr>';
            } else {
                tbody.innerHTML = detections.map((item, idx) => `
                    <tr>
                        <td>${idx + 1}</td>
                        <td>
                            <span class="class-pill">
                                <i class="fa-solid fa-tag" style="font-size: 0.65rem;"></i>
                                ${item.class}
                            </span>
                        </td>
                        <td>
                            <div style="display: flex; justify-content: space-between; font-family: 'JetBrains Mono'; font-size: 0.75rem; color: var(--text-primary);">
                                <span>${(item.confidence * 100).toFixed(1)}%</span>
                            </div>
                            <div class="progress-bar-bg">
                                <div class="progress-bar-fill" style="width: ${item.confidence * 100}%"></div>
                            </div>
                        </td>
                        <td><span class="mono-box">[${item.box.join(', ')}]</span></td>
                        <td>
                            ${item.is_vehicle ? (item.license_plate ? `<span class="plate-badge"><i class="fa-solid fa-id-card"></i> ${item.license_plate}</span>` : '<span style="color: var(--text-muted); font-size: 0.75rem;">Plate not visible</span>') : '<span style="color: var(--text-muted); font-size: 0.75rem;">-</span>'}
                        </td>
                    </tr>
                `).join('');
            }
        }

        // Default setup
        window.addEventListener('DOMContentLoaded', () => {
            selectSample('bus');
        });
    </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/predict", methods=["POST"])
def predict():
    start_time = time.time()
    try:
        conf_thresh = float(request.form.get("conf", 0.25))
        iou_thresh = float(request.form.get("iou", 0.45))
        run_alpr = request.form.get("alpr", "1") == "1"

        if "image" in request.files and request.files["image"].filename != "":
            file = request.files["image"]
            img_bytes = file.read()
            nparr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        elif "url" in request.form:
            url = request.form["url"]
            resp = requests.get(url, timeout=10)
            nparr = np.frombuffer(resp.content, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        else:
            return jsonify({"success": False, "error": "No valid image file or URL supplied"})

        # Execute YOLO inference
        results = model.predict(source=img, conf=conf_thresh, iou=iou_thresh)
        result = results[0]

        # Draw base annotations
        annotated_bgr = result.plot()

        # Extract structured detection results & run ALPR on vehicles
        detections = []
        if result.boxes is not None:
            for box in result.boxes:
                cls_id = int(box.cls[0].item())
                cls_name = model.names[cls_id]
                conf_score = float(box.conf[0].item())
                coords = [int(x) for x in box.xyxy[0].tolist()]

                is_vehicle = cls_name in VEHICLE_CLASSES
                plate_num = None

                # Check if vehicle for ALPR
                if run_alpr and is_vehicle:
                    plate_num = extract_license_plate_text(img, coords)
                    if plate_num:
                        # Draw License Plate Box & Tag on Image
                        px1, py1, px2, py2 = coords
                        cv2.rectangle(annotated_bgr, (px1, py1), (px2, py2), (0, 215, 255), 2)
                        tag_text = f"PLATE: {plate_num}"
                        cv2.putText(
                            annotated_bgr,
                            tag_text,
                            (px1, max(20, py1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (0, 215, 255),
                            2,
                        )

                detections.append(
                    {
                        "class": cls_name,
                        "confidence": conf_score,
                        "box": coords,
                        "is_vehicle": is_vehicle,
                        "license_plate": plate_num,
                    }
                )

        _, buffer = cv2.imencode(".jpg", annotated_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        base64_str = base64.b64encode(buffer).decode("utf-8")

        elapsed_ms = round((time.time() - start_time) * 1000, 1)

        return jsonify(
            {
                "success": True,
                "image": base64_str,
                "count": len(detections),
                "detections": detections,
                "time_ms": elapsed_ms,
            }
        )

    except Exception as e:
        return jsonify({"success": False, "error": str(e)})


@app.route("/predict_video", methods=["POST"])
def predict_video():
    try:
        conf_thresh = float(request.form.get("conf", 0.25))
        iou_thresh = float(request.form.get("iou", 0.45))

        if "video" not in request.files:
            return jsonify({"success": False, "error": "No video file provided"})

        video_file = request.files["video"]
        in_path = os.path.join(TEMP_DIR, "input_video.mp4")
        out_path = os.path.join(TEMP_DIR, "output_video.mp4")

        video_file.save(in_path)

        cap = cv2.VideoCapture(in_path)
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 24
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Setup VideoWriter
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

        total_detections = 0
        all_classes = set()
        frame_times = []
        sample_detections = []

        max_frames = 120
        frame_count = 0

        while cap.isOpened() and frame_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            t0 = time.time()
            results = model.predict(source=frame, conf=conf_thresh, iou=iou_thresh, verbose=False)
            res = results[0]
            t1 = time.time()
            frame_times.append((t1 - t0) * 1000)

            annotated_frame = res.plot()

            if res.boxes is not None:
                total_detections += len(res.boxes)
                for box in res.boxes:
                    cls_id = int(box.cls[0].item())
                    cls_name = model.names[cls_id]
                    all_classes.add(cls_name)
                    coords = [int(x) for x in box.xyxy[0].tolist()]

                    is_vehicle = cls_name in VEHICLE_CLASSES
                    plate_num = None

                    if is_vehicle and frame_count % 5 == 0:
                        plate_num = extract_license_plate_text(frame, coords)
                        if plate_num:
                            px1, py1, px2, py2 = coords
                            cv2.rectangle(annotated_frame, (px1, py1), (px2, py2), (0, 215, 255), 2)
                            cv2.putText(
                                annotated_frame,
                                f"PLATE: {plate_num}",
                                (px1, max(20, py1 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (0, 215, 255),
                                2,
                            )

                    if len(sample_detections) < 10:
                        sample_detections.append(
                            {
                                "class": cls_name,
                                "confidence": float(box.conf[0].item()),
                                "box": coords,
                                "is_vehicle": is_vehicle,
                                "license_plate": plate_num,
                            }
                        )

            out.write(annotated_frame)
            frame_count += 1

        cap.release()
        out.release()

        avg_latency = round(np.mean(frame_times), 1) if frame_times else 0

        return jsonify(
            {
                "success": True,
                "video_url": "/video_stream",
                "total_detections": total_detections,
                "unique_classes": len(all_classes),
                "avg_time_ms": avg_latency,
                "sample_detections": sample_detections,
            }
        )

    except Exception as e:
        return jsonify({"success": False, "error": str(e)})


@app.route("/video_stream")
def video_stream():
    out_path = os.path.join(TEMP_DIR, "output_video.mp4")
    if os.path.exists(out_path):
        return send_file(out_path, mimetype="video/mp4")
    return "Video not found", 404


if __name__ == "__main__":
    port = 5000
    print(f"Starting Ultralytics Vision Studio Workbench on http://localhost:{port}...")
    app.run(host="0.0.0.0", port=port, debug=False)
