import os
import io
import time
import base64
import re
import tempfile
import cv2
import numpy as np
import requests
from PIL import Image
from flask import Flask, request, jsonify, render_template, send_file
from ultralytics import YOLO

# Try importing EasyOCR for license plate reading
try:
    import easyocr
    ocr_reader = easyocr.Reader(['en'], gpu=False)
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

TEMP_DIR = os.path.join(tempfile.gettempdir(), 'yolo_processed_videos')
os.makedirs(TEMP_DIR, exist_ok=True)

VEHICLE_CLASSES = {'car', 'bus', 'truck', 'motorcycle'}

def extract_license_plate_text(img, box):
    """
    Extracts license plate region from vehicle crop and runs OCR text recognition
    """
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
        vh, vw = vehicle_crop.shape[:2]

        # Crop lower region of vehicle where plates are located
        plate_region_crop = vehicle_crop[int(vh * 0.3):, :]
        
        # Preprocessing: Grayscale & Contrast Enhancement
        gray = cv2.cvtColor(plate_region_crop, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        contrast = clahe.apply(gray)
        blur = cv2.bilateralFilter(contrast, 9, 15, 15)

        # Run OCR on vehicle region
        results = ocr_reader.readtext(blur)
        
        best_text = ""
        highest_conf = 0.0

        for (bbox, text, prob) in results:
            clean_str = re.sub(r'[^A-Z0-9]', '', text.upper())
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

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    Executes real-time YOLOv8 object detection and ALPR license plate recognition
    on uploaded image or sample URL payload.
    """
    start_time = time.time()
    try:
        conf_thresh = float(request.form.get('conf', 0.25))
        iou_thresh = float(request.form.get('iou', 0.45))
        run_alpr = request.form.get('alpr', '1') == '1'

        if 'image' in request.files and request.files['image'].filename != '':
            file = request.files['image']
            img_bytes = file.read()
            nparr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        elif 'url' in request.form:
            url = request.form['url']
            resp = requests.get(url, timeout=10)
            nparr = np.frombuffer(resp.content, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        else:
            return jsonify({'success': False, 'error': 'No valid image file or URL supplied'})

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
                        cv2.putText(annotated_bgr, tag_text, (px1, max(20, py1 - 10)), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 215, 255), 2)

                detections.append({
                    'class': cls_name,
                    'confidence': conf_score,
                    'box': coords,
                    'is_vehicle': is_vehicle,
                    'license_plate': plate_num
                })

        _, buffer = cv2.imencode('.jpg', annotated_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        base64_str = base64.b64encode(buffer).decode('utf-8')

        elapsed_ms = round((time.time() - start_time) * 1000, 1)

        return jsonify({
            'success': True,
            'image': base64_str,
            'count': len(detections),
            'detections': detections,
            'time_ms': elapsed_ms
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/predict_video', methods=['POST'])
def predict_video():
    try:
        conf_thresh = float(request.form.get('conf', 0.25))
        iou_thresh = float(request.form.get('iou', 0.45))

        if 'video' not in request.files:
            return jsonify({'success': False, 'error': 'No video file provided'})

        video_file = request.files['video']
        in_path = os.path.join(TEMP_DIR, 'input_video.mp4')
        out_path = os.path.join(TEMP_DIR, 'output_video.mp4')

        video_file.save(in_path)

        cap = cv2.VideoCapture(in_path)
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 24
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Setup VideoWriter
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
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
                            cv2.putText(annotated_frame, f"PLATE: {plate_num}", (px1, max(20, py1 - 10)), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 215, 255), 2)

                    if len(sample_detections) < 10:
                        sample_detections.append({
                            'class': cls_name,
                            'confidence': float(box.conf[0].item()),
                            'box': coords,
                            'is_vehicle': is_vehicle,
                            'license_plate': plate_num
                        })

            out.write(annotated_frame)
            frame_count += 1

        cap.release()
        out.release()

        avg_latency = round(np.mean(frame_times), 1) if frame_times else 0

        return jsonify({
            'success': True,
            'video_url': '/video_stream',
            'total_detections': total_detections,
            'unique_classes': len(all_classes),
            'avg_time_ms': avg_latency,
            'sample_detections': sample_detections
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/video_stream')
def video_stream():
    out_path = os.path.join(TEMP_DIR, 'output_video.mp4')
    if os.path.exists(out_path):
        return send_file(out_path, mimetype='video/mp4')
    return "Video not found", 404

if __name__ == '__main__':
    port = 5000
    print(f"Starting Vision Studio Object Detector Workbench on http://localhost:{port}...")
    app.run(host='0.0.0.0', port=port, debug=False)
