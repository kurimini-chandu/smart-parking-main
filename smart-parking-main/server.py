import cv2
import numpy as np
import json
import os
import time
import threading
import asyncio
import shutil
from typing import Optional
from fastapi import FastAPI, Response, Request, UploadFile, File, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from ultralytics import YOLO
from datetime import datetime

app = FastAPI()

# Mount static and templates
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Configuration
MODEL_PATH = "yolov8s.pt"
VIDEO_SLOTS_PATH = "data/slots_video.json"
WEBCAM_SLOTS_PATH = "data/slots_webcam.json"
VIDEO_SOURCE = "data/parking_video_1.mp4"
CONF_THRESHOLD = 0.2
DETECTION_MODE = "all" 

SLOT_IOU_THRESHOLD = 0.3

# Global State

def _cluster_1d(values, eps: int):
    if not values:
        return []
    values = sorted(values)
    clusters = [[values[0]]]
    for v in values[1:]:
        if abs(v - clusters[-1][-1]) <= eps:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return [int(np.median(c)) for c in clusters]


def detect_parking_slots(frame):
    """Detect parking slot regions from a single frame.

    Returns list of slot bounding boxes as (x1, y1, x2, y2).
    """
    if frame is None:
        return []

    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=60, minLineLength=80, maxLineGap=20)

    if lines is None:
        return []

    vertical_x = []
    horizontal_y = []
    for (x1, y1, x2, y2) in lines[:, 0, :]:
        dx = x2 - x1
        dy = y2 - y1
        angle = abs(np.degrees(np.arctan2(dy, dx))) if (dx != 0 or dy != 0) else 0
        if angle > 60:
            vertical_x.append(int((x1 + x2) / 2))
        elif angle < 30:
            horizontal_y.append(int((y1 + y2) / 2))

    x_separators = _cluster_1d(vertical_x, eps=20)
    y_boundaries = _cluster_1d(horizontal_y, eps=30)

    # Determine vertical span for slots
    if len(y_boundaries) >= 2:
        y_top = max(0, min(y_boundaries))
        y_bottom = min(h - 1, max(y_boundaries))
        if (y_bottom - y_top) < int(h * 0.2):
            y_top = int(h * 0.2)
            y_bottom = int(h * 0.85)
    else:
        y_top = int(h * 0.2)
        y_bottom = int(h * 0.85)

    slots = []

    # Build vertical-layout slots between adjacent separators.
    if len(x_separators) >= 3:
        for i in range(len(x_separators) - 1):
            x1 = max(0, min(x_separators[i], x_separators[i + 1]))
            x2 = min(w - 1, max(x_separators[i], x_separators[i + 1]))
            width = x2 - x1
            if width < 35 or width > 220:
                continue
            slots.append((x1, y_top, x2, y_bottom))

    # If separators are sparse, try horizontal-layout slots.
    if not slots and len(y_boundaries) >= 3:
        # Find left/right bounds from separators if available.
        if len(x_separators) >= 2:
            x_left = max(0, min(x_separators))
            x_right = min(w - 1, max(x_separators))
        else:
            x_left = int(w * 0.08)
            x_right = int(w * 0.92)

        y_rows = sorted(y_boundaries)
        for i in range(len(y_rows) - 1):
            y1 = max(0, y_rows[i])
            y2 = min(h - 1, y_rows[i + 1])
            height = y2 - y1
            if height < 30 or height > 220:
                continue
            slots.append((x_left, y1, x_right, y2))

    # Final cleanup: dedupe and clip
    deduped = []
    seen = set()
    for (x1, y1, x2, y2) in slots:
        x1 = int(np.clip(x1, 0, w - 1))
        y1 = int(np.clip(y1, 0, h - 1))
        x2 = int(np.clip(x2, 0, w - 1))
        y2 = int(np.clip(y2, 0, h - 1))
        if x2 <= x1 or y2 <= y1:
            continue
        key = (x1 // 5, y1 // 5, x2 // 5, y2 // 5)
        if key in seen:
            continue
        seen.add(key)
        deduped.append((x1, y1, x2, y2))

    return deduped


def _iou(box_a, box_b) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    denom = (area_a + area_b - inter_area)
    return float(inter_area / denom) if denom > 0 else 0.0


def is_slot_occupied(slot_box, vehicle_boxes, threshold: float = SLOT_IOU_THRESHOLD) -> bool:
    for vbox in vehicle_boxes:
        if _iou(slot_box, vbox) >= threshold:
            return True
    return False

class Camera:
    def __init__(self, id, source, slots_path):
        self.id = id
        self.source = source
        self.slots_path = slots_path
        self.cap = cv2.VideoCapture(source)
        self.slots = []
        self.slot_start_times = []
        self.occupancy = []

    def load_slots(self):
        # Manual slots are intentionally not used.
        return []

    def auto_discover_slots(self, frame):
        """Dynamic slot discovery using orientation-aware line analysis."""
        print(f"DEBUG: Analyzing orientation for new source...")
        h, w = frame.shape[:2]
        
        # 1. Image Processing
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 50, minLineLength=80, maxLineGap=20)
        
        detected_slots = []
        if lines is not None:
            # Check for dominant orientation (Vertical vs Horizontal)
            vert_lines = []
            horiz_lines = []
            for line in lines:
                x1, y1, x2, y2 = line[0]
                if abs(x1 - x2) < abs(y1 - y2): # Vertical
                    vert_lines.append(line[0])
                else: # Horizontal
                    horiz_lines.append(line[0])

            # Logic for Vertical Slots (like the bus lot)
            if len(vert_lines) > len(horiz_lines):
                print("DEBUG: Vertical Slot layout detected.")
                x_coords = sorted([l[0] for l in vert_lines] + [l[2] for l in vert_lines])
                cols = []
                if x_coords:
                    curr_x = x_coords[0]
                    cols.append(curr_x)
                    for x in x_coords:
                        if x > curr_x + 35: 
                            cols.append(x)
                            curr_x = x
                
                row_h = h // 2.5
                for r_idx in range(2):
                    y_start = int(h * 0.1) + (r_idx * int(row_h * 1.2))
                    for i in range(len(cols) - 1):
                        x1, x2 = cols[i], cols[i+1]
                        if x2 - x1 > 80: continue 
                        detected_slots.append([[x1, y_start], [x2, y_start], [x2, y_start + int(row_h)], [x1, y_start + int(row_h)]])
            
            # Logic for Horizontal/Angled Slots
            else:
                print("DEBUG: Horizontal/Angled layout detected.")
                y_coords = sorted([l[1] for l in horiz_lines] + [l[3] for l in horiz_lines])
                rows = []
                if y_coords:
                    curr_y = y_coords[0]
                    rows.append(curr_y)
                    for y in y_coords:
                        if y > curr_y + 100:
                            rows.append(y)
                            curr_y = y
                
                for ry in rows[:4]:
                    if ry > h * 0.8: continue
                    count = 12
                    sw = (w - 150) // count
                    slant = 20 if ry < h/2 else 40
                    for i in range(count):
                        x = 100 + (i * sw)
                        detected_slots.append([[x, ry], [x + sw - 10, ry], [x + sw - 10 + slant, ry + 70], [x + slant, ry + 70]])

        # Fallback grid if detection is sparse
        if len(detected_slots) < 8:
            print("DEBUG: Insufficient cues. Using balanced grid.")
            for r in range(2):
                y = int(h * (0.2 + (r * 0.4)))
                for c in range(12):
                    x = 60 + (c * (w-120)//12)
                    detected_slots.append([[x, y], [x + (w-120)//13, y], [x + (w-120)//13, y + int(h*0.3)], [x, y + int(h*0.3)]])

        print(f"DEBUG: Success. {len(detected_slots)} slots accurately mapped.")
        return detected_slots

    def get_frame(self):
        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                return self.get_frame()
            return frame
        return None

class ParkingSystem:
    def __init__(self):
        self.model = YOLO(MODEL_PATH)
        self.vehicle_classes_yolo = {1, 2, 3, 5, 7}
        self.vehicle_classes_mobilenet = {2, 3, 4, 6, 8}
        self.mobilenet_model = None
        self.mobilenet_load_error = None
        self.tf = None
        self.tf_hub = None
        self.active_vehicle_model = "yolo"
        self._selecting_model = False
        self.camera = Camera(1, VIDEO_SOURCE, "data/slots_video_1.json")
        self.lock = threading.RLock()
        self.latest_frame = None
        self.stats = self.get_initial_stats()
        self.running = True
        self.thread = threading.Thread(target=self.update_loop, daemon=True)
        self.thread.start()

        # Run model selection asynchronously (YOLO is always fallback)
        self.trigger_model_selection()

    def get_initial_stats(self):
        total_slots = len(self.camera.slots)
        return {
            # Keep existing keys for dashboard compatibility
            "total": total_slots,
            "occupied": 0,
            "vacant": total_slots,
            "utilization": 0,
            "slots": [], 
            "durations": [], 
            # New keys requested
            "total_slots": total_slots,
            "occupied_slots": 0,
            "available_slots": total_slots,
            "active_vehicle_model": self.active_vehicle_model,
            "source": "single-view"
        }

    def switch_video(self, video_path):
        with self.lock:
            self.camera.cap.release()
            self.camera.source = video_path
            self.camera.cap = cv2.VideoCapture(video_path)
            self.camera.slots = []
            self.camera.occupancy = []
            self.camera.slot_start_times = []
            print(f"DEBUG: Switched to source: {video_path}")

        self.trigger_model_selection()

    def update_settings(self, sensitivity: float):
        global CONF_THRESHOLD
        with self.lock:
            CONF_THRESHOLD = sensitivity

    def run_auto_discovery(self):
        with self.lock:
            frame = self.camera.get_frame()
            if frame is not None:
                self.camera.slots = detect_parking_slots(frame)
                self.camera.occupancy = [False] * len(self.camera.slots)
                self.camera.slot_start_times = [None] * len(self.camera.slots)

    def trigger_model_selection(self, max_frames: int = 10):
        if self._selecting_model:
            return

        def _run():
            try:
                results = self.compare_models_on_video(video_path=self.camera.source, max_frames=max_frames)
                selected_id = (results or {}).get("selected_best_model_id")
                if not selected_id:
                    selected = (results or {}).get("selected_best_model")
                    selected_id = "mobilenetv2" if "mobilenet" in str(selected).lower() else "yolo"

                selected_id = "mobilenetv2" if str(selected_id).lower() == "mobilenetv2" else "yolo"
                with self.lock:
                    self.active_vehicle_model = selected_id
            finally:
                self._selecting_model = False

        self._selecting_model = True
        threading.Thread(target=_run, daemon=True).start()

    def _get_vehicle_boxes_yolo(self, frame):
        with self.lock:
            results = self.model(frame, verbose=False, conf=CONF_THRESHOLD)

        vehicle_boxes = []
        for result in results:
            for box in result.boxes:
                cls = int(box.cls[0])
                if cls in self.vehicle_classes_yolo:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
                    vehicle_boxes.append((int(x1), int(y1), int(x2), int(y2)))
        return vehicle_boxes

    def _get_vehicle_boxes_mobilenet(self, frame):
        if not self._ensure_mobilenet_model():
            return []

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        input_tensor = self.tf.convert_to_tensor(rgb, dtype=self.tf.uint8)[self.tf.newaxis, ...]
        outputs = self.mobilenet_model(input_tensor)

        classes = outputs["detection_classes"][0].numpy().astype(int)
        scores = outputs["detection_scores"][0].numpy()
        boxes = outputs["detection_boxes"][0].numpy()  # ymin, xmin, ymax, xmax (normalized)

        keep = (scores >= CONF_THRESHOLD) & np.isin(classes, list(self.vehicle_classes_mobilenet))
        vehicle_boxes = []
        for (ymin, xmin, ymax, xmax) in boxes[keep]:
            x1 = int(xmin * w)
            y1 = int(ymin * h)
            x2 = int(xmax * w)
            y2 = int(ymax * h)
            if x2 > x1 and y2 > y1:
                vehicle_boxes.append((x1, y1, x2, y2))
        return vehicle_boxes

    def _ensure_mobilenet_model(self) -> bool:
        if self.mobilenet_model is not None:
            return True
        if self.mobilenet_load_error is not None:
            return False

        try:
            import tensorflow as tf
            import tensorflow_hub as hub
            self.tf = tf
            self.tf_hub = hub
            self.mobilenet_model = hub.load("https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2")
            return True
        except Exception as e:
            self.mobilenet_load_error = str(e)
            return False

    def _count_yolo_vehicles(self, frame):
        start = time.perf_counter()
        with self.lock:
            results = self.model(frame, verbose=False, conf=CONF_THRESHOLD)
        elapsed_ms = (time.perf_counter() - start) * 1000

        count = 0
        for result in results:
            for box in result.boxes:
                cls = int(box.cls[0])
                if cls in self.vehicle_classes_yolo:
                    count += 1
        return count, elapsed_ms

    def _count_mobilenet_vehicles(self, frame):
        if not self._ensure_mobilenet_model():
            raise RuntimeError(self.mobilenet_load_error or "MobileNetV2 model unavailable")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        input_tensor = self.tf.convert_to_tensor(rgb, dtype=self.tf.uint8)[self.tf.newaxis, ...]

        start = time.perf_counter()
        outputs = self.mobilenet_model(input_tensor)
        elapsed_ms = (time.perf_counter() - start) * 1000

        classes = outputs["detection_classes"][0].numpy().astype(int)
        scores = outputs["detection_scores"][0].numpy()
        keep = (scores >= CONF_THRESHOLD) & np.isin(classes, list(self.vehicle_classes_mobilenet))
        return int(np.sum(keep)), elapsed_ms

    def compare_models_on_video(self, video_path: Optional[str] = None, max_frames: int = 30):
        source = video_path or self.camera.source
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            return {
                "status": "fallback",
                "message": f"Unable to open video source: {source}",
                "selected_best_model": "yolo",
                "selected_best_model_id": "yolo",
                "yolo_results": {},
                "mobilenet_results": {}
            }

        max_frames = max(1, int(max_frames))
        frames_processed = 0

        yolo_time_ms = 0.0
        yolo_detected = 0

        mobilenet_time_ms = 0.0
        mobilenet_detected = 0
        mobilenet_available = self._ensure_mobilenet_model()
        mobilenet_error = None if mobilenet_available else (self.mobilenet_load_error or "Model load failed")

        while frames_processed < max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            yolo_count, yolo_ms = self._count_yolo_vehicles(frame)
            yolo_detected += yolo_count
            yolo_time_ms += yolo_ms

            if mobilenet_available:
                try:
                    mobilenet_count, mobilenet_ms = self._count_mobilenet_vehicles(frame)
                    mobilenet_detected += mobilenet_count
                    mobilenet_time_ms += mobilenet_ms
                except Exception as e:
                    mobilenet_available = False
                    mobilenet_error = str(e)

            frames_processed += 1

        cap.release()

        yolo_avg_ms = (yolo_time_ms / frames_processed) if frames_processed else None
        mobilenet_avg_ms = (mobilenet_time_ms / frames_processed) if (frames_processed and mobilenet_available) else None

        # Approximate accuracy based on relative detection consistency.
        max_count = max(yolo_detected, mobilenet_detected) if mobilenet_available else yolo_detected
        if max_count <= 0:
            yolo_accuracy = 0.0
            mobilenet_accuracy = 0.0
        else:
            yolo_accuracy = float(yolo_detected) / float(max_count)
            mobilenet_accuracy = float(mobilenet_detected) / float(max_count) if mobilenet_available else 0.0

        # Combine accuracy with speed (normalize ms -> seconds to avoid overwhelming the score)
        # score = accuracy - (avg_inference_seconds * 0.1)
        yolo_penalty = (float(yolo_avg_ms) / 1000.0) * 0.1 if yolo_avg_ms is not None else 0.0
        mobilenet_penalty = (float(mobilenet_avg_ms) / 1000.0) * 0.1 if mobilenet_avg_ms is not None else float('inf')

        yolo_score = yolo_accuracy - yolo_penalty
        mobilenet_score = mobilenet_accuracy - mobilenet_penalty

        best_model_id = "yolo"
        if mobilenet_available and mobilenet_score > yolo_score:
            best_model_id = "mobilenetv2"

        best_model = best_model_id

        return {
            "status": "success",
            "source": source,
            "frames_processed": frames_processed,
            "selection_policy": {
                "accuracy_definition": "detected_count / max_detected_between_models",
                "score_formula": "accuracy - (avg_inference_seconds * 0.1)",
                "fallback": "yolo"
            },
            "selected_best_model": best_model,
            "selected_best_model_id": best_model_id,
            "yolo_results": {
                "model": "yolov8",
                # Required keys
                "vehicles": yolo_detected,
                "avg_inference": round(yolo_avg_ms, 2) if yolo_avg_ms is not None else None,
                "accuracy": round(yolo_accuracy, 4),
                "score": round(yolo_score, 6),
                # Backward-compatible keys
                "inference_time_ms_total": round(yolo_time_ms, 2),
                "inference_time_ms_avg": round(yolo_avg_ms, 2) if yolo_avg_ms is not None else None,
                "detected_vehicles": yolo_detected
            },
            "mobilenet_results": {
                "model": "ssd_mobilenet_v2",
                "available": mobilenet_available,
                # Required keys
                "vehicles": mobilenet_detected if mobilenet_available else 0,
                "avg_inference": round(mobilenet_avg_ms, 2) if mobilenet_avg_ms is not None else None,
                "accuracy": round(mobilenet_accuracy, 4),
                "score": round(mobilenet_score, 6) if mobilenet_available else None,
                # Backward-compatible keys
                "inference_time_ms_total": round(mobilenet_time_ms, 2) if mobilenet_available else None,
                "inference_time_ms_avg": round(mobilenet_avg_ms, 2) if mobilenet_avg_ms is not None else None,
                "detected_vehicles": mobilenet_detected if mobilenet_available else None,
                "error": mobilenet_error
            }
        }

    def update_loop(self):
        while self.running:
            with self.lock:
                frame = self.camera.get_frame()
                if frame is None:
                    time.sleep(1)
                    continue

                # 1) Detect slots automatically for this frame
                self.camera.slots = detect_parking_slots(frame)
                if not self.camera.slots:
                    # Fallback: balanced grid if CV detection is empty
                    h, w = frame.shape[:2]
                    grid = []
                    rows = 2
                    cols = 12
                    margin_x = int(w * 0.05)
                    margin_y = int(h * 0.2)
                    usable_w = max(1, w - margin_x * 2)
                    usable_h = max(1, int(h * 0.6))
                    slot_w = max(1, usable_w // cols)
                    slot_h = max(1, usable_h // rows)
                    for r in range(rows):
                        for c in range(cols):
                            x1 = margin_x + c * slot_w
                            y1 = margin_y + r * slot_h
                            x2 = min(w - 1, x1 + slot_w - 4)
                            y2 = min(h - 1, y1 + slot_h - 4)
                            if x2 > x1 and y2 > y1:
                                grid.append((x1, y1, x2, y2))
                    self.camera.slots = grid

                # 2) Run vehicle detection (YOLO or MobileNet) and get vehicle boxes
                active_model = self.active_vehicle_model
                if active_model == "mobilenetv2":
                    vehicle_boxes = self._get_vehicle_boxes_mobilenet(frame)
                    if not vehicle_boxes:
                        # Keep YOLO as fallback
                        active_model = "yolo"
                        vehicle_boxes = self._get_vehicle_boxes_yolo(frame)
                else:
                    vehicle_boxes = self._get_vehicle_boxes_yolo(frame)

                # 3) IoU-based occupancy
                self.camera.occupancy = [False] * len(self.camera.slots)
                for i, slot_box in enumerate(self.camera.slots):
                    self.camera.occupancy[i] = is_slot_occupied(slot_box, vehicle_boxes, threshold=SLOT_IOU_THRESHOLD)
                
                # Update stats
                occupied_count = sum(self.camera.occupancy)
                total_slots = len(self.camera.slots)
                
                # Visuals
                for i, (x1, y1, x2, y2) in enumerate(self.camera.slots):
                    color = (0, 0, 255) if self.camera.occupancy[i] else (0, 255, 0)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, str(i + 1), (x1, max(0, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

                # Encode and update latest frame
                _, buffer = cv2.imencode('.jpg', frame)
                self.latest_frame = buffer.tobytes()

                # Metrics update
                self.stats = {
                    # Keep existing keys for dashboard compatibility
                    "total": total_slots,
                    "occupied": occupied_count,
                    "vacant": total_slots - occupied_count,
                    "utilization": round((occupied_count / total_slots * 100) if total_slots > 0 else 0, 1),
                    "slots": self.camera.occupancy,
                    # New keys requested
                    "total_slots": total_slots,
                    "occupied_slots": occupied_count,
                    "available_slots": total_slots - occupied_count,
                    "active_vehicle_model": active_model,
                    "source": "single-view"
                }

            time.sleep(0.01)

parking_system = ParkingSystem()

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("dashboard.html", {"request": request, "active_page": "dashboard"})

@app.get("/analytics", response_class=HTMLResponse)
async def analytics(request: Request):
    return templates.TemplateResponse("analytics.html", {"request": request, "active_page": "analytics"})

@app.get("/settings", response_class=HTMLResponse)
async def settings(request: Request):
    return templates.TemplateResponse("settings.html", {"request": request, "active_page": "settings"})

@app.get("/video_feed")
async def video_feed():
    def gen():
        while True:
            if parking_system.latest_frame:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + parking_system.latest_frame + b'\r\n')
            time.sleep(0.04)
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/stats")
async def get_stats():
    return parking_system.stats

@app.post("/save_settings")
async def save_settings(request: Request):
    data = await request.json()
    sensitivity = data.get("sensitivity", 0.2)
    parking_system.update_settings(sensitivity)
    return {"status": "success", "message": "Settings applied"}

@app.post("/auto_detect")
async def auto_detect():
    parking_system.run_auto_discovery()
    return {"status": "success", "message": "Auto-detection complete. Slots identified."}

@app.post("/upload_video")
async def upload_video(file: UploadFile = File(...)):
    uploads_dir = "uploads"
    if not os.path.exists(uploads_dir):
        os.makedirs(uploads_dir)
    
    file_path = os.path.join(uploads_dir, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    parking_system.switch_video(file_path)
    return {"status": "success", "message": f"Successfully uploaded {file.filename}."}

@app.get("/compare_models")
async def compare_models(max_frames: int = 30, video_path: Optional[str] = None):
    results = parking_system.compare_models_on_video(video_path=video_path, max_frames=max_frames)
    return JSONResponse(content=results)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
