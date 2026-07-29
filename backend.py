"""
FastAPI backend for emotion tracker webapp.
Reuses same detection/tracking/emotion logic as pipeline.py.

Run: uvicorn backend:app --reload --port 8000
"""

import os
import base64
import tempfile
import urllib.request

import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from hsemotion_onnx.facial_emotions import HSEmotionRecognizer


MODEL_PATH = "blaze_face_short_range.tflite"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"

if not os.path.exists(MODEL_PATH):
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
detector_options = mp_vision.FaceDetectorOptions(base_options=base_options)
face_detector = mp_vision.FaceDetector.create_from_options(detector_options)

emotion_model = HSEmotionRecognizer(model_name='enet_b0_8_best_afew')


def detect_faces(frame):
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = face_detector.detect(mp_image)
    boxes = []
    for det in result.detections:
        bbox = det.bounding_box
        x1 = max(0, bbox.origin_x)
        y1 = max(0, bbox.origin_y)
        x2 = min(w, bbox.origin_x + bbox.width)
        y2 = min(h, bbox.origin_y + bbox.height)
        boxes.append((x1, y1, x2, y2))
    return boxes


def crop_face(frame, box):
    x1, y1, x2, y2 = box
    return frame[y1:y2, x1:x2]


def classify_emotion(face_crop):
    if face_crop.size == 0:
        return None, None
    emotion, scores = emotion_model.predict_emotions(face_crop, logits=False)
    return emotion, scores


# ---- Simple IOU tracker (same as pipeline.py) ----
class SimpleTracker:
    def __init__(self, iou_threshold=0.3, max_missed=25):
        self.next_id = 1
        self.tracks = {}
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed

    @staticmethod
    def iou(a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0

    def update(self, boxes):
        assigned = {}
        used = set()
        for box in boxes:
            best_id, best_iou = None, self.iou_threshold
            for tid, track in self.tracks.items():
                if tid in used:
                    continue
                score = self.iou(box, track["box"])
                if score > best_iou:
                    best_iou, best_id = score, tid
            if best_id is not None:
                self.tracks[best_id] = {"box": box, "missed": 0}
                assigned[best_id] = box
                used.add(best_id)
            else:
                new_id = self.next_id
                self.next_id += 1
                self.tracks[new_id] = {"box": box, "missed": 0}
                assigned[new_id] = box
                used.add(new_id)
        for tid in list(self.tracks.keys()):
            if tid not in used:
                self.tracks[tid]["missed"] += 1
                if self.tracks[tid]["missed"] > self.max_missed:
                    del self.tracks[tid]
        return list(assigned.items())


def process_frame(frame, tracker):
    """Run full pipeline on one frame. Returns list of result dicts."""
    boxes = detect_faces(frame)
    tracked = tracker.update(boxes)
    results = []
    for track_id, box in tracked:
        face_crop = crop_face(frame, box)
        emotion, scores = classify_emotion(face_crop)
        if emotion:
            results.append({
                "id": track_id,
                "box": box,
                "emotion": emotion,
                "conf": round(float(max(scores)), 2)
            })
    return results


# ---- FastAPI app ----
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.post("/process-video")
async def process_video(file: UploadFile = File(...)):
    """Upload a video file, run full pipeline, return per-frame results."""
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tmp.write(await file.read())
    tmp.close()

    cap = cv2.VideoCapture(tmp.name)
    tracker = SimpleTracker()
    all_results = []
    frame_num = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_num += 1
        results = process_frame(frame, tracker)
        for r in results:
            r["frame"] = frame_num
            all_results.append(r)

    cap.release()
    os.unlink(tmp.name)
    return {"total_frames": frame_num, "results": all_results}


@app.websocket("/ws/live")
async def ws_live(websocket: WebSocket):
    """Live webcam mode: browser sends base64 JPEG frames, we return emotion results."""
    await websocket.accept()
    tracker = SimpleTracker()
    try:
        while True:
            data = await websocket.receive_text()
            # data is base64-encoded JPEG (data URL stripped on client side)
            img_bytes = base64.b64decode(data)
            np_arr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue
            results = process_frame(frame, tracker)
            await websocket.send_json({"results": results})
    except WebSocketDisconnect:
        pass


app.mount("/static", StaticFiles(directory="static"), name="static")