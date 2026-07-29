"""
Phase 1 pipeline: Camera/Video -> OpenCV -> Face Detection -> Crop -> HSEmotion
No tracking yet. Run: python pipeline.py <video_path_or_0_for_webcam>
"""

import os
import sys
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from hsemotion_onnx.facial_emotions import HSEmotionRecognizer

# ---- Folder to save cropped face images ----
CROPS_DIR = "crops"
os.makedirs(CROPS_DIR, exist_ok=True)

# ---- Auto-download face detection model (new Tasks API needs a .tflite file) ----
MODEL_PATH = "blaze_face_short_range.tflite"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"

if not os.path.exists(MODEL_PATH):
    print(f"downloading face detection model to {MODEL_PATH} ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("model downloaded.")

# ---- Setup models (load once) ----
base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
detector_options = mp_vision.FaceDetectorOptions(base_options=base_options)
face_detector = mp_vision.FaceDetector.create_from_options(detector_options)

emotion_model = HSEmotionRecognizer(model_name='enet_b0_8_best_afew')


# ---- Simple IOU-based tracker (ByteTrack-lite: assigns/keeps IDs across frames) ----
class SimpleTracker:
    def __init__(self, iou_threshold=0.3, max_missed=25):
        self.next_id = 1
        self.tracks = {}   # id -> {"box": (x1,y1,x2,y2), "missed": 0}
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed

    @staticmethod
    def iou(box_a, box_b):
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0

    def update(self, boxes):
        """boxes: list of (x1,y1,x2,y2). Returns list of (track_id, box)."""
        assigned = {}
        used_track_ids = set()

        for box in boxes:
            best_id, best_iou = None, self.iou_threshold
            for tid, track in self.tracks.items():
                if tid in used_track_ids:
                    continue
                score = self.iou(box, track["box"])
                if score > best_iou:
                    best_iou, best_id = score, tid

            if best_id is not None:
                self.tracks[best_id] = {"box": box, "missed": 0}
                assigned[best_id] = box
                used_track_ids.add(best_id)
            else:
                new_id = self.next_id
                self.next_id += 1
                self.tracks[new_id] = {"box": box, "missed": 0}
                assigned[new_id] = box
                used_track_ids.add(new_id)

        # age out tracks not matched this frame
        for tid in list(self.tracks.keys()):
            if tid not in used_track_ids:
                self.tracks[tid]["missed"] += 1
                if self.tracks[tid]["missed"] > self.max_missed:
                    del self.tracks[tid]

        return list(assigned.items())


tracker = SimpleTracker()


def detect_faces(frame):
    """Returns list of (x1, y1, x2, y2) boxes in pixel coords."""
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
    # HSEmotion trained on RGB images; OpenCV crops are BGR — convert before classifying
    face_crop_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
    emotion, scores = emotion_model.predict_emotions(face_crop_rgb, logits=False)
    return emotion, scores


def run(source):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"ERROR: cannot open source: {source}")
        return

    frame_num = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_num += 1

        boxes = detect_faces(frame)
        tracked = tracker.update(boxes)   # [(track_id, box), ...]

        for track_id, box in tracked:
            face_crop = crop_face(frame, box)
            emotion, scores = classify_emotion(face_crop)
            if emotion:
                print(f"frame={frame_num} id={track_id} box={box} emotion={emotion} conf={max(scores):.2f}")

    cap.release()
    print("done.")


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else 0
    src = int(src) if str(src).isdigit() else src
    run(src)