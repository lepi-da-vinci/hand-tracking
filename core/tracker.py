# core/tracker.py
"""Modul HandTracker & Inisialisasi MediaPipe Tasks Vision."""

import os
import urllib.request
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from core.config import MODEL_PATH, MODEL_URL, DEFAULT_WIDTH, DEFAULT_HEIGHT

def ensure_model_exists():
    """Mengunduh model MediaPipe Hand Landmarker jika belum tersedia di direktori lokal."""
    if not os.path.exists(MODEL_PATH):
        print("Mengunduh model MediaPipe Hand Landmarker...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model berhasil diunduh.")

def open_camera():
    """Membuka kamera webcam dengan DirectShow backend pada Windows."""
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, DEFAULT_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, DEFAULT_HEIGHT)
        return cap
    return cv2.VideoCapture(0)

class HandTracker:
    """Modul pelacakan landmark tangan berbasis MediaPipe HandLandmarker."""
    def __init__(self, max_hands=2):
        ensure_model_exists()
        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=max_hands,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.5,
            running_mode=vision.RunningMode.IMAGE
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

    def process(self, frame):
        """Memproses frame dan mengembalikan landmark piksel untuk setiap tangan terdeteksi."""
        h, w, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        results = self.detector.detect(mp_image)
        
        hands_data = []
        if results.hand_landmarks:
            for idx, hand_lms in enumerate(results.hand_landmarks):
                hand_label = "Right" if idx == 0 else "Left"
                if results.handedness and idx < len(results.handedness):
                    hand_label = results.handedness[idx][0].category_name

                landmarks_px = []
                for lm in hand_lms:
                    landmarks_px.append((int(lm.x * w), int(lm.y * h)))

                hands_data.append({
                    "label": hand_label,
                    "landmarks": landmarks_px
                })

        return frame, hands_data
