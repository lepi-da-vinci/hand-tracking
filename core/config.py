# core/config.py
"""Konfigurasi Global & Konstanta Sistem Hand-Tracking."""

WINDOW_NAME = "Dynamic Quantum Particle & Spatial Vision"
MODEL_PATH = "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"

DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Ibu Jari (Thumb)
    (0, 5), (5, 6), (6, 7), (7, 8),        # Telunjuk (Index)
    (5, 9), (9, 10), (10, 11), (11, 12),   # Jari Tengah (Middle)
    (9, 13), (13, 14), (14, 15), (15, 16), # Jari Manis (Ring)
    (13, 17), (17, 18), (18, 19), (19, 20),# Kelingking (Pinky)
    (0, 17)                                # Dasar Telapak Tangan (Palm)
]
