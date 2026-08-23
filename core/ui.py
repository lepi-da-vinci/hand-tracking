# core/ui.py
"""Modul Render UI, Minimalist HUD, dan Animasi Efek Visual."""

import cv2
import math
import numpy as np

def draw_hud(frame, fps, mode_name, sub_info=""):
    """Menampilkan FPS di pojok kiri atas dan Nama Mode di pojok kanan atas berwarna putih bersih."""
    h, w, _ = frame.shape
    
    # 1. FPS di Pojok Kiri Atas
    cv2.putText(frame, f"FPS: {int(fps)}", (25, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

    # 2. Nama Mode di Pojok Kanan Atas (Right-Aligned)
    mode_text = f"[ {mode_name} ]"
    text_size = cv2.getTextSize(mode_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)[0]
    text_x = w - text_size[0] - 25
    text_y = 45
    cv2.putText(frame, mode_text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

    # Sub-info status di bawah nama mode
    if sub_info:
        sub_size = cv2.getTextSize(sub_info, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0]
        sub_x = w - sub_size[0] - 25
        cv2.putText(frame, sub_info, (sub_x, text_y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 245, 255), 1, cv2.LINE_AA)

def draw_korean_heart(frame, center_x, center_y, size=24, time_val=0):
    """Merender bentuk Hati Merah 2D dengan efek denyut dan partikel bintang."""
    pulse = 1.0 + 0.18 * math.sin(time_val * 8.0)
    curr_size = size * pulse

    t_vals = np.linspace(0, 2 * math.pi, 60)
    heart_pts = []
    for t in t_vals:
        hx = 16 * (math.sin(t) ** 3)
        hy = -(13 * math.cos(t) - 5 * math.cos(2*t) - 2 * math.cos(3*t) - math.cos(4*t))
        px = int(center_x + (hx / 16.0) * curr_size)
        py = int(center_y + (hy / 16.0) * curr_size)
        heart_pts.append([px, py])

    heart_pts_np = np.array([heart_pts], dtype=np.int32)
    cv2.polylines(frame, heart_pts_np, isClosed=True, color=(160, 50, 255), thickness=5, lineType=cv2.LINE_AA)
    cv2.fillPoly(frame, heart_pts_np, (35, 35, 245), lineType=cv2.LINE_AA)
    cv2.polylines(frame, heart_pts_np, isClosed=True, color=(255, 120, 220), thickness=2, lineType=cv2.LINE_AA)

    hl_x = int(center_x - curr_size * 0.32)
    hl_y = int(center_y - curr_size * 0.38)
    cv2.circle(frame, (hl_x, hl_y), int(max(2, curr_size * 0.16)), (255, 255, 255), cv2.FILLED, cv2.LINE_AA)
