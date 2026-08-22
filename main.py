import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import math
import time
import os
import urllib.request

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Ibu Jari (Thumb)
    (0, 5), (5, 6), (6, 7), (7, 8),        # Telunjuk (Index)
    (5, 9), (9, 10), (10, 11), (11, 12),   # Jari Tengah (Middle)
    (9, 13), (13, 14), (14, 15), (15, 16), # Jari Manis (Ring)
    (13, 17), (17, 18), (18, 19), (19, 20),# Kelingking (Pinky)
    (0, 17)                                # Dasar Telapak Tangan (Palm)
]

MODEL_PATH = "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
WINDOW_NAME = "Quantum Spatial Vision Engine Pro"

def ensure_model_exists():
    if not os.path.exists(MODEL_PATH):
        print("Mengunduh model MediaPipe Hand Landmarker...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model berhasil diunduh.")

def open_physical_camera(preferred_idx=0):
    cap = cv2.VideoCapture(preferred_idx, cv2.CAP_DSHOW)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        return cap, preferred_idx
    cap = cv2.VideoCapture(0)
    return cap, 0

class LandmarkSmoother:
    """
    Exponential Moving Average (EMA) filter untuk menghilangkan jitter mikro pada koordinat tangan.
    Membuat gerakan wireframe 3D dan poligon sangat halus dan sinematik.
    """
    def __init__(self, alpha=0.65):
        self.alpha = alpha
        self.prev_hands = {}

    def smooth(self, hands_data):
        smoothed_hands = []
        current_labels = []

        for hand in hands_data:
            label = hand["label"]
            current_labels.append(label)
            raw_lms = np.array(hand["landmarks"], dtype=np.float32)

            if label in self.prev_hands:
                prev_lms = self.prev_hands[label]
                # Formula EMA: P_smooth = alpha * P_raw + (1 - alpha) * P_prev
                smoothed = self.alpha * raw_lms + (1.0 - self.alpha) * prev_lms
            else:
                smoothed = raw_lms

            self.prev_hands[label] = smoothed

            smoothed_list = []
            for pt in smoothed:
                smoothed_list.append((int(pt[0]), int(pt[1]), float(pt[2])))

            smoothed_hands.append({
                "label": label,
                "landmarks": smoothed_list
            })

        # Bersihkan cache tangan yang hilang
        for k in list(self.prev_hands.keys()):
            if k not in current_labels:
                del self.prev_hands[k]

        return smoothed_hands

class HandTracker:
    def __init__(self, max_hands=2, min_detection_con=0.6, min_tracking_con=0.5):
        ensure_model_exists()
        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=max_hands,
            min_hand_detection_confidence=min_detection_con,
            min_hand_presence_confidence=min_tracking_con,
            running_mode=vision.RunningMode.IMAGE
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.smoother = LandmarkSmoother(alpha=0.68)

    def process(self, frame):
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
                    px_x = int(lm.x * w)
                    px_y = int(lm.y * h)
                    landmarks_px.append((px_x, px_y, lm.z))

                hands_data.append({
                    "label": hand_label,
                    "landmarks": landmarks_px
                })

        # Haluskan koordinat menggunakan EMA Filter
        hands_data = self.smoother.smooth(hands_data)

        # Gambar skeleton estetik
        for hand in hands_data:
            lms = hand["landmarks"]
            label = hand["label"]
            skel_color = (0, 255, 200) if label == "Left" else (240, 50, 255)

            for start_idx, end_idx in HAND_CONNECTIONS:
                pt1 = (lms[start_idx][0], lms[start_idx][1])
                pt2 = (lms[end_idx][0], lms[end_idx][1])
                cv2.line(frame, pt1, pt2, skel_color, 2, cv2.LINE_AA)

            for pt in lms:
                cv2.circle(frame, (pt[0], pt[1]), 3, (0, 255, 255), cv2.FILLED, cv2.LINE_AA)

        return frame, hands_data

class UltraFastFilterEngine:
    """
    Kumpulan algoritma Computer Vision berkecepatan tinggi dengan operasi NumPy teroptimasi.
    """
    @staticmethod
    def apply_invert(frame):
        return cv2.bitwise_not(frame)

    @staticmethod
    def apply_neon_matrix(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 40, 120)
        out = np.zeros_like(frame)
        out[edges > 0] = [0, 255, 120]
        return out

    @staticmethod
    def apply_pixelate(frame, pixel_size=16):
        h, w, _ = frame.shape
        small = cv2.resize(frame, (max(1, w // pixel_size), max(1, h // pixel_size)), interpolation=cv2.INTER_LINEAR)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

    @staticmethod
    def apply_thermal_inferno(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)

    @staticmethod
    def apply_cartoon_ink(frame):
        color = cv2.bilateralFilter(frame, d=7, sigmaColor=60, sigmaSpace=60)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.medianBlur(gray, 5)
        edges = cv2.adaptiveThreshold(gray_blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 2)
        edges_3ch = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        return cv2.bitwise_and(color, edges_3ch)

    @staticmethod
    def apply_cyber_hologram(frame, time_val):
        h, w, _ = frame.shape
        holo = frame.copy().astype(np.float32)
        holo[:, :, 0] = np.clip(holo[:, :, 0] * 1.35, 0, 255)
        holo[:, :, 1] = np.clip(holo[:, :, 1] * 1.15, 0, 255)
        holo[:, :, 2] = np.clip(holo[:, :, 2] * 0.35, 0, 255)

        y_coords = np.arange(h).reshape(-1, 1)
        scanline = 0.82 + 0.18 * np.sin(y_coords * 0.45 + time_val * 6.0)
        holo = holo * scanline[:, :, np.newaxis]
        return np.clip(holo, 0, 255).astype(np.uint8)

    @staticmethod
    def apply_rgb_chroma_glitch(frame, time_val):
        shift = int(16 * math.sin(time_val * 11.0))
        b, g, r = cv2.split(frame)
        r_shift = np.roll(r, shift, axis=1)
        b_shift = np.roll(b, -shift, axis=1)
        return cv2.merge([b_shift, g, r_shift])

    @staticmethod
    def apply_night_vision(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        high_contrast = clahe.apply(gray)
        nv = np.zeros_like(frame)
        nv[:, :, 1] = high_contrast
        nv[:, :, 0] = (high_contrast * 0.15).astype(np.uint8)
        nv[:, :, 2] = (high_contrast * 0.05).astype(np.uint8)
        return nv

    @staticmethod
    def apply_pencil_sketch(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        inv = 255 - gray
        blur = cv2.GaussianBlur(inv, (21, 21), 0)
        sketch = cv2.divide(gray, 255 - blur, scale=256)
        return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def apply_psychedelic_spectrum(frame, time_val):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
        shift = (time_val * 65.0) % 180.0
        hsv[:, :, 0] = (hsv[:, :, 0] + shift) % 180.0
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.45, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    @staticmethod
    def apply_vortex_warp(frame, center_pt, time_val):
        """Distorsi lubang cacing / Gravitational Vortex di ruang 2D."""
        h, w, _ = frame.shape
        cx, cy = center_pt
        # Generate grid
        y, x = np.indices((h, w), dtype=np.float32)
        dx = x - cx
        dy = y - cy
        r = np.sqrt(dx*dx + dy*dy) + 1e-5
        theta = np.arctan2(dy, dx)

        # Swirl angle
        strength = 120.0
        swirl_radius = 240.0
        mask_r = r < swirl_radius
        theta[mask_r] += (1.0 - r[mask_r] / swirl_radius) * (strength / 20.0) * math.sin(time_val * 3.0)

        map_x = cx + r * np.cos(theta)
        map_y = cy + r * np.sin(theta)
        return cv2.remap(frame, map_x, map_y, interpolation=cv2.INTER_LINEAR)

    def apply_named_filter(self, frame, filter_name, time_val, center_pt=(640, 360)):
        if filter_name == "NEON_MATRIX":
            return self.apply_neon_matrix(frame)
        elif filter_name == "HOLO_SCAN":
            return self.apply_cyber_hologram(frame, time_val)
        elif filter_name == "RGB_GLITCH":
            return self.apply_rgb_chroma_glitch(frame, time_val)
        elif filter_name == "PSYCHEDELIC":
            return self.apply_psychedelic_spectrum(frame, time_val)
        elif filter_name == "THERMAL_INFERNO":
            return self.apply_thermal_inferno(frame)
        elif filter_name == "PIXELATE":
            return self.apply_pixelate(frame, pixel_size=16)
        elif filter_name == "CARTOON_INK":
            return self.apply_cartoon_ink(frame)
        elif filter_name == "NIGHT_VISION":
            return self.apply_night_vision(frame)
        elif filter_name == "PENCIL_SKETCH":
            return self.apply_pencil_sketch(frame)
        elif filter_name == "VORTEX_WARP":
            return self.apply_vortex_warp(frame, center_pt, time_val)
        elif filter_name == "INVERT":
            return self.apply_invert(frame)
        else:
            return frame

class Floating3DGeometry:
    def __init__(self):
        self.geo_types = ["GYROSCOPE", "HYPERCUBE", "OCTA_CRYSTAL", "OFF"]
        self.current_idx = 0

        self.cube_vertices = np.array([
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
            [-1, -1,  1], [1, -1,  1], [1, 1,  1], [-1, 1,  1]
        ], dtype=np.float32)

        self.cube_edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7)
        ]

        self.octa_vertices = np.array([
            [ 0, -1.3,  0], [ 0,  1.3,  0],
            [-1,    0, -1], [ 1,    0, -1],
            [ 1,    0,  1], [-1,    0,  1]
        ], dtype=np.float32)

        self.octa_edges = [
            (0, 2), (0, 3), (0, 4), (0, 5),
            (1, 2), (1, 3), (1, 4), (1, 5),
            (2, 3), (3, 4), (4, 5), (5, 2)
        ]

    def cycle(self):
        self.current_idx = (self.current_idx + 1) % len(self.geo_types)
        return self.geo_types[self.current_idx]

    @staticmethod
    def get_rotation_matrix(ax, ay, az):
        rx = np.array([
            [1, 0, 0],
            [0, math.cos(ax), -math.sin(ax)],
            [0, math.sin(ax),  math.cos(ax)]
        ])
        ry = np.array([
            [math.cos(ay), 0, math.sin(ay)],
            [0, 1, 0],
            [-math.sin(ay), 0, math.cos(ay)]
        ])
        rz = np.array([
            [math.cos(az), -math.sin(az), 0],
            [math.sin(az),  math.cos(az), 0],
            [0, 0, 1]
        ])
        return rz @ ry @ rx

    def draw_wireframe(self, frame, vertices, edges, rot_mat, center_pt, scale, color, thickness=2):
        rotated = (rot_mat @ vertices.T).T
        projected_2d = []
        d = 3.5

        for v in rotated:
            factor = scale / (1.0 + v[2] / d)
            px = int(center_pt[0] + v[0] * factor)
            py = int(center_pt[1] + v[1] * factor)
            projected_2d.append((px, py))

        for (i, j) in edges:
            cv2.line(frame, projected_2d[i], projected_2d[j], color, thickness, cv2.LINE_AA)

        for (px, py) in projected_2d:
            cv2.circle(frame, (px, py), 3, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)

    def draw_gyroscope(self, frame, center_pt, base_scale, t):
        num_rings = 3
        colors = [(0, 255, 200), (0, 200, 255), (100, 255, 100)]
        for r_idx in range(num_rings):
            speed = (r_idx + 1) * 0.9
            r_mat = self.get_rotation_matrix(t * speed, t * (speed * 0.7), t * (speed * 1.1))
            ring_scale = base_scale * (0.85 - r_idx * 0.22)

            segments = 28
            ring_pts = []
            for s in range(segments):
                angle = (2 * math.pi * s) / segments
                ring_pts.append([math.cos(angle), math.sin(angle), 0])
            ring_pts = np.array(ring_pts, dtype=np.float32)

            rotated = (r_mat @ ring_pts.T).T
            proj_pts = []
            for v in rotated:
                factor = ring_scale / (1.0 + v[2] / 3.5)
                px = int(center_pt[0] + v[0] * factor)
                py = int(center_pt[1] + v[1] * factor)
                proj_pts.append((px, py))

            proj_pts_np = np.array(proj_pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [proj_pts_np], isClosed=True, color=colors[r_idx], thickness=2, lineType=cv2.LINE_AA)

            orbit_idx = int((t * speed * 6) % segments)
            orb_pt = (proj_pts[orbit_idx][0], proj_pts[orbit_idx][1])
            cv2.circle(frame, orb_pt, 4, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)

    def render(self, frame, center_pt, scale, time_val):
        geo_mode = self.geo_types[self.current_idx]
        if geo_mode == "OFF":
            return

        pulse = 0.5 + 0.5 * math.sin(time_val * 8.0)
        core_radius = int(5 + pulse * 5)
        cv2.circle(frame, center_pt, core_radius, (0, 255, 255), cv2.FILLED, cv2.LINE_AA)
        cv2.circle(frame, center_pt, core_radius + 6, (0, 200, 255), 1, cv2.LINE_AA)

        if geo_mode == "GYROSCOPE":
            self.draw_gyroscope(frame, center_pt, scale, time_val)
        elif geo_mode == "HYPERCUBE":
            r_mat1 = self.get_rotation_matrix(time_val * 1.2, time_val * 0.9, time_val * 0.5)
            self.draw_wireframe(frame, self.cube_vertices, self.cube_edges, r_mat1, center_pt, scale, (255, 50, 200), 2)
            r_mat2 = self.get_rotation_matrix(-time_val * 1.4, -time_val * 1.0, time_val * 0.7)
            self.draw_wireframe(frame, self.cube_vertices, self.cube_edges, r_mat2, center_pt, scale * 0.5, (255, 200, 0), 1)
        elif geo_mode == "OCTA_CRYSTAL":
            r_mat = self.get_rotation_matrix(time_val * 1.3, time_val * 1.0, 0)
            self.draw_wireframe(frame, self.octa_vertices, self.octa_edges, r_mat, center_pt, scale, (0, 255, 255), 2)

class QuantumSpatialVisionEngine:
    """
    Engine Utama Cerdas:
    1. Mode 4-Point Homography Perspective Warp (4 Jari dari 2 Tangan)
    2. Mode Multi-Sector Finger Prism (Kipas Multi-Layer)
    3. Mode Quantum Gravitational Vortex (Pusaran Distorsi 3D)
    """
    def __init__(self):
        self.filter_engine = UltraFastFilterEngine()
        self.floating_geo = Floating3DGeometry()
        self.wireframe_enabled = True

        self.portal_modes = ["HOMOGRAPHY_4POINT_HUD", "MULTI_SECTOR_FAN", "GRAVITATIONAL_VORTEX"]
        self.current_portal_mode_idx = 0

        # Koleksi Tema Sektor Tangan
        self.left_filters = ["NEON_MATRIX", "HOLO_SCAN", "RGB_GLITCH", "PSYCHEDELIC"]
        self.right_filters = ["THERMAL_INFERNO", "PIXELATE", "CARTOON_INK", "NIGHT_VISION"]

    def cycle_portal_mode(self):
        self.current_portal_mode_idx = (self.current_portal_mode_idx + 1) % len(self.portal_modes)
        return self.portal_modes[self.current_portal_mode_idx]

    @staticmethod
    def calculate_distance(pt1, pt2):
        return math.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1])

    def render_homography_4point_quad(self, frame, clean_frame, hands_data, time_val):
        """
        4 Jari dari 2 Tangan (Thumb L, Index L, Index R, Thumb R) membentuk Layar Perspektif 3D Homografi!
        """
        h, w, _ = frame.shape
        # Pastikan ada 2 tangan
        hand_left = None
        hand_right = None
        for h_d in hands_data:
            if h_d["label"] == "Left":
                hand_left = h_d
            else:
                hand_right = h_d

        if not hand_left or not hand_right:
            return frame, "Need 2 Hands for 4-Point Homography Quad"

        l_thumb = hand_left["landmarks"][4]
        l_index = hand_left["landmarks"][8]
        r_index = hand_right["landmarks"][8]
        r_thumb = hand_right["landmarks"][4]

        # 4 Titik Sudut Quad Spasial
        src_quad = np.float32([
            [l_thumb[0], l_thumb[1]],
            [l_index[0], l_index[1]],
            [r_index[0], r_index[1]],
            [r_thumb[0], r_thumb[1]]
        ])

        # Hitung ukuran bounding box quad
        quad_pts_int = np.array(src_quad, dtype=np.int32)
        quad_hull = cv2.convexHull(quad_pts_int)

        # 1. Terapkan Filter Pilihan (Hologram / Glitch / Neon)
        filtered_canvas = self.filter_engine.apply_named_filter(clean_frame, "HOLO_SCAN", time_val)

        # 2. Warp Perspektif ke dalam Quad
        dst_rect = np.float32([[0, h], [0, 0], [w, 0], [w, h]])
        homography_matrix = cv2.getPerspectiveTransform(dst_rect, src_quad)
        warped_screen = cv2.warpPerspective(filtered_canvas, homography_matrix, (w, h))

        # 3. Masking Spasial Quad
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [quad_hull], 255)
        mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

        frame[:] = np.where(mask_3ch == 255, warped_screen, frame)

        # 4. Wireframe Neon Futuristik & Crosshair
        cv2.polylines(frame, [quad_pts_int], isClosed=True, color=(0, 255, 255), thickness=2, lineType=cv2.LINE_AA)

        # Titik 4 Jari dengan Label Khusus
        labels = ["L-Thumb", "L-Index", "R-Index", "R-Thumb"]
        for pt, lbl in zip(src_quad, labels):
            px, py = int(pt[0]), int(pt[1])
            cv2.circle(frame, (px, py), 6, (0, 255, 200), cv2.FILLED, cv2.LINE_AA)
            cv2.circle(frame, (px, py), 10, (0, 200, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, lbl, (px - 20, py - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

        # 5. Objek 3D Melayang di Pusat Quad
        center_x = int(np.mean(src_quad[:, 0]))
        center_y = int(np.mean(src_quad[:, 1]))
        span_dist = self.calculate_distance((l_index[0], l_index[1]), (r_index[0], r_index[1]))
        self.floating_geo.render(frame, (center_x, center_y), np.clip(span_dist * 0.25, 40, 130), time_val)

        return frame, "4-POINT HOMOGRAPHY PERSPECTIVE QUAD [ACTIVE]"

    def render_multi_sector_fan(self, frame, clean_frame, hands_data, time_val):
        """Mode Kipas Multi-Sektor di sela-sela jari tangan."""
        h, w, _ = frame.shape
        for hand in hands_data:
            label = hand["label"]
            lms = hand["landmarks"]
            thumb_tip = lms[4]
            wrist = lms[0]
            finger_tips = [lms[8], lms[12], lms[16], lms[20]]
            palette = self.left_filters if label == "Left" else self.right_filters

            sectors = [
                ([thumb_tip, finger_tips[0], lms[5], wrist], palette[0], (0, 255, 180)),
                ([thumb_tip, finger_tips[0], finger_tips[1]], palette[1], (0, 255, 255)),
                ([thumb_tip, finger_tips[1], finger_tips[2]], palette[2], (255, 100, 200)),
                ([thumb_tip, finger_tips[2], finger_tips[3]], palette[3], (255, 220, 0))
            ]

            for pts, filt_name, border_col in sectors:
                pts_np = np.array([[p[0], p[1]] for p in pts], dtype=np.int32)
                mask = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(mask, [pts_np], 255)

                filtered_img = self.filter_engine.apply_named_filter(clean_frame, filt_name, time_val)
                mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                frame[:] = np.where(mask_3ch == 255, filtered_img, frame)

                if self.wireframe_enabled:
                    cv2.polylines(frame, [pts_np], isClosed=True, color=border_col, thickness=2, lineType=cv2.LINE_AA)

        # Jika 2 tangan: Munculkan 3D Floating Geometry di tengah kedua tangan
        if len(hands_data) >= 2:
            c1 = (hands_data[0]["landmarks"][9][0], hands_data[0]["landmarks"][9][1])
            c2 = (hands_data[1]["landmarks"][9][0], hands_data[1]["landmarks"][9][1])
            mid_pt = (int((c1[0] + c2[0]) / 2), int((c1[1] + c2[1]) / 2))
            dist = self.calculate_distance(c1, c2)
            cv2.line(frame, c1, c2, (0, 255, 255), 2, cv2.LINE_AA)
            self.floating_geo.render(frame, mid_pt, np.clip(dist * 0.22, 35, 120), time_val)

        return frame, "MULTI-SECTOR FINGER PRISM FAN [ACTIVE]"

    def render_gravitational_vortex(self, frame, clean_frame, hands_data, time_val):
        """Mode Pusaran Lubang Cacing / Gravitational Vortex Spasial."""
        h, w, _ = frame.shape
        if len(hands_data) >= 2:
            c1 = (hands_data[0]["landmarks"][9][0], hands_data[0]["landmarks"][9][1])
            c2 = (hands_data[1]["landmarks"][9][0], hands_data[1]["landmarks"][9][1])
            vortex_center = (int((c1[0] + c2[0]) / 2), int((c1[1] + c2[1]) / 2))
            vortex_dist = self.calculate_distance(c1, c2)
        elif len(hands_data) == 1:
            lms = hands_data[0]["landmarks"]
            vortex_center = (lms[9][0], lms[9][1])
            vortex_dist = 180
        else:
            return frame, "Standby"

        # Terapkan filter Vortex Warp
        warped = self.filter_engine.apply_vortex_warp(clean_frame, vortex_center, time_val)
        
        # Masking lingkaran event horizon
        mask = np.zeros((h, w), dtype=np.uint8)
        radius = int(np.clip(vortex_dist * 0.65, 50, 280))
        cv2.circle(mask, vortex_center, radius, 255, cv2.FILLED)

        mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        frame[:] = np.where(mask_3ch == 255, warped, frame)

        # Cincin energi berputar di sekeliling lubang hitam
        cv2.circle(frame, vortex_center, radius, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(frame, vortex_center, radius + 10, (255, 0, 255), 1, cv2.LINE_AA)
        self.floating_geo.render(frame, vortex_center, np.clip(radius * 0.45, 30, 100), time_val)

        return frame, "QUANTUM GRAVITATIONAL VORTEX [ACTIVE]"

    def process(self, original_frame, hands_data, time_val):
        if not hands_data:
            return original_frame, "STANDBY (Angkat Tangan ke Kamera)"

        clean_frame = original_frame.copy()
        portal_mode = self.portal_modes[self.current_portal_mode_idx]

        if portal_mode == "HOMOGRAPHY_4POINT_HUD" and len(hands_data) >= 2:
            return self.render_homography_4point_quad(original_frame, clean_frame, hands_data, time_val)
        elif portal_mode == "GRAVITATIONAL_VORTEX":
            return self.render_gravitational_vortex(original_frame, clean_frame, hands_data, time_val)
        else:
            return self.render_multi_sector_fan(original_frame, clean_frame, hands_data, time_val)

class MultiGestureAIController:
    def __init__(self, pinch_threshold=35, cooldown_sec=0.6):
        self.pinch_threshold = pinch_threshold
        self.cooldown_sec = cooldown_sec
        self.last_trigger_time = 0

    @staticmethod
    def calculate_distance(pt1, pt2):
        return math.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1])

    def update(self, frame, hands_data, spatial_engine):
        current_time = time.time()
        gesture_detected = None

        pinched_hands = []

        for hand in hands_data:
            label = hand["label"]
            lms = hand["landmarks"]
            thumb_tip = lms[4]
            index_tip = lms[8]

            dist = self.calculate_distance(thumb_tip, index_tip)
            if dist < self.pinch_threshold:
                pinched_hands.append(label)
                mid_x = int((thumb_tip[0] + index_tip[0]) / 2)
                mid_y = int((thumb_tip[1] + index_tip[1]) / 2)
                p_color = (0, 255, 200) if label == "Left" else (255, 100, 255)
                cv2.circle(frame, (mid_x, mid_y), 8, p_color, cv2.FILLED, cv2.LINE_AA)

        # 1. Dual Pinch (Kedua tangan mencubit bersamaan) -> TOGGLE PORTAL MODE!
        if len(pinched_hands) >= 2:
            gesture_detected = "DUAL PINCH -> SWITCH PORTAL MODE"
            if (current_time - self.last_trigger_time) > self.cooldown_sec:
                new_mode = spatial_engine.cycle_portal_mode()
                print(f"[AI Gesture] Switch Portal Mode: {new_mode}")
                self.last_trigger_time = current_time

        # 2. Single Pinch (Kiri / Kanan) -> Rotasi Filter Sektor Masing-Masing
        elif len(pinched_hands) == 1:
            lbl = pinched_hands[0]
            gesture_detected = f"PINCH {lbl.upper()} HAND"
            if (current_time - self.last_trigger_time) > self.cooldown_sec:
                if lbl == "Left":
                    spatial_engine.left_filters.append(spatial_engine.left_filters.pop(0))
                else:
                    spatial_engine.right_filters.append(spatial_engine.right_filters.pop(0))
                self.last_trigger_time = current_time

        return gesture_detected

def draw_hud(frame, fps, hands_data, active_gesture, status_str, portal_mode_name, geo_name, is_fullscreen, wireframe_on):
    overlay = frame.copy()
    panel_w, panel_h = 760, 155
    cv2.rectangle(overlay, (15, 15), (15 + panel_w, 15 + panel_h), (10, 12, 16), cv2.FILLED)
    cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

    cv2.rectangle(frame, (15, 15), (15 + panel_w, 15 + panel_h), (0, 255, 200), 1, cv2.LINE_AA)
    corner_len = 12
    cv2.line(frame, (15, 15), (15 + corner_len, 15), (0, 255, 255), 3, cv2.LINE_AA)
    cv2.line(frame, (15, 15), (15, 15 + corner_len), (0, 255, 255), 3, cv2.LINE_AA)

    fps_color = (0, 255, 100) if fps >= 25 else (0, 165, 255)
    cv2.putText(frame, f"FPS: {int(fps)}", (25, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.6, fps_color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"| HANDS: {len(hands_data)}/2", (125, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, f"| 3D GEO: {geo_name} [G]", (250, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 120, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"| FULLSCREEN: [F]", (520, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

    # Portal Mode Status
    cv2.putText(frame, f"ACTIVE PORTAL MODE: {portal_mode_name} [M to Cycle]", (25, 74),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2, cv2.LINE_AA)

    # Telemetry Status Line
    cv2.putText(frame, f"STATUS: {status_str}", (25, 104),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 150), 1, cv2.LINE_AA)

    # Gesture & Controls Tips
    if active_gesture:
        cv2.putText(frame, f"GESTURE: {active_gesture}", (25, 134),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 150, 255), 2, cv2.LINE_AA)
    else:
        cv2.putText(frame, "TIPS: Dual Pinch / Tekan 'm' = Ganti Mode Portal | Cubit 1 Tangan = Ganti Filter", (25, 134),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (150, 150, 160), 1, cv2.LINE_AA)

def main():
    cam_idx = 0
    cap, cam_idx = open_physical_camera(cam_idx)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1280, 720)

    tracker = HandTracker(max_hands=2)
    ai_gestures = MultiGestureAIController(pinch_threshold=35, cooldown_sec=0.65)
    quantum_engine = QuantumSpatialVisionEngine()
    
    prev_time = 0
    start_time = time.time()
    is_fullscreen = False

    print("=" * 75)
    print(" 🌌 QUANTUM SPATIAL VISION ENGINE PRO - ULTIMATE EDITION")
    print("=" * 75)
    print(" • MODE 1: 4-Point Homography Perspective Quad (4 Jari dari 2 Tangan)")
    print(" • MODE 2: Multi-Sector Finger Fan (Kipas Filter Antar-Jari)")
    print(" • MODE 3: Gravitational Vortex (Pusaran Lubang Cacing 3D)")
    print(" • Dual Pinch / Tombol 'm' : Ganti Mode Portal")
    print(" • Cubit Jempol-Telunjuk   : Ganti Filter Sektor Tangan Tersebut")
    print(" • Tombol 'g'              : Ganti Objek 3D (Gyroscope/Hypercube/Crystal/OFF)")
    print(" • Tombol 'w'              : Toggle Wireframe 3D (ON/OFF)")
    print(" • Tombol 'f'              : Toggle Fullscreen")
    print(" • Tombol 'q'              : Keluar")
    print("=" * 75)

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        current_time_val = time.time() - start_time

        # 1. Pipeline Hand Tracking dengan EMA Smoothing Anti-Jitter
        frame, hands = tracker.process(frame)

        # 2. Analisis AI Multi-Gestur
        active_gesture = ai_gestures.update(frame, hands, quantum_engine)

        # 3. Komposisi Engine Spasial
        frame, status_str = quantum_engine.process(frame, hands, current_time_val)

        # 4. Hitung FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time

        # 5. Render HUD Glassmorphism
        current_portal_name = quantum_engine.portal_modes[quantum_engine.current_portal_mode_idx]
        current_geo_name = quantum_engine.floating_geo.geo_types[quantum_engine.floating_geo.current_idx]

        draw_hud(
            frame=frame,
            fps=fps,
            hands_data=hands,
            active_gesture=active_gesture,
            status_str=status_str,
            portal_mode_name=current_portal_name,
            geo_name=current_geo_name,
            is_fullscreen=is_fullscreen,
            wireframe_on=quantum_engine.wireframe_enabled
        )

        cv2.imshow(WINDOW_NAME, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('f'):
            is_fullscreen = not is_fullscreen
            if is_fullscreen:
                cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            else:
                cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(WINDOW_NAME, 1280, 720)
        elif key == ord('w'):
            quantum_engine.wireframe_enabled = not quantum_engine.wireframe_enabled
        elif key == ord('m'):
            new_mode = quantum_engine.cycle_portal_mode()
            print(f"[Key 'm'] Beralih ke Mode Portal: {new_mode}")
        elif key == ord('g'):
            new_geo = quantum_engine.floating_geo.cycle()
            print(f"[Key 'g'] Beralih ke Objek 3D: {new_geo}")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
