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
WINDOW_NAME = "Adaptive Hand Tracking 3D N-Gon Vision Pro"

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

    def process(self, frame):
        h, w, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        results = self.detector.detect(mp_image)
        
        hands_data = []
        if results.hand_landmarks:
            for idx, hand_lms in enumerate(results.hand_landmarks):
                hand_label = "Hand"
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

                for start_idx, end_idx in HAND_CONNECTIONS:
                    pt1 = (landmarks_px[start_idx][0], landmarks_px[start_idx][1])
                    pt2 = (landmarks_px[end_idx][0], landmarks_px[end_idx][1])
                    cv2.line(frame, pt1, pt2, (0, 220, 100), 2, cv2.LINE_AA)

                for pt in landmarks_px:
                    cv2.circle(frame, (pt[0], pt[1]), 3, (0, 255, 255), cv2.FILLED, cv2.LINE_AA)

        return frame, hands_data

class VisualFilterEngine:
    @staticmethod
    def apply_invert(frame):
        """1. Membalik semua channel warna BGR (Negative effect)."""
        return cv2.bitwise_not(frame)

    @staticmethod
    def apply_neon_edge(frame):
        """2. Garis tepi objek bercahaya Neon Emerald Matrix."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 40, 120)
        neon_edges = np.zeros_like(frame)
        neon_edges[edges > 0] = [50, 255, 100]
        return neon_edges

    @staticmethod
    def apply_pixelate(frame, pixel_size=18):
        """3. Sub-sampling retro 8-Bit Arcade mosaic."""
        h, w, _ = frame.shape
        small = cv2.resize(frame, (max(1, w // pixel_size), max(1, h // pixel_size)), interpolation=cv2.INTER_LINEAR)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

    @staticmethod
    def apply_thermal(frame):
        """4. Pemetaan suhu inframerah Predator Vision."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.applyColorMap(gray, cv2.COLORMAP_JET)

    @staticmethod
    def apply_cartoon(frame):
        """5. Anime Cel-Shading dengan outline tinta komik."""
        color = cv2.bilateralFilter(frame, d=9, sigmaColor=75, sigmaSpace=75)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.medianBlur(gray, 7)
        edges = cv2.adaptiveThreshold(gray_blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 2)
        edges_3ch = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        return cv2.bitwise_and(color, edges_3ch)

    @staticmethod
    def apply_hologram_scanline(frame, time_val):
        """6. Hologram Cyberpunk dengan garis scanline sinusoidal bergerak."""
        h, w, _ = frame.shape
        holo = frame.copy().astype(np.float32)
        holo[:, :, 0] = np.clip(holo[:, :, 0] * 1.3, 0, 255)
        holo[:, :, 1] = np.clip(holo[:, :, 1] * 1.1, 0, 255)
        holo[:, :, 2] = np.clip(holo[:, :, 2] * 0.4, 0, 255)

        y_coords = np.arange(h).reshape(-1, 1)
        scanline_pattern = 0.8 + 0.2 * np.sin(y_coords * 0.4 + time_val * 6.0)
        holo = holo * scanline_pattern[:, :, np.newaxis]
        return np.clip(holo, 0, 255).astype(np.uint8)

    @staticmethod
    def apply_rgb_glitch(frame, time_val):
        """7. Chromatic Aberration / RGB Split Glitch yang bergetar dinamis."""
        shift = int(14 * math.sin(time_val * 10.0))
        b, g, r = cv2.split(frame)
        r_shifted = np.roll(r, shift, axis=1)
        b_shifted = np.roll(b, -shift, axis=1)
        return cv2.merge([b_shifted, g, r_shifted])

    @staticmethod
    def apply_night_vision(frame):
        """8. Military Night Vision Goggles dengan phosphor green glow & high contrast."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Normalisasi kontras
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        high_contrast = clahe.apply(gray)
        # Tint ke warna hijau militer neon
        nv = np.zeros_like(frame)
        nv[:, :, 1] = high_contrast
        nv[:, :, 0] = (high_contrast * 0.2).astype(np.uint8)
        nv[:, :, 2] = (high_contrast * 0.1).astype(np.uint8)
        return nv

    @staticmethod
    def apply_pencil_sketch(frame):
        """9. Lukisan Sketsa Pensil Halus (Color Dodge Sketch)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        inv = 255 - gray
        blur = cv2.GaussianBlur(inv, (21, 21), 0)
        sketch = cv2.divide(gray, 255 - blur, scale=256)
        return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def apply_psychedelic_rainbow(frame, time_val):
        """10. Pergeseran Spektrum Warna HSV Pelangi Berputar (Color Cycling)."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
        shift = (time_val * 60.0) % 180.0
        hsv[:, :, 0] = (hsv[:, :, 0] + shift) % 180.0
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.4, 0, 255) # Tingkatkan saturasi
        hsv = hsv.astype(np.uint8)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    @staticmethod
    def apply_vintage_sepia(frame):
        """11. Foto Kuno Klasik / Sepia Nostalgia 1920-an."""
        kernel = np.array([[0.272, 0.534, 0.131],
                           [0.349, 0.686, 0.168],
                           [0.393, 0.769, 0.189]])
        sepia = cv2.transform(frame, kernel)
        return np.clip(sepia, 0, 255).astype(np.uint8)

    @staticmethod
    def apply_cyber_solarize(frame):
        """12. Efek Solarize Neon Cyberpunk / X-Ray Glow."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        solar = np.where(gray < 128, gray * 2, 255 - (gray - 128) * 2)
        solar_color = cv2.applyColorMap(solar.astype(np.uint8), cv2.COLORMAP_MAGMA)
        return solar_color

class Floating3DGeometry:
    def __init__(self):
        self.geo_types = ["HYPERCUBE", "GYROSCOPE", "OCTA_CRYSTAL", "OFF"]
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

    def cycle_geometry(self):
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

    def project_and_draw_wireframe(self, frame, vertices, edges, rot_mat, center_pt, scale, color, thickness=2):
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
        colors = [(0, 255, 255), (255, 100, 255), (0, 255, 150)]

        for r_idx in range(num_rings):
            speed = (r_idx + 1) * 0.8
            r_mat = self.get_rotation_matrix(t * speed, t * (speed * 0.7), t * (speed * 1.1))
            ring_scale = base_scale * (0.85 - r_idx * 0.22)

            segments = 32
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
            cv2.circle(frame, orb_pt, 5, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)
            cv2.circle(frame, orb_pt, 8, colors[r_idx], 1, cv2.LINE_AA)

    def render(self, frame, center_pt, hand_span_px, time_val):
        geo_mode = self.geo_types[self.current_idx]
        if geo_mode == "OFF":
            return

        base_scale = np.clip(hand_span_px * 0.24, 35, 150)

        pulse = 0.5 + 0.5 * math.sin(time_val * 8.0)
        core_radius = int(5 + pulse * 6)
        cv2.circle(frame, center_pt, core_radius, (0, 255, 255), cv2.FILLED, cv2.LINE_AA)
        cv2.circle(frame, center_pt, core_radius + 6, (0, 200, 255), 1, cv2.LINE_AA)

        if geo_mode == "HYPERCUBE":
            r_mat1 = self.get_rotation_matrix(time_val * 1.2, time_val * 0.9, time_val * 0.5)
            self.project_and_draw_wireframe(frame, self.cube_vertices, self.cube_edges, r_mat1, center_pt, base_scale, (0, 255, 200), 2)
            r_mat2 = self.get_rotation_matrix(-time_val * 1.5, -time_val * 1.1, time_val * 0.8)
            self.project_and_draw_wireframe(frame, self.cube_vertices, self.cube_edges, r_mat2, center_pt, base_scale * 0.5, (255, 0, 255), 1)

        elif geo_mode == "GYROSCOPE":
            self.draw_gyroscope(frame, center_pt, base_scale, time_val)

        elif geo_mode == "OCTA_CRYSTAL":
            r_mat = self.get_rotation_matrix(time_val * 1.4, time_val * 1.0, 0)
            self.project_and_draw_wireframe(frame, self.octa_vertices, self.octa_edges, r_mat, center_pt, base_scale, (255, 200, 0), 2)
            r_mat_ring = self.get_rotation_matrix(0, 0, time_val * 3.0)
            self.project_and_draw_wireframe(frame, self.octa_vertices * 0.6, self.octa_edges, r_mat_ring, center_pt, base_scale * 1.2, (0, 255, 255), 1)

class GestureRecognizer:
    def __init__(self, pinch_threshold=35, cooldown_sec=0.6):
        self.pinch_threshold = pinch_threshold
        self.cooldown_sec = cooldown_sec
        self.last_trigger_time = 0
        self.current_mode_idx = 1
        
        # Daftar 12 Filter Visual Tingkat Lanjut
        self.modes = [
            "NORMAL",
            "1. INVERT (NEGATIVE)",
            "2. NEON CANNY EDGE",
            "3. 8-BIT RETRO PIXELATE",
            "4. THERMAL HEATMAP",
            "5. CARTOON CEL-SHADING",
            "6. CYBER SCANLINE HOLO",
            "7. RGB CHROMATIC GLITCH",
            "8. MILITARY NIGHT VISION",
            "9. PENCIL SKETCH ART",
            "10. PSYCHEDELIC RAINBOW",
            "11. VINTAGE NOIR SEPIA",
            "12. NEON SOLAR X-RAY"
        ]

    @staticmethod
    def calculate_distance(pt1, pt2):
        return math.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1])

    def is_fist(self, lms):
        wrist = lms[0]
        finger_tips = [8, 12, 16, 20]
        finger_pips = [6, 10, 14, 18]
        folded_count = 0
        for tip, pip in zip(finger_tips, finger_pips):
            if self.calculate_distance(lms[tip], wrist) < self.calculate_distance(lms[pip], wrist):
                folded_count += 1
        return folded_count >= 3

    def update(self, frame, hands_data):
        current_time = time.time()
        gesture_detected = None

        for hand in hands_data:
            lms = hand["landmarks"]
            thumb_tip = lms[4]
            index_tip = lms[8]
            pinky_tip = lms[20]

            dist_thumb_index = self.calculate_distance(thumb_tip, index_tip)
            dist_thumb_middle = self.calculate_distance(thumb_tip, lms[12])

            # 1. Cubit Jempol-Telunjuk (Thumb-Index Pinch) -> TRIGGER NEXT FILTER
            if dist_thumb_index < self.pinch_threshold:
                mid_x = int((thumb_tip[0] + index_tip[0]) / 2)
                mid_y = int((thumb_tip[1] + index_tip[1]) / 2)
                cv2.line(frame, (thumb_tip[0], thumb_tip[1]), (index_tip[0], index_tip[1]), (0, 255, 255), 3, cv2.LINE_AA)
                cv2.circle(frame, (mid_x, mid_y), 8, (0, 255, 255), cv2.FILLED, cv2.LINE_AA)
                cv2.circle(frame, (mid_x, mid_y), 13, (0, 200, 255), 2, cv2.LINE_AA)
                gesture_detected = "PINCH THUMB-INDEX -> NEXT FILTER"

                if (current_time - self.last_trigger_time) > self.cooldown_sec:
                    self.current_mode_idx = (self.current_mode_idx + 1) % len(self.modes)
                    self.last_trigger_time = current_time

            # 2. Cubit Jempol-Jari Tengah (Opsional)
            elif dist_thumb_middle < self.pinch_threshold:
                cv2.line(frame, (thumb_tip[0], thumb_tip[1]), (lms[12][0], lms[12][1]), (255, 100, 0), 2, cv2.LINE_AA)
                gesture_detected = "PINCH THUMB-MIDDLE"

            # 3. Kepalan Tangan (Fist) -> Reset Normal
            elif self.is_fist(lms):
                gesture_detected = "FIST -> RESET NORMAL"
                if (current_time - self.last_trigger_time) > self.cooldown_sec:
                    self.current_mode_idx = 0
                    self.last_trigger_time = current_time

        return gesture_detected, self.modes[self.current_mode_idx]

class AdaptiveNGonPrismEngine:
    """
    Mendeteksi jari yang aktif terangkat, membentuk poligon N-gon dinamis (Segi-3, Segi-4, Segi-5, dst.),
    memproyeksikan Prisma 3D adaptif, dan mengomposisikan filter visual.
    """
    def __init__(self):
        self.filter_engine = VisualFilterEngine()
        self.floating_geo = Floating3DGeometry()
        self.wireframe_enabled = True

        # Mapping jari: (Tip index, PIP index, Nama Jari)
        self.finger_info = [
            (4, 2, "Thumb"),
            (8, 6, "Index"),
            (12, 10, "Middle"),
            (16, 14, "Ring"),
            (20, 18, "Pinky")
        ]

    @staticmethod
    def calculate_distance(pt1, pt2):
        return math.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1])

    def get_active_fingers(self, lms):
        """
        Mengecek jari mana saja yang sedang terbuka/terangkat pada tangan.
        Returns:
            active_points: List koordinat (x, y, z) ujung jari yang terbuka.
            active_names: List nama jari yang terbuka.
        """
        wrist = lms[0]
        active_points = []
        active_names = []

        # 1. Ibu Jari (Thumb): Bandingkan jarak ujung jempol (4) ke pangkal kelingking (17) vs sendi jempol (2)
        dist_thumb_tip = self.calculate_distance(lms[4], lms[17])
        dist_thumb_ip = self.calculate_distance(lms[2], lms[17])
        if dist_thumb_tip > dist_thumb_ip * 1.15:
            active_points.append(lms[4])
            active_names.append("Thumb")

        # 2. Empat Jari Lainnya (Telunjuk, Tengah, Manis, Kelingking)
        for tip_idx, pip_idx, name in self.finger_info[1:]:
            dist_tip = self.calculate_distance(lms[tip_idx], wrist)
            dist_pip = self.calculate_distance(lms[pip_idx], wrist)
            if dist_tip > dist_pip * 1.12:
                active_points.append(lms[tip_idx])
                active_names.append(name)

        return active_points, active_names

    @staticmethod
    def get_shape_name(num_vertices):
        """Mengembalikan nama geometri berdasarkan jumlah sudut N-gon."""
        names = {
            0: "NONE",
            1: "POINT",
            2: "LINE",
            3: "SEGI-TIGA (Triangular Prism 3D)",
            4: "SEGI-EMPAT (Tetragonal Prism 3D)",
            5: "SEGI-LIMA (Pentagonal Prism 3D)",
            6: "SEGI-ENAM (Hexagonal Prism 3D)",
            7: "SEGI-TUJUH (Heptagonal Prism 3D)",
            8: "SEGI-DELAPAN (Octagonal Prism 3D)",
            9: "SEGI-SEMBILAN (Nonagonal Prism 3D)",
            10: "SEGI-SEPULUH (Decagonal Prism 3D)"
        }
        return names.get(num_vertices, f"SEGI-{num_vertices} (Multi-Vertex 3D Prism)")

    def process(self, original_frame, hands_data, current_mode, time_val):
        h, w, _ = original_frame.shape

        if not hands_data or current_mode == "NORMAL":
            return original_frame, None

        # 1. Ekstraksi ujung jari yang aktif dari semua tangan yang terdeteksi
        all_active_points = []
        z_vals = []
        active_finger_names = []

        for hand in hands_data:
            lms = hand["landmarks"]
            pts, names = self.get_active_fingers(lms)
            for p in pts:
                all_active_points.append([p[0], p[1]])
                z_vals.append(p[2])
            active_finger_names.extend(names)

        # Jika jari aktif kurang dari 3, kita tambahkan pergelangan tangan (wrist) agar tetap membentuk poligon minimal segi-3
        if len(all_active_points) < 3:
            for hand in hands_data:
                lms = hand["landmarks"]
                wrist = lms[0]
                all_active_points.append([wrist[0], wrist[1]])
                z_vals.append(wrist[2])

        # Pastikan minimal 3 titik untuk membentuk poligon
        if len(all_active_points) < 3:
            return original_frame, None

        points_np = np.array(all_active_points, dtype=np.int32)
        hull = cv2.convexHull(points_np)
        num_vertices = len(hull)
        shape_name = self.get_shape_name(num_vertices)

        # 2. Masking Spasial Poligon N-gon
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [hull], 255)

        # 3. Terapkan Filter Sesuai Mode Aktif
        if "INVERT" in current_mode:
            filtered_frame = self.filter_engine.apply_invert(original_frame)
        elif "NEON CANNY" in current_mode:
            filtered_frame = self.filter_engine.apply_neon_edge(original_frame)
        elif "PIXELATE" in current_mode:
            filtered_frame = self.filter_engine.apply_pixelate(original_frame, pixel_size=18)
        elif "THERMAL" in current_mode:
            filtered_frame = self.filter_engine.apply_thermal(original_frame)
        elif "CARTOON" in current_mode:
            filtered_frame = self.filter_engine.apply_cartoon(original_frame)
        elif "HOLO" in current_mode:
            filtered_frame = self.filter_engine.apply_hologram_scanline(original_frame, time_val)
        elif "GLITCH" in current_mode:
            filtered_frame = self.filter_engine.apply_rgb_glitch(original_frame, time_val)
        elif "NIGHT VISION" in current_mode:
            filtered_frame = self.filter_engine.apply_night_vision(original_frame)
        elif "SKETCH" in current_mode:
            filtered_frame = self.filter_engine.apply_pencil_sketch(original_frame)
        elif "RAINBOW" in current_mode:
            filtered_frame = self.filter_engine.apply_psychedelic_rainbow(original_frame, time_val)
        elif "SEPIA" in current_mode:
            filtered_frame = self.filter_engine.apply_vintage_sepia(original_frame)
        elif "SOLAR" in current_mode:
            filtered_frame = self.filter_engine.apply_cyber_solarize(original_frame)
        else:
            filtered_frame = original_frame

        # 4. Komposisi Spasial
        mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        composed_frame = np.where(mask_3ch == 255, filtered_frame, original_frame)

        # 5. Geometri Pusat Massa (Centroid)
        moments = cv2.moments(hull)
        if moments["m00"] != 0:
            cx_val = int(moments["m10"] / moments["m00"])
            cy_val = int(moments["m01"] / moments["m00"])
            center_pt = (cx_val, cy_val)
        else:
            center_pt = (w // 2, h // 2)

        # Hitung rentang lebar poligon
        x_coords = hull[:, 0, 0]
        y_coords = hull[:, 0, 1]
        poly_span = math.hypot(np.max(x_coords) - np.min(x_coords), np.max(y_coords) - np.min(y_coords))

        avg_z = float(np.mean(z_vals)) if z_vals else 0.0
        depth_scale = np.clip(0.76 + (avg_z * 0.6), 0.60, 0.90)

        # 6. Render Wireframe 3D Prisma N-gon
        if self.wireframe_enabled:
            back_hull = []
            for pt in hull:
                px, py = pt[0][0], pt[0][1]
                bx = int(center_pt[0] + (px - center_pt[0]) * depth_scale)
                by = int(center_pt[1] + (py - center_pt[1]) * depth_scale)
                back_hull.append([bx, by])
            back_hull_np = np.array(back_hull, dtype=np.int32).reshape((-1, 1, 2))

            # A. Bidang Belakang (Magenta Neon)
            cv2.polylines(composed_frame, [back_hull_np], isClosed=True, color=(220, 50, 255), thickness=1, lineType=cv2.LINE_AA)

            # B. Pilar Penghubung 3D (Extrusion Ribs)
            for (f_pt, b_pt) in zip(hull, back_hull_np):
                fp = (f_pt[0][0], f_pt[0][1])
                bp = (b_pt[0][0], b_pt[0][1])
                cv2.line(composed_frame, fp, bp, (150, 255, 255), 1, cv2.LINE_AA)
                cv2.circle(composed_frame, bp, 3, (255, 100, 255), cv2.FILLED, cv2.LINE_AA)

        # 7. Render Poligon Depan (Cyan Neon)
        cv2.polylines(composed_frame, [hull], isClosed=True, color=(255, 255, 0), thickness=2, lineType=cv2.LINE_AA)
        
        # Gambar titik sudut bercahaya & label indeks sudut
        for v_i, pt in enumerate(hull):
            vx, vy = pt[0][0], pt[0][1]
            cv2.circle(composed_frame, (vx, vy), 6, (0, 255, 255), cv2.FILLED, cv2.LINE_AA)
            cv2.circle(composed_frame, (vx, vy), 10, (255, 200, 0), 1, cv2.LINE_AA)
            cv2.putText(composed_frame, f"V{v_i+1}", (vx + 8, vy - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

        # 8. Render 3D Floating Geometry di Pusat Portal
        self.floating_geo.render(composed_frame, center_pt, poly_span, time_val)

        return composed_frame, (hull, avg_z, depth_scale, shape_name, num_vertices, self.floating_geo.geo_types[self.floating_geo.current_idx])

def draw_hud(frame, fps, hands_count, current_mode, active_gesture, prism_info, is_fullscreen, wireframe_on):
    overlay = frame.copy()
    panel_w, panel_h = 690, 150
    cv2.rectangle(overlay, (15, 15), (15 + panel_w, 15 + panel_h), (12, 14, 18), cv2.FILLED)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    cv2.rectangle(frame, (15, 15), (15 + panel_w, 15 + panel_h), (0, 255, 180), 1, cv2.LINE_AA)
    corner_len = 12
    cv2.line(frame, (15, 15), (15 + corner_len, 15), (0, 255, 255), 3, cv2.LINE_AA)
    cv2.line(frame, (15, 15), (15, 15 + corner_len), (0, 255, 255), 3, cv2.LINE_AA)

    fps_color = (0, 255, 100) if fps >= 25 else (0, 165, 255)
    cv2.putText(frame, f"FPS: {int(fps)}", (25, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.6, fps_color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"| HANDS: {hands_count}", (125, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, f"| 3D PRISM: {'ON [W]' if wireframe_on else 'OFF [W]'}", (245, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"| FULLSCREEN: [F]", (465, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

    # Active Filter Name
    cv2.putText(frame, f"FILTER: {current_mode}", (25, 74),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

    # Dynamic N-Gon Shape Telemetry
    if prism_info and hands_count >= 1:
        _, avg_z, depth_scale, shape_name, num_v, geo_mode = prism_info
        depth_percent = int(depth_scale * 100)
        
        cv2.putText(frame, f"DYNAMIC SHAPE: {shape_name}", (25, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 120), 2, cv2.LINE_AA)

        cv2.putText(frame, f"3D OBJECT: {geo_mode} [G] | DEPTH: {depth_percent}%", (25, 126),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 120, 255), 1, cv2.LINE_AA)
        
        # Depth Bar Meter
        bar_x, bar_y, bar_w, bar_h = 400, 115, 150, 12
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 60), cv2.FILLED)
        fill_w = int(np.clip(depth_scale, 0.0, 1.0) * bar_w)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), (0, 255, 200), cv2.FILLED)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (100, 255, 220), 1, cv2.LINE_AA)
    else:
        cv2.putText(frame, "PORTAL: STANDBY (Buka minimal 3 jari di depan kamera)", (25, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (160, 160, 160), 1, cv2.LINE_AA)

    # Action / Gesture Tips
    if active_gesture:
        cv2.putText(frame, f"ACTION: {active_gesture}", (25, 145),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 120, 255), 2, cv2.LINE_AA)
    else:
        cv2.putText(frame, "TIPS: Cubit Jempol-Telunjuk = Ganti Filter | Kepalan Tangan = Reset Normal", (25, 145),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 140, 150), 1, cv2.LINE_AA)

def main():
    cam_idx = 0
    cap, cam_idx = open_physical_camera(cam_idx)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1280, 720)

    tracker = HandTracker(max_hands=2)
    gesture_ctrl = GestureRecognizer(pinch_threshold=35, cooldown_sec=0.7)
    adaptive_prism_fx = AdaptiveNGonPrismEngine()
    
    prev_time = 0
    start_time = time.time()
    is_fullscreen = False

    print("=" * 65)
    print(" 🌟 ADAPTIVE N-GON 3D PRISM VISION - READY")
    print("=" * 65)
    print(" • Buka 3 Jari          : Otomatis membentuk Segitiga 3D")
    print(" • Buka 4 Jari          : Otomatis membentuk Segiempat 3D")
    print(" • Buka 5 Jari          : Otomatis membentuk Segilima 3D")
    print(" • [Jempol + Telunjuk]  : Ganti Filter Visual (Cubit Cepat)")
    print(" • [Kepalan Tangan]     : Reset ke Mode Normal")
    print(" • Tombol 'g'           : Ganti Geometri Melayang (Cube/Gyro/Crystal/OFF)")
    print(" • Tombol 'w'           : Toggle Wireframe 3D Prisma (ON/OFF)")
    print(" • Tombol 'f'           : Toggle Fullscreen")
    print(" • Tombol 'q'           : Keluar")
    print("=" * 65)

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        current_time_val = time.time() - start_time

        # 1. Pipeline Hand Tracking
        frame, hands = tracker.process(frame)

        # 2. Analisis Gestur
        active_gesture, current_mode = gesture_ctrl.update(frame, hands)

        # 3. Komposisi Poligon N-Gon Adaptif & 3D Prisma
        frame, prism_info = adaptive_prism_fx.process(frame, hands, current_mode, current_time_val)

        # 4. Hitung FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time

        # 5. Render HUD Glassmorphism
        draw_hud(
            frame=frame,
            fps=fps,
            hands_count=len(hands),
            current_mode=current_mode,
            active_gesture=active_gesture,
            prism_info=prism_info,
            is_fullscreen=is_fullscreen,
            wireframe_on=adaptive_prism_fx.wireframe_enabled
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
            adaptive_prism_fx.wireframe_enabled = not adaptive_prism_fx.wireframe_enabled
        elif key == ord('g'):
            new_geo = adaptive_prism_fx.floating_geo.cycle_geometry()
            print(f"Beralih ke Geometri 3D: {new_geo}")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
