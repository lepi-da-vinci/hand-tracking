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
WINDOW_NAME = "Dual-Hand Multi-Layer Spatial Vision"

def ensure_model_exists():
    """Mengunduh model hand_landmarker otomatis jika belum ada."""
    if not os.path.exists(MODEL_PATH):
        print("Mengunduh model MediaPipe Hand Landmarker...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model berhasil diunduh.")

def open_camera():
    """Membuka webcam fisik menggunakan DirectShow."""
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        return cap
    return cv2.VideoCapture(0)

class HandTracker:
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
        h, w, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        results = self.detector.detect(mp_image)
        
        hands_data = []
        if results.hand_landmarks:
            for idx, hand_lms in enumerate(results.hand_landmarks):
                # Deteksi label tangan (Left / Right)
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

                # Warna skeleton: Hijau Cyan untuk Tangan Kiri, Magenta untuk Tangan Kanan
                skel_color = (0, 255, 200) if hand_label == "Left" else (240, 50, 255)

                for start_idx, end_idx in HAND_CONNECTIONS:
                    pt1 = landmarks_px[start_idx]
                    pt2 = landmarks_px[end_idx]
                    cv2.line(frame, pt1, pt2, skel_color, 2, cv2.LINE_AA)

                for pt in landmarks_px:
                    cv2.circle(frame, pt, 3, (0, 255, 255), cv2.FILLED, cv2.LINE_AA)

        return frame, hands_data

class FilterEngine:
    """Koleksi filter visual teroptimasi."""
    @staticmethod
    def apply_invert(frame):
        return cv2.bitwise_not(frame)

    @staticmethod
    def apply_neon_edge(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 40, 120)
        neon = np.zeros_like(frame)
        neon[edges > 0] = [0, 255, 120]
        return neon

    @staticmethod
    def apply_pixelate(frame, pixel_size=16):
        h, w, _ = frame.shape
        small = cv2.resize(frame, (max(1, w // pixel_size), max(1, h // pixel_size)), interpolation=cv2.INTER_LINEAR)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

    @staticmethod
    def apply_thermal(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.applyColorMap(gray, cv2.COLORMAP_JET)

    @staticmethod
    def apply_cartoon(frame):
        color = cv2.bilateralFilter(frame, d=7, sigmaColor=60, sigmaSpace=60)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.medianBlur(gray, 5)
        edges = cv2.adaptiveThreshold(gray_blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 2)
        edges_3ch = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        return cv2.bitwise_and(color, edges_3ch)

    @staticmethod
    def apply_cyber_hologram(frame):
        h, w, _ = frame.shape
        holo = frame.copy().astype(np.float32)
        holo[:, :, 0] = np.clip(holo[:, :, 0] * 1.35, 0, 255)
        holo[:, :, 1] = np.clip(holo[:, :, 1] * 1.15, 0, 255)
        holo[:, :, 2] = np.clip(holo[:, :, 2] * 0.35, 0, 255)
        return holo.astype(np.uint8)

    @staticmethod
    def apply_rgb_glitch(frame):
        b, g, r = cv2.split(frame)
        r_shift = np.roll(r, 14, axis=1)
        b_shift = np.roll(b, -14, axis=1)
        return cv2.merge([b_shift, g, r_shift])

    def get_filter_by_name(self, frame, name):
        if name == "INVERT":
            return self.apply_invert(frame)
        elif name == "NEON_EDGE":
            return self.apply_neon_edge(frame)
        elif name == "PIXELATE":
            return self.apply_pixelate(frame, pixel_size=16)
        elif name == "THERMAL":
            return self.apply_thermal(frame)
        elif name == "CARTOON":
            return self.apply_cartoon(frame)
        elif name == "HOLO":
            return self.apply_cyber_hologram(frame)
        elif name == "GLITCH":
            return self.apply_rgb_glitch(frame)
        else:
            return frame

class MultiLayerSpatialBridge:
    """
    Membagi area di antara tangan kiri dan tangan kanan menjadi beberapa Layer bertingkat (1 - 5 Layer).
    - Tangan Kiri: Menambah jumlah layer (1 -> 2 -> 3 -> 4 -> 5 -> 1)
    - Tangan Kanan: Mengganti tema efek filter
    """
    def __init__(self):
        self.filter_engine = FilterEngine()
        self.num_layers = 2 # Default 2 layer
        self.base_filter_idx = 0
        
        # Daftar Efek Filter yang Tersedia
        self.filter_pool = [
            "INVERT",
            "NEON_EDGE",
            "PIXELATE",
            "THERMAL",
            "CARTOON",
            "HOLO",
            "GLITCH"
        ]

        # Warna Garis Pembatas Tiap Layer
        self.layer_border_colors = [
            (0, 255, 255),  # Kuning Neon
            (0, 255, 120),  # Hijau Emerald
            (255, 0, 255),  # Magenta
            (0, 180, 255),  # Oranye
            (255, 220, 0)   # Cyan
        ]

    def add_layer(self):
        """Tangan Kiri Interaksi: Menambah jumlah layer."""
        self.num_layers = (self.num_layers % 5) + 1
        return self.num_layers

    def next_filter_effect(self):
        """Tangan Kanan Interaksi: Mengganti tema filter."""
        self.base_filter_idx = (self.base_filter_idx + 1) % len(self.filter_pool)
        return self.filter_pool[self.base_filter_idx]

    def render_single_hand(self, original_frame, hand_data):
        """
        Mode 1 Tangan: Membentuk poligon spasial dari:
        - Pergelangan/Telapak Tangan [0]
        - Ujung Ibu Jari [4]
        - Ujung Telunjuk [8]
        - Ujung Kelingking [20]
        """
        h, w, _ = original_frame.shape
        lms = hand_data["landmarks"]

        p_wrist = np.array(lms[0], dtype=np.float32)
        p_thumb = np.array(lms[4], dtype=np.float32)
        p_index = np.array(lms[8], dtype=np.float32)
        p_pinky = np.array(lms[20], dtype=np.float32)

        # 4 Simpul Utama 1 Tangan
        raw_pts = np.array([p_wrist, p_thumb, p_index, p_pinky], dtype=np.int32)
        hull = cv2.convexHull(raw_pts)

        n = self.num_layers
        composed_frame = original_frame.copy()

        if n == 1:
            # 1 Layer: Isi penuh poligon tangan tunggal
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [hull], 255)

            filt_name = self.filter_pool[self.base_filter_idx]
            filtered_canvas = self.filter_engine.get_filter_by_name(original_frame, filt_name)

            mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            composed_frame = np.where(mask_3ch == 255, filtered_canvas, composed_frame)

            # Garis Luar Poligon Neon
            cv2.polylines(composed_frame, [hull], isClosed=True, color=(0, 255, 255), thickness=2, lineType=cv2.LINE_AA)
            for pt in hull:
                cv2.circle(composed_frame, (pt[0][0], pt[0][1]), 6, (0, 255, 200), cv2.FILLED, cv2.LINE_AA)
                cv2.circle(composed_frame, (pt[0][0], pt[0][1]), 10, (0, 200, 255), 1, cv2.LINE_AA)

            # Label Filter
            cx = int(np.mean(hull[:, 0, 0]))
            cy = int(np.mean(hull[:, 0, 1]))
            cv2.putText(composed_frame, f"1-HAND: {filt_name}", (cx - 50, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)

        else:
            # Multi-Layer (2-5 Layer) di dalam 1 Tangan (Interpolasi Sisi Jempol-Telunjuk ke Sisi Telapak-Kelingking)
            edge_left_top, edge_left_bot = p_thumb, p_wrist
            edge_right_top, edge_right_bot = p_index, p_pinky

            for k in range(n):
                t_start = (1.0 - (k / n)) * edge_left_top + (k / n) * edge_right_top
                t_end   = (1.0 - ((k + 1) / n)) * edge_left_top + ((k + 1) / n) * edge_right_top

                b_start = (1.0 - (k / n)) * edge_left_bot + (k / n) * edge_right_bot
                b_end   = (1.0 - ((k + 1) / n)) * edge_left_bot + ((k + 1) / n) * edge_right_bot

                layer_quad = np.array([
                    [int(t_start[0]), int(t_start[1])],
                    [int(t_end[0]), int(t_end[1])],
                    [int(b_end[0]), int(b_end[1])],
                    [int(b_start[0]), int(b_start[1])]
                ], dtype=np.int32)

                mask = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(mask, [layer_quad], 255)

                filt_idx = (self.base_filter_idx + k) % len(self.filter_pool)
                filt_name = self.filter_pool[filt_idx]
                filtered_canvas = self.filter_engine.get_filter_by_name(original_frame, filt_name)

                mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                composed_frame = np.where(mask_3ch == 255, filtered_canvas, composed_frame)

                border_col = self.layer_border_colors[k % len(self.layer_border_colors)]
                cv2.polylines(composed_frame, [layer_quad], isClosed=True, color=border_col, thickness=2, lineType=cv2.LINE_AA)

            # Garis Luar Poligon Induk
            cv2.polylines(composed_frame, [hull], isClosed=True, color=(0, 255, 255), thickness=2, lineType=cv2.LINE_AA)

        # Tandai 4 titik simpul pembentuk
        node_labels = ["Wrist", "Thumb", "Index", "Pinky"]
        for p_v, lbl in zip([p_wrist, p_thumb, p_index, p_pinky], node_labels):
            vx, vy = int(p_v[0]), int(p_v[1])
            cv2.circle(composed_frame, (vx, vy), 6, (0, 255, 200), cv2.FILLED, cv2.LINE_AA)
            cv2.circle(composed_frame, (vx, vy), 10, (0, 200, 255), 1, cv2.LINE_AA)
            cv2.putText(composed_frame, lbl, (vx + 8, vy - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

        return composed_frame, n

    def process(self, original_frame, hands_data):
        h, w, _ = original_frame.shape

        if not hands_data:
            return original_frame, 0

        # JIKA 1 TANGAN: MODE POLIGON TELAPAK-JEMPOL-TELUNJUK-KELINGKING
        if len(hands_data) == 1:
            return self.render_single_hand(original_frame, hands_data[0])

        # JIKA 2 TANGAN: MODE JEMBATAN MULTI-LAYER KIRI KE KANAN
        hand_left = None
        hand_right = None
        for h_d in hands_data:
            if h_d["label"] == "Left":
                hand_left = h_d
            else:
                hand_right = h_d

        if not hand_left or not hand_right:
            hand_left = hands_data[0]
            hand_right = hands_data[1]

        l_lms = hand_left["landmarks"]
        r_lms = hand_right["landmarks"]

        # Titik Sudut Utama Tangan Kiri (Telunjuk [8], Ibu Jari [4], Pergelangan [0])
        l_top = np.array(l_lms[8], dtype=np.float32)
        l_bot = np.array(l_lms[4], dtype=np.float32)

        # Titik Sudut Utama Tangan Kanan (Telunjuk [8], Ibu Jari [4], Pergelangan [0])
        r_top = np.array(r_lms[8], dtype=np.float32)
        r_bot = np.array(r_lms[4], dtype=np.float32)

        n = self.num_layers
        composed_frame = original_frame.copy()

        # Render n layer bertingkat dari Tangan Kiri ke Tangan Kanan
        for k in range(n):
            # Interpolasi garis batas atas dan bawah untuk Layer k
            t_start = (1.0 - (k / n)) * l_top + (k / n) * r_top
            t_end   = (1.0 - ((k + 1) / n)) * l_top + ((k + 1) / n) * r_top

            b_start = (1.0 - (k / n)) * l_bot + (k / n) * r_bot
            b_end   = (1.0 - ((k + 1) / n)) * l_bot + ((k + 1) / n) * r_bot

            # Poligon Quad untuk Layer k
            layer_quad = np.array([
                [int(t_start[0]), int(t_start[1])],
                [int(t_end[0]), int(t_end[1])],
                [int(b_end[0]), int(b_end[1])],
                [int(b_start[0]), int(b_start[1])]
            ], dtype=np.int32)

            # Buat mask untuk Layer k
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [layer_quad], 255)

            # Pilih filter untuk layer ini
            filt_idx = (self.base_filter_idx + k) % len(self.filter_pool)
            filt_name = self.filter_pool[filt_idx]

            # Hasilkan frame filter
            filtered_canvas = self.filter_engine.get_filter_by_name(original_frame, filt_name)

            # Komposisikan ke frame
            mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            composed_frame = np.where(mask_3ch == 255, filtered_canvas, composed_frame)

            # Gambar Garis Pembatas Layer
            border_col = self.layer_border_colors[k % len(self.layer_border_colors)]
            cv2.polylines(composed_frame, [layer_quad], isClosed=True, color=border_col, thickness=2, lineType=cv2.LINE_AA)

            # Label Nama Layer & Filter di Tengah Layer
            mid_x = int((t_start[0] + t_end[0] + b_start[0] + b_end[0]) / 4)
            mid_y = int((t_start[1] + t_end[1] + b_start[1] + b_end[1]) / 4)
            cv2.putText(composed_frame, f"L{k+1}: {filt_name}", (mid_x - 45, mid_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        return composed_frame, n

class DualGestureController:
    """
    Mendeteksi peran interaksi terpisah:
    - Tangan Kiri: Cubit Jempol-Telunjuk -> Tambah Layer (+1)
    - Tangan Kanan: Cubit Jempol-Telunjuk -> Ganti Efek Filter
    """
    def __init__(self, pinch_threshold=35, cooldown_sec=0.6):
        self.pinch_threshold = pinch_threshold
        self.cooldown_sec = cooldown_sec
        self.last_left_trigger = 0
        self.last_right_trigger = 0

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

    def update(self, frame, hands_data, spatial_bridge):
        current_time = time.time()
        active_action = None

        for hand in hands_data:
            label = hand["label"]
            lms = hand["landmarks"]
            thumb_tip = lms[4]
            index_tip = lms[8]

            dist_pinch = self.calculate_distance(thumb_tip, index_tip)

            # Cubit Jempol-Telunjuk
            if dist_pinch < self.pinch_threshold:
                mid_x = int((thumb_tip[0] + index_tip[0]) / 2)
                mid_y = int((thumb_tip[1] + index_tip[1]) / 2)

                if label == "Left":
                    # TANGAN KIRI: TAMBAH LAYER
                    cv2.line(frame, thumb_tip, index_tip, (0, 255, 200), 3, cv2.LINE_AA)
                    cv2.circle(frame, (mid_x, mid_y), 8, (0, 255, 200), cv2.FILLED, cv2.LINE_AA)
                    active_action = "LEFT HAND PINCH -> ADD LAYER (+1)"

                    if (current_time - self.last_left_trigger) > self.cooldown_sec:
                        new_layer_count = spatial_bridge.add_layer()
                        print(f"[Tangan Kiri] Jumlah Layer: {new_layer_count}")
                        self.last_left_trigger = current_time

                else:
                    # TANGAN KANAN: GANTI EFEK FILTER
                    cv2.line(frame, thumb_tip, index_tip, (240, 50, 255), 3, cv2.LINE_AA)
                    cv2.circle(frame, (mid_x, mid_y), 8, (240, 50, 255), cv2.FILLED, cv2.LINE_AA)
                    active_action = "RIGHT HAND PINCH -> NEXT EFFECT"

                    if (current_time - self.last_right_trigger) > self.cooldown_sec:
                        new_effect = spatial_bridge.next_filter_effect()
                        print(f"[Tangan Kanan] Ganti Efek Utama: {new_effect}")
                        self.last_right_trigger = current_time

            # Kepalan Tangan -> Reset ke 1 Layer & Normal
            elif self.is_fist(lms):
                active_action = f"FIST {label.upper()} -> RESET"

        return active_action

def draw_hud(frame, fps, hands_count, num_layers, current_effect, active_action):
    """Merender panel informasi HUD yang bersih dan informatif."""
    overlay = frame.copy()
    panel_w, panel_h = 680, 125
    cv2.rectangle(overlay, (15, 15), (15 + panel_w, 15 + panel_h), (12, 14, 18), cv2.FILLED)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    cv2.rectangle(frame, (15, 15), (15 + panel_w, 15 + panel_h), (0, 255, 200), 1, cv2.LINE_AA)

    fps_color = (0, 255, 100) if fps >= 25 else (0, 165, 255)
    cv2.putText(frame, f"FPS: {int(fps)}", (25, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.6, fps_color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"| HANDS: {hands_count}/2", (125, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, f"| ACTIVE LAYERS: {num_layers} LAYER", (255, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "| FULLSCREEN: [F]", (495, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

    cv2.putText(frame, f"CURRENT BASE FILTER: {current_effect}", (25, 74),
                cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 100, 255), 2, cv2.LINE_AA)

    # Petunjuk Kontrol Interaksi
    if active_action:
        cv2.putText(frame, f"ACTION: {active_action}", (25, 104),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 200), 2, cv2.LINE_AA)
    else:
        cv2.putText(frame, "Cubit Tangan Kiri = Tambah Layer (1-5) | Cubit Tangan Kanan = Ganti Efek", (25, 104),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160, 160, 170), 1, cv2.LINE_AA)

def main():
    cap = open_camera()

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1280, 720)

    tracker = HandTracker(max_hands=2)
    spatial_bridge = MultiLayerSpatialBridge()
    gesture_ctrl = DualGestureController(pinch_threshold=35, cooldown_sec=0.6)
    
    prev_time = 0
    is_fullscreen = False

    print("=" * 70)
    print(" 🌟 DUAL-HAND MULTI-LAYER SPATIAL VISION - READY")
    print("=" * 70)
    print(" • Tangan Kiri (Cubit Jempol-Telunjuk)  : Tambah Jumlah Layer (1 s.d. 5 Layer)")
    print(" • Tangan Kanan (Cubit Jempol-Telunjuk) : Ganti Efek Filter")
    print(" • Angkat 2 Tangan                     : Membentuk Jembatan Layer Spasial")
    print(" • Tombol 'f'                          : Toggle Fullscreen")
    print(" • Tombol 'q'                          : Keluar")
    print("=" * 70)

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)

        # 1. Pipeline Hand Tracking
        frame, hands = tracker.process(frame)

        # 2. Analisis Gestur Tangan Kiri vs Tangan Kanan
        active_action = gesture_ctrl.update(frame, hands, spatial_bridge)

        # 3. Komposisi Multi-Layer Spasial Antar-Tangan
        frame, active_layer_count = spatial_bridge.process(frame, hands)

        # 4. Hitung FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time

        # 5. Render HUD Status
        current_filter_name = spatial_bridge.filter_pool[spatial_bridge.base_filter_idx]
        draw_hud(
            frame=frame,
            fps=fps,
            hands_count=len(hands),
            num_layers=spatial_bridge.num_layers,
            current_effect=current_filter_name,
            active_action=active_action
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

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
