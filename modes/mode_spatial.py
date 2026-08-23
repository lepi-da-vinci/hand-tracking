# modes/mode_spatial.py
"""MODE 1: SPATIAL VISION & FINGER-BRIDGED MULTI-LAYERS
Mencakup FilterEngine (16 filter visual), FingerBridgedLayerSystem (poligon jembatan layer),
dan DualGestureController (cubit jempol-telunjuk, cubit jempol-kelingking, love korea).
"""

import cv2
import numpy as np
import math
import time
from core.ui import draw_korean_heart

class FilterEngine:
    """Mesin Pemrosesan 16 Filter Visual Spektakuler."""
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

    @staticmethod
    def apply_matrix(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 45, 130)
        res = np.zeros_like(frame)
        res[:, :, 1] = np.clip(gray * 0.75 + edges * 0.9, 0, 255)
        return res

    @staticmethod
    def apply_synthwave(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        res = np.zeros_like(frame, dtype=np.float32)
        res[:, :, 0] = gray * 230.0 + (1.0 - gray) * 40.0
        res[:, :, 1] = gray * 40.0  + (1.0 - gray) * 190.0
        res[:, :, 2] = gray * 230.0 + (1.0 - gray) * 15.0
        return np.clip(res, 0, 255).astype(np.uint8)

    @staticmethod
    def apply_solarize(frame, threshold=128):
        return np.where(frame < threshold, frame * 2, 255 - (frame - threshold) * 2).astype(np.uint8)

    @staticmethod
    def apply_vintage_sepia(frame):
        kernel = np.array([[0.272, 0.534, 0.131],
                           [0.349, 0.686, 0.168],
                           [0.393, 0.769, 0.189]])
        return np.clip(cv2.transform(frame, kernel), 0, 255).astype(np.uint8)

    @staticmethod
    def apply_night_vision(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        res = np.zeros_like(frame)
        res[:, :, 1] = np.clip(gray * 1.35, 0, 255)
        return res

    @staticmethod
    def apply_xray(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        inv = cv2.bitwise_not(gray)
        return cv2.applyColorMap(inv, cv2.COLORMAP_BONE)

    @staticmethod
    def apply_gold_amber(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.applyColorMap(gray, cv2.COLORMAP_AUTUMN)

    @staticmethod
    def apply_rainbow_prism(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.applyColorMap(gray, cv2.COLORMAP_RAINBOW)

    @staticmethod
    def apply_pencil_sketch(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        inv = 255 - gray
        blur = cv2.GaussianBlur(inv, (21, 21), 0)
        sketch = cv2.divide(gray, 255 - blur, scale=256)
        return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)

    def get_filter_by_name(self, frame, name):
        if name == "NEON_EDGE":
            return self.apply_neon_edge(frame)
        elif name == "THERMAL":
            return self.apply_thermal(frame)
        elif name == "PIXELATE":
            return self.apply_pixelate(frame, pixel_size=16)
        elif name == "INVERT":
            return self.apply_invert(frame)
        elif name == "CARTOON":
            return self.apply_cartoon(frame)
        elif name == "HOLO":
            return self.apply_cyber_hologram(frame)
        elif name == "GLITCH":
            return self.apply_rgb_glitch(frame)
        elif name == "MATRIX":
            return self.apply_matrix(frame)
        elif name == "SYNTHWAVE":
            return self.apply_synthwave(frame)
        elif name == "SOLARIZE":
            return self.apply_solarize(frame)
        elif name == "SEPIA":
            return self.apply_vintage_sepia(frame)
        elif name == "NIGHT_VISION":
            return self.apply_night_vision(frame)
        elif name == "XRAY":
            return self.apply_xray(frame)
        elif name == "AMBER":
            return self.apply_gold_amber(frame)
        elif name == "RAINBOW":
            return self.apply_rainbow_prism(frame)
        elif name == "SKETCH":
            return self.apply_pencil_sketch(frame)
        else:
            return frame

class FingerBridgedLayerSystem:
    """Sistem Render Poligon Layer & Jembatan Antar Jari."""
    def __init__(self):
        self.filter_engine = FilterEngine()
        self.num_layers = 1
        self.base_filter_idx = 0
        
        self.filter_pool = [
            "NEON_EDGE",
            "THERMAL",
            "PIXELATE",
            "INVERT",
            "CARTOON",
            "HOLO",
            "GLITCH",
            "MATRIX",
            "SYNTHWAVE",
            "SOLARIZE",
            "SEPIA",
            "NIGHT_VISION",
            "XRAY",
            "AMBER",
            "RAINBOW",
            "SKETCH"
        ]

        self.layer_finger_bridges = [
            (8, 4, "L1: Telunjuk-Jempol"),
            (8, 12, "L2: Telunjuk-Tengah"),
            (12, 16, "L3: Tengah-Manis"),
            (16, 20, "L4: Manis-Kelingking"),
            (20, 0, "L5: Kelingking-Telapak")
        ]

        self.is_split_dual_mode = False

    def toggle_split_mode(self):
        self.is_split_dual_mode = not self.is_split_dual_mode
        return self.is_split_dual_mode

    def add_layer(self):
        self.num_layers = (self.num_layers % 5) + 1
        return self.num_layers

    def next_filter_effect(self):
        self.base_filter_idx = (self.base_filter_idx + 1) % len(self.filter_pool)
        return self.filter_pool[self.base_filter_idx]

    def render_single_hand(self, original_frame, hand_data):
        h, w, _ = original_frame.shape
        lms = hand_data["landmarks"]

        p_wrist = lms[0]
        p_thumb = lms[4]
        p_index = lms[8]
        p_pinky = lms[20]

        pts = np.array([p_wrist, p_thumb, p_index, p_pinky], dtype=np.int32)
        hull = cv2.convexHull(pts)

        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [hull], 255)

        filt_name = self.filter_pool[self.base_filter_idx]
        filtered_canvas = self.filter_engine.get_filter_by_name(original_frame, filt_name)

        mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        composed_frame = np.where(mask_3ch == 255, filtered_canvas, original_frame)

        cv2.polylines(composed_frame, [hull], isClosed=True, color=(255, 255, 255), thickness=2, lineType=cv2.LINE_AA)

        for pt in [p_wrist, p_thumb, p_index, p_pinky]:
            cv2.circle(composed_frame, pt, 4, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)

        return composed_frame, 1

    def render_dual_hand_separate_layers(self, original_frame, hands_data):
        """Merender 2 Layer Poligon Terpisah untuk masing-masing tangan (Mode Pisah 2 Tangan)."""
        h, w, _ = original_frame.shape
        composed_frame = original_frame.copy()

        for i, hand in enumerate(hands_data[:2]):
            lms = hand["landmarks"]
            p_wrist = lms[0]
            p_thumb = lms[4]
            p_index = lms[8]
            p_pinky = lms[20]

            pts = np.array([p_wrist, p_thumb, p_index, p_pinky], dtype=np.int32)
            hull = cv2.convexHull(pts)

            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [hull], 255)

            filt_idx = (self.base_filter_idx + i) % len(self.filter_pool)
            filt_name = self.filter_pool[filt_idx]
            filtered_canvas = self.filter_engine.get_filter_by_name(original_frame, filt_name)

            mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            composed_frame = np.where(mask_3ch == 255, filtered_canvas, composed_frame)

            cv2.polylines(composed_frame, [hull], isClosed=True, color=(255, 255, 255), thickness=2, lineType=cv2.LINE_AA)
            for p in [p_wrist, p_thumb, p_index, p_pinky]:
                cv2.circle(composed_frame, p, 4, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)

        return composed_frame, 2

    def render_dual_hand_bridged_layers(self, original_frame, hands_data):
        h, w, _ = original_frame.shape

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

        composed_frame = original_frame.copy()

        for k in range(self.num_layers):
            idx_top, idx_bot, _ = self.layer_finger_bridges[k]

            pt_l_top = l_lms[idx_top]
            pt_r_top = r_lms[idx_top]
            pt_r_bot = r_lms[idx_bot]
            pt_l_bot = l_lms[idx_bot]

            bridge_quad = np.array([
                pt_l_top,
                pt_r_top,
                pt_r_bot,
                pt_l_bot
            ], dtype=np.int32)

            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [bridge_quad], 255)

            filt_idx = (self.base_filter_idx + k) % len(self.filter_pool)
            filt_name = self.filter_pool[filt_idx]
            filtered_canvas = self.filter_engine.get_filter_by_name(original_frame, filt_name)

            mask_3ch = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            composed_frame = np.where(mask_3ch == 255, filtered_canvas, composed_frame)

            border_col = (255, 255, 255)
            cv2.polylines(composed_frame, [bridge_quad], isClosed=True, color=border_col, thickness=2, lineType=cv2.LINE_AA)

            for p in [pt_l_top, pt_r_top, pt_r_bot, pt_l_bot]:
                cv2.circle(composed_frame, p, 4, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)

        return composed_frame, self.num_layers

    def process(self, original_frame, hands_data):
        if not hands_data:
            return original_frame, 0

        if len(hands_data) == 1:
            return self.render_single_hand(original_frame, hands_data[0])
        else:
            if self.is_split_dual_mode:
                return self.render_dual_hand_separate_layers(original_frame, hands_data)
            else:
                return self.render_dual_hand_bridged_layers(original_frame, hands_data)

class DualGestureController:
    """Pengontrol Gestur Tangan Khusus Mode 1."""
    def __init__(self, pinch_threshold=38, cooldown_sec=0.55):
        self.pinch_threshold = pinch_threshold
        self.cooldown_sec = cooldown_sec
        self.last_both_trigger = 0
        self.last_single_trigger = 0
        self.last_pinky_toggle = 0

    @staticmethod
    def calculate_distance(pt1, pt2):
        return math.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1])

    def is_korean_finger_heart(self, lms):
        thumb_tip = lms[4]
        index_tip = lms[8]
        wrist = lms[0]

        if self.calculate_distance(thumb_tip, index_tip) > 48:
            return False

        other_tips = [12, 16, 20]
        other_pips = [10, 14, 18]
        folded_count = 0
        for tip, pip in zip(other_tips, other_pips):
            if self.calculate_distance(lms[tip], wrist) < self.calculate_distance(lms[pip], wrist) * 1.12:
                folded_count += 1

        return folded_count >= 2

    def update(self, frame, hands_data, layer_system, time_val, current_system_mode):
        current_time = time.time()
        active_action = None

        if not hands_data:
            return active_action

        # 1. Cek K-FINGER HEART
        for hand in hands_data:
            lms = hand["landmarks"]
            if self.is_korean_finger_heart(lms):
                heart_x = int((lms[4][0] + lms[8][0]) / 2)
                heart_y = int(min(lms[4][1], lms[8][1]) - 36)
                draw_korean_heart(frame, heart_x, heart_y, size=22, time_val=time_val)
                active_action = "💖 K-FINGER HEART!"

        # 2. LOGIKA GESTUR MODE 1 (SPATIAL FILTER)
        if current_system_mode == "SPATIAL_FILTER_MODE":
            # A. CEK GESTUR JEMPOL - KELINGKING (TOGGLE MODE PISAH DUA TANGAN)
            pinky_pinched = False
            for hand in hands_data:
                lms = hand["landmarks"]
                thumb_tip = lms[4]
                pinky_tip = lms[20]
                dist_pinky = self.calculate_distance(thumb_tip, pinky_tip)

                if dist_pinky < 42:
                    pinky_pinched = True
                    cv2.line(frame, thumb_tip, pinky_tip, (255, 255, 255), 2, cv2.LINE_AA)
                    mid_p = ((thumb_tip[0] + pinky_tip[0]) // 2, (thumb_tip[1] + pinky_tip[1]) // 2)
                    cv2.circle(frame, mid_p, 6, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)
                    break

            if pinky_pinched:
                if (current_time - self.last_pinky_toggle) > self.cooldown_sec:
                    is_split = layer_system.toggle_split_mode()
                    mode_name = "PISAH DUA LAYER INDEPENDEN" if is_split else "JEMBATAN LAYER NYAMBUNG"
                    print(f"[Jempol-Kelingking] Toggle Mode Layer: {mode_name}")
                    self.last_pinky_toggle = current_time
                active_action = f"JEMPOL-KELINGKING: {'PISAH 2 LAYER' if layer_system.is_split_dual_mode else 'JEMBATAN NYAMBUNG'}"
                return active_action

            # B. CEK GESTUR JEMPOL - TELUNJUK (TAMBAH LAYER / GANTI EFEK)
            pinched_hands = []

            for hand in hands_data:
                lms = hand["landmarks"]
                thumb_tip = lms[4]
                index_tip = lms[8]
                dist_pinch = self.calculate_distance(thumb_tip, index_tip)

                if dist_pinch < self.pinch_threshold:
                    pinched_hands.append(hand)
                    cv2.line(frame, thumb_tip, index_tip, (255, 255, 255), 2, cv2.LINE_AA)
                    mid_p = ((thumb_tip[0] + index_tip[0]) // 2, (thumb_tip[1] + index_tip[1]) // 2)
                    cv2.circle(frame, mid_p, 5, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)

            # ATURAN 1: KEDUA TANGAN PINCH BERSAMAAN -> TAMBAH LAYER (+1)
            if len(pinched_hands) >= 2:
                if (current_time - self.last_both_trigger) > self.cooldown_sec:
                    new_layer_count = layer_system.add_layer()
                    print(f"[Kedua Tangan Pinch] Tambah Jembatan Layer: {new_layer_count}")
                    self.last_both_trigger = current_time
                    self.last_single_trigger = current_time
                active_action = f"DUA TANGAN PINCH: TAMBAH LAYER ({layer_system.num_layers}/5)"

            # ATURAN 2: HANYA SALAH SATU TANGAN (KANAN ATAU KIRI) PINCH -> GANTI EFEK
            elif len(pinched_hands) == 1:
                if (current_time - self.last_single_trigger) > self.cooldown_sec and (current_time - self.last_both_trigger) > 0.4:
                    new_effect = layer_system.next_filter_effect()
                    hand_side = pinched_hands[0]["label"]
                    print(f"[Satu Tangan Pinch ({hand_side})] Ganti Efek Filter: {new_effect}")
                    self.last_single_trigger = current_time
                curr_filt = layer_system.filter_pool[layer_system.base_filter_idx]
                active_action = f"SATU TANGAN PINCH: GANTI EFEK ({curr_filt})"

        return active_action
