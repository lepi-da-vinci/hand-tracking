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
WINDOW_NAME = "Dynamic Quantum Particle & Spatial Vision"

def ensure_model_exists():
    if not os.path.exists(MODEL_PATH):
        print("Mengunduh model MediaPipe Hand Landmarker...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model berhasil diunduh.")

def open_camera():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        return cap
    return cv2.VideoCapture(0)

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

# ==============================================================================
# ENGINE PARTIKEL DINAMIS KUANTUM (VORTEX TELUNJUK & REBOUND SUPERNOVA BURST)
# ==============================================================================
class DynamicMonoParticleSystem:
    """
    Sistem Partikel Dinamis Monokromatik:
    1. Mode 2 Tangan: Efek SLOW-MOTION (Waktu melambat drastis, partikel bergerak slow-mo dramatis).
    2. Kepal / Cubit Tangan: Partikel DIKUMPULKAN & TERSERAP padat ke dalam tangan (Charging Energy).
    3. Lepas / Buka Kepalan: Partikel yang terkumpul MELEDAK MENYEBAR ke seluruh penjuru layar!
    4. Telunjuk Menunjuk: Pusaran spiral dinamis berputar di ujung jari telunjuk.
    5. Tanpa Tangan: Aliran melayang bebas dinamis di udara.
    """
    def __init__(self, num_particles=850, width=1280, height=720):
        self.num_particles = num_particles
        self.width = width
        self.height = height

        # Posisi & Kecepatan Partikel
        self.pos = np.random.rand(num_particles, 2).astype(np.float32)
        self.pos[:, 0] *= width
        self.pos[:, 1] *= height

        angle = np.random.uniform(0, 2 * math.pi, num_particles)
        speed = np.random.uniform(2.5, 5.5, num_particles)
        self.vel = np.stack([speed * np.cos(angle), speed * np.sin(angle)], axis=1).astype(np.float32)
        self.sizes = np.random.randint(2, 4, size=num_particles)

        # Properti Spiral Orbit Rasengan Raksasa di Ujung Telunjuk (Odama Rasengan Scale)
        self.rasengan_layer = np.arange(num_particles) % 3
        r0 = np.random.uniform(15.0, 45.0, size=num_particles)
        r1 = np.random.uniform(40.0, 85.0, size=num_particles)
        r2 = np.random.uniform(75.0, 140.0, size=num_particles)
        self.rasengan_radii = np.where(self.rasengan_layer == 0, r0, np.where(self.rasengan_layer == 1, r1, r2)).astype(np.float32)

        self.rasengan_speeds = np.where(self.rasengan_layer == 0, 16.0, np.where(self.rasengan_layer == 1, -19.0, 14.0)).astype(np.float32)
        self.orbit_angles = np.random.uniform(0, 2 * math.pi, size=num_particles).astype(np.float32)

        # Properti Piringan Galaxy 2 Tangan (Tersebar Rata 360 Derajat Penuh - Anti Numpuk / Anti Garis)
        self.disk_angles = np.random.uniform(0, 2 * math.pi, size=num_particles).astype(np.float32)
        self.disk_radii_ratio = np.sqrt(np.random.uniform(0.04, 1.0, size=num_particles)).astype(np.float32)
        self.disk_phase = 0.0

        # State Pengumpulan & Pelepasan Ledakan
        self.was_gathering = False
        self.last_gather_center = (640, 360)

    def is_pointing(self, lms):
        """
        Mendeteksi pose menunjuk telunjuk.
        Syarat: Jari telunjuk (8) lurus terentang ke atas/luar, sedangkan jari lainnya terlipat.
        """
        wrist = lms[0]
        index_tip = lms[8]
        index_pip = lms[6]

        # Telunjuk harus terentang jauh dari pergelangan
        dist_index_tip = math.hypot(index_tip[0] - wrist[0], index_tip[1] - wrist[1])
        dist_index_pip = math.hypot(index_pip[0] - wrist[0], index_pip[1] - wrist[1])
        
        if dist_index_tip > dist_index_pip * 1.15:
            # Cek jari tengah, manis, kelingking terlipat
            folded = 0
            for tip_idx, pip_idx in [(12, 10), (16, 14), (20, 18)]:
                d_tip = math.hypot(lms[tip_idx][0] - wrist[0], lms[tip_idx][1] - wrist[1])
                d_pip = math.hypot(lms[pip_idx][0] - wrist[0], lms[pip_idx][1] - wrist[1])
                if d_tip < d_pip * 1.15:
                    folded += 1

            if folded >= 2:
                # Kunci titik PERSIS di Ujung Jari Telunjuk (Landmark 8)
                return True, (index_tip[0], index_tip[1])

        return False, None

    def is_fist_or_pinch(self, lms):
        """Mendeteksi kepalan tangan penuh (seluruh 4 jari terlipat) atau cubitan."""
        wrist = lms[0]
        thumb_tip = lms[4]
        index_tip = lms[8]

        # 1. Cek Cubit Jempol - Telunjuk
        pinch_dist = math.hypot(index_tip[0] - thumb_tip[0], index_tip[1] - thumb_tip[1])
        if pinch_dist < 38:
            return True, ((thumb_tip[0] + index_tip[0]) // 2, (thumb_tip[1] + index_tip[1]) // 2)

        # 2. Cek Kepalan Tangan Penuh (Telunjuk WAJIB terlipat juga!)
        all_folded = 0
        for tip_idx, pip_idx in [(8, 6), (12, 10), (16, 14), (20, 18)]:
            d_tip = math.hypot(lms[tip_idx][0] - wrist[0], lms[tip_idx][1] - wrist[1])
            d_pip = math.hypot(lms[pip_idx][0] - wrist[0], lms[pip_idx][1] - wrist[1])
            if d_tip < d_pip * 1.08:
                all_folded += 1

        # Semua 4 jari (termasuk telunjuk) harus terlipat untuk menjadi Kepalan Tangan
        if all_folded >= 4:
            palm_center = ((wrist[0] + lms[9][0]) // 2, (wrist[1] + lms[9][1]) // 2)
            return True, palm_center

        return False, None

    def trigger_supernova_burst(self, center_pt, shockwave_power=24.0):
        """
        Memicu gelombang kejut repulsi murni TANPA memindahkan (teleport) posisi partikel.
        Setiap partikel terpental menjauh secara dinamis dari posisi fisiknya saat ini!
        """
        cx, cy = center_pt
        dx = self.pos[:, 0] - cx
        dy = self.pos[:, 1] - cy
        dist = np.sqrt(dx*dx + dy*dy) + 1e-4

        # Arah menjauh radial dari pusat tangan berdasarkan posisi partikel saat ini
        dir_x = dx / dist
        dir_y = dy / dist

        # Turbulensi sebaran alami
        rand_tangent = np.random.uniform(-0.35, 0.35, size=self.num_particles)
        blast_force = np.random.uniform(shockwave_power * 0.7, shockwave_power * 1.3, size=self.num_particles)

        # Berikan impuls dorongan kecepatan keluar seketika
        self.vel[:, 0] = (dir_x + (-dir_y * rand_tangent)) * blast_force
        self.vel[:, 1] = (dir_y + (dir_x * rand_tangent)) * blast_force

    def update_and_render(self, frame, hands_data, time_val):
        h, w, _ = frame.shape

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (8, 12, 16), cv2.FILLED)
        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

        status_msg = ""
        is_pointing_mode = False
        pointing_pt = None

        is_gathering_mode = False
        gather_pt = None

        # 1. ANALISIS KONDISI TANGAN (PRIORITASKAN CEK MENUNJUK TELUNJUK TERLEBIH DAHULU)
        if hands_data:
            lms = hands_data[0]["landmarks"]

            # PRIORITAS 1: Cek apakah sedang Menunjuk dengan Jari Telunjuk
            is_pointing_mode, pointing_pt = self.is_pointing(lms)

            # PRIORITAS 2: Jika tidak sedang menunjuk, cek apakah sedang Mengepal / Mencubit
            if not is_pointing_mode:
                for hand in hands_data:
                    is_closed, c_pt = self.is_fist_or_pinch(hand["landmarks"])
                    if is_closed:
                        is_gathering_mode = True
                        gather_pt = c_pt
                        break

        # 2. DETEKSI PELEPASAN DARI MENGUMPULKAN -> DILEPAS (TRIGGER SUPERNOVA BURST DARI POSISI SAAT INI)
        if self.was_gathering and not is_gathering_mode:
            self.trigger_supernova_burst(self.last_gather_center, shockwave_power=24.0)
            status_msg = "💥 SHOCKWAVE BURST: PARTIKEL TERPENTAL MENYEBAR DARI POSISINYA!"
            print("[Partikel] Shockwave Burst Triggered!")

        if is_gathering_mode and gather_pt:
            self.last_gather_center = gather_pt

        self.was_gathering = is_gathering_mode

        # 3. EKSEKUSI VEKTOR FISIKA
        if is_pointing_mode and pointing_pt:
            # 🌀 MODE 1: 1 TANGAN MENUNJUK -> RASENGAN CHAKRA VORTEX PERSIS DI UJUNG TELUNJUK
            px_idx, py_idx = pointing_pt

            # Hitung posisi target orbit multi-layer Rasengan yang berputar kencang
            current_angles = self.orbit_angles + self.rasengan_speeds * time_val
            target_x = px_idx + self.rasengan_radii * np.cos(current_angles)
            target_y = py_idx + self.rasengan_radii * np.sin(current_angles)

            # Tarik cepat & presisi ke ujung jari telunjuk
            dx = target_x - self.pos[:, 0]
            dy = target_y - self.pos[:, 1]
            self.vel[:, 0] = self.vel[:, 0] * 0.45 + dx * 0.45
            self.vel[:, 1] = self.vel[:, 1] * 0.45 + dy * 0.45

            # VISUAL RASENGAN: Cincin Orbit Chakra & Inti Cahaya di Ujung Telunjuk (Skala Besar)
            pulse_core = int(45 + 8 * math.sin(time_val * 24.0))
            cv2.circle(frame, (px_idx, py_idx), pulse_core, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(frame, (px_idx, py_idx), pulse_core + 25, (0, 200, 255), 1, cv2.LINE_AA)

            rot_angle = int((time_val * 360.0) % 360)
            cv2.ellipse(frame, (px_idx, py_idx), (pulse_core + 35, pulse_core + 12), rot_angle, 0, 360, (255, 255, 0), 1, cv2.LINE_AA)
            cv2.ellipse(frame, (px_idx, py_idx), (pulse_core + 12, pulse_core + 35), -rot_angle * 1.5, 0, 360, (255, 200, 0), 1, cv2.LINE_AA)
            cv2.circle(frame, (px_idx, py_idx), 9, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)

            self.pos += self.vel
            status_msg = "🌀 GIANT RASENGAN VORTEX: BOLA CHAKRA RAKSASA DI UJUNG TELUNJUK!"

        elif is_gathering_mode and gather_pt:
            # 🧲 MODE 2: SERAP CEPAT & SLINGSHOT GRAVITASI TANPA TELEPORTASI
            cx, cy = gather_pt
            dx = cx - self.pos[:, 0]
            dy = cy - self.pos[:, 1]
            dist = np.sqrt(dx*dx + dy*dy) + 1.0

            pull_accel = 18.0
            self.vel[:, 0] = (dx / dist) * pull_accel + self.vel[:, 0] * 0.65
            self.vel[:, 1] = (dy / dist) * pull_accel + self.vel[:, 1] * 0.65

            # Partikel yang melintas di pusat tangan mengalami pantulan slingshot keluar secara mulus
            near_mask = dist < 30.0
            if np.any(near_mask):
                num_near = np.sum(near_mask)
                blast_angles = np.random.uniform(0, 2 * math.pi, size=num_near)
                blast_speeds = np.random.uniform(16.0, 28.0, size=num_near)

                self.vel[near_mask, 0] = blast_speeds * np.cos(blast_angles)
                self.vel[near_mask, 1] = blast_speeds * np.sin(blast_angles)

            pulse_r = int(22 + 6 * math.sin(time_val * 18.0))
            cv2.circle(frame, gather_pt, pulse_r, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(frame, gather_pt, pulse_r + 10, (0, 200, 255), 1, cv2.LINE_AA)
            cv2.circle(frame, gather_pt, 6, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)

            self.pos += self.vel
            status_msg = "💥 ABSORPTION & DYNAMIC REBOUND: TERSEDOT & MELEDAK MENYEBAR SECARA ORGANIK!"

        elif len(hands_data) >= 2:
            # ⏱️ MODE 3: KEDUA TANGAN MELEBAR -> PIRINGAN GALAXY 360 DERAJAT TERSEBAR RATA (ANTI-NUMPUK / ANTI-GARIS)
            h1 = hands_data[0]["landmarks"][9]
            h2 = hands_data[1]["landmarks"][9]
            
            left_pt = h1 if h1[0] < h2[0] else h2
            right_pt = h2 if h1[0] < h2[0] else h1

            mid_x = (left_pt[0] + right_pt[0]) // 2
            mid_y = (left_pt[1] + right_pt[1]) // 2

            # Jarak rentang antar kedua tangan
            hands_span = math.hypot(right_pt[0] - left_pt[0], right_pt[1] - left_pt[1])
            galaxy_radius = max(100.0, hands_span * 0.70)

            # Hitung sudut kemiringan dalam radian & derajat
            delta_x = right_pt[0] - left_pt[0]
            delta_y = right_pt[1] - left_pt[1]
            tilt_angle_rad = math.atan2(delta_y, max(delta_x, 1))
            tilt_angle_deg = int(math.degrees(tilt_angle_rad))

            # KURVA KECEPATAN PROGRESIF (Miring dikit = sangat pelan, Miring banyak = baru makin cepat)
            norm_tilt = min(1.0, abs(tilt_angle_rad) / (math.pi / 2.5))
            progressive_speed = (norm_tilt ** 2.2) * 12.0
            direction_sign = 1.0 if tilt_angle_rad >= 0 else -1.0
            
            # Putar fase global piringan galaxy
            if norm_tilt < 0.08:
                # Sejajar Datar: Melayang tenang slow-motion
                self.disk_phase += 0.003
            else:
                self.disk_phase += direction_sign * progressive_speed * 0.015

            # HITUNG POSISI SETIAP PARTIKEL DALAM PIRINGAN GALAXY 360 DERAJAT LENGKAP
            cur_angles = self.disk_angles + self.disk_phase
            target_r = self.disk_radii_ratio * galaxy_radius
            target_x = mid_x + target_r * np.cos(cur_angles)
            target_y = mid_y + target_r * np.sin(cur_angles)

            # Tarik partikel secara stabil dan halus ke posisi target piringan 360 derajatnya
            dx = target_x - self.pos[:, 0]
            dy = target_y - self.pos[:, 1]
            self.vel[:, 0] = self.vel[:, 0] * 0.55 + dx * 0.45
            self.vel[:, 1] = self.vel[:, 1] * 0.55 + dy * 0.45
            self.pos += self.vel

            # VISUAL KOKPIT: Garis Kemudi & Cincin Galaxy Antar-Tangan (Warna Putih Bersih)
            cv2.line(frame, (left_pt[0], left_pt[1]), (right_pt[0], right_pt[1]), (255, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(frame, (left_pt[0], left_pt[1]), 7, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)
            cv2.circle(frame, (right_pt[0], right_pt[1]), 7, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)
            cv2.circle(frame, (mid_x, mid_y), int(galaxy_radius * 0.4), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(frame, (mid_x, mid_y), int(galaxy_radius), (255, 255, 255), 1, cv2.LINE_AA)

            speed_display = progressive_speed / 3.0
            status_msg = f"🌌 GALAXY 2 TANGAN: SUDUT {tilt_angle_deg:+d}° | KECEPATAN {speed_display:.1f}x (TERSEBAR RATA 360°)"

        else:
            # 🌊 MODE 4: ALIRAN KOSMIK DINAMIS MERATA (ANTI-NUMPUK & ANTI-GARIS)
            t = time_val * 1.5
            noise_x = np.sin(self.pos[:, 1] * 0.006 + t + self.disk_angles) * 1.8 + np.random.uniform(-0.3, 0.3, self.num_particles)
            noise_y = np.cos(self.pos[:, 0] * 0.006 - t * 0.8 + self.disk_angles * 1.4) * 1.8 + np.random.uniform(-0.3, 0.3, self.num_particles)
            
            self.vel[:, 0] = self.vel[:, 0] * 0.94 + noise_x * 0.16
            self.vel[:, 1] = self.vel[:, 1] * 0.94 + noise_y * 0.16
            self.pos += self.vel
            status_msg = "🌊 AMBIENT FLOW: PARTIKEL MELAYANG DINAMIS MERATA (ANTI-NUMPUK)"

        # Pantulan & Wrap Batas Layar
        mask_x_low = self.pos[:, 0] < 0
        mask_x_high = self.pos[:, 0] >= w
        self.vel[mask_x_low | mask_x_high, 0] *= -0.8
        self.pos[:, 0] = np.clip(self.pos[:, 0], 0, w - 1)

        mask_y_low = self.pos[:, 1] < 0
        mask_y_high = self.pos[:, 1] >= h
        self.vel[mask_y_low | mask_y_high, 1] *= -0.8
        self.pos[:, 1] = np.clip(self.pos[:, 1], 0, h - 1)

        # 4. RENDER PARTIKEL BULAT BERSIH & TERANG (ELECTRIC CYAN & INTI PUTIH)
        particle_color = (255, 240, 50)   # Cyan Neon
        core_color = (255, 255, 255)       # Titik Inti Putih

        for i in range(self.num_particles):
            px, py = int(self.pos[i, 0]), int(self.pos[i, 1])
            cv2.circle(frame, (px, py), self.sizes[i], particle_color, cv2.FILLED, cv2.LINE_AA)
            cv2.circle(frame, (px, py), 1, core_color, cv2.FILLED, cv2.LINE_AA)

        return frame, status_msg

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

class FilterEngine:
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

        self.layer_colors = [
            (255, 255, 255),
            (255, 255, 255),
            (255, 255, 255),
            (255, 255, 255),
            (255, 255, 255)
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

            # Efek filter bergantian untuk tangan 1 dan tangan 2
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
                active_action = "FINGER HEART!"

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

def draw_hud(frame, fps):
    """Menampilkan hanya penghitung FPS minimalis berwarna putih bersih di pojok kiri atas."""
    cv2.putText(frame, f"FPS: {int(fps)}", (25, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

def main():
    cap = open_camera()

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1280, 720)

    tracker = HandTracker(max_hands=2)
    layer_system = FingerBridgedLayerSystem()
    particle_system = DynamicMonoParticleSystem(num_particles=850, width=1280, height=720)
    gesture_ctrl = DualGestureController(pinch_threshold=38, cooldown_sec=0.6)
    
    system_modes = ["SPATIAL_FILTER_MODE", "DYNAMIC_PARTICLE_MODE"]
    current_mode_idx = 0

    prev_time = 0
    start_time = time.time()
    is_fullscreen = False

    print("=" * 75)
    print(" 🌌 DYNAMIC MONO-PARTICLE & SPATIAL VISION - READY")
    print("=" * 75)
    print(" • Tekan TAB atau 'm' : Ganti Mode (Spatial Filter <-> Dynamic Particles)")
    print(" • Tombol 'f'         : Toggle Fullscreen")
    print(" • Tombol 'q'         : Keluar")
    print("=" * 75)

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        current_time_val = time.time() - start_time
        active_mode = system_modes[current_mode_idx]

        # 1. Tracking Tangan
        frame, hands = tracker.process(frame)

        # 2. Analisis Gestur
        active_action = gesture_ctrl.update(frame, hands, layer_system, current_time_val, active_mode)

        # 3. Eksekusi Mode Aktif
        if active_mode == "SPATIAL_FILTER_MODE":
            frame, active_layers = layer_system.process(frame, hands)
        else:
            frame, particle_status = particle_system.update_and_render(frame, hands, current_time_val)

        # 4. Hitung FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time

        # 5. Render FPS Minimalis Putih Bersih
        draw_hud(frame=frame, fps=fps)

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
        elif key == 9 or key == ord('m') or key == ord('p'): # TAB / 'm' / 'p'
            current_mode_idx = (current_mode_idx + 1) % len(system_modes)
            print(f"[Mode Switch] -> {system_modes[current_mode_idx]}")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
