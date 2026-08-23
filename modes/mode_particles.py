# modes/mode_particles.py
"""MODE 2: DYNAMIC MONOCHROMATIC PARTICLE SYSTEM
Mencakup simulasi 850 partikel elektrik monokromatik, jurus Rasengan raksasa di ujung telunjuk,
setir galaksi 360° dua tangan, dan ledakan gelombang kejut supernova tanpa teleportasi.
"""

import cv2
import numpy as np
import math
import random

class DynamicMonoParticleSystem:
    """Sistem Partikel Elektrik Monokromatik Berkecepatan Tinggi."""
    def __init__(self, num_particles=850, width=1280, height=720):
        self.num_particles = num_particles
        self.width = width
        self.height = height

        # Posisi awal partikel
        self.pos = np.random.rand(num_particles, 2) * [width, height]
        self.vel = (np.random.rand(num_particles, 2) - 0.5) * 6.0
        self.sizes = np.random.randint(2, 4, size=num_particles)
        self.phases = np.random.rand(num_particles) * 2 * np.pi

        # Konfigurasi Rasengan Berlapis
        self.rasengan_layers = [
            {"radius": 55, "speed": 16.0, "color": (255, 255, 255), "dir": 1},
            {"radius": 85, "speed": -18.5, "color": (255, 240, 100), "dir": -1},
            {"radius": 115, "speed": 19.0, "color": (255, 220, 50), "dir": 1}
        ]
        self.particle_layer_assignment = np.random.choice([0, 1, 2], size=num_particles, p=[0.4, 0.35, 0.25])
        self.ring_phase = 0.0

        # Galaxy Disk 360 Derajat
        self.disk_angles = np.linspace(0, 2 * np.pi, num_particles, endpoint=False)
        np.random.shuffle(self.disk_angles)
        self.disk_radii_ratio = np.random.power(1.8, num_particles)
        self.disk_rotation_angle = 0.0

        # Supernova non-teleportasi
        self.prev_fist_state = False
        self.shockwave_impulses = []

    def is_pointing(self, lms):
        """Mendeteksi pose jari telunjuk menunjuk."""
        wrist = lms[0]
        # Telunjuk lurus
        idx_tip = lms[8]
        idx_pip = lms[6]
        d_idx_tip = math.hypot(idx_tip[0] - wrist[0], idx_tip[1] - wrist[1])
        d_idx_pip = math.hypot(idx_pip[0] - wrist[0], idx_pip[1] - wrist[1])
        if d_idx_tip <= d_idx_pip * 1.15:
            return False

        # Jari tengah, manis, kelingking harus tertekuk
        for tip, pip in zip([12, 16, 20], [10, 14, 18]):
            d_tip = math.hypot(lms[tip][0] - wrist[0], lms[tip][1] - wrist[1])
            d_pip = math.hypot(lms[pip][0] - wrist[0], lms[pip][1] - wrist[1])
            if d_tip > d_pip * 1.12:
                return False
        return True

    def is_fist_or_pinch(self, lms):
        """Mendeteksi pose kepalan tangan (fist) atau cubitan."""
        wrist = lms[0]
        folded_fingers = 0
        for tip, pip in zip([8, 12, 16, 20], [6, 10, 14, 18]):
            d_tip = math.hypot(lms[tip][0] - wrist[0], lms[tip][1] - wrist[1])
            d_pip = math.hypot(lms[pip][0] - wrist[0], lms[pip][1] - wrist[1])
            if d_tip < d_pip * 1.1:
                folded_fingers += 1

        d_thumb_idx = math.hypot(lms[4][0] - lms[8][0], lms[4][1] - lms[8][1])
        return (folded_fingers >= 4) or (d_thumb_idx < 38)

    def trigger_supernova_burst(self, center):
        """Menerapkan impuls kecepatan keluar secara radial dari posisi fisik partikel saat ini."""
        cx, cy = center
        diff = self.pos - np.array([cx, cy])
        dist = np.linalg.norm(diff, axis=1, keepdims=True) + 1e-4
        dir_vec = diff / dist

        # Impuls kecepatan tinggi ke luar
        blast_speed = np.random.uniform(25.0, 55.0, size=(self.num_particles, 1))
        # Tambah turbulensi acak
        turbulence = (np.random.rand(self.num_particles, 2) - 0.5) * 16.0
        self.vel = dir_vec * blast_speed + turbulence

    def update_and_render(self, frame, hands_data, time_val):
        h, w, _ = frame.shape
        center_target = None
        status_msg = "AMBIENT FLOW (KOSMIK)"

        pointing_hand_idx = None
        fist_hand_idx = None

        if hands_data:
            for idx, hand in enumerate(hands_data):
                lms = hand["landmarks"]
                if self.is_pointing(lms):
                    pointing_hand_idx = idx
                    break
                elif self.is_fist_or_pinch(lms):
                    fist_hand_idx = idx

        # A. PRIORITAS 1: JURUS RASENGAN DI UJUNG TELUNJUK
        if pointing_hand_idx is not None:
            lms = hands_data[pointing_hand_idx]["landmarks"]
            center_target = np.array(lms[8], dtype=np.float32) # Kunci tepat di ujung jari telunjuk
            status_msg = "JURUS RASENGAN CAKRA (螺旋丸)"

            cx, cy = center_target
            diff = self.pos - center_target
            dist = np.linalg.norm(diff, axis=1, keepdims=True) + 1e-3

            for lay_idx, layer in enumerate(self.rasengan_layers):
                mask = (self.particle_layer_assignment == lay_idx)
                if not np.any(mask):
                    continue

                r_target = layer["radius"]
                v_mag = layer["speed"]

                tangent_vec = np.zeros_like(diff[mask])
                tangent_vec[:, 0] = -diff[mask, 1] / dist[mask, 0] * (layer["dir"])
                tangent_vec[:, 1] = diff[mask, 0] / dist[mask, 0] * (layer["dir"])

                radial_error = dist[mask, 0] - r_target
                radial_correction = -(diff[mask] / dist[mask]) * (radial_error[:, np.newaxis] * 0.45)

                self.vel[mask] = tangent_vec * abs(v_mag) + radial_correction

            # Render Cincin Orbit Cakra Putih
            self.ring_phase += 0.12
            for ring_idx, ring_r in enumerate([65, 95, 125]):
                axes = (int(ring_r), int(ring_r * 0.35))
                angle_deg = int(math.degrees(self.ring_phase * (1 if ring_idx % 2 == 0 else -1) + ring_idx * 60))
                cv2.ellipse(frame, (int(cx), int(cy)), axes, angle_deg, 0, 360, (255, 255, 255), 1, cv2.LINE_AA)

            # Inti Energi Rasengan
            cv2.circle(frame, (int(cx), int(cy)), 12, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)
            cv2.circle(frame, (int(cx), int(cy)), 22, (255, 240, 100), 2, cv2.LINE_AA)

        # B. PRIORITAS 2: KEVALAN / PINCH -> MENYIAPKAN SUPERNOVA
        elif fist_hand_idx is not None:
            lms = hands_data[fist_hand_idx]["landmarks"]
            center_target = np.array(lms[9], dtype=np.float32)
            status_msg = "GRAVITASI TINGGI (COMPRESSION)"

            diff = center_target - self.pos
            dist = np.linalg.norm(diff, axis=1, keepdims=True) + 1.0
            force = (diff / dist) * (18000.0 / (dist + 50.0))
            self.vel = self.vel * 0.88 + force * 0.25

            cv2.circle(frame, (int(center_target[0]), int(center_target[1])), 8, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)
            self.prev_fist_state = True

        # C. DETEKSI RELEASE FIST -> SUPERNOVA SHOCKWAVE IMPULSE
        elif self.prev_fist_state:
            if hands_data:
                release_center = hands_data[0]["landmarks"][9]
            else:
                release_center = (w // 2, h // 2)
            self.trigger_supernova_burst(release_center)
            print("[Partikel] Shockwave Burst Triggered!")
            self.prev_fist_state = False
            status_msg = "💥 SUPERNOVA SHOCKWAVE BURST!"

        # D. PRIORITAS 3: DUA TANGAN TERBUKA -> SETIR PIRINGAN GALAKSI 360 DERAJAT
        elif len(hands_data) >= 2:
            p1 = np.array(hands_data[0]["landmarks"][9], dtype=np.float32)
            p2 = np.array(hands_data[1]["landmarks"][9], dtype=np.float32)
            mid_point = (p1 + p2) * 0.5
            dist_hands = float(np.linalg.norm(p2 - p1))
            status_msg = "SETIR GALAKSI 360° (DUAL HANDS)"

            delta_y = p2[1] - p1[1]
            delta_x = p2[0] - p1[0]
            tilt_angle = math.atan2(delta_y, delta_x)

            norm_tilt = tilt_angle / (math.pi / 2.5)
            norm_tilt = max(-1.0, min(1.0, norm_tilt))
            rot_speed = math.copysign(abs(norm_tilt) ** 2.2, norm_tilt) * 0.16

            self.disk_rotation_angle += rot_speed
            max_galaxy_radius = max(80.0, dist_hands * 0.52)

            curr_angles = self.disk_angles + self.disk_rotation_angle
            curr_radii = self.disk_radii_ratio * max_galaxy_radius

            target_x = mid_point[0] + curr_radii * np.cos(curr_angles)
            target_y = mid_point[1] + curr_radii * np.sin(curr_angles)
            target_pos = np.column_stack((target_x, target_y))

            diff_to_orbit = target_pos - self.pos
            self.vel = self.vel * 0.72 + diff_to_orbit * 0.28

            # Visualisasi Garis Setir Putih Bersih
            cv2.line(frame, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (255, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(frame, (int(mid_point[0]), int(mid_point[1])), int(max_galaxy_radius), (255, 255, 255), 1, cv2.LINE_AA)

        # E. DEFAULT: AMBIENT FLOW
        else:
            t = time_val * 0.6
            flow_x = np.sin(self.pos[:, 1] * 0.005 + t + self.phases) * 3.5
            flow_y = np.cos(self.pos[:, 0] * 0.005 - t + self.phases) * 3.5
            curl_force = np.column_stack((flow_x, flow_y))
            self.vel = self.vel * 0.94 + curl_force * 0.06

        # Update Integrasi Posisi & Batas Layar
        self.pos += self.vel

        mask_x_low = self.pos[:, 0] < 0
        mask_x_high = self.pos[:, 0] >= w
        self.vel[mask_x_low | mask_x_high, 0] *= -0.8
        self.pos[:, 0] = np.clip(self.pos[:, 0], 0, w - 1)

        mask_y_low = self.pos[:, 1] < 0
        mask_y_high = self.pos[:, 1] >= h
        self.vel[mask_y_low | mask_y_high, 1] *= -0.8
        self.pos[:, 1] = np.clip(self.pos[:, 1], 0, h - 1)

        # Render Partikel Elektrik Cyan & Inti Putih
        particle_color = (255, 240, 50)
        core_color = (255, 255, 255)

        for i in range(self.num_particles):
            px, py = int(self.pos[i, 0]), int(self.pos[i, 1])
            cv2.circle(frame, (px, py), self.sizes[i], particle_color, cv2.FILLED, cv2.LINE_AA)
            cv2.circle(frame, (px, py), 1, core_color, cv2.FILLED, cv2.LINE_AA)

        return frame, status_msg
