# modes/mode_blackhole.py
"""MODE 4: BLACK HOLE SINGULARITY
Mencakup simulasi lubang hitam relativistik, distorsi optik ruang-waktu (Gravitational Lensing & Einstein Ring),
piringan akresi gas Doppler beaming, semburan jet relativistik, dan ledakan radiasi Hawking.
"""

import cv2
import numpy as np
import math
import random

class BlackHoleSingularitySystem:
    """Sistem Simulasi Lubang Hitam Relativistik & Distorsi Ruang-Waktu."""
    def __init__(self, width=1280, height=720, num_particles=420):
        self.width = width
        self.height = height
        self.num_particles = num_particles
        
        # Pre-alokasi partikel piringan akresi
        self.radii = np.random.uniform(38.0, 230.0, num_particles)
        self.angles = np.random.uniform(0, 2 * np.pi, num_particles)
        self.speeds = np.sqrt(420.0 / np.maximum(self.radii, 25.0)) * 0.12
        self.z_offsets = np.random.normal(0, 6.0, num_particles)

        # Partikel ledakan radiasi Hawking
        self.burst_particles = [] # [x, y, vx, vy, life, max_life, r, g, b]
        self.prev_fist_state = False

    def is_fist(self, lms):
        """Mendeteksi kepalan tangan untuk kompresi singularitas."""
        wrist = lms[0]
        folded = 0
        for tip, pip in zip([8, 12, 16, 20], [6, 10, 14, 18]):
            if math.hypot(lms[tip][0] - wrist[0], lms[tip][1] - wrist[1]) < math.hypot(lms[pip][0] - wrist[0], lms[pip][1] - wrist[1]) * 1.1:
                folded += 1
        return folded >= 3

    def trigger_hawking_burst(self, cx, cy):
        """Memicu ledakan partikel radiasi Hawking kosmik ke segala arah."""
        for _ in range(160):
            ang = random.uniform(0, 2 * np.pi)
            spd = random.uniform(8.0, 28.0)
            self.burst_particles.append([
                cx, cy,
                spd * math.cos(ang), spd * math.sin(ang),
                1.0, 1.0,
                255, random.randint(220, 255), random.randint(180, 255)
            ])

    def apply_gravitational_lensing(self, frame, cx, cy, radius=110, schwarzchild_r=26):
        """Membelokkan ruang-waktu optik kamera (Einstein Ring Remap) di sekitar singularitas."""
        h, w, _ = frame.shape
        x1, y1 = max(0, cx - radius), max(0, cy - radius)
        x2, y2 = min(w, cx + radius), min(h, cy + radius)

        if x2 - x1 > 20 and y2 - y1 > 20:
            roi = frame[y1:y2, x1:x2]
            rh, rw, _ = roi.shape
            grid_y, grid_x = np.mgrid[0:rh, 0:rw]
            rel_x = grid_x - (cx - x1)
            rel_y = grid_y - (cy - y1)
            dist = np.sqrt(rel_x**2 + rel_y**2) + 1e-3

            # Faktor defleksi lensa gravitasi Einstein
            factor = np.where(dist < schwarzchild_r, 0.0, 1.0 + (schwarzchild_r * 15.0) / (dist * dist + 40.0))
            map_x = np.clip((cx - x1) + rel_x * factor, 0, rw - 1).astype(np.float32)
            map_y = np.clip((cy - y1) + rel_y * factor, 0, rh - 1).astype(np.float32)

            warped_roi = cv2.remap(roi, map_x, map_y, cv2.INTER_LINEAR)
            frame[y1:y2, x1:x2] = warped_roi

    def update_and_render(self, frame, hands_data, time_val):
        h, w, _ = frame.shape
        status_msg = "STABIL: EVENT HORIZON AKTIF"

        # Update burst particles
        alive_burst = []
        for bp in self.burst_particles:
            bp[0] += bp[2]
            bp[1] += bp[3]
            bp[4] -= 0.035
            if bp[4] > 0:
                cv2.circle(frame, (int(bp[0]), int(bp[1])), 2, (bp[6], bp[7], bp[8]), cv2.FILLED, cv2.LINE_AA)
                alive_burst.append(bp)
        self.burst_particles = alive_burst

        centers = []
        is_fist_active = False

        if hands_data:
            for hand in hands_data:
                lms = hand["landmarks"]
                centers.append(lms[9])
                if self.is_fist(lms):
                    is_fist_active = True
        else:
            # Default center orbit jika belum ada tangan
            centers.append((w // 2, h // 2))

        # Check Hawking burst trigger on fist release
        if self.prev_fist_state and not is_fist_active and centers:
            self.trigger_hawking_burst(centers[0][0], centers[0][1])
            status_msg = "💥 HAWKING RADIATION SUPERNOVA BURST!"
        self.prev_fist_state = is_fist_active

        tilt = 0.38 # Sudut kemiringan piringan akresi
        speed_mult = 2.5 if is_fist_active else 1.0
        self.angles += self.speeds * speed_mult

        for (cx, cy) in centers:
            # 1. Distorsi Lensing Ruang-Waktu
            schwarz_r = 18 if is_fist_active else 28
            self.apply_gravitational_lensing(frame, cx, cy, radius=120, schwarzchild_r=schwarz_r)

            # 2. Relativistic Polar Jets
            jet_length = 160
            for dir_y in [-1, 1]:
                p_jet_end = (cx, int(cy + dir_y * jet_length))
                cv2.line(frame, (cx, cy), p_jet_end, (255, 255, 255), 3, cv2.LINE_AA)
                cv2.line(frame, (cx, cy), p_jet_end, (255, 200, 80), 1, cv2.LINE_AA)

            # 3. Accretion Disk Particles with Doppler Beaming
            for i in range(self.num_particles):
                r = self.radii[i]
                th = self.angles[i]
                z = self.z_offsets[i]

                px = int(cx + r * math.cos(th))
                py = int(cy + r * math.sin(th) * math.cos(tilt) + z * math.sin(tilt))

                if 0 <= px < w and 0 <= py < h:
                    # Doppler Beaming: Sisi mendekat putih-emas, sisi menjauh amber-oranye
                    if math.cos(th) > 0:
                        p_color = (255, 250, 220)
                        p_size = 2
                    else:
                        p_color = (40, 120, 245)
                        p_size = 1
                    cv2.circle(frame, (px, py), p_size, p_color, cv2.FILLED, cv2.LINE_AA)

            # 4. Photon Sphere Glow & Event Horizon Black Void
            cv2.circle(frame, (cx, cy), int(schwarz_r * 1.35), (255, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(frame, (cx, cy), schwarz_r, (0, 0, 0), cv2.FILLED, cv2.LINE_AA)

        # Binary Black Holes Interaction
        if len(centers) >= 2:
            p1, p2 = centers[0], centers[1]
            dist_bbh = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            # Gravitational wave ripples
            for ring_k in range(3):
                ring_r = int((dist_bbh * 0.4) + (time_val * 45.0 + ring_k * 25.0) % 90.0)
                mid_bbh = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
                cv2.circle(frame, mid_bbh, ring_r, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.line(frame, p1, p2, (255, 240, 150), 1, cv2.LINE_AA)
            status_msg = "🌌 BINARY BLACK HOLES: LIGO GRAVITATIONAL WAVES"

        return frame, status_msg
