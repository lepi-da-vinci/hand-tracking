# modes/mode_avatar.py
"""MODE 3: AVATAR ELEMENTAL BENDING
Mencakup pengendalian 4 Elemen Kosmik (Petir ⚡, Api 🔥, Es ❄️, Angin 🌪️)
berdasarkan jumlah jari, serta fusi elemen gabungan saat kedua tangan didekatkan.
"""

import cv2
import numpy as np
import math
import random

class ElementalAvatarSystem:
    """Sistem Pengendalian 4 Elemen Kosmik & Fusi Dua Elemen."""
    def __init__(self, width=1280, height=720):
        self.width = width
        self.height = height
        self.fire_particles = []    # [x, y, vx, vy, life, max_life, size]
        self.spark_particles = []   # [x, y, vx, vy, life, max_life, r, g, b]
        self.ice_particles = []     # [x, y, vx, vy, life, max_life, size]
        self.wind_angle = 0.0
        self.wind_shock_radius = 20.0

    def count_extended_fingers(self, lms):
        """Menghitung jumlah jari yang terentang."""
        wrist = lms[0]
        tips = [8, 12, 16, 20]
        pips = [6, 10, 14, 18]
        extended = 0
        for tip, pip in zip(tips, pips):
            d_tip = math.hypot(lms[tip][0] - wrist[0], lms[tip][1] - wrist[1])
            d_pip = math.hypot(lms[pip][0] - wrist[0], lms[pip][1] - wrist[1])
            if d_tip > d_pip * 1.15:
                extended += 1
        return extended

    def get_element_by_fingers(self, finger_count):
        if finger_count == 1:
            return "LIGHTNING", "PETIR (CHIDORI) ⚡", (255, 245, 100)
        elif finger_count == 2:
            return "FIRE", "API (INFERNO) 🔥", (0, 140, 255)
        elif finger_count == 3:
            return "ICE", "ES (CRYOMANCY) ❄️", (255, 235, 180)
        else: # 0, 4, 5
            return "WIND", "ANGIN (RASENSHURIKEN) 🌪️", (240, 255, 230)

    def generate_lightning_branch(self, pt1, pt2, depth=4, displacement=24):
        """Menghasilkan sambaran petir fraktal bercabang."""
        if depth == 0:
            return [pt1, pt2]
        mid_x = (pt1[0] + pt2[0]) / 2 + random.uniform(-displacement, displacement)
        mid_y = (pt1[1] + pt2[1]) / 2 + random.uniform(-displacement, displacement)
        mid = (int(mid_x), int(mid_y))
        left = self.generate_lightning_branch(pt1, mid, depth - 1, displacement * 0.6)
        right = self.generate_lightning_branch(mid, pt2, depth - 1, displacement * 0.6)
        return left[:-1] + right

    def render_lightning(self, frame, center, lms, time_val):
        index_tip = lms[8]
        # Sambaran petir dari pusat telapak ke telunjuk
        branch1 = self.generate_lightning_branch(center, index_tip, depth=4, displacement=22)
        for j in range(len(branch1) - 1):
            cv2.line(frame, branch1[j], branch1[j+1], (255, 255, 200), 3, cv2.LINE_AA)
            cv2.line(frame, branch1[j], branch1[j+1], (255, 255, 255), 1, cv2.LINE_AA)

        # Sambaran petir liar ke udara di sekitar jari
        for _ in range(3):
            angle = random.uniform(0, 2 * np.pi)
            reach = random.uniform(50, 140)
            target = (int(index_tip[0] + reach * math.cos(angle)), int(index_tip[1] + reach * math.sin(angle)))
            wild_branch = self.generate_lightning_branch(index_tip, target, depth=3, displacement=18)
            for j in range(len(wild_branch) - 1):
                cv2.line(frame, wild_branch[j], wild_branch[j+1], (255, 230, 80), 2, cv2.LINE_AA)
                cv2.line(frame, wild_branch[j], wild_branch[j+1], (255, 255, 255), 1, cv2.LINE_AA)

        # Spawn spark particles
        for _ in range(6):
            sp_angle = random.uniform(0, 2 * np.pi)
            sp_spd = random.uniform(4, 12)
            self.spark_particles.append([
                index_tip[0], index_tip[1],
                sp_spd * math.cos(sp_angle), sp_spd * math.sin(sp_angle),
                1.0, 1.0,
                255, random.randint(220, 255), random.randint(100, 255)
            ])

        cv2.circle(frame, index_tip, 12, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)
        cv2.circle(frame, index_tip, 22, (255, 240, 120), 2, cv2.LINE_AA)

    def render_fire(self, frame, center, lms, time_val):
        index_tip = lms[8]
        middle_tip = lms[12]
        fire_center = ((index_tip[0] + middle_tip[0]) // 2, (index_tip[1] + middle_tip[1]) // 2)

        # Spawn fire particles with buoyant upward velocity
        for _ in range(12):
            ang = random.uniform(0, 2 * np.pi)
            spd = random.uniform(1.5, 6.0)
            self.fire_particles.append([
                fire_center[0] + random.uniform(-12, 12),
                fire_center[1] + random.uniform(-12, 12),
                spd * math.cos(ang),
                spd * math.sin(ang) - random.uniform(3.5, 7.5), # Upward thermal buoyancy
                1.0, 1.0,
                random.uniform(14, 28)
            ])

        # Core flame glow
        cv2.circle(frame, fire_center, 18, (0, 220, 255), cv2.FILLED, cv2.LINE_AA)
        cv2.circle(frame, fire_center, 10, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)

    def render_ice(self, frame, center, lms, time_val):
        # Procedural 6-point Snowflake Crystal Spines
        num_arms = 6
        crystal_radius = 75 + 10 * math.sin(time_val * 4.0)
        for a in range(num_arms):
            arm_angle = a * (np.pi / 3.0) + time_val * 0.5
            p_end = (int(center[0] + crystal_radius * math.cos(arm_angle)),
                     int(center[1] + crystal_radius * math.sin(arm_angle)))
            cv2.line(frame, center, p_end, (255, 245, 200), 2, cv2.LINE_AA)

            # Sub-branches
            for frac in [0.4, 0.7]:
                sub_root = (int(center[0] + crystal_radius * frac * math.cos(arm_angle)),
                            int(center[1] + crystal_radius * frac * math.sin(arm_angle)))
                for side in [-1, 1]:
                    sub_ang = arm_angle + side * (np.pi / 4.0)
                    sub_len = 16
                    sub_end = (int(sub_root[0] + sub_len * math.cos(sub_ang)),
                               int(sub_root[1] + sub_len * math.sin(sub_ang)))
                    cv2.line(frame, sub_root, sub_end, (255, 220, 150), 2, cv2.LINE_AA)

        # Frost mist particles
        for _ in range(4):
            ang = random.uniform(0, 2 * np.pi)
            spd = random.uniform(1.0, 3.5)
            self.ice_particles.append([
                center[0] + random.uniform(-40, 40),
                center[1] + random.uniform(-40, 40),
                spd * math.cos(ang),
                spd * math.sin(ang) + random.uniform(0.5, 2.0), # Gentle falling cold mist
                1.0, 1.0,
                random.uniform(3, 7)
            ])

        cv2.circle(frame, center, 8, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)

    def render_wind(self, frame, center, lms, time_val):
        self.wind_angle += 0.35
        # 4-Blade Aerodynamic Rasenshuriken Vortex
        num_blades = 4
        blade_length = 95.0
        for b in range(num_blades):
            b_angle = self.wind_angle + b * (np.pi / 2.0)
            pts_blade = []
            for step in range(8):
                t_ratio = step / 7.0
                r_dist = blade_length * t_ratio
                curved_angle = b_angle + t_ratio * 1.1
                px = int(center[0] + r_dist * math.cos(curved_angle))
                py = int(center[1] + r_dist * math.sin(curved_angle))
                pts_blade.append((px, py))
            for k in range(len(pts_blade) - 1):
                cv2.line(frame, pts_blade[k], pts_blade[k+1], (255, 255, 255), 2, cv2.LINE_AA)

        # Pulsating pressure shockwave rings
        self.wind_shock_radius = 20.0 + (self.wind_shock_radius + 4.0) % 90.0
        cv2.circle(frame, center, int(self.wind_shock_radius), (240, 255, 220), 2, cv2.LINE_AA)
        cv2.circle(frame, center, int(self.wind_shock_radius * 0.6), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(frame, center, 14, (255, 255, 255), cv2.FILLED, cv2.LINE_AA)

    def update_and_render(self, frame, hands_data, time_val):
        h, w, _ = frame.shape
        element_status = "MENUNGGU GESTUR TANGAN..."

        # Update and draw fire particles
        alive_fire = []
        for p in self.fire_particles:
            p[0] += p[2]
            p[1] += p[3]
            p[4] -= 0.045
            if p[4] > 0:
                life_ratio = p[4] / p[5]
                if life_ratio > 0.7:
                    color = (255, 255, 255)
                elif life_ratio > 0.4:
                    color = (0, int(200 * life_ratio + 55), 255)
                elif life_ratio > 0.2:
                    color = (0, 80, int(255 * life_ratio))
                else:
                    color = (60, 60, 60)
                cur_size = max(1, int(p[6] * life_ratio))
                cv2.circle(frame, (int(p[0]), int(p[1])), cur_size, color, cv2.FILLED, cv2.LINE_AA)
                alive_fire.append(p)
        self.fire_particles = alive_fire

        # Update and draw spark particles
        alive_sparks = []
        for sp in self.spark_particles:
            sp[0] += sp[2]
            sp[1] += sp[3]
            sp[4] -= 0.06
            if sp[4] > 0:
                cv2.circle(frame, (int(sp[0]), int(sp[1])), 2, (sp[6], sp[7], sp[8]), cv2.FILLED, cv2.LINE_AA)
                alive_sparks.append(sp)
        self.spark_particles = alive_sparks

        # Update and draw ice particles
        alive_ice = []
        for ic in self.ice_particles:
            ic[0] += ic[2]
            ic[1] += ic[3]
            ic[4] -= 0.035
            if ic[4] > 0:
                life_ratio = ic[4] / ic[5]
                alpha_size = max(1, int(ic[6] * life_ratio))
                cv2.circle(frame, (int(ic[0]), int(ic[1])), alpha_size, (255, 240, 200), cv2.FILLED, cv2.LINE_AA)
                alive_ice.append(ic)
        self.ice_particles = alive_ice

        if not hands_data:
            return frame, element_status

        hand_elements = []
        hand_centers = []

        for hand in hands_data:
            lms = hand["landmarks"]
            palm_center = lms[9]
            hand_centers.append(palm_center)

            fingers = self.count_extended_fingers(lms)
            elem_code, elem_name, elem_col = self.get_element_by_fingers(fingers)
            hand_elements.append((elem_code, elem_name, elem_col, palm_center, lms))

            if elem_code == "LIGHTNING":
                self.render_lightning(frame, palm_center, lms, time_val)
            elif elem_code == "FIRE":
                self.render_fire(frame, palm_center, lms, time_val)
            elif elem_code == "ICE":
                self.render_ice(frame, palm_center, lms, time_val)
            elif elem_code == "WIND":
                self.render_wind(frame, palm_center, lms, time_val)

        # Check Elemental Fusion if 2 hands are close
        if len(hand_elements) >= 2:
            p1 = hand_elements[0][3]
            p2 = hand_elements[1][3]
            dist_hands = math.hypot(p2[0] - p1[0], p2[1] - p1[1])

            code1 = hand_elements[0][0]
            code2 = hand_elements[1][0]

            if dist_hands < 180:
                mid_x = (p1[0] + p2[0]) // 2
                mid_y = (p1[1] + p2[1]) // 2

                # Connecting plasma energy arc
                cv2.line(frame, p1, p2, (255, 255, 255), 4, cv2.LINE_AA)
                cv2.line(frame, p1, p2, (255, 200, 50), 2, cv2.LINE_AA)
                cv2.circle(frame, (mid_x, mid_y), int(35 + 10 * math.sin(time_val * 8.0)), (255, 255, 255), 3, cv2.LINE_AA)

                codes = {code1, code2}
                if codes == {"FIRE", "WIND"}:
                    element_status = "🔥🌪️ ELEMENTAL FUSION: FIRE TORNADO!"
                elif codes == {"LIGHTNING", "FIRE"}:
                    element_status = "⚡🔥 ELEMENTAL FUSION: PLASMA OVERLOAD!"
                elif codes == {"FIRE", "ICE"}:
                    element_status = "🔥❄️ ELEMENTAL FUSION: THERMAL STEAM BURST!"
                elif codes == {"LIGHTNING", "WIND"}:
                    element_status = "⚡🌪️ ELEMENTAL FUSION: THUNDER HURRICANE!"
                else:
                    element_status = f"💥 ELEMENTAL RESONANCE: {code1} + {code2}!"
            else:
                element_status = f"L: {hand_elements[0][1]} | R: {hand_elements[1][1]}"
        elif len(hand_elements) == 1:
            element_status = f"ELEMEN: {hand_elements[0][1]}"

        return frame, element_status
