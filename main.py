"""
Dynamic Quantum Particle & Multi-Dimensional Spatial Vision System
Pusat Kendali & Orchestrator Sistem Hand-Tracking Real-time 4-Mode.
"""

import cv2
import time

from core import (
    WINDOW_NAME,
    DEFAULT_WIDTH,
    DEFAULT_HEIGHT,
    HandTracker,
    open_camera,
    draw_hud
)
from modes import (
    FingerBridgedLayerSystem,
    DualGestureController,
    DynamicMonoParticleSystem,
    ElementalAvatarSystem,
    BlackHoleSingularitySystem
)

def main():
    cap = open_camera()

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, DEFAULT_WIDTH, DEFAULT_HEIGHT)

    tracker = HandTracker(max_hands=2)
    layer_system = FingerBridgedLayerSystem()
    particle_system = DynamicMonoParticleSystem(num_particles=850, width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT)
    elemental_system = ElementalAvatarSystem(width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT)
    blackhole_system = BlackHoleSingularitySystem(width=DEFAULT_WIDTH, height=DEFAULT_HEIGHT)
    gesture_ctrl = DualGestureController(pinch_threshold=38, cooldown_sec=0.6)
    
    system_modes = [
        ("SPATIAL_FILTER_MODE", "MODE 1: SPATIAL VISION"),
        ("DYNAMIC_PARTICLE_MODE", "MODE 2: DYNAMIC PARTICLES"),
        ("AVATAR_ELEMENTAL_MODE", "MODE 3: AVATAR ELEMENTAL"),
        ("BLACK_HOLE_SINGULARITY_MODE", "MODE 4: BLACK HOLE SINGULARITY")
    ]
    current_mode_idx = 0

    prev_time = 0
    start_time = time.time()
    is_fullscreen = False

    print("=" * 75)
    print(" 🌌 4-MODE MULTI-DIMENSIONAL SPATIAL VISION - READY")
    print("=" * 75)
    print(" • Tekan TAB / 'm' / 'p' : Ganti Mode (Spatial -> Particle -> Avatar -> Black Hole)")
    print(" • Tombol 'f'            : Toggle Fullscreen")
    print(" • Tombol 'q'            : Keluar")
    print("=" * 75)

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        current_time_val = time.time() - start_time
        active_mode_key, active_mode_name = system_modes[current_mode_idx]
        sub_status = ""

        # 1. Tracking Tangan
        frame, hands = tracker.process(frame)

        # 2. Analisis Gestur (K-Heart / Spatial Gestures)
        active_action = gesture_ctrl.update(frame, hands, layer_system, current_time_val, active_mode_key)

        # 3. Eksekusi Mode Aktif
        if active_mode_key == "SPATIAL_FILTER_MODE":
            frame, active_layers = layer_system.process(frame, hands)
            filt_name = layer_system.filter_pool[layer_system.base_filter_idx]
            sub_status = f"FILTER: {filt_name}"
        elif active_mode_key == "DYNAMIC_PARTICLE_MODE":
            frame, particle_status = particle_system.update_and_render(frame, hands, current_time_val)
            sub_status = particle_status
        elif active_mode_key == "AVATAR_ELEMENTAL_MODE":
            frame, elem_status = elemental_system.update_and_render(frame, hands, current_time_val)
            sub_status = elem_status
        elif active_mode_key == "BLACK_HOLE_SINGULARITY_MODE":
            frame, bh_status = blackhole_system.update_and_render(frame, hands, current_time_val)
            sub_status = bh_status

        # 4. Hitung FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time

        # 5. Render HUD (Kiri Atas: FPS, Kanan Atas: Nama Mode)
        draw_hud(frame=frame, fps=fps, mode_name=active_mode_name, sub_info=sub_status)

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
                cv2.resizeWindow(WINDOW_NAME, DEFAULT_WIDTH, DEFAULT_HEIGHT)
        elif key == 9 or key == ord('m') or key == ord('p'): # TAB / 'm' / 'p'
            current_mode_idx = (current_mode_idx + 1) % len(system_modes)
            print(f"[Mode Switch] -> {system_modes[current_mode_idx][1]}")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
