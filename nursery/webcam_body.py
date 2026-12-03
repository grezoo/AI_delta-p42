"""Live Multimodal Webcam + Mic + Dashboard Body for ΔP-42 V2."""

from __future__ import annotations

import argparse
import queue
import time
from typing import Optional

import cv2
import numpy as np

from nursery.brain_dashboard import BrainDashboardServer
from nursery.dp42_brain import SensoryFrame, SovereignBrain


def encode_visual_48d(bgr: np.ndarray, prev_gray: Optional[np.ndarray]) -> tuple[np.ndarray, np.ndarray, float]:
    gray = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (64, 48))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy) / 255.0
    motion = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))) / 255.0) if prev_gray is not None else 0.0
    pooled = cv2.resize(mag, (8, 6)).flatten()[:48].astype(np.float32)
    return pooled, gray, motion


def run_webcam_loop(camera_index: int = 0, no_vlm: bool = False, max_seconds: Optional[float] = None) -> None:
    brain = SovereignBrain(enable_cortex=True, enable_vlm=not no_vlm)
    say_q: "queue.Queue[str]" = queue.Queue(maxsize=16)
    dash = BrainDashboardServer(on_say=lambda txt: say_q.put_nowait(txt))
    port = dash.start()
    print(f"ΔP-42 Live Dashboard: http://127.0.0.1:{port}")

    cap = cv2.VideoCapture(camera_index)
    prev_gray: Optional[np.ndarray] = None
    t0 = time.perf_counter()
    try:
        while True:
            t_tick = time.perf_counter()
            if max_seconds is not None and (t_tick - t0) >= max_seconds:
                break
            ret, bgr = cap.read()
            if not ret:
                bgr = np.zeros((240, 320, 3), dtype=np.uint8)
            vis_48d, prev_gray, motion = encode_visual_48d(bgr, prev_gray)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            txt_in = None
            try:
                txt_in = say_q.get_nowait()
            except queue.Empty:
                pass
            out = brain.step(SensoryFrame(sensory_vec_48d=vis_48d, image_rgb=rgb, text_input=txt_in))
            dash.update_state({
                "tick": out.tick,
                "theta_deg": out.theta_deg,
                "delta_p": out.delta_p_tension,
                "active_goal": out.active_goal,
                "beta_synesthesia": out.beta_synesthesia,
                "language_temperature": out.language_temperature,
                "cortex_status": out.cortex_status,
                "visual_percept": out.visual_percept,
                "epistemic_query": out.latest_epistemic_query,
                "epistemic_summary": out.latest_epistemic_summary,
                "latest_thought": out.latest_thought,
                "bus_packets": out.bus_packets,
                "dev_requests": out.dev_requests,
                "motion": round(motion, 4),
            })
            dt = time.perf_counter() - t_tick
            if dt < 0.02:
                time.sleep(0.02 - dt)
    finally:
        dash.stop()
        cap.release()
        brain.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--no-vlm", action="store_true")
    p.add_argument("--seconds", type=float, default=None)
    a = p.parse_args()
    run_webcam_loop(camera_index=a.camera, no_vlm=a.no_vlm, max_seconds=a.seconds)
