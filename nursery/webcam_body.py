"""Live Multimodal Webcam + Mic + Dashboard Body for ΔP-42 V2."""

from __future__ import annotations

import argparse
import queue
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from nursery.brain_dashboard import BrainDashboardServer
from nursery.dp42_brain import SensoryFrame, SovereignBrain
from nursery.face_memory import FaceMemory


def adapt_frame_brightness(bgr: np.ndarray, prev_gamma: float = 1.0) -> Tuple[np.ndarray, float]:
    """Smoothly boost brightness/gamma in dark scenes and restore 1.0x in bright light."""
    if bgr is None or bgr.size == 0:
        return bgr, prev_gamma
    luma = float(np.mean(bgr))
    if luma < 90.0:
        target_gamma = min(2.35, max(1.0, 95.0 / max(15.0, luma)))
    elif luma >= 100.0:
        target_gamma = 1.0
    else:
        target_gamma = prev_gamma
    gamma = 0.85 * float(prev_gamma) + 0.15 * float(target_gamma)
    if gamma <= 1.04:
        return bgr, gamma
    inv_g = 1.0 / gamma
    lut = np.array([min(255, int(((i / 255.0) ** inv_g) * 255.0)) for i in range(256)], dtype=np.uint8)
    out = cv2.LUT(bgr, lut)
    if luma < 55.0:
        out = cv2.convertScaleAbs(out, alpha=1.08, beta=4)
    return out, gamma


class AudioEar:
    """Sensitive & Accurate Hungarian Microphone Ear (sounddevice + faster-whisper small/base)."""

    def __init__(self, sample_rate: int = 16000, vad_threshold: float = 0.008, mic_gain: float = 2.5) -> None:
        self.sample_rate = int(sample_rate)
        self.vad_threshold = float(vad_threshold)
        self.mic_gain = float(mic_gain)
        self.text_queue: "queue.Queue[str]" = queue.Queue(maxsize=16)
        self.current_rms: float = 0.0
        self.acoustic_event: str = "csend"
        self.muted: bool = False
        self._running = False
        self._stream = None
        self._whisper = None

    def start(self) -> None:
        try:
            import sounddevice as sd  # type: ignore
            from faster_whisper import WhisperModel  # type: ignore

            for m_size in ("small", "base", "tiny"):
                try:
                    self._whisper = WhisperModel(m_size, device="cpu", compute_type="int8")
                    break
                except Exception:
                    continue
            if self._whisper is None:
                return
            self._running = True
            buf: list[np.ndarray] = []
            last_voice = 0.0
            lock = threading.Lock()

            def cb(indata, frames, time_info, status):
                nonlocal last_voice
                if self.muted:
                    return
                mono = np.tanh(indata[:, 0].copy() * self.mic_gain).astype(np.float32)
                rms = float(np.sqrt(np.mean(mono * mono)))
                peak = float(np.max(np.abs(mono)))
                self.current_rms = rms
                if peak >= 0.25:
                    self.acoustic_event = "hirtelen zaj / koppantás"
                elif rms >= 0.03:
                    self.acoustic_event = "élénk beszéd / hang"
                elif rms >= self.vad_threshold:
                    self.acoustic_event = "halk hang / beszéd"
                else:
                    self.acoustic_event = "csend"
                if rms >= self.vad_threshold:
                    with lock:
                        buf.append(mono)
                        last_voice = time.perf_counter()

            def worker():
                nonlocal buf
                while self._running:
                    time.sleep(0.25)
                    with lock:
                        if not buf or (time.perf_counter() - last_voice) < 0.85:
                            continue
                        audio = np.concatenate(buf)
                        buf = []
                    if len(audio) < int(self.sample_rate * 0.4):
                        continue
                    segs, _ = self._whisper.transcribe(
                        audio,
                        language="hu",
                        beam_size=3,
                        vad_filter=True,
                        initial_prompt="Magyar nyelvű párbeszéd a ΔP-42 entitással.",
                    )
                    txt = " ".join(s.text.strip() for s in segs if getattr(s, "no_speech_prob", 0.0) < 0.6).strip()
                    if txt:
                        try:
                            self.text_queue.put_nowait(txt)
                        except queue.Full:
                            pass

            self._stream = sd.InputStream(samplerate=self.sample_rate, channels=1, dtype="float32", callback=cb)
            self._stream.start()
            threading.Thread(target=worker, daemon=True, name="ΔP42-AudioEar").start()
        except Exception:
            self._running = False

    def stop(self) -> None:
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass


class AudioMouth:
    """Non-blocking Hungarian Neural TTS Mouth (edge-tts hu-HU-TamasNeural + pyttsx3 fallback)."""

    def __init__(self, ear: Optional[AudioEar] = None) -> None:
        self.ear = ear
        self._q: "queue.Queue[str]" = queue.Queue(maxsize=4)
        self._running = True
        threading.Thread(target=self._loop, daemon=True, name="ΔP42-AudioMouth").start()

    def speak(self, text: str) -> None:
        clean = text.split("KERESÉS:")[0].split("FEJLESZTÉS:")[0].strip()
        if not clean:
            return
        while self._q.qsize() >= 2:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        try:
            self._q.put_nowait(clean[:260])
        except queue.Full:
            pass

    def _loop(self) -> None:
        import asyncio
        import io
        while self._running:
            try:
                txt = self._q.get(timeout=0.25)
            except queue.Empty:
                continue
            if self.ear is not None:
                self.ear.muted = True
            try:
                import av  # type: ignore
                import edge_tts  # type: ignore
                import sounddevice as sd  # type: ignore

                async def _synth() -> bytes:
                    comm = edge_tts.Communicate(txt, "hu-HU-TamasNeural")
                    chunks = []
                    async for msg in comm.stream():
                        if msg["type"] == "audio":
                            chunks.append(msg["data"])
                    return b"".join(chunks)

                mp3 = asyncio.run(_synth())
                if mp3:
                    container = av.open(io.BytesIO(mp3), format="mp3")
                    frames = [f.to_ndarray().T for f in container.decode(audio=0)]
                    sr = container.streams.audio[0].rate
                    pcm = np.concatenate(frames, axis=0).astype(np.float32)
                    sd.play(pcm, samplerate=sr, blocking=True)
                    continue
            except Exception:
                pass
            try:
                import pyttsx3  # type: ignore
                eng = pyttsx3.init()
                eng.say(txt)
                eng.runAndWait()
            except Exception:
                pass
            finally:
                if self.ear is not None:
                    self.ear.muted = False

    def stop(self) -> None:
        self._running = False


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
    taste_q: "queue.Queue[list]" = queue.Queue(maxsize=8)
    dash = BrainDashboardServer(
        on_say=lambda txt: say_q.put_nowait(txt),
        on_taste=lambda vec: taste_q.put_nowait(vec),
        on_topic=lambda top: say_q.put_nowait(f"Új téma indítása: olvass utána a {top} témának, és mondd el a véleményedet!"),
    )
    port = dash.start()
    print(f"ΔP-42 Live Dashboard: http://127.0.0.1:{port}")

    ear = AudioEar()
    ear.start()
    mouth = AudioMouth(ear=ear)
    last_spoken = ""
    cap = None
    for idx in (camera_index, 0, 1, 2):
        for api in (cv2.CAP_DSHOW, cv2.CAP_ANY):
            c = cv2.VideoCapture(idx, api)
            if c.isOpened():
                ok, test_fr = c.read()
                if ok and test_fr is not None and float(np.mean(test_fr)) > 1.0:
                    cap = c
                    break
            c.release()
        if cap is not None:
            break
    if cap is None:
        cap = cv2.VideoCapture(camera_index)
    prev_gray: Optional[np.ndarray] = None
    prev_gamma: float = 1.0
    face_mem = FaceMemory()
    recognized_person = "nincs"
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml") if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data") else None
    last_faces: list = []
    t0 = time.perf_counter()
    try:
        while True:
            t_tick = time.perf_counter()
            if max_seconds is not None and (t_tick - t0) >= max_seconds:
                break
            ret, bgr = cap.read()
            if not ret:
                bgr = np.zeros((240, 320, 3), dtype=np.uint8)
            else:
                bgr, prev_gamma = adapt_frame_brightness(bgr, prev_gamma)
            vis_48d, prev_gray, motion = encode_visual_48d(bgr, prev_gray)
            if int((t_tick - t0) * 50) % 5 == 0:
                if face_cascade is not None:
                    small_g = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (320, 240))
                    last_faces = list(face_cascade.detectMultiScale(small_g, scaleFactor=1.15, minNeighbors=4, minSize=(24, 24)))
                else:
                    # Fallback YCrCb skin-region detector when CascadeClassifier is absent
                    ycrcb = cv2.cvtColor(cv2.resize(bgr, (320, 240)), cv2.COLOR_BGR2YCrCb)
                    mask = cv2.inRange(ycrcb, np.array([40, 133, 77], dtype=np.uint8), np.array([240, 173, 127], dtype=np.uint8))
                    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    last_faces = [cv2.boundingRect(c) for c in cnts if cv2.contourArea(c) > 900][:3]
                if len(last_faces) > 0 and int((t_tick - t0) * 50) % 25 == 0:
                    fx, fy, fw, fh = last_faces[0]
                    sx, sy = bgr.shape[1] / 320.0, bgr.shape[0] / 240.0
                    crop = bgr[int(fy * sy):int((fy + fh) * sy), int(fx * sx):int((fx + fw) * sx)]
                    recognized_person = face_mem.identify_or_register(crop)
                elif len(last_faces) == 0:
                    recognized_person = "nincs"
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            txt_in = None
            try:
                txt_in = say_q.get_nowait()
            except queue.Empty:
                try:
                    txt_in = ear.text_queue.get_nowait()
                except queue.Empty:
                    pass
            taste_in = [0.0] * 5
            try:
                taste_in = taste_q.get_nowait()
            except queue.Empty:
                pass
            out = brain.step(SensoryFrame(sensory_vec_48d=vis_48d, image_rgb=rgb, text_input=txt_in, taste_profile=taste_in, audio_rms=ear.current_rms * 3000.0, faces_count=len(last_faces), recognized_person=recognized_person))
            if out.latest_thought and out.latest_thought != last_spoken:
                last_spoken = out.latest_thought
                mouth.speak(out.latest_thought)
            draw_bgr = bgr.copy()
            if len(last_faces) > 0:
                sx, sy = bgr.shape[1] / 320.0, bgr.shape[0] / 240.0
                for (fx, fy, fw, fh) in last_faces:
                    cv2.rectangle(draw_bgr, (int(fx * sx), int(fy * sy)), (int((fx + fw) * sx), int((fy + fh) * sy)), (0, 240, 255), 2)
            _, jpg_buf = cv2.imencode(".jpg", draw_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            dash.update_state(
                {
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
                    "active_topic": brain._active_topic,
                    "self_model": brain.self_awareness.get_self_model(),
                    "last_critique": brain.self_critique.last_critique,
                    "causal_links": brain.causal_planner.stats()["causal_links"],
                    "acoustic_event": ear.acoustic_event,
                    "motion": round(motion, 4),
                },
                cam_jpeg=bytes(jpg_buf),
            )
            dt = time.perf_counter() - t_tick
            if dt < 0.02:
                time.sleep(0.02 - dt)
    finally:
        mouth.stop()
        ear.stop()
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
