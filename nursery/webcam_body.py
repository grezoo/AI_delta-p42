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
from nursery.audit_checklist import AuditChecklistV1
from nursery.curriculum import CurriculumGradebook
from nursery.dp42_brain import SensoryFrame, SovereignBrain
from nursery.face_memory import FaceMemory


def _read_teacher_replies(brain: Any = None) -> list[str]:
    """Collect latest live Antigravity + Gemini/Groq teacher replies (no stale cache)."""
    import json
    from pathlib import Path

    out: list[str] = []
    ag_path = Path(".ai_bridge/p42_antigravity_replies.jsonl")
    if ag_path.exists():
        try:
            for line in ag_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-3:]:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                txt = str(obj.get("reply") or "").strip()
                if txt:
                    out.append(f"[ANTIGRAVITY] {txt[:320]}")
        except Exception:
            pass
    if brain is not None:
        live = getattr(brain, "_live_teacher_replies", None) or []
        out.extend(str(x) for x in live[-3:] if x)
    return out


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


def _enqueue_bounded(q: "queue.Queue", item: object) -> None:
    """Thread-safe bounded enqueue that drops oldest instead of raising queue.Full."""
    if q.full():
        try:
            q.get_nowait()
        except queue.Empty:
            pass
    try:
        q.put_nowait(item)
    except queue.Full:
        pass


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
        self._noise_mu: float = float(vad_threshold) * 0.5
        self._noise_sigma: float = float(vad_threshold) * 0.25

    def start(self) -> None:
        try:
            import sounddevice as sd  # type: ignore
            from faster_whisper import WhisperModel  # type: ignore

            for m_size in ("small", "base", "tiny"):
                try:
                    self._whisper = WhisperModel(m_size, device="cpu", compute_type="int8", cpu_threads=2)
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
                    self.current_rms = 0.0
                    self.acoustic_event = "csend"
                    return
                mono = np.tanh(indata[:, 0].copy() * self.mic_gain).astype(np.float32)
                rms = float(np.sqrt(np.mean(mono * mono)))
                peak = float(np.max(np.abs(mono)))
                self.current_rms = rms
                # Olivocochlear efferent adaptive noise-floor tracking
                adaptive_vad = max(self.vad_threshold * 0.5, self._noise_mu + 3.0 * self._noise_sigma)
                if rms < adaptive_vad:
                    self._noise_mu = 0.96 * self._noise_mu + 0.04 * rms
                    self._noise_sigma = 0.96 * self._noise_sigma + 0.04 * max(0.001, abs(rms - self._noise_mu))
                if peak >= max(0.20, adaptive_vad * 8.0):
                    self.acoustic_event = "hirtelen zaj / koppantás"
                elif rms >= adaptive_vad * 2.5:
                    self.acoustic_event = "élénk beszéd / hang"
                elif rms >= adaptive_vad:
                    self.acoustic_event = "halk hang / beszéd"
                else:
                    self.acoustic_event = "csend"
                if rms >= adaptive_vad:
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
                        _enqueue_bounded(self.text_queue, txt)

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
        clean = (
            text.split("KERESÉS:")[0]
            .split("FEJLESZTÉS:")[0]
            .split("ESZKÖZ:")[0]
            .split("Keressünk:")[0]
            .replace("**", "")
            .replace("__", "")
            .replace("`", "")
            .strip()
        )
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
                self.ear.current_rms = 0.0
                self.ear.acoustic_event = "csend"
            try:
                spoke = False
                for _attempt in range(2):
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

                        mp3 = asyncio.run(asyncio.wait_for(_synth(), timeout=14.0))
                        if mp3:
                            container = av.open(io.BytesIO(mp3), format="mp3")
                            frames = [f.to_ndarray().T for f in container.decode(audio=0)]
                            sr = container.streams.audio[0].rate
                            pcm = np.concatenate(frames, axis=0).astype(np.float32)
                            sd.play(pcm, samplerate=sr, blocking=True)
                            spoke = True
                            break
                    except Exception:
                        time.sleep(0.25)
                if not spoke:
                    try:
                        import pyttsx3  # type: ignore
                        eng = pyttsx3.init()
                        hu_voice_id = None
                        for v in eng.getProperty("voices") or []:
                            vid = f"{getattr(v, 'id', '')} {getattr(v, 'name', '')} {getattr(v, 'languages', '')}".lower()
                            if "hu" in vid and ("hu-hu" in vid or "hu_hu" in vid or "hungar" in vid or "szabolcs" in vid):
                                hu_voice_id = v.id
                                break
                        if hu_voice_id:
                            eng.setProperty("voice", hu_voice_id)
                            eng.say(txt)
                            eng.runAndWait()
                    except Exception:
                        pass
            finally:
                if self.ear is not None:
                    time.sleep(0.35)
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
    face_mem = FaceMemory()
    say_q: "queue.Queue[str]" = queue.Queue(maxsize=16)
    taste_q: "queue.Queue[list]" = queue.Queue(maxsize=8)
    cam_state_ref: Dict[str, Any] = {}

    def _rename_face_hook(old_label: str, new_name: str) -> Optional[str]:
        renamed = face_mem.rename_person(old_label, new_name)
        if renamed and cam_state_ref:
            cam_state_ref["recognized_person"] = renamed
        return renamed

    brain = SovereignBrain(
        enable_cortex=True,
        enable_vlm=not no_vlm,
        enable_external_advisors=True,
        face_rename_fn=_rename_face_hook,
        face_emotion_fn=face_mem.record_emotion,
    )
    if hasattr(brain, "teacher_exam"):
        brain.teacher_exam.audit_provider = lambda: getattr(brain, "_last_audit_res", {})
    brain.mission_engine.seed_default_user_missions()

    def _on_topic(top: str) -> None:
        brain.set_active_topic(top, explicit=True)
        _enqueue_bounded(say_q, f"Új téma indítása: olvass utána a {top} témának, és mondd el a véleményedet!")

    def _on_mission(data: Dict[str, Any]) -> None:
        title = str(data.get("title", "")).strip()
        if not title:
            return
        mid = str(data.get("mission_id") or f"user_{int(time.time())}")
        queries = [str(q) for q in (data.get("queries") or [title]) if str(q).strip()]
        obj = str(data.get("objective") or title)
        sk = str(data.get("skill_goal") or "")
        brain.mission_engine.add_mission(mid, title, queries, obj, skill_goal=sk)

    dash = BrainDashboardServer(
        on_say=lambda txt: _enqueue_bounded(say_q, txt),
        on_taste=lambda vec: _enqueue_bounded(taste_q, vec),
        on_topic=_on_topic,
        on_mission=_on_mission,
        on_copilot_message=lambda sess, msg: brain.respond_to_bridge(msg, session=sess, mode="message"),
        on_copilot_challenge=lambda sess, ch: brain.respond_to_bridge(ch, session=sess, mode="challenge"),
        on_run_exam=lambda: brain.teacher_exam.run_exam(),
        on_mcw1_backlog=lambda it: brain.v3_pipeline.backlog.add_item(**it),
        on_run_curriculum=lambda: brain.autonomous_curriculum.run_step(sandbox=brain.skill_sandbox),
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
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml") if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data") else None

    zero_bgr = np.zeros((240, 320, 3), dtype=np.uint8)
    cam_state = {
        "bgr": zero_bgr,
        "rgb": cv2.cvtColor(zero_bgr, cv2.COLOR_BGR2RGB),
        "vis_48d": np.zeros(48, dtype=np.float32),
        "motion": 0.0,
        "faces": [],
        "recognized_person": "nincs",
    }
    cam_state_ref.update(cam_state)
    cam_running = True

    def _camera_worker() -> None:
        prev_gray: Optional[np.ndarray] = None
        prev_gamma: float = 1.0
        last_faces: list = []
        rec_person = "nincs"
        frame_i = 0
        while cam_running:
            ret, bgr = cap.read()
            if not ret:
                bgr = zero_bgr
                time.sleep(0.03)
            else:
                bgr, prev_gamma = adapt_frame_brightness(bgr, prev_gamma)
            vis_48d, prev_gray, motion = encode_visual_48d(bgr, prev_gray)
            frame_i += 1
            if frame_i % 3 == 0:
                if face_cascade is not None:
                    small_g = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (320, 240))
                    last_faces = list(face_cascade.detectMultiScale(small_g, scaleFactor=1.15, minNeighbors=4, minSize=(24, 24)))
                else:
                    ycrcb = cv2.cvtColor(cv2.resize(bgr, (320, 240)), cv2.COLOR_BGR2YCrCb)
                    mask = cv2.inRange(ycrcb, np.array([40, 133, 77], dtype=np.uint8), np.array([240, 173, 127], dtype=np.uint8))
                    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    last_faces = [cv2.boundingRect(c) for c in cnts if cv2.contourArea(c) > 900][:3]
                if len(last_faces) > 0 and frame_i % 15 == 0:
                    fx, fy, fw, fh = last_faces[0]
                    sx, sy = bgr.shape[1] / 320.0, bgr.shape[0] / 240.0
                    crop = bgr[int(fy * sy):int((fy + fh) * sy), int(fx * sx):int((fx + fw) * sx)]
                    rec_person = face_mem.identify_or_register(crop)
                elif len(last_faces) == 0:
                    rec_person = "nincs"
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            cam_state.update({
                "bgr": bgr,
                "rgb": rgb,
                "vis_48d": vis_48d,
                "motion": motion,
                "faces": list(last_faces),
                "recognized_person": rec_person,
            })

    cam_thread = threading.Thread(target=_camera_worker, daemon=True, name="ΔP42-CameraCapture")
    cam_thread.start()

    t0 = time.perf_counter()
    next_deadline = t0
    last_jpg_ts = 0.0
    try:
        while True:
            t_tick = time.perf_counter()
            if max_seconds is not None and (t_tick - t0) >= max_seconds:
                break
            snap_cam = dict(cam_state)
            bgr = snap_cam["bgr"]
            rgb = snap_cam["rgb"]
            vis_48d = snap_cam["vis_48d"]
            motion = float(snap_cam["motion"])
            last_faces = snap_cam["faces"]
            recognized_person = str(snap_cam["recognized_person"])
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
            jpg_bytes: Optional[bytes] = None
            if (t_tick - last_jpg_ts) >= 0.08:
                last_jpg_ts = t_tick
                draw_bgr = bgr.copy()
                if len(last_faces) > 0:
                    sx, sy = bgr.shape[1] / 320.0, bgr.shape[0] / 240.0
                    for (fx, fy, fw, fh) in last_faces:
                        cv2.rectangle(draw_bgr, (int(fx * sx), int(fy * sy)), (int((fx + fw) * sx), int((fy + fh) * sy)), (0, 240, 255), 2)
                _, jpg_buf = cv2.imencode(".jpg", draw_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                jpg_bytes = bytes(jpg_buf)
            state_payload = {
                    "tick": out.tick,
                    "theta_deg": out.theta_deg,
                    "delta_p": out.delta_p_tension,
                    "active_goal": out.active_goal,
                    "beta_synesthesia": out.beta_synesthesia,
                    "language_temperature": out.language_temperature,
                    "cortex_status": out.cortex_status,
                    "visual_percept": out.visual_percept,
                    "faces_count": len(last_faces),
                    "recognized_person": recognized_person,
                    "reflex_trigger": getattr(brain, "_last_reflex_trigger", ""),
                    "vlm_ms": round(getattr(brain, "_last_vlm_latency_ms", 0.0), 1),
                    "epistemic_query": out.latest_epistemic_query,
                    "epistemic_summary": out.latest_epistemic_summary,
                    "latest_thought": out.latest_thought,
                    "bus_packets": out.bus_packets,
                    "dev_requests": (
                        list(out.dev_requests)
                        if out.dev_requests
                        else [
                            f"[{it.get('component','SELF_MODEL')}] {it.get('problem','')} -> {it.get('proposal','')}"
                            for it in ((brain.v3_pipeline.backlog.summary().get("top_open") or []) if hasattr(brain, "v3_pipeline") else [])
                        ]
                    ),
                    "teacher_replies": _read_teacher_replies(brain),
                    "active_topic": getattr(brain, "_active_topic", ""),
                    "self_model": brain.self_awareness.get_self_model(),
                    "last_critique": brain.self_critique.last_critique,
                    "causal_links": brain.causal_planner.stats()["causal_links"],
                    "working_memory": brain.working_memory.snapshot() if hasattr(brain, "working_memory") else {},
                    "identity": brain.identity_tracker.snapshot() if hasattr(brain, "identity_tracker") else {},
                    "skills": brain.skill_registry.snapshot() if hasattr(brain, "skill_registry") else {},
                    "reflection": (
                        lambda base_r, v3_s, exp_s: {
                            **base_r,
                            "identified_problem": (
                                (v3_s.get("last_cycle") or {}).get("plan", {}).get("reason")
                                or ((v3_s.get("backlog") or {}).get("top_open") or [{}])[0].get("problem")
                                or exp_s.get("current_self_gap", "önértékelési hurok inicializálása")
                            ),
                            "hypothesis": (
                                (v3_s.get("last_cycle") or {}).get("plan", {}).get("proposal")
                                or ((v3_s.get("backlog") or {}).get("top_open") or [{}])[0].get("proposal")
                                or exp_s.get("current_approach", "világmodell -> hipotézis -> kísérlet")
                            ),
                            "experiment": f"{exp_s.get('stage', 'STANDARD_COGNITIVE')} v{exp_s.get('best_version', 0)} ({round(float(exp_s.get('best_score', 0.0))*100)}%)",
                            "confidence": round(float(exp_s.get("best_score", 0.0)) or 0.72, 2),
                        }
                    )(
                        brain.self_reflection.snapshot() if hasattr(brain, "self_reflection") else {},
                        brain.v3_pipeline.get_summary() if hasattr(brain, "v3_pipeline") else {},
                        brain.experiment_lab.get_summary() if hasattr(brain, "experiment_lab") else {},
                    ),
                    "self_policy": brain.self_policy.snapshot() if hasattr(brain, "self_policy") else {},
                    "decision_weights": brain.decision_weights.snapshot() if hasattr(brain, "decision_weights") else {},
                    "missions": brain.mission_engine.snapshot() if hasattr(brain, "mission_engine") else {},
                    "evolution_diagnostics": {
                        "blocker": getattr(brain, "_last_evolution_blocker", "none"),
                        "last_skill_attempt": getattr(brain, "_last_skill_attempt", ""),
                        "last_skill_result": getattr(brain, "_last_skill_result", ""),
                        "cognitive_health": round(brain._compute_cognitive_health_score(), 2) if hasattr(brain, "_compute_cognitive_health_score") else 0.0,
                        "inference_trace": getattr(brain, "_last_inference_trace", {}),
                    },
                    "curriculum": (
                        {**brain.curriculum.summary(), "schedule": brain.school_schedule.snapshot()}
                        if hasattr(brain, "curriculum") and hasattr(brain, "school_schedule")
                        else CurriculumGradebook().summary()
                    ),
                    "homeostasis": brain.homeostasis.snapshot() if hasattr(brain, "homeostasis") else {},
                    "experiment_lab": brain.experiment_lab.get_summary() if hasattr(brain, "experiment_lab") else {},
                    "teacher_exam": brain.teacher_exam.get_summary() if hasattr(brain, "teacher_exam") else {},
                    "v3_improvement": brain.v3_pipeline.get_summary() if hasattr(brain, "v3_pipeline") else {},
                    "v4_lifecycle": brain.v4_lifecycle.get_summary() if hasattr(brain, "v4_lifecycle") else {},
                    "curiosity": brain.curiosity_engine.get_summary() if hasattr(brain, "curiosity_engine") else {},
                    "autonomous_curriculum": brain.autonomous_curriculum.get_summary() if hasattr(brain, "autonomous_curriculum") else {},
                    "safety_blocked": brain.amygdala_gate.is_blocked() if hasattr(brain, "amygdala_gate") else False,
                    "hybrid_memory": {
                        "semantic": brain.semantic_store.count() if hasattr(brain, "semantic_store") else 0,
                        "episodic": brain.episodic_store.count() if hasattr(brain, "episodic_store") else 0,
                    },
                    "sensory_pred_error": out.sensory_pred_error,
                    "td_error": out.td_error,
                    "thalamus_delta": out.thalamus_delta,
                    "g_agc": out.g_agc,
                    "maslow_v": out.maslow_v,
                    "selected_action_name": out.selected_action_name,
                    "acoustic_event": ear.acoustic_event,
                    "motion": round(motion, 4),
                    "learning_first": {
                        "repair_mode": getattr(brain, "_repair_mode", False),
                        "research_allowed": getattr(brain, "_research_allowed", True),
                        "audit_pass_ratio": getattr(brain, "_audit_pass_ratio", 1.0),
                        "audit_score": int(round(getattr(brain, "_audit_pass_ratio", 1.0) * 100)),
                        "learning_debt": getattr(brain, "_learning_debt", 0),
                        "new_topic_allowed": getattr(brain, "_new_topic_allowed", True),
                        "research_dead_end": getattr(brain, "_research_dead_end", False),
                        "research_roi_tail": list(getattr(brain, "_research_roi_history", []))[-3:],
                        "research_calls_count": getattr(brain, "_research_calls_count", 0),
                        "blocked_research_count": getattr(brain, "_blocked_research_count", 0),
                        "current_task": getattr(brain, "_active_topic", ""),
                        "bottleneck": getattr(brain, "_repair_bottleneck", "none"),
                    },
                }
            if out.tick % 25 == 1 or not getattr(brain, "_last_audit_res", None):
                try:
                    audit_res = AuditChecklistV1().run_audit(state_payload)
                    gate = brain.evaluate_learning_first_gate(audit_res)
                    state_payload["learning_first"] = {
                        "repair_mode": gate["repair_mode"],
                        "research_allowed": gate["research_allowed"],
                        "audit_pass_ratio": gate["pass_ratio"],
                        "audit_score": gate["audit_score"],
                        "learning_debt": gate["learning_debt"],
                        "new_topic_allowed": gate["new_topic_allowed"],
                        "research_dead_end": gate["research_dead_end"],
                        "research_roi_tail": list(getattr(brain, "_research_roi_history", []))[-3:],
                        "research_calls_count": getattr(brain, "_research_calls_count", 0),
                        "blocked_research_count": getattr(brain, "_blocked_research_count", 0),
                        "current_task": getattr(brain, "_active_topic", ""),
                        "bottleneck": gate["largest_bottleneck"],
                    }
                except Exception:
                    pass
            dash.update_state(state_payload, cam_jpeg=jpg_bytes)
            next_deadline += 0.02
            sleep_s = next_deadline - time.perf_counter()
            if sleep_s > 0.0:
                time.sleep(sleep_s)
            elif sleep_s < -0.1:
                next_deadline = time.perf_counter()
    finally:
        cam_running = False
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
