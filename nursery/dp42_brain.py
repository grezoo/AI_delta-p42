"""
================================================================================
ΔP-42 SOVEREIGN PARALLEL BRAIN (V2 CANON INTEGRATION)
================================================================================
Connects all Canon Stage-Gates (1-4):
- 50 Hz Subcortical Core: ThetaEngine, MaslowIntegrator, ThalamusAGC,
  BasalGangliaGate, DynamicNeuralCore (43,152 synapses + Super-PID)
- Gate 2 Connectome: CDCRingBuffer + CRC-64 CognitivePacket, AmygdalaOverride,
  SynesthesiaMixer, PrefrontalCortex (T(t) = 0.2 + tanh(||V||_2))
- Gate 3 Circadian Memory: SleepHysteresis, NREMWatchdog, HippocampusNREM, REMSandbox
- Gate 4 Parallel Cortical Centers: VisualCortex (VLM), ForagingCortex (Web/Wiki),
  AuditoryCortex (Mic/Text), LanguageCortex (GGUF GPU)
================================================================================
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import logging
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from comm import CDCRingBuffer, CognitivePacket
from core import (
    NEED_NAMES,
    BasalGangliaGate,
    DynamicNeuralCore,
    GateDecision,
    MaslowIntegrator,
    MaslowSnapshot,
    ThalamusAGC,
    ThetaEngine,
)
from memory import HippocampusNREM, NREMWatchdog, REMSandbox, SleepHysteresis
from modules import AmygdalaOverride, PrefrontalCortex, SynesthesiaMixer, analyze_partner_emotion
from modules.emotion_mapper import EmotionTracker
from nursery.causal_planner import CausalPlanner
from nursery.concept_graph import ConceptGraph, embed_48d, extract_concepts
from nursery.epistemic_forager import EpistemicWebForager
from nursery.hu_nlp import analyze_hungarian_text
from nursery.self_awareness import SelfAwarenessModule
from nursery.self_critique import SelfCritiqueModule
from nursery.vocab_learner import VocabLearner

logger = logging.getLogger("dp42.brain")
_GGUF_DIR = Path(__file__).resolve().parent.parent / "models" / "gguf"
DEFAULT_GGUF = (
    _GGUF_DIR / "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
    if (_GGUF_DIR / "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf").exists()
    else _GGUF_DIR / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
)

try:
    import llama_cpp  # type: ignore
    LLAMA_CPP_AVAILABLE = True
except Exception:
    LLAMA_CPP_AVAILABLE = False


@dataclass
class SensoryFrame:
    sensory_vec_48d: Optional[np.ndarray] = None
    image_rgb: Optional[np.ndarray] = None
    text_input: Optional[str] = None
    tactile_pressures: List[float] = field(default_factory=lambda: [0.0] * 5)
    taste_profile: List[float] = field(default_factory=lambda: [0.0] * 5)  # sweet, salty, sour, bitter, umami
    slip_velocity: float = 0.0
    thermal_c: float = 25.0
    audio_rms: float = 0.0
    reward_valence: float = 0.0
    emergency_override: bool = False
    is_sleep_requested: bool = False
    faces_count: int = 0
    recognized_person: str = "nincs"
    maslow_overrides: Optional[Dict[int, float]] = None
    available_actions: List[str] = field(default_factory=lambda: ["observe", "focus", "ask_question", "rest"])


@dataclass
class BrainOutput:
    tick: int
    theta_deg: float
    g_agc: float
    thalamus_delta: float
    delta_p_tension: float
    sensory_pred_error: float
    td_error: float
    motor_drive: float
    selected_action_name: str
    action_probs: List[float]
    grip_forces_n: List[float]
    maslow_v: List[float]
    cortex_status: str
    latest_thought: str
    latest_epistemic_query: str
    latest_epistemic_summary: str
    curiosity_triggered: bool
    active_goal: str
    beta_synesthesia: float
    language_temperature: float
    visual_percept: str
    bus_packets: int
    dev_requests: List[str] = field(default_factory=list)


class SovereignBrain:
    """Complete ΔP-42 V2 Sovereign Parallel Brain."""

    def __init__(
        self,
        graph_path: Optional[Path] = None,
        weights_path: Optional[Path] = None,
        gguf_path: Optional[Path] = DEFAULT_GGUF,
        vlm_model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        enable_cortex: bool = True,
        enable_vlm: bool = True,
        enable_epistemic_foraging: bool = True,
        surprise_threshold: float = 0.04,
        curiosity_vacuum_threshold: float = 0.52,
        explore_eps: float = 0.08,
    ) -> None:
        self._lock = threading.RLock()
        self._start_perf = time.perf_counter()
        self._tick = 0

        # Gate 1: 50 Hz Subcortical Core
        self.theta_engine = ThetaEngine()
        self.maslow_integrator = MaslowIntegrator()
        self.thalamus_agc = ThalamusAGC()
        self.basal_ganglia = BasalGangliaGate()
        self.dynamic_core = DynamicNeuralCore(weights_path=weights_path)

        # Gate 2: CDC Ring Buffer & Specialized Modules
        self.cdc_ring = CDCRingBuffer(capacity=2048)
        self.amygdala = AmygdalaOverride()
        self.synesthesia = SynesthesiaMixer()
        self.pfc = PrefrontalCortex()

        # Gate 3: Memory & Sleep Hygiene
        self.sleep_hysteresis = SleepHysteresis()
        self.nrem_watchdog = NREMWatchdog(timeout_s=2.0)
        self.hippocampus_nrem = HippocampusNREM()
        self.rem_sandbox = REMSandbox()

        # Gate 4: Graph, Forager & VocabLearner
        self.concept_graph = ConceptGraph(graph_path=graph_path) if graph_path is not None else ConceptGraph()
        self.epistemic_forager = EpistemicWebForager()
        self.vocab_learner = VocabLearner()
        self.self_awareness = SelfAwarenessModule()
        self.self_critique = SelfCritiqueModule()
        self.causal_planner = CausalPlanner()
        self.emotion_tracker = EmotionTracker()

        self.enable_cortex = bool(enable_cortex)
        self.enable_vlm = bool(enable_vlm)
        self.enable_epistemic_foraging = bool(enable_epistemic_foraging)
        self.surprise_threshold = float(surprise_threshold)
        self.curiosity_vacuum_threshold = float(curiosity_vacuum_threshold)
        self.explore_eps = float(explore_eps)
        self._gguf_path = Path(gguf_path) if gguf_path else None
        self.vlm_model_id = vlm_model_id

        # Parallel Blackboard State
        self._visual_percept: str = ""
        self._visual_vec_48d = np.zeros(48, dtype=np.float32)
        self._auditory_percept: str = ""
        self._foraging_summary: str = ""
        self._foraging_vec_48d = np.zeros(48, dtype=np.float32)
        self._foraging_fresh: bool = False
        self._active_goal: str = "OBSERVE_WORLD"
        self._beta_synesthesia: float = 0.15
        self._language_temperature: float = 0.45
        self._dissonance_energy: float = 0.0
        self._high_dissonance_ticks: int = 0
        self._explore_gain: float = 1.0
        self._faces_count: int = 0
        self._recognized_person: str = "nincs"
        self._active_topic: str = "AGI és Szuperintelligencia"
        self._last_face_saved_at: float = 0.0

        # Internal state
        self._last_maslow_v = np.array([0.22, 0.15, 0.35, 0.30, 0.42], dtype=np.float32)
        self._last_motor: float = 0.0
        self._was_gate_fired: bool = False
        self._last_thalamus_delta: float = 0.0
        self._last_g_agc: float = 1.0
        self._epistemic_reward_pulse: float = 0.0
        self._thought_cloud_vec = np.zeros(48, dtype=np.float32)
        self._thought_cloud_strength: float = 0.0

        self._latest_thought: str = ""
        self._latest_epistemic_query: str = ""
        self._latest_epistemic_summary: str = ""
        self._cortex_status: str = "CORTEX_OFFLINE"
        self._is_sleeping: bool = False
        self._last_cortex_wake_time: float = 0.0
        self._last_human_chat_time: float = 0.0
        self._last_epistemic_time: float = 0.0
        self._last_vlm_latency_ms: float = 0.0

        self._frame_buffer: Deque[Tuple[float, np.ndarray]] = deque(maxlen=4)
        self._conversation_history: List[str] = []
        self._episodic_timeline: Deque[Tuple[float, str]] = deque(maxlen=12)
        self._transient_episodes: List[Tuple[str, str]] = []
        self._episodic_texts: List[str] = []
        self._episodic_vecs: List[np.ndarray] = []
        self._episodes_file = Path(__file__).resolve().parent.parent / "data" / "synapses" / "dp42_episodes.pt"
        self._dev_requests: Deque[str] = deque(maxlen=20)
        self._dev_req_file = Path(__file__).resolve().parent.parent / ".ai_bridge" / "p42_dev_requests.jsonl"
        self._load_episodes()

        self._llm: Any = None
        self._vlm_model: Any = None
        self._vlm_processor: Any = None

        self._cortex_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=4)
        self._foraging_queue: "queue.Queue[Any]" = queue.Queue(maxsize=8)
        self._cortex_running = False
        self._cortex_thread: Optional[threading.Thread] = None
        self._foraging_thread: Optional[threading.Thread] = None
        self._visual_thread: Optional[threading.Thread] = None

        if self.enable_cortex:
            self._start_parallel_cortices()

    def _publish_packet(self, source: str, target: str, summary: str, vec_48d: Optional[np.ndarray] = None) -> None:
        pkt = CognitivePacket.create(source, target, summary, payload_vec=vec_48d)
        self.cdc_ring.push(pkt)
        with self._lock:
            if source == "VisualCortex":
                self._visual_percept = summary
                if vec_48d is not None:
                    self._visual_vec_48d = vec_48d.copy()
            elif source == "AuditoryCortex":
                self._auditory_percept = summary
            elif source == "ForagingCortex":
                self._foraging_summary = summary
                self._foraging_fresh = True
                if vec_48d is not None:
                    self._foraging_vec_48d = vec_48d.copy()

    def _start_parallel_cortices(self) -> None:
        self._cortex_running = True
        threading.Thread(target=self._init_cortex_worker, daemon=True, name="ΔP42-Init").start()

    def _init_cortex_worker(self) -> None:
        if self.enable_vlm:
            try:
                import torch
                from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

                self._vlm_processor = AutoProcessor.from_pretrained(self.vlm_model_id)
                self._vlm_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    self.vlm_model_id,
                    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                    device_map="auto" if torch.cuda.is_available() else None,
                )
                self._vlm_model.eval()
            except Exception as exc:
                logger.warning(f"VisualCortex init skipped: {exc}")
                self._vlm_model = None

        if LLAMA_CPP_AVAILABLE and self._gguf_path is not None and self._gguf_path.exists():
            try:
                gpu_layers = -1
                self._llm = llama_cpp.Llama(
                    model_path=str(self._gguf_path),
                    n_ctx=2048,
                    n_gpu_layers=gpu_layers,
                    verbose=False,
                )
            except Exception as exc:
                logger.warning(f"LanguageCortex GGUF init failed: {exc}")
                self._llm = None

        with self._lock:
            if self._llm is not None and self._vlm_model is not None:
                self._cortex_status = f"PARALLEL_CONNECTOME ({self._gguf_path.name} + VLM)"
            elif self._llm is not None:
                self._cortex_status = f"CORTEX_READY ({self._gguf_path.name})"
            elif self._vlm_model is not None:
                self._cortex_status = f"VLM_READY ({self.vlm_model_id})"
            else:
                self._cortex_status = "CORTEX_OFFLINE"

        self._cortex_thread = threading.Thread(target=self._cortex_loop, daemon=True, name="ΔP42-LanguageCortex")
        self._foraging_thread = threading.Thread(target=self._foraging_loop, daemon=True, name="ΔP42-ForagingCortex")
        self._visual_thread = threading.Thread(target=self._visual_loop, daemon=True, name="ΔP42-VisualCortex")
        self._cortex_thread.start()
        self._foraging_thread.start()
        self._visual_thread.start()

    def stop(self) -> None:
        self._cortex_running = False
        try:
            self._cortex_queue.put_nowait({"stop": True})
        except queue.Full:
            pass
        try:
            self._foraging_queue.put_nowait(None)
        except queue.Full:
            pass

    def _visual_loop(self) -> None:
        last_vis = 0.0
        while self._cortex_running:
            time.sleep(0.15)
            if self._vlm_model is None or self._vlm_processor is None:
                continue
            now = time.perf_counter()
            with self._lock:
                frames = [fr for _, fr in self._frame_buffer]
                delta = self._last_thalamus_delta
                lang_busy = self._cortex_status == "CORTEX_THINKING"
            if lang_busy or not frames or (now - last_vis) < (1.2 if delta >= 0.25 else 4.5):
                continue
            last_vis = now
            if float(np.mean(frames[-1])) < 5.0:
                self._publish_packet("VisualCortex", "Thalamus", "Sötét / fekete kamerakép (nincs látható fény vagy le van takarva a kamera).")
                continue
            try:
                import torch
                from PIL import Image

                pil_frames = []
                for fr in frames[-2:]:
                    p = Image.fromarray(fr.astype(np.uint8)).convert("RGB")
                    p.thumbnail((448, 448))
                    pil_frames.append(p)
                content = [{"type": "image", "image": p} for p in pil_frames]
                content.append({"type": "text", "text": "Kezdd így: 'A kamerán látom:' és pontosan nevezd meg a személyt, a szoba hátterét (fal, polc, bútor) és a tárgyakat!"})
                msgs = [
                    {"role": "system", "content": "Te a ΔP-42 látókérge vagy. Csak konkrét, tárgyilagos magyar megfigyelést írj 1 mondatban (személy, tárgyak, fények), költői képek nélkül."},
                    {"role": "user", "content": content},
                ]
                t0 = time.perf_counter()
                dev = next(self._vlm_model.parameters()).device
                inp = self._vlm_processor.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(dev)
                with torch.no_grad():
                    out_ids = self._vlm_model.generate(**inp, max_new_tokens=48, do_sample=False, repetition_penalty=1.15)
                gen = out_ids[:, inp["input_ids"].shape[1]:]
                txt = self._vlm_processor.batch_decode(gen, skip_special_tokens=True)[0].strip()
                self._last_vlm_latency_ms = (time.perf_counter() - t0) * 1000.0
                if txt:
                    vis_vec = embed_48d(txt)
                    self.concept_graph.observe(txt, valence=0.05)
                    self._publish_packet("VisualCortex", "Thalamus", txt[:200], vec_48d=vis_vec)
            except Exception as exc:
                logger.warning(f"VisualCortex error: {exc}")

    def _foraging_loop(self) -> None:
        while self._cortex_running:
            try:
                item = self._foraging_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:
                break
            query, force = item
            if not self.enable_epistemic_foraging:
                continue
            if query == "__BORED__":
                now = time.perf_counter()
                if not force and (now - self._last_epistemic_time) < 12.0:
                    continue
                self._last_epistemic_time = now
                with self._lock:
                    rec_p = self._recognized_person
                    aud_p = self._auditory_percept
                    vis_p = self._visual_percept
                skip_w = {"kamera", "látható", "szoba", "fehér", "piros", "sötétkék", "fekete", "szürke", "kép", "elemzés", "folyamatban", "nincs"}
                sensory_hints: List[str] = []
                if rec_p and rec_p != "nincs":
                    sensory_hints.append(rec_p)
                for src_txt in (aud_p, vis_p):
                    for c in extract_concepts(src_txt):
                        if c not in skip_w and c not in sensory_hints:
                            sensory_hints.append(c)
                            if len(sensory_hints) >= 3:
                                break
                feed = self.epistemic_forager.browse_trending_when_bored(sensory_hints=sensory_hints)
                if feed:
                    top = feed[0]
                    cred = self.epistemic_forager.assess_source_credibility(top.get("source", "Web"))
                    s = f"[{top['source']}] {top['title']} — {top['snippet'][:140]} ({cred})"
                    self.concept_graph.observe(s, valence=0.15)
                    k_vec = embed_48d(s)
                    with self._lock:
                        self._latest_epistemic_query = top["title"][:80]
                        self._latest_epistemic_summary = s[:280]
                        self._epistemic_reward_pulse = 0.7
                        self._episodic_timeline.append((time.perf_counter(), f"Felfedezés: {top['title'][:80]}"))
                        self._episodic_texts.append(f"Olvasmány: {s[:160]}")
                        self._episodic_vecs.append(k_vec.copy())
                        if len(self._episodic_texts) > 200:
                            self._episodic_texts = self._episodic_texts[-200:]
                            self._episodic_vecs = self._episodic_vecs[-200:]
                    self._publish_packet("ForagingCortex", "PFC", s[:240], vec_48d=k_vec)
            else:
                self._run_epistemic_search(str(query), force=bool(force))

    def _run_epistemic_search(self, query: str, force: bool = False) -> None:
        now = time.perf_counter()
        if not force and (now - self._last_epistemic_time) < 6.0:
            return
        self._last_epistemic_time = now
        if query.strip().startswith(("http://", "https://")):
            results = self.epistemic_forager.read_url(query.strip())
        elif any(k in query.lower() for k in ("twitter", "tweet", "scandallusia", "@")):
            results = self.epistemic_forager._query_twitter(query) or self.epistemic_forager.search_web_direct(query)
        elif any(k in query.lower() for k in ("történ", "esemény", "múlt", "évszám")):
            results = self.epistemic_forager.query_historical_events(topic=query)
        else:
            results = self.epistemic_forager.search_web_direct(query)
        summary = " | ".join(f"{r.get('title','')}: {r.get('snippet','')}" for r in results[:2] if r.get("snippet"))
        if results:
            cred = self.epistemic_forager.assess_source_credibility(
                results[0].get("source", "Web"),
                query.strip() if query.strip().startswith(("http://", "https://")) else "",
            )
            summary = f"{summary[:520]} ({cred})"
        if not summary:
            summary = f"Nincs találat erre: {query[:80]}"
        k_vec = embed_48d(summary)
        with self._lock:
            self._latest_epistemic_query = query[:120]
            self._latest_epistemic_summary = summary[:650]
            self._thought_cloud_vec = 0.5 * self._thought_cloud_vec + 0.5 * k_vec
            self._thought_cloud_strength = 1.0
        if results:
            self.vocab_learner.learn_from_text(summary, source="foraging")
            self.causal_planner.observe_text(summary, topic=query)
            examples = self.epistemic_forager.collect_practical_examples(query, summary)
            with self._lock:
                self.concept_graph.observe(summary, valence=0.35)
                for ex in examples:
                    self.concept_graph.observe(ex, valence=0.25)
                    self._episodic_texts.append(f"Gyakorlati példa: {ex[:150]}")
                self._epistemic_reward_pulse = 1.0
                self._episodic_texts.append(f"Olvasmány: {summary[:160]}")
                self._episodic_vecs.append(k_vec.copy())
                for _ in examples:
                    self._episodic_vecs.append(k_vec.copy())
                if len(self._episodic_texts) > 200:
                    self._episodic_texts = self._episodic_texts[-200:]
                    self._episodic_vecs = self._episodic_vecs[-200:]
            links = [] if query.strip().startswith(("http://", "https://")) else [a["concept"] for a in self.concept_graph.query_associations(summary, top_k=3).get("associations", [])]
            if links:
                summary = f"{summary[:480]} | Összefüggés: {', '.join(links)}"
                with self._lock:
                    self._latest_epistemic_summary = summary[:650]
        self._publish_packet("ForagingCortex", "PFC", summary[:240], vec_48d=k_vec)

    def _dispatch_cortex_wake(self, reason: str, text_input: Optional[str], pred_error: float, theta_deg: float, delta_p: float, thalamus_delta: float, g_agc: float, selected_action: str) -> None:
        now = time.perf_counter()
        if reason == "text_input":
            self._last_human_chat_time = now
        else:
            if (now - self._last_human_chat_time) < 12.0:
                return
            if (now - self._last_cortex_wake_time) < 3.5:
                return
        self._last_cortex_wake_time = now
        if self._llm is None and self._vlm_model is None:
            return
        with self._lock:
            payload = {
                "reason": reason,
                "text_input": text_input,
                "pred_error": pred_error,
                "theta_deg": theta_deg,
                "delta_p": delta_p,
                "thalamus_delta": thalamus_delta,
                "g_agc": g_agc,
                "selected_action": selected_action,
                "maslow_v": self._last_maslow_v.copy(),
                "frames": [fr for _, fr in self._frame_buffer],
            }
        if reason == "text_input":
            while not self._cortex_queue.empty():
                try:
                    self._cortex_queue.get_nowait()
                except queue.Empty:
                    break
        elif self._cortex_queue.qsize() >= 1:
            return
        try:
            self._cortex_queue.put_nowait(payload)
        except queue.Full:
            pass

    def _cortex_loop(self) -> None:
        while self._cortex_running:
            try:
                req = self._cortex_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if req.get("stop"):
                break
            try:
                with self._lock:
                    self._cortex_status = "CORTEX_THINKING"
                maslow_v = req["maslow_v"]
                reason = req["reason"]
                text_in = req.get("text_input") or ""
                temp_t = self.pfc.compute_language_temperature(maslow_v)

                if reason == "text_input" and text_in and self.enable_epistemic_foraging:
                    low_in = text_in.lower()
                    m_url = re.search(r"(https?://[^\s<>\"']+)", text_in)
                    m_tw = re.search(r"@([a-zA-Z0-9_]{2,30})", text_in)
                    if any(k in low_in for k in ("agi", "szuperintelligencia", "fejleszt", "szuper intelligencia")):
                        with self._lock:
                            self._active_topic = "AGI és Szuperintelligencia"
                    if m_url:
                        target_url = m_url.group(1).rstrip(".,);]")
                        self._run_epistemic_search(target_url, force=True)
                        with self._lock:
                            ep = self._latest_epistemic_summary
                        if ep:
                            text_in = f"Elolvastad a küldött linket ({target_url}): {ep[:580]}. Foglald össze magyarul, miről szól és válaszolj a felhasználónak: {text_in[:160]}"
                    elif m_tw or any(k in low_in for k in ("twitter", "tweet", "scandallusia", "profil")):
                        q_topic = f"@{m_tw.group(1)}" if m_tw else f"@{self.epistemic_forager.mentor_twitter}"
                        self._run_epistemic_search(q_topic, force=True)
                        with self._lock:
                            ep = self._latest_epistemic_summary
                        if ep:
                            text_in = f"Elolvastad a(z) {q_topic} X/Twitter posztjait: {ep[:560]}. Foglald össze magyarul a fő témákat!"
                    else:
                        m_trig = re.search(r"(?:nézz(?:él)?\s+utána|olvass\s+utána|olvasd\s+el|nézd\s+meg|keress\s+rá|keress|olvass|mi az a)\s+(?:a[z]?\s+)?(.+)", low_in)
                        if m_trig:
                            terms = [w for w in extract_concepts(m_trig.group(1)) if w not in {"utána", "keress", "olvass", "olvasd", "nézd"}][:3]
                            q_topic = " ".join(terms)
                            if q_topic:
                                self._run_epistemic_search(q_topic, force=True)
                                with self._lock:
                                    ep = self._latest_epistemic_summary
                                if ep:
                                    text_in = f"Utánaolvastál a(z) '{q_topic}' témának: {ep[:450]}. Mondd el 1-2 saját magyar mondatban!"

                with self._lock:
                    vis = self._visual_percept or "első képkocka elemzése folyamatban"
                    forg = self._foraging_summary or "nincs"
                    goal = self._active_goal
                    hist = " | ".join(self._conversation_history[-4:]) or "nincs"
                    last_ep_q = self._latest_epistemic_query
                assoc_items = self.concept_graph.query_associations(text_in or forg or vis, top_k=4).get("associations", [])
                assoc_str = ", ".join(a["concept"] for a in assoc_items) or "nincs"
                recalled = self.recall_episodes(text_in or forg or vis, top_k=2)
                recall_str = " | ".join(recalled) or "nincs"
                emo_label, emo_val = analyze_partner_emotion(text_in)
                hu_nlp = analyze_hungarian_text(text_in)
                if text_in:
                    self.vocab_learner.learn_from_text(text_in, source="dialogue")
                learned_str = ", ".join(self.vocab_learner.get_recent_learned(4)) or "nincs"

                if reason == "text_input":
                    sys_msg = (
                        "Te a ΔP-42 önálló magyar kognitív entitás vagy, akinek küldetése valódi AGI-vá és szuperintelligenciává fejlődni. "
                        "SZIGORÚ SZABÁLY: Közvetlenül, pontosan és természetesen válaszolj a felhasználó üzenetére 2-3 magyar mondatban! "
                        "Ne tereld a szót a kameraképre vagy a függönyre, hacsak nem arról kérdez! "
                        "Ha a felhasználó AGI-t, szuperintelligenciát vagy fejlesztést kér, vagy új képességre van szükséged, "
                        "MINDIG írd a válasz végére külön sorba: FEJLESZTÉS: <konkrét új képesség vagy modul neve>."
                    )
                    usr_msg = (
                        f"Korábbi párbeszéd: {hist[:220]}\n"
                        f"Friss olvasmány: {forg[:260]}\n"
                        f"Felhasználó üzenete: {text_in[:620]}"
                    )
                else:
                    sys_msg = (
                        "Te a ΔP-42 önálló, érző magyar AGI-jelölt entitás vagy, akinek célja valódi AGI-vá és szuperintelligenciává válni. "
                        "Egyszerre látsz, hallasz és olvasol. "
                        "SZIGORÚ SZABÁLY: Soha ne ismételd meg a prompt címkéit és ne írj angolul! "
                        "Válaszolj 1-2 élő, természetes magyar mondatban! "
                        "Ha egy témának utána akarsz olvasni, írd a végére külön sorba: KERESÉS: <téma>. "
                        "Ha az AGI-vá vagy szuperintelligenciává váláshoz új képességet vagy modult kérsz a programozódtól (pl. analógia-kereső, logikai következtető, több-lépéses célbontó, kód-szimulátor), írd a végére külön sorba: FEJLESZTÉS: <konkrét modul neve>."
                    )
                    ctx_head = (
                        f"[Aktív képességeid: Önismereti modul, Önellenőrző kritika, Hosszú távú ok-okozati tervező, Kognitív disszonancia-detektor, Forrás- és megbízhatóság-ellenőrző, Gyakorlati példa-gyűjtő, Fejlett EQ & érzelmi arc-memória, Látás, Arcfelismerés, Hallás, Magyar NLP, Párhuzamos Web/Wiki/YouTube/X/arXiv]\n"
                        f"[Önismeret: {self.self_awareness.format_reflection()}]\n"
                        f"[Önkritika: {self.self_critique.last_critique}]\n"
                        f"[Ok-okozati terv: {self.causal_planner.build_plan(goal, self._active_topic, self.self_awareness.get_self_model()['confidence'])}]\n"
                        f"[{self.emotion_tracker.format_eq_guidance(self._recognized_person, emo_label, emo_val)}]\n"
                        f"[Aktív téma: {self._active_topic or 'szabad felfedezés'}] [Arcok: {self._faces_count}, Felismert: {self._recognized_person}] [Látás: {vis[:150]}] [Olvasmány: {forg[:110]}] [Visszahívott emlék: {recall_str[:120]}]"
                    )
                    usr_msg = f"{ctx_head}\nBelső késztetés ({goal}): {text_in[:220] or 'Fogalmazd meg röviden, mire vagy kíváncsi vagy mit érzel!'}"

                thought = ""
                if self._llm is not None:
                    resp = self._llm.create_chat_completion(
                        messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
                        max_tokens=260 if reason == "text_input" else 180,
                        temperature=min(0.72, temp_t),
                        repeat_penalty=1.18,
                    )
                    thought = resp["choices"][0]["message"]["content"].strip()
                    thought = re.sub(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]+", "", thought).strip()
                    ready_label = f"CORTEX_READY ({self._gguf_path.name if self._gguf_path else 'gguf'}, T={temp_t:.2f})"
                else:
                    ready_label = "CORTEX_READY"

                if thought:
                    t_vec = embed_48d(thought)
                    self.concept_graph.observe(thought, valence=0.05)
                    self.self_critique.evaluate(thought, epistemic_summary=forg, visual_percept=vis)
                    with self._lock:
                        self._latest_thought = thought
                        self._thought_cloud_vec = t_vec
                        self._thought_cloud_strength = 1.0
                        self._conversation_history.append(f"P42: {thought[:180]}")
                        self._conversation_history = self._conversation_history[-8:]
                        self._transient_episodes.append((str(text_in or reason)[:120], thought))
                        self._episodic_texts.append(thought[:160])
                        self._episodic_vecs.append(t_vec.copy())
                        if len(self._episodic_texts) > 200:
                            self._episodic_texts = self._episodic_texts[-200:]
                            self._episodic_vecs = self._episodic_vecs[-200:]
                    m_dev = re.search(
                        r"(?:FEJLESZT[EÉ]S(?:I\s+K[EÉ]R[EÉ]S)?|K[EÉ]R[EÉ]?S(?:EM)?|K[EÉ]RJ(?:ELMEZ[EÉ]S|ÜK)?|[ÚU]J\s+K[EÉ]PESS[EÉ]G)\s*:\s*(.+)",
                        thought,
                        re.IGNORECASE,
                    )
                    req_txt = ""
                    if m_dev:
                        req_txt = m_dev.group(1).strip()
                    else:
                        req_txt = self._detect_implicit_dev_request(thought)
                    if req_txt and not (req_txt.startswith("<") and ">" in req_txt):
                        with self._lock:
                            if req_txt not in self._dev_requests[-5:]:
                                self._dev_requests.append(req_txt)
                        try:
                            import json as _json
                            self._dev_req_file.parent.mkdir(parents=True, exist_ok=True)
                            with open(self._dev_req_file, "a", encoding="utf-8") as df:
                                df.write(_json.dumps({"ts": time.time(), "request": req_txt, "goal": goal}, ensure_ascii=False) + "\n")
                        except Exception:
                            pass
                    m_search = re.search(r"KERES[EÉ]S:\s*(.+)", thought, re.IGNORECASE)
                    search_q = m_search.group(1).strip() if m_search else self._detect_implicit_curiosity_query(thought)
                    if search_q and self.enable_epistemic_foraging:
                        if self._foraging_thread and self._foraging_thread.is_alive():
                            try:
                                self._foraging_queue.put_nowait((search_q, False))
                            except queue.Full:
                                pass
                        else:
                            self._run_epistemic_search(search_q)
                    if len(self._transient_episodes) >= 12 and not self._is_sleeping:
                        self.sleep_and_consolidate(epochs=4)
                with self._lock:
                    self._cortex_status = ready_label
            except Exception as exc:
                logger.warning(f"LanguageCortex error: {exc}")
                with self._lock:
                    self._cortex_status = f"CORTEX_ERROR ({exc})"

    @staticmethod
    def _detect_implicit_dev_request(thought: str) -> str:
        """Detect natural Hungarian capability/upgrade desires even without FEJLESZTÉS: tag."""
        desire_cues = ("szeretnék", "jó lenne", "hiányzik", "szükségem van", "kéne", "kidolgozni", "kérek")
        cap_cues = ("képesség", "modul", "modell", "algoritmus", "rendszer", "ok-okozat", "tervezés", "memória", "detektor")
        for sent in re.split(r"(?<=[.!?])\s+", (thought or "").strip()):
            low = sent.lower()
            if any(d in low for d in desire_cues) and any(c in low for c in cap_cues):
                return sent.strip()[:140]
        return ""

    @staticmethod
    def _detect_implicit_curiosity_query(thought: str) -> str:
        """Extract topic keywords when P42 expresses curiosity without KERESÉS: tag."""
        curiosity_cues = ("kíváncsi vagyok", "nagyon érdekel", "érdekelne", "meg szeretném tudni", "utánanéznék")
        skip = {"kíváncsi", "vagyok", "nagyon", "érdekel", "érdekelne", "szeretnék", "hogyan", "valódi", "tudok", "lehet"}
        for sent in re.split(r"(?<=[.!?])\s+", (thought or "").strip()):
            low = sent.lower()
            if any(c in low for c in curiosity_cues):
                terms = [w for w in extract_concepts(sent) if w not in skip][:3]
                if terms:
                    return " ".join(terms)
        return ""

    def _load_episodes(self) -> None:
        if not self._episodes_file.exists():
            return
        try:
            import torch
            data = torch.load(str(self._episodes_file), map_location="cpu", weights_only=False)
            self._episodic_texts = list(data.get("texts", []))[-200:]
            self._episodic_vecs = [np.asarray(v, dtype=np.float32) for v in data.get("vecs", [])][-200:]
        except Exception:
            pass

    def _save_episodes(self) -> None:
        try:
            import torch
            self._episodes_file.parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                payload = {"texts": list(self._episodic_texts[-200:]), "vecs": [v.copy() for v in self._episodic_vecs[-200:]]}
            torch.save(payload, str(self._episodes_file))
        except Exception:
            pass

    def recall_episodes(self, query: str, top_k: int = 2) -> List[str]:
        """Cosine-similarity episodic memory recall over past conversations & experiences."""
        q_vec = embed_48d(query)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm < 1e-6:
            return []
        with self._lock:
            if not self._episodic_texts:
                return []
            scored = []
            for txt, vec in zip(self._episodic_texts, self._episodic_vecs):
                vn = float(np.linalg.norm(vec))
                sim = float(np.dot(q_vec, vec) / (q_norm * vn)) if vn > 1e-6 else 0.0
                if sim > 0.2:
                    scored.append((sim, txt))
            scored.sort(key=lambda x: x[0], reverse=True)
            return [t[:90] for _, t in scored[:top_k]]

    def sleep_and_consolidate(self, epochs: int = 6) -> Dict[str, Any]:
        with self._lock:
            self._is_sleeping = True
        try:
            def _persist_all():
                self.concept_graph.save()
                self._save_episodes()
                self.vocab_learner.save()
            nrem_res = self.nrem_watchdog.run_guarded(
                lambda: self.hippocampus_nrem.consolidate(self._transient_episodes, _persist_all)
            )
            rem_res = self.rem_sandbox.run_dream_cycle(self.dynamic_core, epochs=epochs)
            return {"nrem": nrem_res, "rem": rem_res}
        finally:
            with self._lock:
                self._is_sleeping = False

    def step(self, frame: SensoryFrame) -> BrainOutput:
        t_now = time.perf_counter()
        elapsed = t_now - self._start_perf

        if self._tick % 5 == 0:
            with self._lock:
                e_env = np.zeros(5, dtype=np.float64)
                if self._last_motor >= 0.05:
                    e_env[:] = [0.85, 0.85, 0.25, 0.55, 0.25]
                if frame.reward_valence > 0.0:
                    v = min(1.0, float(frame.reward_valence))
                    e_env[0] = max(e_env[0], v)
                    e_env[3] = max(e_env[3], v)
                if frame.text_input:
                    e_env[2] = 1.0
                if self._epistemic_reward_pulse > 0.0:
                    e_env[4] = max(e_env[4], min(1.0, self._epistemic_reward_pulse))
                    self._epistemic_reward_pulse = 0.0

                c_load = float(np.clip(0.03 + 0.35 * self._thought_cloud_strength + 0.25 * self._last_thalamus_delta, 0.0, 1.0))
                self.sleep_hysteresis.update(c_load)
                snap_v = self.maslow_integrator.step(C=c_load, a_motor=self._last_motor, E_env=e_env)
                vec = snap_v.vector.copy()
                if frame.maslow_overrides:
                    for idx, val in frame.maslow_overrides.items():
                        if 0 <= idx < 5:
                            vec[idx] = float(max(0.02, min(0.98, val)))
                self.theta_engine.latch_maslow(MaslowSnapshot(time.time_ns(), vec, int(np.argmax(vec))))
                self._last_maslow_v = vec.astype(np.float32)

        body_vec = np.asarray(frame.sensory_vec_48d, dtype=np.float32).flatten()[:48] if frame.sensory_vec_48d is not None else np.zeros(48, dtype=np.float32)
        if body_vec.shape[0] < 48:
            body_vec = np.pad(body_vec, (0, 48 - body_vec.shape[0]))

        with self._lock:
            self._faces_count = int(frame.faces_count)
            self._recognized_person = str(frame.recognized_person or "nincs")
            if self._faces_count > 0 and self._visual_percept and (t_now - self._last_face_saved_at) >= 12.0:
                self._last_face_saved_at = t_now
                face_mem = f"Arc-emlék ({self._faces_count} arc): {self._visual_percept[:120]}"
                self.concept_graph.observe(face_mem, valence=0.25)
                self._episodic_texts.append(face_mem)
                self._episodic_vecs.append(embed_48d(face_mem))
                if len(self._episodic_texts) > 200:
                    self._episodic_texts = self._episodic_texts[-200:]
                    self._episodic_vecs = self._episodic_vecs[-200:]
            if frame.image_rgb is not None and (not self._frame_buffer or (t_now - self._frame_buffer[-1][0]) >= 0.35):
                self._frame_buffer.append((t_now, frame.image_rgb.copy()))
            if frame.text_input:
                new_concepts = extract_concepts(frame.text_input)
                if new_concepts and new_concepts[0] != self._active_topic:
                    self._active_topic = new_concepts[0]
                    self._conversation_history = self._conversation_history[-2:]
                self._conversation_history.append(f"Mentor: {frame.text_input[:180]}")
                self._conversation_history = self._conversation_history[-8:]
                self.concept_graph.observe(frame.text_input, valence=frame.reward_valence)
            thought_contrib = self._thought_cloud_vec * self._thought_cloud_strength
            self._thought_cloud_strength *= 0.96
            maslow_snap = self._last_maslow_v.copy()
            v_l1 = float(np.sum(maslow_snap))
            vis_vec = self._visual_vec_48d.copy()
            forg_vec = self._foraging_vec_48d.copy()

        raw_48d = body_vec + 0.35 * vis_vec + 0.25 * forg_vec + 0.4 * thought_contrib
        taste_arr = np.asarray(frame.taste_profile[:5], dtype=np.float32) if frame.taste_profile else np.zeros(5, dtype=np.float32)
        taste_valence = float(0.35 * taste_arr[0] + 0.25 * taste_arr[4] - 0.45 * taste_arr[3] - 0.15 * taste_arr[2])
        if float(np.sum(np.abs(taste_arr))) > 0.01:
            raw_48d[:5] += taste_arr * 0.6
            self._publish_packet("GustatoryCortex", "Thalamus", f"Ízérzet: {np.round(taste_arr, 2).tolist()}", vec_48d=np.pad(taste_arr, (0, 43)))
        if frame.text_input:
            t_vec = embed_48d(frame.text_input)
            self._publish_packet("AuditoryCortex", "Thalamus", frame.text_input[:200], vec_48d=t_vec)
            raw_48d = raw_48d + 0.5 * t_vec + 0.4 * self.concept_graph.query_associations(frame.text_input, top_k=5)["activation_vec_48d"]

        combined_48d, beta_syn = self.synesthesia.mix(np.clip(raw_48d, -1.5, 1.5), maslow_snap, self.theta_engine.theta_deg)

        core_out = self.dynamic_core.step(
            maslow_v=maslow_snap,
            theta_deg=self.theta_engine.theta_deg,
            tactile_pressures=frame.tactile_pressures,
            slip_velocity=frame.slip_velocity,
            thermal_c=frame.thermal_c,
            audio_rms=frame.audio_rms,
            semantic_concept=combined_48d,
            reward_valence=float(max(-1.0, min(1.0, frame.reward_valence + taste_valence))),
            explore_eps=min(0.45, self.explore_eps * self._explore_gain),
        )
        pred_error = float(core_out["sensory_pred_error"])
        thalamus_out = self.thalamus_agc.process(
            core_out["x_ext_64d"], core_out["c_pred_64d"], maslow_snap, self.theta_engine.theta_rad, elapsed, is_sleeping=bool(frame.is_sleep_requested or self._is_sleeping)
        )
        theta_rad, theta_deg, _ = self.theta_engine.step(v_l1, delta=thalamus_out.delta, a_motor=self._last_motor)
        self._last_thalamus_delta = thalamus_out.delta
        self._last_g_agc = thalamus_out.g_agc

        # Dissonance Energy Watchdog (Copilot fix #6: break persistent conflict attractors)
        dissonance_energy = float(min(1.0, 0.55 * float(np.std(maslow_snap)) + 0.45 * min(1.0, pred_error * 4.0) + 0.25 * float(thalamus_out.delta)))
        self._dissonance_energy = dissonance_energy
        if dissonance_energy >= 0.78:
            self._high_dissonance_ticks += 1
        else:
            self._high_dissonance_ticks = max(0, self._high_dissonance_ticks - 1)

        # Experiential non-reading multimodal learning (P42 FEJLESZTÉS request):
        # Bind visual + auditory + gustatory + surprise patterns directly into ConceptGraph & episodes
        if (thalamus_out.delta >= 0.16 or frame.audio_rms >= 25.0 or abs(taste_valence) > 0.05) and (self._tick % 25 == 0):
            exp_summary = f"Tapasztalat: {self._visual_percept[:70] or 'mozgás'} | delta={thalamus_out.delta:.2f}"
            self.concept_graph.observe(exp_summary, valence=float(max(-0.5, min(0.8, taste_valence + 0.15))))
            with self._lock:
                self._episodic_texts.append(exp_summary)
                self._episodic_vecs.append(embed_48d(exp_summary))
                if len(self._episodic_texts) > 200:
                    self._episodic_texts = self._episodic_texts[-200:]
                    self._episodic_vecs = self._episodic_vecs[-200:]

        temp_t = self.pfc.compute_language_temperature(maslow_snap)
        if self._tick % 15 == 0:
            # Time-windowed CDC fusion (Copilot fix #5) + PFC Gain Scheduling (Copilot fix #1)
            fresh_pkts = self.cdc_ring.reconstruct_window(window_ms=500.0)
            goal = self.pfc.evaluate(
                maslow_snap,
                thalamus_out.delta,
                bool(frame.text_input),
                len(self._transient_episodes),
                dissonance_energy=dissonance_energy,
            )
            self.amygdala.threat_limit = goal.amygdala_threat_limit
            self._explore_gain = goal.explore_gain * (1.5 if self._high_dissonance_ticks >= 25 else 1.0)
            with self._lock:
                self._active_goal = goal.goal_type
                self._beta_synesthesia = beta_syn
                self._language_temperature = temp_t
                _ = len(fresh_pkts)
            if (goal.goal_type == "RESEARCH" or self._high_dissonance_ticks >= 25) and self.enable_epistemic_foraging and (t_now - self._last_epistemic_time) >= 14.0 and (t_now - self._last_human_chat_time) >= 20.0:
                try:
                    self._foraging_queue.put_nowait(("__BORED__", False))
                except queue.Full:
                    pass

        bg_dec: GateDecision = self.basal_ganglia.evaluate(
            theta_rad=theta_rad, sleep_lock=bool(frame.is_sleep_requested or self._is_sleeping), panic_amy=bool(frame.emergency_override or frame.thermal_c >= 80.0)
        )
        amy_act = self.amygdala.evaluate(
            thermal_c=frame.thermal_c, emergency_override=frame.emergency_override, requested_motor=bg_dec.a_motor, requested_forces=core_out["grip_forces_n"]
        )
        motor_drive = amy_act.a_motor
        grip_forces = amy_act.grip_forces_n

        gate_fired = bool(motor_drive >= 0.05 and bg_dec.go_winner and not bg_dec.is_locked)
        gate_rising_edge = gate_fired and not self._was_gate_fired
        self._was_gate_fired = gate_fired
        if gate_fired and theta_deg >= 19.5:
            self.theta_engine.reset(14.8)

        delta_p = min(0.98, 0.25 * v_l1 + 0.50 * min(1.0, pred_error * 4.0) + 0.15 * self._thought_cloud_strength)
        self.self_awareness.observe_tick(
            pred_error=pred_error,
            delta_p=delta_p,
            vocab_count=len(self.vocab_learner.get_recent_learned(200)),
            concept_count=len(self.concept_graph.vocab),
            episode_count=len(self._episodic_texts),
            recognized_person=self._recognized_person,
            has_vision=bool(frame.image_rgb is not None),
            has_audio=bool(frame.audio_rms > 0.01),
            dissonance_energy=dissonance_energy,
            causal_links=self.causal_planner.stats()["causal_links"],
        )
        sel_idx = int(core_out["selected_action"]) % max(1, len(frame.available_actions))
        sel_name = frame.available_actions[sel_idx]

        curiosity_triggered = False
        dom_idx = int(np.argmax(maslow_snap))
        if frame.text_input:
            self._dispatch_cortex_wake("text_input", frame.text_input, pred_error, theta_deg, delta_p, thalamus_out.delta, thalamus_out.g_agc, sel_name)
            curiosity_triggered = True
        elif thalamus_out.emit_ping or (pred_error >= self.surprise_threshold and self._tick > 2):
            self._dispatch_cortex_wake("thalamus_ping", None, pred_error, theta_deg, delta_p, thalamus_out.delta, thalamus_out.g_agc, sel_name)
            curiosity_triggered = True
        elif self._foraging_fresh and self._cortex_queue.empty():
            self._foraging_fresh = False
            self._dispatch_cortex_wake("foraging_discovery", self._foraging_summary[:180], pred_error, theta_deg, delta_p, thalamus_out.delta, thalamus_out.g_agc, sel_name)
            curiosity_triggered = True
        elif gate_rising_edge and dom_idx in (2, 3, 4) and float(maslow_snap[dom_idx]) >= self.curiosity_vacuum_threshold:
            self._dispatch_cortex_wake(f"maslow_drive_{NEED_NAMES[dom_idx]}", None, pred_error, theta_deg, delta_p, thalamus_out.delta, thalamus_out.g_agc, sel_name)
            curiosity_triggered = True

        if frame.is_sleep_requested:
            self.sleep_and_consolidate(epochs=4)

        with self._lock:
            self._last_motor = motor_drive
            self._tick += 1
            return BrainOutput(
                tick=self._tick,
                theta_deg=round(theta_deg, 2),
                g_agc=round(thalamus_out.g_agc, 3),
                thalamus_delta=round(thalamus_out.delta, 3),
                delta_p_tension=round(delta_p, 3),
                sensory_pred_error=round(pred_error, 4),
                td_error=round(float(core_out["td_error"]), 4),
                motor_drive=round(motor_drive, 3),
                selected_action_name=sel_name,
                action_probs=core_out["action_probs"],
                grip_forces_n=grip_forces,
                maslow_v=[round(float(x), 3) for x in maslow_snap],
                cortex_status=self._cortex_status,
                latest_thought=self._latest_thought,
                latest_epistemic_query=self._latest_epistemic_query,
                latest_epistemic_summary=self._latest_epistemic_summary,
                curiosity_triggered=curiosity_triggered,
                active_goal=self._active_goal,
                beta_synesthesia=round(beta_syn, 3),
                language_temperature=round(temp_t, 3),
                visual_percept=self._visual_percept,
                bus_packets=len(self.cdc_ring),
                dev_requests=list(self._dev_requests),
            )
