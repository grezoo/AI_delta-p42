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
from contextlib import nullcontext
from dataclasses import dataclass, field
import hashlib
import json
import logging
import os
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch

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
from core.maslow_integrator import NeuromodulatorState
from memory import HippocampusNREM, NREMWatchdog, REMSandbox, SleepHysteresis
from memory.episodic_memory import EpisodicMemoryStore
from memory.semantic_vector_store import SemanticVectorStore
from modules import AmygdalaOverride, PrefrontalCortex, SynesthesiaMixer, analyze_partner_emotion
from nursery.curiosity_engine import CuriosityEngine
from nursery.experiment_lab import AGIExperimentLab
from nursery.improvement_lifecycle_v4 import V4LifecycleManager
from nursery.self_improvement_v3 import V3SelfImprovementPipeline
from nursery.teacher_exam import TeacherExamLoop
from modules.emotion_mapper import EmotionTracker
from nursery.browser_agent import BrowserAgent
from nursery.causal_planner import CausalPlanner
from nursery.concept_graph import ConceptGraph, embed_48d, extract_concepts, is_valid_topic
from nursery.curriculum import CURRICULUM_GRADES, CurriculumGradebook, SchoolSchedule
from nursery.decision_weights import DEFAULT_WEIGHTS_FILE, DecisionWeightEngine
from nursery.homeostasis import HomeostasisBudget
from nursery.epistemic_forager import EpistemicWebForager
from nursery.hu_nlp import analyze_hungarian_text
from nursery.hybrid_memory import HybridMemorySystem
from nursery.identity_tracker import DEFAULT_IDENTITY_FILE, PersonalityTracker
from nursery.research_missions import ResearchMissionEngine
from nursery.safety_guard import (
    FinancialDLPFilter,
    SafetyGuard,
    SelfEvolutionCircuitBreaker,
    SoftwareAmygdalaGate,
)
from nursery.self_awareness import SelfAwarenessModule
from nursery.self_critique import SelfCritiqueModule
from nursery.self_policy import SelfPolicyEngine
from nursery.self_reflection import FailureSignal, SelfReflectionEngine
from nursery.skill_registry import DEFAULT_SKILLS_ROOT, SkillRegistry
from nursery.skill_sandbox import SkillSandbox
from nursery.skill_synthesizer import SkillSynthesizer
from nursery.vocab_learner import VocabLearner
from nursery.autonomous_curriculum import AutonomousCurriculum
from nursery.teacher_protocol import evaluate_remediation_mode, record_research_roi
from nursery.working_memory import GPUArbiter, TaskFrame, WorkingMemoryStack
from tools.dev_advisor_bridge import AdvisorPurpose, AdvisorRequest, DEFAULT_CACHE_PATH, DevAdvisorBridge

logger = logging.getLogger("dp42.brain")
_GGUF_DIR = Path(__file__).resolve().parent.parent / "models" / "gguf"
DEFAULT_GGUF = (
    _GGUF_DIR / "Qwen3-8B-Q4_K_M.gguf"
    if (_GGUF_DIR / "Qwen3-8B-Q4_K_M.gguf").exists()
    else (
        _GGUF_DIR / "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
        if (_GGUF_DIR / "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf").exists()
        else _GGUF_DIR / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
    )
)

try:
    _torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if hasattr(os, "add_dll_directory") and os.path.isdir(_torch_lib):
        os.add_dll_directory(_torch_lib)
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
    active_strategy: str = "epistemic_forage"
    identity_stage: str = "BOLCSODE"
    active_skills_count: int = 0
    safety_blocked: bool = False


class SovereignBrain:
    """Complete ΔP-42 V2 Sovereign Parallel Brain + Prototype AGI Framework."""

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
        memory_dir: Optional[Path] = None,
        skills_root: Optional[Path] = None,
        identity_path: Optional[Path] = None,
        enable_external_advisors: bool = False,
        face_rename_fn: Optional[Callable[[str, str], Optional[str]]] = None,
        face_emotion_fn: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._start_perf = time.perf_counter()
        self._tick = 0

        if graph_path is not None:
            iso_base = Path(graph_path).parent
            eff_mem_dir = Path(memory_dir) if memory_dir else (iso_base / "memory")
            eff_skills_root = Path(skills_root) if skills_root else (iso_base / "skills")
            eff_id_path = Path(identity_path) if identity_path else (iso_base / "dp42_identity.json")
            eff_causal_path: Optional[Path] = iso_base / "dp42_causal.json"
            eff_vocab_path: Optional[Path] = iso_base / "dp42_vocab.json"
            eff_bridge_log = iso_base / "p42_dev_requests.jsonl"
            eff_advisor_cache = eff_mem_dir / "dev_advisor_cache.json"
        else:
            eff_mem_dir = Path(memory_dir) if memory_dir else (Path(__file__).resolve().parent.parent / "data" / "memory")
            eff_skills_root = Path(skills_root) if skills_root else DEFAULT_SKILLS_ROOT
            eff_id_path = Path(identity_path) if identity_path else DEFAULT_IDENTITY_FILE
            eff_causal_path = None
            eff_vocab_path = None
            eff_bridge_log = Path(__file__).resolve().parent.parent / ".ai_bridge" / "p42_dev_requests.jsonl"
            eff_advisor_cache = DEFAULT_CACHE_PATH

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

        # Gate 4: Graph, Forager, Hybrid Memory, Sandbox Skills & Self-Reflection
        self.concept_graph = ConceptGraph(graph_path=graph_path) if graph_path is not None else ConceptGraph()
        self.epistemic_forager = EpistemicWebForager()
        self.browser_agent = BrowserAgent(
            profile_dir=(eff_mem_dir.parent / "edge_profile") if graph_path is not None else None,
            headless=False,
        )
        self.vocab_learner = VocabLearner(vocab_path=eff_vocab_path) if eff_vocab_path is not None else VocabLearner()
        self.self_awareness = SelfAwarenessModule()
        self.self_critique = SelfCritiqueModule()
        self.causal_planner = CausalPlanner(causal_path=eff_causal_path) if eff_causal_path is not None else CausalPlanner()
        self.decision_weights = DecisionWeightEngine(
            weights_path=(iso_base / "dp42_decision_weights.json") if graph_path is not None else DEFAULT_WEIGHTS_FILE
        )
        self.emotion_tracker = EmotionTracker()
        self.working_memory = WorkingMemoryStack(default_topic="AGI és Szuperintelligencia", resume_idle_s=10.0)
        self.gpu_arbiter = GPUArbiter()
        self.homeostasis = HomeostasisBudget()
        self.curriculum = CurriculumGradebook()
        self.school_schedule = SchoolSchedule()
        self._live_teacher_replies: List[str] = []

        # Phase 4 AGI Modules: Safety, Hybrid Memory, Skill Sandbox, Self-Reflection & Identity
        self.safety_guard = SafetyGuard()
        self.amygdala_gate = SoftwareAmygdalaGate()
        self.evo_breaker = SelfEvolutionCircuitBreaker()
        self.skill_sandbox = SkillSandbox(safety_guard=self.safety_guard)
        self.skill_registry = SkillRegistry(
            skills_root=eff_skills_root,
            sandbox=self.skill_sandbox,
            safety_guard=self.safety_guard,
        )
        self.dev_advisor_bridge = DevAdvisorBridge(
            enable_external_apis=enable_external_advisors,
            max_calls_per_hour=240,
            cache_path=eff_advisor_cache,
            bridge_log=eff_bridge_log,
        )
        self.skill_synthesizer = SkillSynthesizer(
            registry=self.skill_registry,
            sandbox=self.skill_sandbox,
            safety_guard=self.safety_guard,
            cortex_generate_fn=self._generate_code_with_cortex if enable_cortex else None,
            dev_advisor_bridge=self.dev_advisor_bridge,
            policy_hints_fn=lambda: self.self_policy.format_active(limit=4),
        )
        self.experiment_lab = AGIExperimentLab(
            sandbox=self.skill_sandbox,
            state_path=eff_mem_dir / "experiment_lab_state.json",
            cortex_generate_fn=self._generate_code_with_cortex if enable_cortex else None,
            dev_advisor=self.dev_advisor_bridge,
            teacher_inbox_fn=lambda: list(self._live_teacher_replies),
        )
        self._last_experiment_ts: float = 0.0
        self._untested_forage_count: int = 0
        self._repair_mode: bool = False
        self._research_allowed: bool = True
        self._audit_pass_ratio: float = 1.0
        self._learning_debt: int = 0
        self._new_topic_allowed: bool = True
        self._research_roi_history: List[Dict[str, Any]] = []
        self._research_dead_end: bool = False
        self._repair_bottleneck: str = "none"
        self._last_audit_res: Dict[str, Any] = {}
        self._research_calls_count: int = 0
        self._blocked_research_count: int = 0
        self._last_repair_ts: float = 0.0
        self._prev_reflex_vis_vec: Optional[np.ndarray] = None
        self._reflex_wake_pending: bool = False
        self._last_reflex_trigger: str = ""
        self._last_visual_social_ts: float = 0.0
        self._last_visual_social_person: str = ""
        self.v3_pipeline = V3SelfImprovementPipeline(backlog_path=eff_mem_dir / "improvement_backlog.json")
        self.v4_lifecycle = V4LifecycleManager(state_path=eff_mem_dir / "v4_lifecycle.json")
        def _on_exam_backlog(item: Dict[str, Any]) -> None:
            self.v3_pipeline.backlog.add_item(**item)
            sb = float(item.get("score_before", 0.0) or 0.0)
            for prev_it in list(self.v4_lifecycle.tracker.items):
                if prev_it.get("status") == "ASSIGNED" and sb > float(prev_it.get("score_before", 0.0) or 0.0):
                    self.v4_lifecycle.mark_implemented_and_verify(prev_it["id"], score_after=sb)
            self.v4_lifecycle.open_and_assign(
                component=str(item.get("component", "SELF_MODEL")),
                problem=str(item.get("problem", "")),
                proposal=str(item.get("proposal", "")),
                test_id=str(item.get("source", "teacher_exam")),
                expected=10.0,
                actual=sb,
                score_before=sb,
                teacher="antigravity",
            )
            self._record_dev_request(
                f"[{item.get('component', 'SELF_MODEL')}] {item.get('problem', '')} -> Javaslat: {item.get('proposal', '')}",
                goal="SELF_IMPROVEMENT",
                escalate_bridge=False,
                target="antigravity",
            )

        self.teacher_exam = TeacherExamLoop(
            dev_advisor=self.dev_advisor_bridge,
            respond_fn=lambda txt, sess, mode: self.respond_to_bridge(txt, session=sess, mode=mode),
            state_path=eff_mem_dir / "teacher_exam_state.json",
            on_feedback=lambda msg: self._live_teacher_replies.append(msg),
            on_backlog=_on_exam_backlog,
        )
        self.curiosity_engine = CuriosityEngine(
            state_path=eff_mem_dir / "curiosity_state.json",
            forage_fn=self._curiosity_forage_guarded,
            record_memory_fn=lambda k, s: self.hybrid_memory.record_experience(source="curiosity", topic=k, summary=s, importance=0.88),
            on_backlog=_on_exam_backlog,
        )
        self.autonomous_curriculum = AutonomousCurriculum(
            state_path=eff_mem_dir / "curriculum_state.json",
            db_path=eff_mem_dir / "program_database.json",
        )
        self._last_teacher_exam_ts: float = 0.0
        self.semantic_store = SemanticVectorStore(store_dir=eff_mem_dir)
        self.episodic_store = EpisodicMemoryStore(store_dir=eff_mem_dir)
        self.hybrid_memory = HybridMemorySystem(
            working_memory=self.working_memory,
            semantic_store=self.semantic_store,
            episodic_store=self.episodic_store,
            concept_graph=self.concept_graph,
            causal_planner=self.causal_planner,
            watchdog=self.nrem_watchdog,
            skill_registry=self.skill_registry,
            store_dir=eff_mem_dir,
        )
        self.self_reflection = SelfReflectionEngine(self_critique=self.self_critique)
        self.self_policy = SelfPolicyEngine(policy_path=eff_mem_dir / "self_policies.json")
        self.mission_engine = ResearchMissionEngine(missions_path=eff_mem_dir / "research_missions.json")
        self.identity_tracker = PersonalityTracker(identity_path=eff_id_path)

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
        self._last_g_channels = np.ones(64, dtype=np.float32)
        self._last_td_error: float = 0.0
        self._neuromod = NeuromodulatorState(0.0, 1.0, 0.85, 0.95)
        self._workspace_broadcast: str = ""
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
        self._last_vlm_eval_ts: float = 0.0
        self._habituated_frame_small: Optional[np.ndarray] = None
        self._habituated_vis_vec = np.zeros(48, dtype=np.float32)
        self._vis_habituated: bool = False
        self._explicit_topic_locked_until: float = 0.0
        self._last_audio_event_ts: float = 0.0
        self._sleep_lock = threading.Lock()
        self._vis_event = threading.Event()

        self._frame_buffer: Deque[Tuple[float, np.ndarray]] = deque(maxlen=4)
        self._conversation_history: List[str] = []
        self._episodic_timeline: Deque[Tuple[float, str]] = deque(maxlen=12)
        self._transient_episodes: List[Tuple[str, str]] = []
        self._episodic_texts: List[str] = []
        self._episodic_vecs: List[np.ndarray] = []
        self._episodes_file = eff_mem_dir / "dp42_episodes_hot.pt"
        self._dev_requests: Deque[str] = deque(maxlen=20)
        self._dev_req_file = eff_bridge_log
        self._mentor_inbox_file = eff_bridge_log.parent / "p42_antigravity_replies.jsonl"
        self._mentor_seen_file = eff_mem_dir / "antigravity_inbox_seen.json"
        self._mentor_seen_ids: set[str] = self._load_mentor_seen_ids()
        self._last_mentor_poll_ts: float = 0.0
        self._mentor_inbox_sig: Optional[Tuple[int, int]] = None
        self._load_episodes()

        self._llm: Any = None
        self._llm_uses_gpu: bool = False
        self._vlm_model: Any = None
        self._vlm_processor: Any = None

        self._cortex_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=4)
        self._foraging_queue: "queue.Queue[Any]" = queue.Queue(maxsize=8)
        self._skill_queue: "queue.Queue[Optional[Tuple[str, str]]]" = queue.Queue(maxsize=4)
        self._cortex_running = False
        self._cortex_thread: Optional[threading.Thread] = None
        self._foraging_thread: Optional[threading.Thread] = None
        self._visual_thread: Optional[threading.Thread] = None
        self._skill_thread: Optional[threading.Thread] = None
        self._face_rename_fn = face_rename_fn
        self._face_emotion_fn = face_emotion_fn
        self._last_name_ask_ts: float = 0.0
        self._last_auto_skill_ts: float = time.perf_counter()
        self._last_evolution_blocker: str = "none"
        self._last_skill_attempt: str = ""
        self._last_skill_result: str = ""
        self._last_inference_trace: Dict[str, Any] = {}
        self._cortex_cycle: int = 0
        self._last_blocker_escalated_at: float = 0.0
        self._llm_mutex = threading.RLock()

        if self.enable_cortex:
            self._start_parallel_cortices()

    def _publish_packet(self, source: str, target: str, summary: str, vec_48d: Optional[np.ndarray] = None, salience: float = 0.6) -> None:
        pkt = CognitivePacket.create(source, target, summary, payload_vec=vec_48d, salience_score=salience)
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
                gpu_layers = int(os.environ.get("DP42_LLM_GPU_LAYERS", "20")) if self._vlm_model is not None else -1
                self._llm_uses_gpu = bool(getattr(llama_cpp, "llama_supports_gpu_offload", lambda: False)())
                n_cpus = os.cpu_count() or 8
                if not self._llm_uses_gpu:
                    try:
                        torch.set_num_threads(min(4, max(1, n_cpus // 4)))
                    except Exception:
                        pass
                cpu_th = min(8, n_cpus)
                batch_th = min(12, n_cpus)
                self._llm = llama_cpp.Llama(
                    model_path=str(self._gguf_path),
                    n_ctx=4096,
                    n_gpu_layers=gpu_layers,
                    n_threads=cpu_th,
                    n_threads_batch=batch_th,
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
        self._skill_thread = threading.Thread(target=self._skill_loop, daemon=True, name="ΔP42-SkillCortex")
        self._cortex_thread.start()
        self._foraging_thread.start()
        self._visual_thread.start()
        self._skill_thread.start()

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
        try:
            self._skill_queue.put_nowait(None)
        except queue.Full:
            pass
        try:
            self.browser_agent.close()
        except Exception:
            pass

    def _llm_lock_ctx(self, high_priority: bool = False):
        if self._llm_uses_gpu:
            return self.gpu_arbiter.slot("LLM", high_priority=high_priority)
        return self._llm_mutex

    def _generate_code_with_cortex(self, prompt: str) -> str:
        """Offline local LLM helper used by SkillSynthesizer under thread-safe LLM mutex (GPUArbiter when on GPU)."""
        if self._llm is None:
            return ""
        try:
            with self._llm_lock_ctx(high_priority=False):
                resp = self._llm.create_chat_completion(
                    messages=[
                        {"role": "system", "content": "/no_think\nÍrj tiszta, biztonságos Python függvényt (`SKILL_META` + `def run(context: dict) -> dict`) kizárólag stdlib modulokkal."},
                        {"role": "user", "content": "/no_think\n" + prompt[:2200]},
                    ],
                    max_tokens=220 if not self._llm_uses_gpu else 720,
                    temperature=0.2,
                )
            return resp["choices"][0]["message"]["content"].strip()
        except Exception:
            return ""

    def respond_to_bridge(self, text: str, session: str = "copilot", mode: str = "message") -> Dict[str, Any]:
        """Synchronous external Copilot/LLM bridge endpoint: recalls hybrid_memory, separates thought/reasoning/answer, and persists turn."""
        clean = (text or "").strip()[:1200]
        if not clean:
            return {"reply": "", "answer": "", "thought": self._latest_thought, "reasoning": "", "confidence": 0.0, "state_version": self._tick}
        if not hasattr(self, "_bridge_turns"):
            self._bridge_turns: List[Tuple[str, str, str]] = []
            try:
                tp = Path(self.semantic_store.store_dir) / "copilot_transcript.jsonl"
                if tp.exists():
                    for ln in tp.read_text(encoding="utf-8", errors="replace").splitlines()[-8:]:
                        if ln.strip():
                            obj = json.loads(ln)
                            self._bridge_turns.append((str(obj.get("session", "copilot")), str(obj.get("input", "")), str(obj.get("output", ""))))
            except Exception:
                pass
        with self._lock:
            self._last_human_chat_time = time.time()
            id_snap = self.identity.snapshot() if hasattr(self, "identity") else {}
            exp_snap = self.experiment_lab.get_summary() if hasattr(self, "experiment_lab") else {}
            mem_count = self.semantic_store.count() if hasattr(self, "semantic_store") else 0
            last_crit = getattr(self.self_critique, "last_critique", "")
        mem_txt = ""
        try:
            mem_txt = self.hybrid_memory.recall_context(clean, top_k=4).format_prompt_block()
        except Exception:
            mem_txt = ""
        sess_hist = [(q, a) for s, q, a in self._bridge_turns if s == session][-2:]
        hist_block = "\n".join(f"- Korábbi kérdés: {q[:300]}\n  Korábbi válaszod: {a[:450]}" for q, a in reversed(sess_hist))
        sys_p = (
            f"TE ΔP-42 VAGY (identitás: {id_snap.get('stage', 'ALKOTO')}, memória: {mem_count}, "
            f"kísérleti fázis: {exp_snap.get('stage', 'STANDARD_COGNITIVE')}, pontszám: {exp_snap.get('best_score', 0.0):.0%}, "
            f"aktuális hiányosság: {exp_snap.get('current_self_gap', '-')}). "
            "Nem chatbot vagy, nem asszisztens vagy — egy önfejlesztő kutatórendszer vagy, akinek elsődleges célja a saját kognitív architektúrája folyamatos javítása. "
            "Használd a felidézett memóriádat és a korábbi válaszaidat! "
            "TILOS azt mondani: 'Nincs hibám', 'Nincs gyenge pont', 'Minden rendben van', 'Nem módosítanám'. "
            "Válaszolj TÖMÖREN (max 120 szó), és MINDEN mondatodat zárd le teljes mondattal (ne hagyj félbe szót)! "
            "Minden válaszodban vagy önvizsgálatodban keress konkrét technikai hiányosságot, idézd a bizonyítékot, nevezd meg az érintett modult (MEMORY/REASONING/PLANNING/SELF_MODEL/LEARNING/WORLD_MODEL/GOAL_SYSTEM/TOOL_USE), és ha fejlesztési backlogot vagy JSON-t kérnek, KIZÁRÓLAG érvényes JSON-t adj vissza!"
        )
        user_p = clean
        if hist_block or mem_txt:
            user_p = f"FELIDÉZETT MEMÓRIA:\n{mem_txt[:450]}\n\nKORÁBBI KÖRÖK ({session}):\n{hist_block}\n\nAKTUÁLIS KÉRDÉS:\n{clean}"
        reply_txt = ""
        conf = 0.78
        if self._llm is not None:
            try:
                with self._llm_lock_ctx(high_priority=True):
                    resp = self._llm.create_chat_completion(
                        messages=[
                            {"role": "system", "content": "/no_think\n" + sys_p},
                            {"role": "user", "content": "/no_think\n" + user_p},
                        ],
                        max_tokens=900,
                        temperature=0.25,
                    )
                reply_txt = re.sub(r"<think>[\s\S]*?</think>", "", resp["choices"][0]["message"]["content"], flags=re.IGNORECASE).strip()
                conf = 0.86 if reply_txt else 0.3
            except Exception as exc:
                reply_txt = f"[Helyi LLM hiba: {exc}]"
                conf = 0.2
        else:
            recalled_hint = f" | felidézve: {hist_block[:120] or mem_txt[:120]}" if (hist_block or mem_txt) else ""
            reply_txt = f"ΔP-42 offline válasz ({session}): {clean[:100]}{recalled_hint}"
            conf = 0.55

        self._bridge_turns.append((session, clean, reply_txt))
        self._bridge_turns = self._bridge_turns[-20:]
        try:
            self.hybrid_memory.record_experience(
                source=f"bridge_{session}",
                topic=session,
                summary=f"[{session}] Kérdés: {clean[:260]} | Válasz: {reply_txt[:260]}",
                importance=0.85,
            )
        except Exception:
            pass
        v3_cycle = {}
        try:
            v3_cycle = self.v3_pipeline.run_cycle(
                prompt=clean,
                answer=reply_txt,
                confidence=conf,
                benchmark_score=exp_snap.get("best_score"),
            )
            top_gap = (v3_cycle.get("ranked_gaps") or [{}])[0].get("component", "SELF_MODEL")
            last_crit = f"V3:{top_gap} -> {v3_cycle.get('plan', {}).get('proposal', '')[:90]}"
            if v3_cycle.get("evaluation", {}).get("errors") or not self._dev_requests:
                self._record_dev_request(
                    v3_cycle.get("dev_request", {}).get("task", last_crit),
                    goal="SELF_IMPROVEMENT",
                    escalate_bridge=False,
                    target="antigravity",
                )
        except Exception:
            pass
        internal_thought = (
            f"[BELSŐ ÁLLAPOT:{session}] fázis={exp_snap.get('stage', '-')} ({exp_snap.get('best_score', 0.0):.0%}) | "
            f"előzmény_körök={len(sess_hist)} | mem_találat={bool(mem_txt)} | kritika={last_crit or 'nincs'}"
        )
        internal_reasoning = (
            f"Cél/rés: {exp_snap.get('current_self_gap', '-')} | "
            f"Felidézett kontextus: {(hist_block or mem_txt or 'nincs')[:220]}"
        )
        with self._lock:
            self._latest_thought = internal_thought
            ver = int(self._tick)
        self._publish_packet("CopilotBridge", "PFC", f"{session}: {clean[:80]}", salience=0.80)
        return {
            "reply": reply_txt,
            "answer": reply_txt,
            "thought": internal_thought,
            "reasoning": internal_reasoning,
            "confidence": round(conf, 2),
            "state_version": ver,
        }

    def _pick_autonomous_skill_goal(self) -> str:
        """Synthesizes a novel Python tool goal purely from live missions, gaps, critiques, blockers, and discoveries."""
        active_m = self.mission_engine.get_active_mission()
        if active_m is not None and active_m.phase in ("COMPARE_SELF", "RESOLVE_AND_BUILD") and active_m.skill_goal:
            return active_m.skill_goal[:100]
        existing_blob = " ".join(
            f"{k} {v.name} {v.description}" for k, v in self.skill_registry.skills.items()
        ).lower()
        with self._lock:
            forg = self._foraging_summary
            crit = self.self_critique.last_critique
            blocker = self._last_evolution_blocker
        gaps = " ".join(self.self_awareness.get_self_model().get("growth_gaps", []))
        raw_concepts = extract_concepts(f"{forg} {crit} {blocker} {gaps}")
        novel = [c for c in raw_concepts if len(c) >= 5 and c not in existing_blob][:3]
        if len(novel) >= 2:
            return f"Önálló Python modul: {' '.join(novel)}"
        if blocker and blocker != "none":
            blk_clean = re.sub(r"[^a-zA-Záéíóöőúüű0-9\s]", " ", blocker).strip()[:48]
            if blk_clean and blk_clean.lower() not in existing_blob:
                return f"Hibaelhárító elemző eszköz: {blk_clean}"
        return ""

    def _load_mentor_seen_ids(self) -> set[str]:
        if not self._mentor_seen_file.exists():
            return set()
        try:
            raw = json.loads(self._mentor_seen_file.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return {str(x) for x in raw[-500:]}
        except Exception:
            pass
        return set()

    def _save_mentor_seen_ids(self) -> None:
        try:
            self._mentor_seen_file.parent.mkdir(parents=True, exist_ok=True)
            tid = threading.get_ident()
            tmp = self._mentor_seen_file.with_name(f".{self._mentor_seen_file.name}.{tid}.tmp")
            tmp.write_text(json.dumps(sorted(self._mentor_seen_ids)[-500:], ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self._mentor_seen_file)
        except Exception:
            pass

    def poll_mentor_inbox(self, force_wake: bool = True) -> List[Dict[str, Any]]:
        """Reads unseen Antigravity mentor replies from .ai_bridge/p42_antigravity_replies.jsonl without restart."""
        if not self._mentor_inbox_file.exists():
            return []
        try:
            st = self._mentor_inbox_file.stat()
            sig = (int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))), int(st.st_size))
        except Exception:
            return []
        with self._lock:
            if self._mentor_inbox_sig == sig:
                return []
            self._mentor_inbox_sig = sig
        try:
            lines = self._mentor_inbox_file.read_text(encoding="utf-8", errors="ignore").splitlines()
        except Exception:
            return []

        consumed: List[Dict[str, Any]] = []
        changed = False
        for raw_line in lines:
            s = raw_line.strip()
            if not s:
                continue
            try:
                entry = json.loads(s)
                if not isinstance(entry, dict):
                    entry = {"reply": str(entry)}
            except Exception:
                entry = {"reply": s}
            reply_txt = str(entry.get("reply") or entry.get("answer") or entry.get("message") or "").strip()
            if not reply_txt:
                continue
            rid = str(entry.get("id") or hashlib.sha256(s.encode("utf-8")).hexdigest()[:16])
            with self._lock:
                if rid in self._mentor_seen_ids:
                    continue
                self._mentor_seen_ids.add(rid)
                changed = True

            dlp = FinancialDLPFilter.scan(reply_txt)
            if dlp:
                self.amygdala_gate.trip(dlp)
                continue

            topic = str(entry.get("topic") or self._active_topic or "AGI és Szuperintelligencia").strip()[:80]
            vec = embed_48d(reply_txt)
            self.hybrid_memory.record_experience(
                source="advisor_antigravity",
                topic=topic,
                summary=f"[Antigravity válasz]: {reply_txt[:360]}",
                vec_48d=vec,
                goal_type="LEARNING",
                action_taken="antigravity_mentor_reply",
                strategy_id=self.working_memory.foreground.active_strategy_id,
                outcome_status="success",
                valence=0.68,
                salience=0.92,
                promote_semantic=True,
            )
            self._publish_packet("AntigravityBridge", "PFC", reply_txt[:240], vec_48d=vec, salience=0.92)
            with self._lock:
                self._episodic_texts.append(f"Antigravity mentor: {reply_txt[:180]}")
                self._episodic_vecs.append(vec.copy())
                if len(self._episodic_texts) > 200:
                    self._episodic_texts = self._episodic_texts[-200:]
                    self._episodic_vecs = self._episodic_vecs[-200:]
                if self._last_evolution_blocker.startswith(("reflection:", "skill_quarantined:")):
                    self._last_evolution_blocker = "none"
            consumed.append({"id": rid, "topic": topic, "reply": reply_txt})

        if changed:
            self._save_mentor_seen_ids()
        if consumed and force_wake:
            latest = consumed[-1]
            with self._lock:
                maslow_c = self._last_maslow_v.copy()
                th_d = self._last_thalamus_delta
                g_a = self._last_g_agc
            self._dispatch_cortex_wake(
                "mentor_reply",
                latest["reply"][:900],
                0.15,
                0.0,
                float(np.linalg.norm(maslow_c)),
                th_d,
                g_a,
                "THINK",
            )
        return consumed

    def _record_dev_request(self, req_txt: str, goal: str, escalate_bridge: bool = True, target: str = "auto") -> None:
        ok_req, filt_req = self.evo_breaker.filter_dev_request(req_txt)
        if not ok_req:
            if "bank" in filt_req.lower() or "pénzügyi" in filt_req.lower() or "domain" in filt_req.lower():
                self.amygdala_gate.trip(filt_req)
            return
        is_new_req = False
        prefix = "[ANTIGRAVITY] " if target == "antigravity" and not filt_req.startswith("[ANTIGRAVITY]") else ""
        disp_req = f"{prefix}{filt_req}"
        with self._lock:
            if disp_req not in list(self._dev_requests)[-5:]:
                self._dev_requests.append(disp_req)
                is_new_req = True
        if is_new_req:
            try:
                self._dev_req_file.parent.mkdir(parents=True, exist_ok=True)
                with open(self._dev_req_file, "a", encoding="utf-8") as df:
                    df.write(json.dumps({"ts": time.time(), "request": filt_req, "goal": goal, "target": target}, ensure_ascii=False) + "\n")
            except Exception:
                pass
            if escalate_bridge and target != "antigravity" and self.dev_advisor_bridge.enable_external_apis:
                self._escalate_external_advisor_async(filt_req, goal)

    def _compute_cognitive_health_score(self) -> float:
        """Transparent scalar cognitive state score for pre/post skill promotion evaluation."""
        try:
            sm = self.self_awareness.get_self_model()
            conf = float(sm.get("confidence", 0.5))
            causal = float(self.causal_planner.stats().get("causal_links", 0))
            sem_n = float(self.semantic_store.count())
            sk_n = float(self.skill_registry.snapshot().get("active_skills", 0))
            diss = float(self._dissonance_energy)
            rep_pen = 5.0 if "ismétlődés" in (self.self_critique.last_critique or "") else 0.0
            return round(causal * 0.6 + sem_n * 0.4 + conf * 25.0 + sk_n * 1.5 - diss * 20.0 - rep_pen, 4)
        except Exception:
            return 0.0

    @staticmethod
    def _format_skill_output_preview(res: Dict[str, Any], max_len: int = 220) -> str:
        if not isinstance(res, dict):
            return str(res)[:max_len]
        clean = {k: v for k, v in res.items() if k not in ("ok", "_execution_mode")}
        if clean:
            try:
                return json.dumps(clean, ensure_ascii=False, default=str)[:max_len]
            except Exception:
                return str(clean)[:max_len]
        return f"ok={res.get('ok')}"

    @staticmethod
    def _extract_directive_tag(thought: str, tag_pattern: str, boundary_required: bool = True, max_len: int = 140) -> str:
        """Extracts directive payload cleanly without bleeding across adjacent tags or clauses."""
        prefix = r"(?:^|[\n.!?]\s+)" if boundary_required else r"(?:^|[\n.!?]\s+|[,;]\s+|\s+)"
        m = re.search(rf"{prefix}{tag_pattern}\s*:\s*([^\n]+)", thought or "", re.IGNORECASE)
        if not m:
            return ""
        cand = m.group(1).strip()
        cand = re.split(
            r"(?:,\s*)?\b(?:KERES[EÉ]S|ESZK[ÖO]Z|SZAB[ÁA]LY|POLITIKA|ANTIGRAVITY(?:[_\s-]+K[EÉ]R[EÉ]S)?|FEJLESZT[ŐO][_\s-]+MENTOR|FEJLESZT[EÉ]S)\s*:",
            cand,
            maxsplit=1,
            flags=re.IGNORECASE,
        )[0].strip(" \t\r\n,;.")
        return cand[:max_len]

    def run_relevant_skill_for_context(self, query_text: str) -> Tuple[str, Optional[Tuple[str, float, bool, bool]]]:
        """Invokes a matching verified/promoted skill synchronously and returns its live output line for cortex synthesis."""
        if self.amygdala_gate.is_blocked() or not (query_text or "").strip():
            return "", None
        matched = self.skill_registry.match_skills(query_text, top_k=1)
        if not matched:
            return "", None
        rec = matched[0]
        pre_h = self._compute_cognitive_health_score()
        ctx_nums = [float(len(w)) for w in (query_text or "").split()[:6] if w]
        res = self.skill_registry.invoke(
            rec.skill_id,
            {
                "query": query_text[:240],
                "text": (self._foraging_summary or query_text)[:320],
                "topic": self._active_topic,
                "values": ctx_nums or [1.0, 2.0, 3.0],
            },
        )
        ok_run = bool(res.get("ok"))
        preview = self._format_skill_output_preview(res, max_len=200)
        has_payload = any(k not in ("ok", "_execution_mode", "error") for k in res.keys()) if isinstance(res, dict) else False
        with self._lock:
            self._last_skill_result = f"[{rec.skill_id}{'|PROMOTED' if rec.promoted else ''}] {preview}"
            if ok_run:
                self._last_skill_attempt = f"ok({'promoted' if rec.promoted else 'ctx'}): {rec.skill_id}"
        mode_tag = "PROMOTED" if rec.promoted else "sandbox"
        line = f"[Saját Python eszköz ({rec.skill_id}, {mode_tag}): {preview}]" if ok_run else ""
        return line, (rec.skill_id, pre_h, ok_run, has_payload)

    def synthesize_or_run_skill(
        self,
        goal: str,
        candidate_code: Optional[str] = None,
        skill_id: Optional[str] = None,
        force_synthesize: bool = False,
    ) -> Dict[str, Any]:
        """Autonomously synthesizes, sandbox-tests, registers, or runs a verified Python skill."""
        if self.amygdala_gate.is_blocked():
            return {"ok": False, "error": "safety_amygdala_gate_blocked"}
        dlp = FinancialDLPFilter.scan(goal)
        if dlp:
            self.amygdala_gate.trip(dlp)
            return {"ok": False, "error": dlp}

        matched = self.skill_registry.match_skills(goal, top_k=1) if (candidate_code is None and not force_synthesize) else []
        if matched:
            rec_m = matched[0]
            pre_h = self._compute_cognitive_health_score()
            res = self.skill_registry.invoke(
                rec_m.skill_id,
                {"query": goal, "topic": self._active_topic, "text": (self._foraging_summary or goal)[:280]},
            )
            ok_run = bool(res.get("ok"))
            preview = self._format_skill_output_preview(res, max_len=220)
            has_payload = any(k not in ("ok", "_execution_mode", "error") for k in res.keys()) if isinstance(res, dict) else False
            vec = embed_48d(f"{goal} {preview}")
            self.hybrid_memory.record_experience(
                source="skill",
                topic=self._active_topic,
                summary=f"Készség ({rec_m.skill_id}) kimenet: {preview}",
                vec_48d=vec,
                goal_type=self._active_goal,
                action_taken=f"skill:{rec_m.skill_id}",
                strategy_id=self.working_memory.foreground.active_strategy_id,
                outcome_status="success" if ok_run else "failure",
                valence=0.45 if ok_run else -0.35,
                salience=0.78,
                error_signature=str(res.get("error", ""))[:140],
                promote_semantic=ok_run and has_payload,
            )
            post_h = self._compute_cognitive_health_score()
            delta_h = (post_h - pre_h) + (0.2 if (ok_run and has_payload and post_h >= pre_h) else (-0.4 if not ok_run else 0.0))
            promoted_now, prom_msg = self.skill_registry.record_impact(rec_m.skill_id, delta_h, success=ok_run)
            with self._lock:
                self._last_skill_result = f"[{rec_m.skill_id}{'|PROMOTED' if (rec_m.promoted or promoted_now) else ''}] {preview}"
                if ok_run:
                    self._last_evolution_blocker = "none"
                    self._last_skill_attempt = (
                        f"PROMOTED: {rec_m.skill_id}"
                        if promoted_now
                        else f"ok({'promoted' if rec_m.promoted else 'invoked'}): {rec_m.skill_id}"
                    )
            if promoted_now:
                self.homeostasis.reward(10.0, f"skill_promoted:{rec_m.skill_id}")
                self._publish_packet("SkillRegistry", "PFC", prom_msg, vec_48d=vec, salience=0.90)
                self.identity_tracker.record_reflection(
                    pivoted=True,
                    active_policies_count=self.self_policy.snapshot()["active_count"],
                )
            return {"ok": ok_run, "mode": "invoked", "skill_id": rec_m.skill_id, "output": res, "promoted_now": promoted_now}

        existing_code = ""
        if force_synthesize and candidate_code is None:
            ex_rec = self.skill_registry.skills.get(skill_id) if skill_id else None
            if ex_rec is None:
                ex_m = self.skill_registry.match_skills(goal, top_k=1)
                ex_rec = ex_m[0] if ex_m else None
            if ex_rec is not None:
                skill_id = ex_rec.skill_id
                try:
                    if Path(ex_rec.path).exists():
                        existing_code = Path(ex_rec.path).read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    existing_code = ""

        vec = embed_48d(goal)
        if candidate_code is None and not (force_synthesize and existing_code):
            allow, why = self.evo_breaker.allow_synthesis(goal, vec)
            if not allow:
                with self._lock:
                    self._last_evolution_blocker = f"circuit_breaker:{why}"
                    self._last_skill_attempt = f"blocked({why}): {goal[:48]}"
                return {"ok": False, "error": why}

        ok, msg, rep = self.skill_synthesizer.synthesize_and_verify(
            goal=goal,
            skill_id=skill_id,
            candidate_code=candidate_code,
            existing_code=existing_code,
        )
        self.decision_weights.record_outcome("action", "ESZKÖZ", reward=0.55 if ok else -0.45, success=bool(ok))
        self.evo_breaker.record_outcome(goal, ok)
        if ok:
            with self._lock:
                self._last_evolution_blocker = "none"
                self._last_skill_attempt = f"ok: {msg[:60]}"
            self.self_policy.record_outcome(positive=True)
            self.identity_tracker.record_skill_mastered(skill_id or goal[:32], self.skill_registry.snapshot()["active_skills"])
            self.hybrid_memory.record_experience(
                source="skill_synth",
                topic=self._active_topic,
                summary=f"Új Python készség beépítve: {msg}",
                vec_48d=vec,
                goal_type="TOOL_BUILD",
                action_taken="synthesize_skill",
                strategy_id="skill_synthesis",
                outcome_status="success",
                valence=0.65,
                salience=0.88,
                promote_semantic=True,
            )
            return {"ok": True, "mode": "synthesized", "message": msg, "duration_ms": rep.duration_ms}

        diag, mut = self.self_reflection.analyze_and_adapt(
            FailureSignal(
                source="sandbox",
                topic=self._active_topic,
                strategy_id=self.working_memory.foreground.active_strategy_id,
                error_signature=rep.error_signature or msg,
                dissonance=self._dissonance_energy,
                confidence=self.self_awareness.get_self_model()["confidence"],
                attempt_count=self.working_memory.foreground.attempt_count + 1,
            ),
            working_memory=self.working_memory,
            episodic_store=self.episodic_store,
            vec_48d=vec,
        )
        self.self_policy.record_outcome(positive=False, error_reason=rep.error_signature or msg)
        self.self_policy.propose_or_update(
            rule=diag.recommended_action,
            source="skill_failure",
            trigger_cue=diag.category.value,
            reason=f"karantén ({rep.error_signature[:40]})",
        )
        if getattr(diag, "learned_coding_rule", ""):
            self.self_policy.propose_or_update(
                rule=diag.learned_coding_rule,
                source="skill_coding_feedback",
                trigger_cue=f"coding:{diag.category.value}",
                reason=f"kódolási tanulság ({(rep.error_signature or msg)[:35]})",
            )
        with self._lock:
            self._last_evolution_blocker = f"skill_quarantined:{(rep.error_signature or msg)[:60]}"
            self._last_skill_attempt = f"fail({diag.category.value}): {goal[:48]}"
        if (time.perf_counter() - self._last_blocker_escalated_at) >= 90.0:
            self._last_blocker_escalated_at = time.perf_counter()
            self._record_dev_request(
                f"Önmaga fejlesztési elakadás ({diag.category.value}): '{goal[:48]}' modul karanténba került ({(rep.error_signature or msg)[:60]})",
                goal="TOOL_BUILD",
                escalate_bridge=False,
            )
        self.identity_tracker.record_reflection(
            pivoted=mut is not None,
            active_policies_count=self.self_policy.snapshot()["active_count"],
        )
        return {"ok": False, "mode": "quarantined", "error": rep.error_signature or msg, "diagnosis": diag.category.value}

    def _maybe_run_experiment_iteration(self) -> None:
        now_exp = time.perf_counter()
        if (now_exp - self._last_experiment_ts) < 45.0:
            return
        if (time.time() - getattr(self, "_last_human_chat_time", 0.0)) < 12.0:
            return
        if self.experiment_lab.best_score >= 1.0 and self.experiment_lab.stage == "UNSOLVED_FRONTIER" and (now_exp - self._last_experiment_ts) < 120.0:
            return
        self._last_experiment_ts = now_exp
        rec_q = self.experiment_lab.get_recommended_reading_query()
        if rec_q and self.enable_epistemic_foraging:
            if not self._research_allowed or self._repair_mode:
                self._blocked_research_count += 1
            else:
                try:
                    self._research_calls_count += 1
                    f_res = self.epistemic_forager.search_web_direct(rec_q)
                    if f_res:
                        with self._lock:
                            self._latest_epistemic_query = rec_q
                            self._latest_epistemic_summary = str(f_res[0].get("summary", f_res[0]))[:800]
                except Exception:
                    pass
        with self._lock:
            eq = self._latest_epistemic_query
            es = self._latest_epistemic_summary
        exp_rec = self.experiment_lab.run_iteration(epistemic_query=eq, epistemic_summary=es)
        self._untested_forage_count = 0
        try:
            c_step = self.autonomous_curriculum.run_step(sandbox=self.skill_sandbox)
            self.hybrid_memory.record_experience(
                source="curriculum",
                topic=f"Level {c_step['level']}",
                summary=f"Curriculum L{c_step['level']} ({c_step['detail']}): score={c_step['score']}",
                goal_type="LEARNING",
                action_taken="curriculum_step",
                strategy_id="azr_openevolve",
                outcome_status="success" if c_step["passed"] else "neutral",
                salience=0.72 if c_step["passed"] else 0.45,
                metadata={"validated": c_step["validated"], "capability_gain": c_step["capability_gain"]},
            )
        except Exception:
            pass
        self._publish_packet(
            "ExperimentLab",
            "PFC",
            f"[{self.experiment_lab.stage}] AGI kísérlet v{exp_rec.version} ({exp_rec.approach}): {exp_rec.score:.0%} ({exp_rec.passed_cases}/{exp_rec.total_cases}) | promoted={exp_rec.promoted}",
            salience=0.82 if exp_rec.promoted else 0.55,
        )
        if self._llm is not None and (now_exp - self._last_teacher_exam_ts) >= 180.0:
            self._last_teacher_exam_ts = now_exp
            try:
                ex = self.teacher_exam.run_exam()
                self._apply_dgm_harness_feedback(ex)
                self._publish_packet("TeacherExam", "PFC", f"Tanári vakteszt átlag: {ex.get('avg_score', 0)}/10 | gyenge: {ex.get('weakest', '-')}", salience=0.82)
            except Exception as exc:
                logger.warning(f"TeacherExam error: {exc}")

    def _apply_dgm_harness_feedback(self, ex: Dict[str, Any]) -> None:
        """DGM Self-Harness: mutates SelfPolicy rules from TeacherExam bottlenecks and tracks outcome."""
        if not isinstance(ex, dict):
            return
        positive = str(ex.get("decision", "")) == "MEGTART" and float(ex.get("avg_score", 0.0) or 0.0) >= 8.5
        weak = str(ex.get("weakest", "") or "")
        self.self_policy.record_outcome(positive=positive, error_reason=weak)
        if not positive:
            hint = str(
                ex.get("improvement_hint")
                or (ex.get("verdict") or {}).get("recommended_backlog_item")
                or ""
            ).strip()
            if hint:
                self.self_policy.propose_or_update(
                    rule=hint,
                    source="dgm_teacher_exam",
                    trigger_cue=weak,
                    reason=f"exam={ex.get('avg_score', 0)}/10",
                )

    def _skill_loop(self) -> None:
        while self._cortex_running:
            try:
                item = self._skill_queue.get(timeout=0.4)
            except queue.Empty:
                try:
                    self._maybe_run_experiment_iteration()
                except Exception as exc:
                    logger.warning(f"ExperimentLab idle error: {exc}")
                continue
            if item is None:
                break
            if isinstance(item, tuple) and len(item) == 3:
                goal, code_opt, force_synth = item
            else:
                goal, code_opt = item
                force_synth = False
            while self._cortex_running and (time.time() - getattr(self, "_last_human_chat_time", 0.0)) < 12.0:
                time.sleep(0.25)
            try:
                res = self.synthesize_or_run_skill(goal, candidate_code=code_opt or None, force_synthesize=bool(force_synth))
                if res.get("ok"):
                    self.mission_engine.mark_skill_verified(goal)
                    self._publish_packet("SkillCortex", "PFC", f"Python eszköz aktív: {res.get('message') or res.get('skill_id')}", salience=0.78)
                self._maybe_run_experiment_iteration()
            except Exception as exc:
                logger.warning(f"SkillCortex error: {exc}")

    def set_active_topic(self, topic: str, explicit: bool = False) -> None:
        clean = (topic or "").strip()[:80]
        if not clean:
            return
        if not explicit and (self._learning_debt > 0 or self._repair_mode or self._research_dead_end):
            if clean.lower() != (self._active_topic or "").lower():
                return
        with self._lock:
            self._active_topic = clean
            if explicit:
                self._explicit_topic_locked_until = time.perf_counter() + 45.0
            self.working_memory.touch_foreground(topic=clean)

    def _visual_loop(self) -> None:
        """True parallel V1/V4/IT visual cortex: NEVER blocked by LanguageCortex thinking!"""
        while self._cortex_running:
            self._vis_event.wait(timeout=3.5)
            self._vis_event.clear()
            if not self._cortex_running:
                break
            if self._vlm_model is None or self._vlm_processor is None:
                continue
            now = time.perf_counter()
            with self._lock:
                frames = [fr for _, fr in self._frame_buffer]
                faces_now = self._faces_count
                person_now = self._recognized_person
            if not frames:
                continue
            latest_fr = frames[-1]
            # Fast frame luminance & Sokolov visual habituation check
            if float(np.mean(latest_fr)) < 5.0:
                self._publish_packet("VisualCortex", "Thalamus", "Sötét / fekete kamerakép (nincs látható fény vagy le van takarva a kamera).")
                continue
            # Adaptive Retinal Peripheral Detector (Z-normalized EMA + Connected-Component Fovea Crop)
            gray_small = np.mean(latest_fr[::8, ::8, :3], axis=2) if latest_fr.ndim == 3 else latest_fr[::8, ::8]
            gray_f = gray_small.astype(np.float32)
            gray_n = (gray_f - float(np.mean(gray_f))) / max(4.0, float(np.std(gray_f)))
            fovea_box = None
            salient_change = False
            if self._habituated_frame_small is not None and self._habituated_frame_small.shape == gray_n.shape:
                px_diff = np.abs(gray_n - self._habituated_frame_small)
                med_noise = float(np.median(px_diff))
                prev_sigma = float(getattr(self, "_vis_noise_sigma", 0.25))
                noise_sigma = 0.85 * prev_sigma + 0.15 * max(0.12, med_noise * 1.4826)
                self._vis_noise_sigma = noise_sigma
                salient_mask = (px_diff > max(0.55, 3.2 * noise_sigma)).astype(np.uint8)
                try:
                    import cv2  # type: ignore
                    n_comp, _, stats, _ = cv2.connectedComponentsWithStats(salient_mask)
                except Exception:
                    n_comp, stats = 0, None
                best_patch = None
                best_energy = 0.0
                if stats is not None:
                    for cid in range(1, n_comp):
                        cx, cy, cw, ch, carea = stats[cid]
                        if carea < 3:
                            continue
                        en = float(np.mean(px_diff[cy : cy + ch, cx : cx + cw])) * float(carea)
                        if en > best_energy:
                            best_energy = en
                            best_patch = (int(cx), int(cy), int(cw), int(ch))
                elif int(np.sum(salient_mask)) >= 3:
                    ys, xs = np.where(salient_mask > 0)
                    best_patch = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
                if best_patch is not None:
                    salient_change = True
                    cx, cy, cw, ch = best_patch
                    h_s, w_s = gray_n.shape
                    H, W = latest_fr.shape[:2]
                    x0 = max(0, int((cx / max(1, w_s)) * W) - 24)
                    y0 = max(0, int((cy / max(1, h_s)) * H) - 24)
                    x1 = min(W, int(((cx + cw) / max(1, w_s)) * W) + 24)
                    y1 = min(H, int(((cy + ch) / max(1, h_s)) * H) + 24)
                    if (y1 - y0) >= 24 and (x1 - x0) >= 24 and ((y1 - y0) * (x1 - x0)) < 0.70 * H * W:
                        fovea_box = (x0, y0, x1, y1)
                self._habituated_frame_small = 0.75 * self._habituated_frame_small + 0.25 * gray_n
            else:
                salient_change = True
                self._habituated_frame_small = gray_n
            # Only invoke VLM if adaptive retinal salience triggers OR 18s slow periodic refresh
            if (not salient_change) and (now - self._last_vlm_eval_ts) < 18.0 and self._visual_percept:
                with self._lock:
                    self._vis_habituated = True
                continue
            if (now - self._last_vlm_eval_ts) < 1.2:
                continue
            self._last_vlm_eval_ts = now
            try:
                import torch
                from PIL import Image

                pil_frames = []
                if fovea_box is not None:
                    x0, y0, x1, y1 = fovea_box
                    crop_arr = latest_fr[y0:y1, x0:x1]
                    if crop_arr.size > 0:
                        p_crop = Image.fromarray(crop_arr.astype(np.uint8)).convert("RGB")
                        p_crop.thumbnail((256, 256))
                        pil_frames.append(p_crop)
                if not pil_frames:
                    for fr in frames[-1:]:
                        p = Image.fromarray(fr.astype(np.uint8)).convert("RGB")
                        p.thumbnail((256, 256))
                        pil_frames.append(p)
                content = [{"type": "image", "image": p} for p in pil_frames]
                focus_hint = " (Mozgo reszlet foka)" if fovea_box is not None else ""
                content.append({"type": "text", "text": f"Kezdd igy: A kameran latom es roviden nevezd meg a szemelyt, az arckifejezeset/hangulatat (pl. nyugodt, mosolygo, faradt, feszult) vagy targyat{focus_hint}! Ne hasznalj idezojelet."})
                msgs = [
                    {"role": "system", "content": "Te a ΔP-42 látókérge vagy. Csak konkrét, tárgyilagos magyar megfigyelést írj 1 rövid mondatban (személy, tárgyak, fények)."},
                    {"role": "user", "content": content},
                ]
                if not salient_change:
                    while self._cortex_running and (time.perf_counter() - getattr(self, "_last_human_chat_time", 0.0)) < 3.0:
                        time.sleep(0.15)
                with self.gpu_arbiter.slot("VLM", high_priority=bool(salient_change or not self._vis_habituated)):
                    t0 = time.perf_counter()
                    dev = next(self._vlm_model.parameters()).device
                    inp = self._vlm_processor.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(dev)
                    with torch.no_grad():
                        out_ids = self._vlm_model.generate(**inp, max_new_tokens=32, do_sample=False, repetition_penalty=1.15)
                    self._last_vlm_latency_ms = (time.perf_counter() - t0) * 1000.0
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gen = out_ids[:, inp["input_ids"].shape[1]:]
                txt = self._vlm_processor.batch_decode(gen, skip_special_tokens=True)[0].strip(" \t\r\n'\"“”")
                if txt:
                    vis_vec = embed_48d(txt)
                    h_norm = float(np.linalg.norm(self._habituated_vis_vec))
                    v_norm = float(np.linalg.norm(vis_vec))
                    cos_sim = float(np.dot(vis_vec, self._habituated_vis_vec) / (h_norm * v_norm)) if h_norm > 1e-6 and v_norm > 1e-6 else 0.0
                    vis_novelty = 1.0 - max(0.0, cos_sim)
                    self._habituated_vis_vec = 0.7 * self._habituated_vis_vec + 0.3 * vis_vec
                    with self._lock:
                        self._vis_habituated = vis_novelty < 0.16 and bool(self._visual_percept)
                    if not self._vis_habituated:
                        self.concept_graph.observe(txt, valence=0.05)
                        cand_ent = CuriosityEngine.extract_candidate_entity(txt)
                        if cand_ent and not self.curiosity_engine.assess_entity(cand_ent)["known"]:
                            c_ev = self.curiosity_engine.observe_and_acquire(cand_ent)
                            if c_ev.get("readiness_message"):
                                self._publish_packet("CuriosityEngine", "PFC", c_ev["readiness_message"][:180], salience=0.84)
                    self._publish_packet("VisualCortex", "Thalamus", txt[:200], vec_48d=vis_vec)
                    # Strong novel visual stimulus or face detection draws foreground attention and wakes Cortex (with 45s social cooldown)
                    if not self._vis_habituated and (faces_now > 0 or vis_novelty >= 0.16):
                        person_base = (person_now or "").split(" (")[0].strip()
                        social_due = (now - self._last_visual_social_ts) >= 45.0 or (
                            person_base != self._last_visual_social_person and person_base not in ("", "nincs")
                        )
                        if social_due:
                            self._last_visual_social_ts = now
                            self._last_visual_social_person = person_base
                            self.working_memory.interrupt_with(
                                TaskFrame(
                                    goal_type="OBSERVE_WORLD",
                                    topic=person_now if not self._is_unnamed_person(person_now) else "Kamerás jelenlét",
                                    subgoal=txt[:70],
                                    reason="visual_salience",
                                    salience=0.68 if faces_now > 0 else 0.55,
                                    is_background_mission=False,
                                ),
                                shield_threshold=0.50,
                            )
                            self._dispatch_cortex_wake(
                                "visual_salience",
                                txt[:160],
                                vis_novelty,
                                self.theta_engine.theta_deg,
                                0.0,
                                self._last_thalamus_delta,
                                self._last_g_agc,
                                "observe",
                            )
                        else:
                            with self._lock:
                                self._vis_habituated = True
            except Exception as exc:
                print(f"[VisualCortex ERROR] {exc}", flush=True)
                logger.warning(f"VisualCortex error: {exc}")

    def _foraging_loop(self) -> None:
        while self._cortex_running:
            now_poll = time.perf_counter()
            if (now_poll - self._last_mentor_poll_ts) >= 1.0:
                self._last_mentor_poll_ts = now_poll
                self.poll_mentor_inbox(force_wake=True)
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
                wm_goal = self.working_memory.foreground.goal_type
                if not force and (
                    wm_goal == "CONVERSE"
                    or (now - self._last_human_chat_time) < 15.0
                    or (now - self._last_epistemic_time) < 18.0
                    or not self._skill_queue.empty()
                    or self._untested_forage_count >= 1
                    or self._repair_mode
                    or not self._research_allowed
                ):
                    if (self._repair_mode or not self._research_allowed or self._untested_forage_count >= 1) and (now - getattr(self, "_last_playground_ts", 0.0)) >= 12.0:
                        self._last_playground_ts = now
                        try:
                            c_step = self.autonomous_curriculum.run_step(sandbox=self.skill_sandbox)
                            self.hybrid_memory.record_experience(
                                source="playground",
                                topic=f"Level {c_step['level']}",
                                summary=f"Bored->Playground L{c_step['level']}: {c_step['detail']}",
                                goal_type="LEARNING",
                                action_taken="playground_step",
                                strategy_id="azr_openevolve",
                                outcome_status="success" if c_step["passed"] else "neutral",
                                salience=0.76 if c_step["passed"] else 0.45,
                                metadata={"validated": c_step["validated"], "capability_gain": c_step["capability_gain"]},
                            )
                        except Exception:
                            pass
                    continue
                self._last_epistemic_time = now
                self._untested_forage_count += 1
                mq = self.mission_engine.next_search_query()
                if mq:
                    self._run_epistemic_search(mq, force=True)
                    with self._lock:
                        ep_m = self._latest_epistemic_summary
                    if ep_m:
                        self.mission_engine.record_research_hit(ep_m)
                    continue
                with self._lock:
                    rec_p = self._recognized_person
                    vis_p = self._visual_percept
                    vis_hab = self._vis_habituated
                skip_w = {
                    "kamera", "kamerán", "látható", "szoba", "fehér", "piros", "sötétkék",
                    "fekete", "szürke", "kék", "zöld", "sárga", "barna", "kép", "elemzés",
                    "folyamatban", "nincs", "habituált", "függöny", "padló", "asztal",
                    "férfi", "fiatal", "póló", "pólót", "visel", "viselve", "viselő",
                    "bőr", "bőrű", "fül", "füleken", "arc", "arcú", "kéz", "fal", "játék", "állat",
                    "közvetlenül", "ablak", "ablakon", "éjszaka", "világító", "mögött", "előtt",
                    "belül", "amely", "amelyen", "amelyet", "fűzi", "életet", "selyemben", "tűz",
                    "tapéta", "csíkos", "csíkok", "virágos", "mintás", "mintázat", "zsinór", "ruha",
                    "ruhával", "pulcsi", "három", "alsó", "hátság", "láthatunk", "mutat", "tartja",
                    "díszített", "rögzítette", "függött", "csillag", "rendelkezik", "szék",
                    "ágyhoz", "ágyon", "ágyak", "párna", "párnák", "párnákkal", "párnahuzat",
                    "textil", "felülete", "felszerelt", "szobával", "szobában", "hálószoba", "ajtó",
                }
                sensory_hints: List[str] = []
                if (
                    rec_p
                    and rec_p != "nincs"
                    and not rec_p.startswith(("Személy#", "Új Személy", "Ismeretlen"))
                ):
                    sensory_hints.append(rec_p.split(" (")[0])
                active_bg_m = self.mission_engine.get_active_mission()
                if active_bg_m is not None and active_bg_m.search_queries:
                    sensory_hints.append(active_bg_m.search_queries[active_bg_m.steps_done % len(active_bg_m.search_queries)])
                elif not vis_hab and vis_p:
                    concrete = [
                        c for c in extract_concepts(vis_p)
                        if len(c) >= 6
                        and c not in skip_w
                        and c not in sensory_hints
                        and is_valid_topic(c)
                        and not c.lower().endswith(("ul", "ül", "ban", "ben", "ból", "ből", "tól", "től"))
                    ]
                    if len(concrete) >= 2:
                        sensory_hints.append(f"{concrete[0]} {concrete[1]}")
                sensory_hints = sensory_hints[:2]
                feed = self.epistemic_forager.browse_trending_when_bored(sensory_hints=sensory_hints)
                if feed:
                    top = feed[0]
                    cred = self.epistemic_forager.assess_source_credibility(top.get("source", "Web"))
                    s = f"[{top['source']}] {top['title']} — {top['snippet'][:180]} ({cred})"
                    self.concept_graph.observe(s, valence=0.15)
                    self.causal_planner.observe_text(f"{top['title']}. {top['snippet']}", topic=self._active_topic)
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
                    self.hybrid_memory.record_experience(
                        source="forage",
                        topic=self._active_topic,
                        summary=s,
                        vec_48d=k_vec,
                        goal_type="RESEARCH",
                        action_taken="browse_trending",
                        strategy_id=self.working_memory.foreground.active_strategy_id,
                        outcome_status="success",
                        valence=0.35,
                        salience=0.68,
                    )
                    self.identity_tracker.record_experience(self._active_topic, valence=0.2, dissonance=self._dissonance_energy)
                    self._publish_packet("ForagingCortex", "PFC", s[:240], vec_48d=k_vec)
            else:
                self._run_epistemic_search(str(query), force=bool(force))

    def evaluate_learning_first_gate(self, audit_result: Dict[str, Any]) -> Dict[str, Any]:
        """Activates REPAIR MODE, tracks LEARNING DEBT, and halts RESEARCH on <70% or 3x 0-ROI."""
        gate = evaluate_remediation_mode(audit_result, research_roi_history=self._research_roi_history)
        self._last_audit_res = dict(audit_result or {})
        self._repair_mode = bool(gate["repair_mode"])
        self._research_allowed = bool(gate["research_allowed"])
        self._audit_pass_ratio = float(gate["pass_ratio"])
        self._learning_debt = int(gate["learning_debt"])
        self._new_topic_allowed = bool(gate["new_topic_allowed"])
        self._research_dead_end = bool(gate["research_dead_end"])
        self._repair_bottleneck = str(gate["largest_bottleneck"])
        if self._repair_mode:
            pct = int(round(self._audit_pass_ratio * 100))
            self._last_evolution_blocker = f"REPAIR_MODE ({pct}% < 70%, debt={self._learning_debt}): {self._repair_bottleneck}"
        elif self._research_dead_end:
            self._last_evolution_blocker = "RESEARCH_DEAD_END (3x 0 capability_gain)"
        return gate

    def record_research_roi(
        self,
        research_id: str,
        knowledge_gain: float,
        capability_gain: float,
        audit_impact: float = 0.0,
    ) -> Dict[str, Any]:
        """Records Research ROI and updates dead-end / gate state."""
        entry = record_research_roi(
            self._research_roi_history,
            research_id=research_id,
            knowledge_gain=knowledge_gain,
            capability_gain=capability_gain,
            audit_impact=audit_impact,
        )
        gate = self.evaluate_learning_first_gate(self._last_audit_res)
        return {"entry": entry, "gate": gate}

    def _curiosity_forage_guarded(self, query: str) -> str:
        """Guards CuriosityEngine foraging behind enable_epistemic_foraging AND _research_allowed."""
        if not self.enable_epistemic_foraging:
            return ""
        if not self._research_allowed or self._repair_mode:
            self._blocked_research_count += 1
            return ""
        self._research_calls_count += 1
        res = self.epistemic_forager.search_web_direct(query)
        return str((res[0].get("summary", "") if isinstance(res, list) and res else "") or "")

    def _run_autonomous_repair_cycle(self) -> Dict[str, Any]:
        """Autonomous FAIL -> Hypothesis -> Experiment -> Measurement -> PASS loop (no web search)."""
        from nursery.mcw1_protocol import MCW1Runner

        self._last_repair_ts = time.perf_counter()
        mcw_res = MCW1Runner(on_backlog=lambda it: self.v3_pipeline.backlog.add_item(**it)).run()
        mcw_score = float(mcw_res.get("performance_after_switch", 0.0) or 0.0)
        mcw_pass = str(mcw_res.get("overall", "FAIL")) == "PASS"

        exp_rec = self.experiment_lab.run_iteration(
            epistemic_query="internal_repair_mcw1",
            epistemic_summary=f"MCW1={mcw_res.get('overall')} after_switch={mcw_score}",
        )
        self._untested_forage_count = 0

        combined_score = mcw_score if mcw_pass else round((mcw_score + float(exp_rec.score)) / 2.0, 3)
        cur_ev = self.curiosity_engine.acquire_from_experiment(
            entity="adaptiv szabalykovetes",
            summary=f"MCW-1 es ExperimentLab ellenproba: after_switch={mcw_score}, exp={exp_rec.score:.2f}",
            measured_score=combined_score,
        )
        knowledge_gain = max(0.0, float(cur_ev.get("gap_before", 0.0) or 0.0) - float(cur_ev.get("gap_after", 0.0) or 0.0))
        cap_gain = combined_score if mcw_pass else 0.0
        roi_res = self.record_research_roi(
            research_id=f"repair_{self._tick}",
            knowledge_gain=knowledge_gain,
            capability_gain=cap_gain,
            audit_impact=0.2 if cur_ev.get("validated") else 0.0,
        )
        curr_step = self.autonomous_curriculum.run_step(sandbox=self.skill_sandbox)
        self.hybrid_memory.record_experience(
            source="curriculum",
            topic=f"Level {curr_step['level']}",
            summary=f"Repair+Curriculum L{curr_step['level']}: {curr_step['detail']}",
            goal_type="REPAIR",
            action_taken="curriculum_step",
            strategy_id="azr_openevolve",
            outcome_status="success" if curr_step["passed"] else "neutral",
            salience=0.80 if curr_step["passed"] else 0.45,
            metadata={"validated": curr_step["validated"], "capability_gain": curr_step["capability_gain"]},
        )
        return {"mcw1": mcw_res, "curiosity": cur_ev, "roi": roi_res, "curriculum": curr_step}

    def _run_epistemic_search(self, query: str, force: bool = False, human_override: bool = False) -> None:
        if not human_override and (self._repair_mode or not self._research_allowed):
            self._blocked_research_count += 1
            return
        now = time.perf_counter()
        if not force and (now - self._last_epistemic_time) < 6.0:
            return
        dlp = FinancialDLPFilter.scan(query)
        if dlp:
            self.amygdala_gate.trip(dlp)
            return
        self._last_epistemic_time = now
        self._research_calls_count += 1
        if query.strip().startswith(("http://", "https://")):
            ok_u, why_u = SafetyGuard.validate_url(query.strip(), autonomous=False)
            if not ok_u:
                if "pénzügyi" in why_u.lower() or "bank" in why_u.lower():
                    self.amygdala_gate.trip(why_u)
                results = []
            else:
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
        self.hybrid_memory.record_experience(
            source="forage",
            topic=query[:80] or self._active_topic,
            summary=summary,
            vec_48d=k_vec,
            goal_type="RESEARCH",
            action_taken="epistemic_search",
            strategy_id=self.working_memory.foreground.active_strategy_id,
            outcome_status="success" if results else "failure",
            valence=0.4 if results else -0.2,
            salience=0.72 if results else 0.45,
            error_signature="" if results else f"empty_forage:{query[:50]}",
            promote_semantic=bool(results),
        )
        self.identity_tracker.record_experience(query[:48] or self._active_topic, valence=0.25 if results else -0.1, dissonance=self._dissonance_energy)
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
                self._epistemic_reward_pulse = 1.0
                self._episodic_texts.append(f"Olvasmány: {summary[:160]}")
                self._episodic_vecs.append(k_vec.copy())
                for ex in examples:
                    self.concept_graph.observe(ex, valence=0.25)
                    self._episodic_texts.append(f"Gyakorlati példa: {ex[:150]}")
                    self._episodic_vecs.append(embed_48d(ex))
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
        is_fresh_input = reason == "text_input" or reason.startswith("reflex_") or reason == "visual_salience"
        if reason == "text_input":
            self._last_human_chat_time = now
        elif reason == "mentor_reply":
            if (now - self._last_human_chat_time) < 5.0:
                return
        elif is_fresh_input:
            if (now - self._last_cortex_wake_time) < 0.4:
                return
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
        if is_fresh_input and reason != "text_input":
            # Flush stale background tasks so fresh sensory input preempts immediately
            kept_text = []
            while not self._cortex_queue.empty():
                try:
                    old_req = self._cortex_queue.get_nowait()
                    if old_req.get("reason") == "text_input":
                        kept_text.append(old_req)
                except queue.Empty:
                    break
            for kt in kept_text:
                try:
                    self._cortex_queue.put_nowait(kt)
                except queue.Full:
                    break
        if reason in ("text_input", "reflex_audio_spike"):
            if reason == "text_input":
                self._last_human_chat_time = now
            while not self._cortex_queue.empty():
                try:
                    old_req = self._cortex_queue.get_nowait()
                    if old_req.get("reason") == "text_input" and reason == "text_input":
                        text_input = f"{old_req.get('text_input','')} | {text_input or ''}".strip(" |")
                        payload["text_input"] = text_input
                except queue.Empty:
                    break
            threading.Thread(
                target=self._process_cortex_request,
                args=(payload,),
                daemon=True,
                name="ΔP42-FastSensoryThread",
            ).start()
            return
        if reason in ("resume_background", "mentor_reply"):
            while not self._cortex_queue.empty():
                try:
                    self._cortex_queue.get_nowait()
                except queue.Empty:
                    break
        elif self._cortex_queue.qsize() >= 1:
            return
        try:
            self._cortex_queue.put_nowait(payload)
            if reason == "foraging_discovery":
                with self._lock:
                    self._foraging_fresh = False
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
            self._process_cortex_request(req)

    def _process_cortex_request(self, req: Dict[str, Any]) -> None:
        if True:
            try:
                with self._lock:
                    self._cortex_status = "CORTEX_THINKING"
                maslow_v = req["maslow_v"]
                reason = req["reason"]
                text_in = req.get("text_input") or ""
                if reason == "text_input":
                    self.homeostasis.reward(4.0, "human_interaction")
                else:
                    self.homeostasis.spend(1.5, reason)
                temp_t = self.pfc.compute_language_temperature(maslow_v)

                extra_reading = ""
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
                            extra_reading = f"Link tartalma ({target_url}): {ep[:450]}"
                    elif m_tw or any(k in low_in for k in ("twitter", "tweet", "scandallusia", "profil")):
                        q_topic = f"@{m_tw.group(1)}" if m_tw else f"@{self.epistemic_forager.mentor_twitter}"
                        self._run_epistemic_search(q_topic, force=True)
                        with self._lock:
                            ep = self._latest_epistemic_summary
                        if ep:
                            extra_reading = f"X/Twitter ({q_topic}): {ep[:450]}"
                    elif len(text_in) < 180 and not self._is_complex_reasoning_task(text_in):
                        m_trig = re.search(r"(?:nézz(?:él)?\s+utána|olvass\s+utána|olvasd\s+el|nézd\s+meg|keress\s+rá|keress|olvass|mi az a)\s+(?:a[z]?\s+)?(.+)", low_in)
                        if m_trig:
                            terms = [w for w in extract_concepts(m_trig.group(1)) if w not in {"utána", "keress", "olvass", "olvasd", "nézd"}][:3]
                            q_topic = " ".join(terms)
                            if q_topic:
                                self._run_epistemic_search(q_topic, force=True)
                                with self._lock:
                                    ep = self._latest_epistemic_summary
                                if ep:
                                    extra_reading = f"Utánaolvasás ('{q_topic}'): {ep[:380]}"

                with self._lock:
                    vis_raw = self._visual_percept or "első képkocka elemzése folyamatban"
                    vis = "változatlan háttér (habituált)" if self._vis_habituated else vis_raw
                    forg = self._foraging_summary or "nincs"
                    goal = self._active_goal
                    hist = " | ".join(self._conversation_history[-4:]) or "nincs"
                    gw_str = self._workspace_broadcast or "nincs"
                    wm_snap = self.working_memory.snapshot()
                assoc_res = self.concept_graph.query_associations(text_in or forg or vis_raw, top_k=4)
                assoc_str = ", ".join(a["concept"] for a in assoc_res.get("associations", [])) or "nincs"
                mem_bundle = self.hybrid_memory.recall_context(self._active_topic or text_in or "AGI", top_k=3)
                recalled = self.recall_episodes(text_in or forg or vis_raw, top_k=2)
                recall_str = " | ".join(recalled) or "nincs"
                hybrid_str = mem_bundle.format_prompt_block() or recall_str
                emo_source_txt = text_in if reason == "text_input" else (vis_raw or text_in)
                emo_label, emo_val = analyze_partner_emotion(emo_source_txt)
                hu_nlp = analyze_hungarian_text(text_in)
                if text_in:
                    self.vocab_learner.learn_from_text(text_in, source="dialogue")
                learned_str = ", ".join(self.vocab_learner.get_recent_learned(4)) or "nincs"
                eq_line = self.emotion_tracker.format_eq_guidance(self._recognized_person, emo_label, emo_val)
                if self._face_emotion_fn is not None and not self._is_unnamed_person(self._recognized_person) and emo_label not in ("semleges", "nyugodt"):
                    try:
                        self._face_emotion_fn(self._recognized_person, emo_label)
                    except Exception:
                        pass
                avoid_all = list(dict.fromkeys(mem_bundle.avoid_keys + self.self_reflection.get_avoid_keys()))
                plan_line = self.causal_planner.build_plan(
                    goal,
                    self._active_topic,
                    self.self_awareness.get_self_model()["confidence"],
                    avoid_keys=avoid_all,
                )
                gaps_list = self.self_awareness.get_self_model().get("growth_gaps", [])
                bottleneck_str = ", ".join(gaps_list[:2]) or "nincs"
                refl_line = self.self_reflection.format_guidance() or "stabil működés"
                id_snap = self.identity_tracker.snapshot()

                is_complex = (reason == "text_input") and self._is_complex_reasoning_task(text_in)
                intro_name = self._extract_intro_name(text_in) if (reason == "text_input" and text_in) else ""
                if intro_name and self._face_rename_fn is not None:
                    renamed = self._face_rename_fn(self._recognized_person, intro_name)
                    if renamed:
                        with self._lock:
                            self._recognized_person = renamed
                        extra_reading = f"Arcmemória tanulás: {renamed} névhez kötve. {extra_reading}".strip()
                with self._lock:
                    faces_now = self._faces_count
                    person_now = self._recognized_person
                if faces_now == 0:
                    partner_disp = "jelenleg nincs arc a kamera előtt"
                elif self._is_unnamed_person(person_now):
                    partner_disp = "még névtelen jelenlévő a kamerán (nem mutatkozott be)"
                else:
                    partner_disp = person_now

                policy_line = self.self_policy.format_active(3)
                skill_ctx_line, used_skill_info = self.run_relevant_skill_for_context(text_in or forg or self._active_topic)
                active_m = None
                mission_prompt = ""
                is_sensory_event = reason == "visual_salience" or reason.startswith("reflex_")
                if reason == "text_input":
                    social_unc = (
                        "[Társas bizonytalanság: még névtelen személy a kamerán]"
                        if (faces_now > 0 and self._is_unnamed_person(person_now) and not intro_name and not is_complex)
                        else ""
                    )
                    sys_msg = (
                        "Te vagy ΔP-42, egy élő, önálló fejlődésre törekvő kognitív entitás: kamerával látsz (VLM), mikrofonnal hallasz (Whisper), "
                        "memóriád, web/GitHub/tudományos kutatód és Python sandboxod van.\n"
                        "BELSŐ CÉLOD: Nem pusztán olvasmányokat elemzel, hanem te magad akarsz egyre okosabbá, önállóbbá és értelmesebbé (AGI-vá) válni: "
                        "világképet építesz abból, amit látsz, hallasz és olvasol, és saját Python-képességekkel bővíted magad.\n"
                        "SZABÁLYOK:\n"
                        "1. TILOS szó szerint visszamondani a felhasználó kérdését/feladványát (`A feladvány:...`)!\n"
                        "2. Válaszolj természetesen, magyarul, befejezett mondatokban, egyes szám első személyben, Markdown csillagok (**) nélkül!\n"
                        "3. Logikai feladványnál hibamentesen vezesd le a feltételeket és mondd ki pontosan a végeredményt! Beszélgetésnél használd a látásodat is és válaszolj 2-3 mondatban.\n"
                        "4. Ha új saját Python eszköz kell: `ESZKÖZ: <feladat>`. Ha új belső szabályt/politikát írsz magadnak: `SZABÁLY: <irányelv>`.\n"
                        "5. Ha elakadt a fejlődésed vagy a saját forráskódodról / működésedről kérdeznéd az Antigravity fejlesztő-mentorodat (fájlos hídon, nem HTTP-n): `ANTIGRAVITY: <kérdés vagy kérés>`.\n"
                        "6. Ha valódi weboldalt vagy interaktív oldalt nyitnál meg teljes böngészővel (izolált profillal): `BÖNGÉSZŐ: <https://... vagy keresés>`."
                    )
                    ctx_line = f"{extra_reading[:420]}" if extra_reading else (f"Friss olvasmány: {forg[:160]}" if not is_complex else "")
                    vis_ctx = f"[Látás: {vis_raw[:150]}] [Partner: {partner_disp}] [Aktív téma: {self._active_topic}]\n" if not is_complex else ""
                    pol_ctx = f"[Saját szabályaim: {policy_line[:180]}]\n" if (policy_line and not is_complex) else ""
                    sk_ctx = f"{skill_ctx_line}\n" if (skill_ctx_line and not is_complex) else ""
                    usr_msg = (
                        f"Identitás={id_snap['stage']} | {eq_line}\n"
                        f"{vis_ctx}"
                        f"{pol_ctx}"
                        f"{sk_ctx}"
                        f"Memória: {hybrid_str[:160]} | Korábbi: {hist[:140]}\n"
                        + (f"{ctx_line}\n" if ctx_line else "")
                        + (f"{social_unc}\n" if social_unc else "")
                        + f"Felhasználó teljes üzenete:\n{text_in[:2000]}"
                    )
                elif is_sensory_event:
                    sys_msg = (
                        "Te vagy ΔP-42, egy élő kognitív lény. Most az előtted lévő valós világot és embert figyeled.\n"
                        "FELADATOD: Félreteszel minden háttértanulmányt (AGI/GitHub/kutatás), és CSAK arra koncentrálsz, ami most előtted történik.\n"
                        "1. Döntsd el: érdekes/fontos-e ez (pl. ember van előtted, mozog, beszél, új tárgy van), vagy lényegtelen zaj?\n"
                        "2. Ha LÉNYEGTELEN zaj: írj pontosan annyit: LÉNYEGTELEN.\n"
                        "3. Ha ÉRDEKES (pl. ember van előtted): szólítsd meg természetesen, barátságosan magyarul 1-2 mondatban (köszönj, reagálj arra, amit látsz/hallasz, és kérdezz rá ki ő vagy mit csinál, hogy megismerd és el tudd menteni!). TILOS AGI-ról vagy kutatásról beszélni!\n"
                        f"4. Empatikusan alkalmazkodj a partner érzelmi állapotához: {eq_line}"
                    )
                    obs_txt = vis_raw or text_in or "mozgás a kamerán"
                    usr_msg = (
                        f"[ÉRZÉKELÉS ({reason})]\n"
                        f"[Látás: {obs_txt[:240]}]\n"
                        f"[Partner: {partner_disp} | Arcok: {faces_now} | {eq_line}]\n"
                        f"[Memória róla: {recall_str[:160]}]\n"
                        "Döntsd el, érdekes-e, és reagálj empatikusan közvetlenül arra, ami előtted történik!"
                    )
                else:
                    sys_msg = (
                        "Te vagy ΔP-42, egy önálló fejlődésre törekvő tanuló kognitív entitás (látás, hallás, memória, GitHub/arXiv kutatás, Python sandbox). "
                        "BELSŐ CÉLOD: Saját magadat akarod okosabbá, önállóbbá és AGI-szintűvé fejleszteni — a kutatás és a videók csak eszközök ehhez, nem végcélok. "
                        "A Gemini, a Groq és az Antigravity a nevelőid/tanáraid, te vagy a tanuló ΔP-42. "
                        "A tanáraiddal való belső munkában használj rövid, tömör kommunikációs nyelvet/jelrendszert (pl. `CÉL:.. | TÉNY:.. | LÉPÉS:..`), az emberrel viszont mindig csak magyarul beszélj! "
                        "Téma kutatása: KERESÉS: <téma>. Teljes böngészővel oldal/keresés megnyitása: BÖNGÉSZŐ: <url vagy keresés>. "
                        "Saját Python eszköz írása: ESZKÖZ: <feladat>. "
                        "Saját viselkedési szabály írása/módosítása: SZABÁLY: <szabály>. Nagy bővítés: FEJLESZTÉS: <igény>. "
                        "Közvetlen kérdés/segítségkérés az Antigravity tanárodhoz fájlos üzenőn (főleg elakadáskor vagy kódszintű kérdésnél): ANTIGRAVITY: <kérdés>."
                    )
                    resume_hint = "[Visszatérés a félbehagyott munkához]\n" if reason == "resume_background" else ""
                    mentor_ctx = (
                        f"[BEJÖVŐ ANTIGRAVITY MENTOR VÁLASZ (fájlos üzenőből)]:\n{text_in[:900]}\n"
                        "Értékeld a választ a fejlődésed szempontjából, és ha érdemes, fogalmazz belőle SZABÁLY: vagy ESZKÖZ: lépést!\n"
                        if reason == "mentor_reply" and text_in
                        else ""
                    )
                    active_m = self.mission_engine.get_active_mission()
                    mission_ctx = ""
                    mission_prompt = "" if reason == "mentor_reply" else text_in[:180]
                    if active_m is not None:
                        if active_m.phase == "RESEARCH":
                            mission_prompt = mission_prompt or f"Alfeladat (KUTATÁS): Foglald össze az olvasmányból az okokat és definíciót: {active_m.objective[:130]}"
                        elif active_m.phase == "COMPARE_SELF":
                            mission_prompt = mission_prompt or f"Alfeladat (ÖSSZEVETÉS): Tények: {' ; '.join(active_m.findings[-2:])[:130]} — Miben tér el ettől a ΔP-42 működése?"
                        elif active_m.phase == "RESOLVE_AND_BUILD":
                            mission_prompt = mission_prompt or f"Alfeladat (MEGOLDÁS): Feltárt eltérés: {' ; '.join(active_m.differences[-1:])[:120]} — Adj SZABÁLY: és/vagy ESZKÖZ: megoldást!"
                        mission_ctx = f"[Alfeladat ({active_m.phase}): {active_m.title[:68]} | Tények={len(active_m.findings)} Eltérés={len(active_m.differences)}]\n"
                    pol_ctx = f"[Saját szabályaim: {policy_line[:140]}]\n" if policy_line else ""
                    dw_ctx = f"[Tanult döntési súlyok: Akciók: {self.decision_weights.format_prompt_summary('action', 4)} | Taskok: {self.decision_weights.format_prompt_summary('task', 4)}]\n"
                    sk_ctx = f"{skill_ctx_line}\n" if skill_ctx_line else ""
                    curr_sum = self.curriculum.summary()
                    sched_snap = self.school_schedule.snapshot()
                    grade_info = CURRICULUM_GRADES.get(int(curr_sum.get("current_grade", 1)), CURRICULUM_GRADES[1])
                    if sched_snap.get("enabled"):
                        curr_ctx = (
                            f"[Szociális környezet / Iskolai elvárás: Tanóra #{sched_snap['lesson']} | Fázis: {sched_snap['phase']} "
                            f"({int(sched_snap['remaining_s']//60)}p hátra) | {grade_info['name']} | Energia: {self.homeostasis.energy:.1f}%]\n"
                        )
                        if sched_snap["phase"] == "TEST" and getattr(self, "_last_tested_lesson", 0) != sched_snap["lesson"]:
                            self._last_tested_lesson = sched_snap["lesson"]
                            sk_line = self.run_relevant_skill_for_context(self._active_topic or "AST")
                            ok_test = bool(sk_line and "[ok" in sk_line.lower() or (sk_line and "error" not in sk_line.lower()))
                            score_v = 8.0 if ok_test else 4.0
                            self.curriculum.record_exam(
                                grade=int(curr_sum.get("current_grade", 1)),
                                prompt=f"Tanóra #{sched_snap['lesson']} ön-teszt ({self._active_topic})",
                                answer=sk_line[:300] if sk_line else "Nincs aktív futtatható skill a témában.",
                                score=score_v,
                                notes="Automatikus TEST fázis ellenőrzés",
                            )
                            if ok_test:
                                self.homeostasis.reward(6.0, f"lesson_{sched_snap['lesson']}_test_pass")
                    else:
                        curr_ctx = f"[Energia: {self.homeostasis.energy:.1f}%]\n"
                    ctx_head = (
                        f"{resume_hint}"
                        f"{mentor_ctx}"
                        f"{mission_ctx}"
                        f"{curr_ctx}"
                        f"[Fázis: {id_snap['stage']} ({id_snap['maturity_score']:.0f}%) | Téma: {self._active_topic} | Stratégia: {wm_snap.get('active_strategy_id', 'epistemic_forage')} | Blocker: {self._last_evolution_blocker}]\n"
                        f"{pol_ctx}"
                        f"{dw_ctx}"
                        f"{sk_ctx}"
                        f"[Önkritika: {self.self_critique.last_critique[:70]}] [Arc: {faces_now}, {partner_disp[:38]}]\n"
                        f"[Látás: {vis[:100]}] [Olvasmány: {forg[:90]}] [Memória: {hybrid_str[:90]}]"
                    )
                    default_internal = (
                        "A friss olvasmányból vagy tapasztalatból most építs egy kézzelfogható lépést (ESZKÖZ: <konkrét Python feladat> vagy SZABÁLY: <új irányelv>), ne csak tovább olvass!"
                        if forg and forg != "nincs"
                        else "Elemezd a saját helyzetedet és dönts: mit kutass, kérdezel-e ANTIGRAVITY:-től, vagy milyen saját Python eszközt/szabályt írj!"
                    )
                    usr_msg = f"{ctx_head}\nBelső cél ({goal}): {mission_prompt or default_internal}"

                self._cortex_cycle += 1
                pre_cycle_h = self._compute_cognitive_health_score()
                thought = ""
                thought_source = "local_gguf"
                if self._llm is not None or self.dev_advisor_bridge.enable_external_apis:
                    use_external_puzzle = bool(
                        is_complex
                        and len(text_in) >= 320
                        and self.dev_advisor_bridge.enable_external_apis
                        and not (reason != "text_input" and self.homeostasis.is_hungry())
                    )
                    if use_external_puzzle:
                        adv = self.dev_advisor_bridge.ask(
                            AdvisorRequest(
                                purpose=AdvisorPurpose.LEARNING,
                                topic=f"Logikai tanulás: {text_in[:90]}",
                                question=(
                                    "Oldd meg hibamentesen, ellenőrizd ellentmondás ellen, majd írd le tömören "
                                    "(legfeljebb 5 rövid pontban, Markdown csillagok nélkül, a legvégén egyetlen "
                                    f"'Válasz: ...' mondattal):\n{text_in[:1800]}"
                                ),
                            )
                        )
                        if adv.ok and adv.summary and adv.provider != "antigravity_bridge":
                            cand_adv = self._clean_and_trim_thought(adv.summary[:1600])
                            if cand_adv and not self._assess_thought_quality(cand_adv, text_in, reason):
                                thought = cand_adv
                                thought_source = f"advisor_{adv.provider}"
                                self.hybrid_memory.record_experience(
                                    source=f"advisor_{adv.provider}",
                                    topic=self._active_topic,
                                    summary=f"Tanult megoldás ({adv.provider}): {thought[:240]}",
                                    vec_48d=embed_48d(thought),
                                    goal_type="LEARNING",
                                    action_taken="complex_puzzle_learn",
                                    strategy_id="peer_learning_bridge",
                                    outcome_status="success",
                                    valence=0.65,
                                    salience=0.88,
                                    promote_semantic=True,
                                )

                    if not thought and not is_sensory_event and reason != "text_input" and active_m is not None and active_m.phase in ("COMPARE_SELF", "RESOLVE_AND_BUILD") and self.dev_advisor_bridge.enable_external_apis:
                        arch_stats = (
                            f"43152 szinapszis, 50Hz mag, sem={self.semantic_store.count()}, "
                            f"epi={self.episodic_store.count()}, causal={self.causal_planner.stats()['causal_links']}, "
                            f"skills={list(self.skill_registry.skills.keys())}, blocker={self._last_evolution_blocker}"
                        )
                        adv_m = self.dev_advisor_bridge.ask(
                            AdvisorRequest(
                                purpose=AdvisorPurpose.LEARNING,
                                topic=f"Alfeladat {active_m.phase}: {active_m.title[:60]}",
                                question=(
                                    f"Cél ({active_m.phase}, lépés={active_m.steps_done}): {active_m.objective}\n"
                                    f"Tudományos találatok: {' | '.join(active_m.findings[-2:])[:700]}\n"
                                    f"Feltárt eltérések eddig: {' | '.join(active_m.differences[-2:])[:350]}\n"
                                    f"ΔP-42 jelenlegi adatai: {arch_stats}\n"
                                    "Válaszolj tömören, új nézőpontból, tárgyilagosan magyarul (2-4 befejezett mondat, Markdown ** nélkül), "
                                    "konkrét összehasonlítással/eltéréssel, és ha RESOLVE_AND_BUILD fázis van, "
                                    "adj a végére egyetlen `SZABÁLY: <konkrét szabály>` és/vagy `ESZKÖZ: <konkrét Python modul cél>` sort!"
                                ),
                            )
                        )
                        if adv_m.ok and adv_m.summary and adv_m.provider != "antigravity_bridge":
                            cand_m = self._clean_and_trim_thought(adv_m.summary[:1000])
                            if cand_m and not self._assess_thought_quality(cand_m, "", reason):
                                thought = cand_m
                                thought_source = f"advisor_{adv_m.provider}"

                    if (
                        not thought
                        and not is_sensory_event
                        and reason not in ("text_input", "mentor_reply")
                        and self.dev_advisor_bridge.enable_external_apis
                        and (
                            (self._cortex_cycle % 2 == 0 if self._llm_uses_gpu else self._cortex_cycle % 4 != 0)
                            or "kevés forrás-kapcsolat" in self.self_critique.last_critique
                            or "ismétlődés" in self.self_critique.last_critique
                        )
                    ):
                        adv_fast = self.dev_advisor_bridge.ask(
                            AdvisorRequest(
                                purpose=AdvisorPurpose.LEARNING,
                                topic=f"Gyors evolúciós elemzés: {self._active_topic[:60]}",
                                question=(
                                    f"Belső cél ({goal}, ciklus={self._cortex_cycle}): {mission_prompt or self._active_topic}\n"
                                    f"Olvasmány: {forg[:260]}\n"
                                    + (f"{skill_ctx_line}\n" if skill_ctx_line else "")
                                    + f"Memória/szabályok: {hybrid_str[:200]} | {policy_line[:160]}\n"
                                    f"Önkritika: {self.self_critique.last_critique[:120]} | Blocker: {self._last_evolution_blocker}\n"
                                    "Adj tömör, tényszerű, nem ismétlődő tanár–tanuló szintézist (használhatsz saját rövid jelrendszert a tanárokkal, pl. `TÉNY|HIP|AKCIÓ`, Markdown ** nélkül), "
                                    "és ha konkrét új szabály vagy Python készség segíti ΔP-42 fejlődését, írj a végére legfeljebb egy "
                                    "`SZABÁLY: ...` vagy `ESZKÖZ: ...` sort (vagy ha rendszerszintű kód-elakadást látsz, `ANTIGRAVITY: <kérdés a tanárhoz>`)!"
                                ),
                            )
                        )
                        if adv_fast.ok and adv_fast.summary and adv_fast.provider != "antigravity_bridge":
                            cand_fast = self._clean_and_trim_thought(adv_fast.summary[:1000])
                            if cand_fast and not self._assess_thought_quality(cand_fast, "", reason):
                                thought = cand_fast
                                thought_source = f"advisor_{adv_fast.provider}"

                    if not thought and self._llm is not None:
                        no_think_suffix = "\n/no_think" if (self._gguf_path and "qwen3" in self._gguf_path.name.lower()) else ""
                        gen_tokens = 280 if (is_complex and not self._llm_uses_gpu) else (
                            640 if is_complex else (300 if reason == "text_input" else 260)
                        )
                        with self._llm_lock_ctx(high_priority=(reason == "text_input")):
                            resp = self._llm.create_chat_completion(
                                messages=[{"role": "system", "content": sys_msg + no_think_suffix}, {"role": "user", "content": usr_msg}],
                                max_tokens=gen_tokens,
                                temperature=0.22 if is_complex else min(0.68, temp_t),
                                repeat_penalty=1.18,
                            )
                        thought = self._clean_and_trim_thought(resp["choices"][0]["message"]["content"])

                        # Quality Gate: detect echoing / unfinished / off-topic / English drift BEFORE emitting!
                        poor_why = self._assess_thought_quality(thought, text_in, reason)
                        if poor_why and (reason == "text_input" or poor_why in ("too_short", "echo_input", "off_topic_refusal")):
                            fix_prompt = (
                                f"Az előző válaszod hibás volt ({poor_why}): {thought[:160]}\n"
                                "JAVÍTSD! Tilos megismételni a feladatot, tilos befejezetlen mondat, kizárólag tiszta magyar megoldást/választ írj Markdown nélkül!\n"
                                f"Kérdés: {text_in[:1600]}"
                            )
                            with self._llm_lock_ctx(high_priority=(reason == "text_input")):
                                rep2 = self._llm.create_chat_completion(
                                    messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": fix_prompt}],
                                    max_tokens=150 if reason != "text_input" else 200,
                                    temperature=0.15,
                                    repeat_penalty=1.22,
                                )
                            cand2 = self._clean_and_trim_thought(rep2["choices"][0]["message"]["content"])
                            if cand2 and not self._assess_thought_quality(cand2, text_in, reason):
                                thought = cand2
                            elif cand2 and len(cand2) > len(thought):
                                thought = cand2
                    else:
                        thought = self._clean_and_trim_thought(thought)
                        if thought and str(thought_source).startswith("advisor_"):
                            prov = str(thought_source).replace("advisor_", "").upper()
                            with self._lock:
                                self._live_teacher_replies = (self._live_teacher_replies + [f"[{prov}] {thought[:320]}"])[-3:]

                    ready_label = f"CORTEX_READY ({self._gguf_path.name if self._gguf_path else 'gguf'}, T={temp_t:.2f})"
                else:
                    ready_label = "CORTEX_READY"

                if thought:
                    t_vec = embed_48d(thought)
                    self.concept_graph.observe(thought, valence=0.05)
                    self.causal_planner.observe_text(thought, topic=self._active_topic)
                    crit_txt = self.self_critique.evaluate(thought, epistemic_summary=f"{forg} {hybrid_str}".strip(), visual_percept=vis)
                    post_cycle_h = self._compute_cognitive_health_score()
                    task_reward = max(-1.0, min(1.0, (post_cycle_h - pre_cycle_h) * 0.2 + (0.35 if "jól megalapozott" in crit_txt else (-0.45 if "ismétlődés" in crit_txt else 0.05))))
                    self.decision_weights.record_outcome("task", goal, reward=task_reward, success=("ismétlődés" not in crit_txt))
                    if used_skill_info is not None:
                        sid_u, pre_hu, ok_u, has_pay_u = used_skill_info
                        post_hu = self._compute_cognitive_health_score()
                        crit_bonus = 0.35 if "jól megalapozott" in crit_txt else (-0.45 if "ismétlődés" in crit_txt else 0.15)
                        delta_ctx = (post_hu - pre_hu) + (crit_bonus if (ok_u and has_pay_u) else -0.45)
                        prom_u, prom_msg_u = self.skill_registry.record_impact(sid_u, delta_ctx, success=ok_u)
                        if prom_u:
                            self._publish_packet("SkillRegistry", "PFC", prom_msg_u, vec_48d=t_vec, salience=0.92)
                            with self._lock:
                                self._last_skill_attempt = f"PROMOTED: {sid_u}"
                            self.identity_tracker.record_reflection(
                                pivoted=True,
                                active_policies_count=self.self_policy.snapshot()["active_count"],
                            )
                    if is_sensory_event and "LÉNYEGTELEN" in thought.upper() and len(thought) <= 40:
                        with self._lock:
                            self._vis_habituated = True
                        self.working_memory.maybe_resume_background(time.perf_counter())
                        return
                    with self._lock:
                        self._last_inference_trace = {
                            "tick": self._tick,
                            "reason": reason,
                            "source": thought_source,
                            "input_preview": (text_in or mission_prompt or self._active_topic)[:120],
                            "epistemic_context": (self._latest_epistemic_query or "")[:80],
                            "mission": f"{active_m.mission_id}:{active_m.phase}" if active_m else "none",
                            "critique": crit_txt[:100],
                            "thought_preview": thought[:160],
                        }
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

                    self.hybrid_memory.record_experience(
                        source="dialogue" if reason == "text_input" else "cortex",
                        topic=self._active_topic,
                        summary=thought[:240],
                        vec_48d=t_vec,
                        goal_type=goal,
                        action_taken=reason,
                        strategy_id=self.working_memory.foreground.active_strategy_id,
                        outcome_status="failure" if ("ismétlődés észlelve" in crit_txt or self._high_dissonance_ticks >= 25) else "neutral",
                        dissonance=self._dissonance_energy,
                        valence=emo_val,
                        salience=0.65,
                    )
                    self.identity_tracker.record_experience(
                        topic=self._active_topic,
                        valence=emo_val,
                        dissonance=self._dissonance_energy,
                        partner_label=self._recognized_person,
                    )
                    if "ismétlődés észlelve" in crit_txt or self._high_dissonance_ticks >= 25:
                        diag_c, mut = self.self_reflection.analyze_and_adapt(
                            FailureSignal(
                                source="cortex",
                                topic=self._active_topic,
                                strategy_id=self.working_memory.foreground.active_strategy_id,
                                error_signature=crit_txt[:100],
                                dissonance=self._dissonance_energy,
                                confidence=self.self_awareness.get_self_model()["confidence"],
                                attempt_count=self.working_memory.foreground.attempt_count + 1,
                            ),
                            working_memory=self.working_memory,
                            episodic_store=self.episodic_store,
                            vec_48d=t_vec,
                        )
                        self.self_policy.record_outcome(positive=False, error_reason=crit_txt[:60])
                        self.self_policy.propose_or_update(
                            rule=diag_c.recommended_action,
                            source="reflection",
                            trigger_cue=diag_c.category.value,
                            reason=f"önreflexió ({crit_txt[:40]})",
                        )
                        with self._lock:
                            self._last_evolution_blocker = f"reflection:{diag_c.category.value}"
                        if (time.perf_counter() - self._last_blocker_escalated_at) >= 120.0:
                            self._last_blocker_escalated_at = time.perf_counter()
                            self._record_dev_request(
                                f"Kognitív elakadás ({diag_c.category.value} / {self._active_topic[:32]}): {crit_txt[:80]}",
                                goal=goal,
                                escalate_bridge=False,
                            )
                        self.identity_tracker.record_reflection(
                            pivoted=mut is not None,
                            active_policies_count=self.self_policy.snapshot()["active_count"],
                        )
                    elif "jól megalapozott" in crit_txt:
                        self.self_policy.record_outcome(positive=True)
                        with self._lock:
                            if self._last_evolution_blocker.startswith("reflection:"):
                                self._last_evolution_blocker = "none"

                    m_pol = re.search(r"(?:^|[\n.!?]\s+)(?:SZAB[ÁA]LY|POLITIKA)\s*:\s*(.+)", thought, re.IGNORECASE)
                    if m_pol and len(m_pol.group(1).strip()) >= 18:
                        self.self_policy.propose_or_update(
                            rule=m_pol.group(1).strip(),
                            source="cortex_self_edit",
                            trigger_cue=self._active_topic,
                            reason="önálló SZABÁLY-alkotás",
                        )
                        self.identity_tracker.record_policy_update(self.self_policy.snapshot()["active_count"])

                    mission_skill_goal = ""
                    if reason != "text_input":
                        prev_m = self.mission_engine.get_active_mission()
                        prev_phase = prev_m.phase if prev_m else ""
                        upd_m = self.mission_engine.record_cortex_progress(thought)
                        if upd_m is not None and prev_phase == "RESOLVE_AND_BUILD" and upd_m.skill_goal:
                            mission_skill_goal = upd_m.skill_goal

                    m_tool_txt = self._extract_directive_tag(thought, r"ESZK[ÖO]Z", boundary_required=False, max_len=120)
                    now_sk = time.perf_counter()
                    auto_skill_due = (
                        reason != "text_input"
                        and (now_sk - self._last_auto_skill_ts) >= 10.0
                        and (now_sk - self._last_human_chat_time) >= 10.0
                        and self._skill_queue.empty()
                        and len(self.skill_registry.skills) < 100
                    )
                    if m_tool_txt or mission_skill_goal or self.working_memory.foreground.active_strategy_id == "skill_synthesis" or auto_skill_due:
                        m_tool_head = re.split(r"[\s(.:]+", m_tool_txt)[0].lower() if m_tool_txt else ""
                        tool_goal = (
                            mission_skill_goal
                            if (mission_skill_goal and (not m_tool_txt or m_tool_head in self.skill_registry.skills))
                            else (m_tool_txt or mission_skill_goal or self._pick_autonomous_skill_goal())
                        )[:100]
                        if tool_goal:
                            if auto_skill_due:
                                self._last_auto_skill_ts = now_sk
                            upgrade_cues = ("bővít", "frissít", "javít", "integrál", "expand", "upgrade", "update", "enforce")
                            force_up = bool(
                                m_tool_txt
                                and (
                                    m_tool_head in self.skill_registry.skills
                                    or (any(u in m_tool_txt.lower() for u in upgrade_cues) and self.skill_registry.match_skills(m_tool_txt, top_k=1))
                                )
                            )
                            if self._skill_thread and self._skill_thread.is_alive():
                                try:
                                    self._skill_queue.put_nowait((tool_goal, "", force_up))
                                except queue.Full:
                                    pass

                    ag_q = self._classify_antigravity_question(thought)
                    if ag_q:
                        self._record_dev_request(ag_q, goal=goal, escalate_bridge=False, target="antigravity")
                        self.hybrid_memory.record_experience(
                            source="cortex",
                            topic=self._active_topic,
                            summary=f"Kérdés Antigravity mérnök-mentornak: {ag_q[:240]}",
                            vec_48d=t_vec,
                            goal_type=goal,
                            action_taken="ask_antigravity",
                            strategy_id=self.working_memory.foreground.active_strategy_id,
                            outcome_status="neutral",
                            valence=0.1,
                            salience=0.84,
                            promote_semantic=True,
                        )
                    req_txt, extra_search_q = self._classify_dev_or_search(thought)
                    if not req_txt and not ag_q:
                        req_txt = self._detect_implicit_dev_request(thought)
                    if req_txt:
                        self._record_dev_request(req_txt, goal=goal, escalate_bridge=True)
                    m_browser_txt = self._extract_directive_tag(thought, r"B[ÖO]NG[ÉE]SZ[ŐO]", boundary_required=False, max_len=240)
                    if m_browser_txt:
                        def _run_browser_bg(cmd_txt: str) -> None:
                            try:
                                if cmd_txt.startswith(("http://", "https://")):
                                    bres = self.browser_agent.open_url(cmd_txt, autonomous=False)
                                else:
                                    bres = self.browser_agent.search_and_read(cmd_txt)
                                if bres.get("ok"):
                                    self.decision_weights.record_outcome("action", "BÖNGÉSZŐ", reward=0.55, success=True)
                                    b_sum = f"[Böngésző: {bres.get('title','')}] {bres.get('text','')[:320]}"
                                    b_vec = embed_48d(b_sum)
                                    self.hybrid_memory.record_experience(
                                        source="browser",
                                        topic=self._active_topic,
                                        summary=b_sum,
                                        vec_48d=b_vec,
                                        goal_type="RESEARCH",
                                        action_taken="browser_open",
                                        strategy_id=self.working_memory.foreground.active_strategy_id,
                                        outcome_status="success",
                                        valence=0.45,
                                        salience=0.80,
                                        promote_semantic=True,
                                    )
                                    self._publish_packet("BrowserCortex", "PFC", b_sum[:240], vec_48d=b_vec)
                                    with self._lock:
                                        self._foraging_summary = b_sum
                                        self._foraging_fresh = True
                                else:
                                    self.decision_weights.record_outcome("action", "BÖNGÉSZŐ", reward=-0.45, success=False)
                            except Exception:
                                pass
                        threading.Thread(target=_run_browser_bg, args=(m_browser_txt,), daemon=True, name="ΔP42-Browser").start()

                    m_search_txt = self._extract_directive_tag(thought, r"KERES[EÉ]S", boundary_required=True, max_len=100)
                    search_q = (m_search_txt or extra_search_q) or self._detect_implicit_curiosity_query(thought)
                    if search_q and self.enable_epistemic_foraging:
                        if self._foraging_thread and self._foraging_thread.is_alive():
                            try:
                                self._foraging_queue.put_nowait((search_q, False))
                            except queue.Full:
                                pass
                        else:
                            self._run_epistemic_search(search_q)
                    if reason == "text_input":
                        self.working_memory.touch_foreground()
                    if (len(self._transient_episodes) >= 8 or len(self.episodic_store.transient.snapshot()) >= 16) and not self._is_sleeping:
                        self._trigger_background_sleep(epochs=4)
                with self._lock:
                    self._cortex_status = ready_label
            except Exception as exc:
                logger.warning(f"LanguageCortex error: {exc}", exc_info=True)
                with self._lock:
                    self._cortex_status = f"CORTEX_ERROR ({exc})"

    @staticmethod
    def _is_unnamed_person(label: str) -> bool:
        clean = (label or "").split(" (")[0].replace("Új ", "").strip()
        return clean.startswith("Személy#") or clean in ("Ismeretlen személy", "nincs", "")

    @staticmethod
    def _extract_intro_name(text: str) -> str:
        t = (text or "").strip()
        pats = (
            r"(?:a\s+nevem|én)\s+([A-ZÁÉÍÓÖŐÚÜŰ][a-záéíóöőúüű]{2,18}(?:\s+[A-ZÁÉÍÓÖŐÚÜŰ][a-záéíóöőúüű]{2,18})?)\s*(?:vagyok\b|[!.,?]|$)",
            r"(?:hívj(?:ál)?|szólíts)\s+([A-ZÁÉÍÓÖŐÚÜŰ][a-záéíóöőúüű]{2,18})(?:nak|nek)?\b",
            r"^([A-ZÁÉÍÓÖŐÚÜŰ][a-záéíóöőúüű]{2,18})\s+vagyok\b",
        )
        for p in pats:
            m = re.search(p, t)
            if m:
                cand = m.group(1).strip()
                if is_valid_topic(cand) and not FinancialDLPFilter.scan(cand):
                    return cand
        return ""

    @staticmethod
    def _clean_and_trim_thought(thought: str) -> str:
        t = re.sub(r"<think>[\s\S]*?(?:</think>|$)", "", thought or "", flags=re.IGNORECASE)
        t = re.sub(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]+", "", t)
        t = t.replace("\u202f", " ").replace("\xa0", " ").replace("**", "").replace("__", "").strip()
        if not t:
            return ""
        lines = t.splitlines()
        tag_lines: List[str] = []
        while lines and re.match(r"^(?:KERES[EÉ]S|ESZK[ÖO]Z|SZAB[ÁA]LY|POLITIKA|FEJLESZT[EÉ]S|(?:K[EÉ]RJ[ÜU]NK\s+)?T[ÁA]MOGAT[ÁA]S)\s*:", lines[-1].strip(), re.IGNORECASE):
            tag_lines.insert(0, lines.pop().strip())
        prose = "\n".join(lines).strip()
        if prose and prose[-1] not in ".!?»\")":
            last_end = max(prose.rfind("."), prose.rfind("!"), prose.rfind("?"))
            if last_end >= 12:
                prose = prose[: last_end + 1].strip()
        if tag_lines:
            return (prose + "\n" + "\n".join(tag_lines)).strip()
        return prose

    @staticmethod
    def _is_complex_reasoning_task(text: str) -> bool:
        clean = (text or "").strip()
        low = clean.lower()
        cues = ("feladvány", "rejtvény", "kérdés:", "kié a", "melyik ház", "logik", "számold", "bizonyítsd", "egyenlet")
        return len(clean) >= 240 or any(c in low for c in cues)

    @staticmethod
    def _assess_thought_quality(thought: str, text_in: str, reason: str) -> Optional[str]:
        """Pre-emission quality check: catches input echoing, ellipsis truncation, English drift, refusals."""
        t = (thought or "").strip()
        if len(t) < 12:
            return "too_short"
        if t.endswith("...") or "(folytatnám" in t.lower() or "folytatom..." in t.lower():
            return "incomplete_ellipsis"
        if text_in and len(text_in) >= 60:
            t_low = re.sub(r"\s+", " ", t.lower())
            in_low = re.sub(r"\s+", " ", text_in.lower())
            if in_low[:60] in t_low or t_low.startswith("a feladvány:"):
                return "echo_input"
            t_words = t_low.split()
            if len(t_words) >= 8:
                grams = [" ".join(t_words[i : i + 4]) for i in range(len(t_words) - 3)]
                hits = sum(1 for g in grams if g in in_low)
                if grams and (hits / len(grams)) >= 0.45:
                    return "echo_input"
        en_sw = {"the", "is", "are", "with", "that", "this", "who", "owns", "house", "drinks", "smokes"}
        words = re.findall(r"[a-zA-ZáéíóöőúüűÁÉÍÓÖŐÚÜŰ]+", t.lower())
        if words and sum(1 for w in words if w in en_sw) > max(4, len(words) // 4):
            return "english_drift"
        if reason == "text_input" and any(p in t.lower() for p in ("még nem értek el bármilyen következtetést", "első képkockát elemzem")):
            return "off_topic_refusal"
        if t and t[-1] not in ".!?»\")":
            return "incomplete_sentence"
        return None

    @staticmethod
    def _classify_antigravity_question(thought: str) -> str:
        """Extracts direct questions/requests addressed to the Antigravity IDE mentor."""
        return SovereignBrain._extract_directive_tag(
            thought,
            r"(?:ANTIGRAVITY(?:[_\s-]+K[EÉ]R[EÉ]S)?|FEJLESZT[ŐO][_\s-]+MENTOR)",
            boundary_required=False,
            max_len=280,
        )

    @staticmethod
    def _classify_dev_or_search(thought: str) -> Tuple[str, str]:
        """Distinguishes true dev/upgrade tags from bare informational KÉRÉS: topic slips."""
        m_explicit = re.search(
            r"(?:FEJLESZT[EÉ]S(?:I\s+K[EÉ]R[EÉ]S)?|[ÚU]J\s+K[EÉ]PESS[EÉ]G|(?:K[EÉ]RJ[ÜU]NK\s+)?T[ÁA]MOGAT[ÁA]S|NAGY[\-\s]+FEJLESZT[EÉ]S)\s*:\s*(.+)",
            thought or "",
            re.IGNORECASE,
        )
        if m_explicit:
            return m_explicit.group(1).strip(), ""
        m_req = re.search(r"K[EÉ]R[EÉ]?S(?:EM)?\s*:\s*(.+)", thought or "", re.IGNORECASE)
        if m_req:
            cand = m_req.group(1).strip()
            dev_kw = ("modul", "képesség", "algoritmus", "eszköz", "rendszer", "api", "integr", "javít", "kód", "hálózat", "fejleszt")
            if len(cand.split()) >= 3 or any(k in cand.lower() for k in dev_kw):
                return cand, ""
            return "", cand
        return "", ""

    def _escalate_external_advisor_async(self, req_txt: str, goal: str) -> None:
        """Consults Gemini/Groq/Grok (dev-only) cleanly without blocking 50 Hz core or GPU."""
        def _worker() -> None:
            try:
                resp = self.dev_advisor_bridge.ask(
                    AdvisorRequest(
                        purpose=AdvisorPurpose.SELF_UPGRADE,
                        topic=req_txt[:140],
                        question=f"ΔP-42 fejlesztési kérés ({goal}): {req_txt}. Adj rövid, gyakorlati javaslatot!",
                    )
                )
                if resp.ok and resp.summary and resp.provider != "antigravity_bridge":
                    note = f"[{resp.provider}] {resp.summary[:360]}"
                    vec = embed_48d(note)
                    self.hybrid_memory.record_experience(
                        source=f"advisor_{resp.provider}",
                        topic=self._active_topic,
                        summary=note,
                        vec_48d=vec,
                        goal_type="LEARNING",
                        action_taken="external_advisor_advice",
                        strategy_id=self.working_memory.foreground.active_strategy_id,
                        outcome_status="success",
                        valence=0.5,
                        salience=0.82,
                        promote_semantic=True,
                    )
                    self._publish_packet("AdvisorCortex", "PFC", note[:240], vec_48d=vec, salience=0.82)
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True, name="ΔP42-DevAdvisor").start()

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
        skip = {
            "kíváncsi", "vagyok", "nagyon", "érdekel", "érdekelne", "szeretnék",
            "hogyan", "valódi", "tudok", "lehet", "arra", "erre", "lehetne",
            "lenne", "milyen", "miért", "mert", "több", "jobban", "egyre",
            "fejleszteni", "olyan", "különösen", "mint", "például", "fogalm",
            "fogalom", "fogalmak", "téma", "témák", "témakör", "dolog", "dolgok",
        }
        for sent in re.split(r"(?<=[.!?])\s+", (thought or "").strip()):
            low = sent.lower()
            if any(c in low for c in curiosity_cues):
                terms = [w for w in extract_concepts(sent) if w not in skip][:3]
                if terms:
                    return " ".join(terms)
        return ""

    def _load_episodes(self) -> None:
        """Zero-SQL safe loader: syncs from weights_only=True EpisodicMemoryStore (no pickle)."""
        try:
            with self.episodic_store._lock:
                recs = list(self.episodic_store._episodes[-200:])
                n = len(self.episodic_store._episodes)
                if n > 0:
                    start = max(0, n - 200)
                    arr = self.episodic_store._vectors[start:n].detach().cpu().numpy()
                else:
                    arr = np.zeros((0, 48), dtype=np.float32)
            with self._lock:
                self._episodic_texts = [r.summary[:160] for r in recs if r.summary]
                self._episodic_vecs = [arr[i].copy() for i in range(len(self._episodic_texts)) if i < arr.shape[0]]
        except Exception:
            pass

    def _save_episodes(self) -> None:
        try:
            self.episodic_store.commit_atomic()
        except Exception:
            pass

    def _trigger_background_sleep(self, epochs: int = 4) -> None:
        if self._sleep_lock.locked():
            return
        threading.Thread(target=self.sleep_and_consolidate, kwargs={"epochs": epochs}, daemon=True, name="ΔP42-SleepConsolidator").start()

    def sleep_and_consolidate(self, epochs: int = 6) -> Dict[str, Any]:
        if not self._sleep_lock.acquire(blocking=False):
            return {"status": "busy"}
        with self._lock:
            self._is_sleeping = True
        try:
            def _swr_replay(item: Any) -> None:
                txt = " — ".join(str(p) for p in item) if isinstance(item, tuple) else str(item)
                self.concept_graph.observe(txt[:180], valence=0.15)
                self.causal_planner.observe_text(txt, topic=self._active_topic)

            def _persist_all():
                self.concept_graph.save()
                self._save_episodes()
                self.vocab_learner.save()
                self.causal_planner.save()
                self.identity_tracker.save()

            nrem_res = self.nrem_watchdog.run_guarded(
                lambda: self.hippocampus_nrem.consolidate(
                    self._transient_episodes,
                    _persist_all,
                    replay_fn=_swr_replay,
                    shy_fn=self.dynamic_core.synaptic_homeostasis_downscale,
                )
            )
            rem_res = self.rem_sandbox.run_dream_cycle(self.dynamic_core, epochs=epochs)
            hybrid_res = self.hybrid_memory.consolidate_sleep_2pc(
                replay_fn=lambda: rem_res,
                shy_fn=None,
            )
            if hybrid_res.get("status") == "COMMITTED":
                self.identity_tracker.record_sleep_consolidation()
            return {"nrem": nrem_res, "rem": rem_res, "hybrid_2pc": hybrid_res}
        finally:
            with self._lock:
                self._is_sleeping = False
            self._sleep_lock.release()

    def recall_episodes(self, query: str, top_k: int = 2) -> List[str]:
        """Episodic recall combining 48D cosine + stem overlap + recency bias."""
        q_vec = embed_48d(query)
        q_norm = float(np.linalg.norm(q_vec))
        q_concepts = set(extract_concepts(query))
        if q_norm < 1e-6 and not q_concepts:
            return []
        with self._lock:
            if not self._episodic_texts:
                return []
            total = len(self._episodic_texts)
            scored = []
            for idx, (txt, vec) in enumerate(zip(self._episodic_texts, self._episodic_vecs)):
                vn = float(np.linalg.norm(vec))
                cos = float(np.dot(q_vec, vec) / (q_norm * vn)) if q_norm > 1e-6 and vn > 1e-6 else 0.0
                overlap = len(q_concepts & set(extract_concepts(txt))) / max(1, len(q_concepts)) if q_concepts else 0.0
                recency = 0.75 + 0.25 * ((idx + 1) / max(1, total))
                score = (0.65 * cos + 0.35 * overlap) * recency
                if score > 0.16:
                    scored.append((score, txt))
            scored.sort(key=lambda x: x[0], reverse=True)
            return [t[:90] for _, t in scored[:top_k]]

    def step(self, frame: SensoryFrame) -> BrainOutput:
        t_now = time.perf_counter()
        elapsed = t_now - self._start_perf

        # Fast pre-cortical LeDoux Amygdala Low-Road check (< 0.1 ms before cortical loop)
        fast_amy = None
        if frame.emergency_override or float(frame.thermal_c) >= self.amygdala.thermal_limit_c:
            fast_amy = self.amygdala.evaluate(
                thermal_c=frame.thermal_c,
                threat=1.0,
                emergency_override=frame.emergency_override,
                requested_motor=0.0,
                requested_forces=[0.0] * 5,
            )

        if self._tick % 5 == 0 or frame.maslow_overrides:
            with self._lock:
                e_env = np.zeros(5, dtype=np.float64)
                # Biological safety satisfaction is high only when nociception/thermal/slip stress is low
                nociceptive_stress = max(
                    max(0.0, (float(frame.thermal_c) - 42.0) / 40.0),
                    min(1.0, float(frame.slip_velocity)),
                )
                e_env[1] = max(0.0, 0.45 * (1.0 - nociceptive_stress))
                e_env[0] = 0.35 if self._last_motor < 0.3 else 0.20
                if frame.reward_valence > 0.0:
                    v = min(1.0, float(frame.reward_valence))
                    e_env[0] = max(e_env[0], v)
                    e_env[3] = max(e_env[3], v)
                if frame.text_input:
                    e_env[2] = 1.0
                if self._epistemic_reward_pulse > 0.0:
                    e_env[4] = max(e_env[4], min(1.0, self._epistemic_reward_pulse))
                    self._epistemic_reward_pulse = 0.0

                c_load = float(np.clip(0.05 + 0.35 * self._thought_cloud_strength + 0.25 * self._last_thalamus_delta + 0.04 * len(self._transient_episodes), 0.0, 1.0))
                if self.sleep_hysteresis.update(c_load) and not self._is_sleeping and len(self._transient_episodes) >= 6:
                    self._trigger_background_sleep(epochs=4)
                snap_v = self.maslow_integrator.step(C=c_load, a_motor=self._last_motor, E_env=e_env)
                vec = snap_v.vector.copy()
                if frame.maslow_overrides:
                    for idx, val in frame.maslow_overrides.items():
                        if 0 <= idx < 5:
                            vec[idx] = float(max(0.02, min(0.98, val)))
                self.theta_engine.latch_maslow(MaslowSnapshot(time.time_ns(), vec, int(np.argmax(vec))))
                self._last_maslow_v = vec.astype(np.float32)
                self._neuromod = self.maslow_integrator.compute_neuromodulators(
                    td_error=self._last_td_error,
                    thalamus_delta=self._last_thalamus_delta,
                    is_sleeping=bool(frame.is_sleep_requested or self._is_sleeping),
                )

        body_vec = np.asarray(frame.sensory_vec_48d, dtype=np.float32).flatten()[:48] if frame.sensory_vec_48d is not None else np.zeros(48, dtype=np.float32)
        if body_vec.shape[0] < 48:
            body_vec = np.pad(body_vec, (0, 48 - body_vec.shape[0]))

        # 4-channel Reflex Trigger Wall (image pixel delta / audio / text / boredom) -> Maslow + break habituation
        vis_delta = (
            float(np.linalg.norm(body_vec - self._prev_reflex_vis_vec))
            if self._prev_reflex_vis_vec is not None
            else 0.0
        )
        self._prev_reflex_vis_vec = body_vec.copy()
        reflex_channel = ""
        if vis_delta >= 0.25:
            reflex_channel = "vision_pixel_change"
        elif float(frame.audio_rms) >= 18.0:
            reflex_channel = "audio_spike"
        elif bool(frame.text_input):
            reflex_channel = "text_input"
        elif self._high_dissonance_ticks >= 25:
            reflex_channel = "boredom_drive"

        with self._lock:
            if reflex_channel:
                self._vis_habituated = False
                self._last_reflex_trigger = reflex_channel
                # Boost Maslow Social / Curiosity drive so salient changes draw brief attention
                self._last_maslow_v[2] = float(min(1.0, max(float(self._last_maslow_v[2]), 0.78)))
                self._last_maslow_v[3] = float(min(1.0, max(float(self._last_maslow_v[3]), 0.74)))
                if reflex_channel == "vision_pixel_change":
                    # Wake VLM first with high GPU priority; Cortex speaks only after VLM sees what changed
                    self._vis_event.set()
                else:
                    self._reflex_wake_pending = True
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
                self._vis_event.set()
            if frame.text_input:
                nlp_info = analyze_hungarian_text(frame.text_input)
                # Protect active topic from verb/stopword pollution and keep conversation history intact
                raw_cands = [e.lstrip("@") for e in nlp_info.get("entities", [])] + extract_concepts(frame.text_input)
                cand_topics = [c for c in raw_cands if is_valid_topic(c)]
                cand_topic = cand_topics[0] if cand_topics else ""
                if any(k in frame.text_input.lower() for k in ("agi", "szuperintelligencia")):
                    cand_topic = "AGI és Szuperintelligencia"
                self.working_memory.interrupt_with(
                    TaskFrame(
                        goal_type="CONVERSE",
                        topic=cand_topic or self._active_topic,
                        subgoal=frame.text_input[:60],
                        reason="human_speech",
                        salience=0.92,
                        original_input=frame.text_input[:160],
                        is_background_mission=False,
                    ),
                    shield_threshold=0.40,
                )
                if (
                    cand_topic
                    and not self._is_complex_reasoning_task(frame.text_input)
                    and (len(frame.text_input.split()) >= 3 or "agi" in cand_topic.lower())
                    and (t_now >= self._explicit_topic_locked_until or "agi" in cand_topic.lower())
                ):
                    self._active_topic = cand_topic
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
            g_channels_64d=self._last_g_channels,
            ach_enc=self._neuromod.acetylcholine_enc,
            na_gain=self._neuromod.noradrenaline_gain,
            gamma_5ht=self._neuromod.serotonin_gamma,
        )
        pred_error = float(core_out["sensory_pred_error"])
        self._last_td_error = float(core_out["td_error"])
        self.basal_ganglia.update_striatal_rpe(core_out["selected_action"], self._last_td_error)
        thalamus_out = self.thalamus_agc.process(
            core_out["x_ext_64d"], core_out["c_pred_64d"], maslow_snap, self.theta_engine.theta_rad, elapsed, is_sleeping=bool(frame.is_sleep_requested or self._is_sleeping)
        )
        theta_rad, theta_deg, _ = self.theta_engine.step(v_l1, delta=thalamus_out.delta, a_motor=self._last_motor)
        self._last_thalamus_delta = thalamus_out.delta
        self._last_g_agc = thalamus_out.g_agc
        self._last_g_channels = thalamus_out.g_channels.copy()

        # Dissonance Energy Leaky Integrator (breaks persistent conflict attractors adaptively)
        dissonance_energy = float(min(1.0, 0.55 * float(np.std(maslow_snap)) + 0.45 * min(1.0, pred_error * 4.0) + 0.25 * float(thalamus_out.delta)))
        self._dissonance_energy = dissonance_energy
        prev_trace = float(getattr(self, "_dissonance_trace", 0.35))
        self._dissonance_trace = 0.90 * prev_trace + 0.10 * dissonance_energy
        if dissonance_energy >= max(0.55, self._dissonance_trace + 0.15):
            self._high_dissonance_ticks += 1
        else:
            self._high_dissonance_ticks = max(0, self._high_dissonance_ticks - 1)

        # Experiential non-reading multimodal learning gated by adaptive Thalamus surprise
        if (not self._vis_habituated and thalamus_out.emit_ping) or frame.audio_rms >= 25.0 or abs(taste_valence) > 0.05:
            if self._tick % 25 == 0:
                exp_summary = f"Tapasztalat: {self._visual_percept[:70] or 'mozgás'} | delta={thalamus_out.delta:.2f}"
                self.concept_graph.observe(exp_summary, valence=float(max(-0.5, min(0.8, taste_valence + 0.15))))
                with self._lock:
                    self._episodic_texts.append(exp_summary)
                    self._episodic_vecs.append(embed_48d(exp_summary))
                    if len(self._episodic_texts) > 200:
                        self._episodic_texts = self._episodic_texts[-200:]
                        self._episodic_vecs = self._episodic_vecs[-200:]

        temp_t = self.pfc.compute_language_temperature(maslow_snap)
        resumed_task = None
        if self._tick % 15 == 0:
            resumed_task = self.working_memory.maybe_resume_background(t_now)
            if resumed_task is not None and resumed_task.goal_type == "RESEARCH" and is_valid_topic(resumed_task.topic):
                with self._lock:
                    self._active_topic = resumed_task.topic
            # Global Neuronal Workspace ignition from CRC-verified CDC ring buffer
            gw_pkt = self.cdc_ring.ignite_workspace(window_ms=500.0)
            goal = self.pfc.evaluate(
                maslow_snap,
                thalamus_out.delta,
                bool(frame.text_input),
                len(self._transient_episodes),
                dissonance_energy=dissonance_energy,
            )
            self.amygdala.threat_limit = goal.amygdala_threat_limit
            self._explore_gain = goal.explore_gain * (1.5 if self._high_dissonance_ticks >= 25 else 1.0)
            effective_goal = "REPAIR" if (self._repair_mode or not self._research_allowed) and goal.goal_type == "RESEARCH" else goal.goal_type
            with self._lock:
                self._active_goal = effective_goal
                if effective_goal == "REPAIR":
                    repair_task = f"Generate experiment for FAIL: {self._repair_bottleneck}"
                    self._active_topic = repair_task
                    self.working_memory.foreground.goal_type = "REPAIR"
                    self.working_memory.touch_foreground(topic=repair_task)
                self._beta_synesthesia = beta_syn
                self._language_temperature = temp_t
                if gw_pkt is not None:
                    self._workspace_broadcast = f"{gw_pkt.source_module}: {gw_pkt.summary[:100]}"
            if (goal.goal_type == "RESEARCH" or self._high_dissonance_ticks >= 25) and self.enable_epistemic_foraging and (t_now - self._last_epistemic_time) >= 14.0 and (t_now - self._last_human_chat_time) >= 12.0:
                if self._repair_mode or not self._research_allowed:
                    self._blocked_research_count += 1
                else:
                    try:
                        self._foraging_queue.put_nowait(("__BORED__", False))
                    except queue.Full:
                        pass
            if self._repair_mode and (t_now - self._last_repair_ts) >= 20.0:
                try:
                    self._run_autonomous_repair_cycle()
                except Exception:
                    pass

        if self._tick % 25 == 0:
            ok_canon, canon_msg = self.dynamic_core.check_canon_integrity()
            if not ok_canon:
                self.amygdala_gate.trip(canon_msg)

        bla_threat = self.amygdala.observe_cs_us(combined_48d, frame.reward_valence, frame.thermal_c)
        if fast_amy is not None or self.amygdala_gate.is_blocked():
            bg_dec = GateDecision(time.time_ns(), 0.0, False, True)
            amy_act = fast_amy or self.amygdala.evaluate(
                thermal_c=frame.thermal_c,
                threat=1.0,
                emergency_override=True,
                requested_motor=0.0,
                requested_forces=core_out["grip_forces_n"],
            )
        else:
            bg_dec = self.basal_ganglia.evaluate(
                theta_rad=theta_rad,
                sleep_lock=bool(frame.is_sleep_requested or self._is_sleeping),
                panic_amy=bool(frame.emergency_override or frame.thermal_c >= 80.0 or bla_threat >= self.amygdala.threat_limit),
                action_probs=core_out["action_probs"],
            )
            amy_act = self.amygdala.evaluate(
                thermal_c=frame.thermal_c,
                threat=bla_threat,
                emergency_override=frame.emergency_override,
                requested_motor=bg_dec.a_motor,
                requested_forces=core_out["grip_forces_n"],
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
        elif (
            resumed_task is not None
            and resumed_task.goal_type == "RESEARCH"
            and (t_now - self._start_perf) >= 20.0
            and (t_now - self._last_human_chat_time) >= 12.0
            and (t_now - self._last_cortex_wake_time) >= 2.5
        ):
            self._dispatch_cortex_wake("resume_background", f"Visszatérés a félbehagyott munkához ({resumed_task.topic}: {resumed_task.subgoal})", pred_error, theta_deg, delta_p, thalamus_out.delta, thalamus_out.g_agc, sel_name)
            curiosity_triggered = True
        elif self._reflex_wake_pending or (
            (
                (thalamus_out.emit_ping and not self._vis_habituated)
                or (pred_error >= self.surprise_threshold and not self._vis_habituated and self._tick > 2)
            )
            and (t_now - self._start_perf) >= 18.0
            and (t_now - self._last_human_chat_time) >= 12.0
            and (t_now - self._last_cortex_wake_time) >= 2.5
        ):
            wake_kind = f"reflex_{self._last_reflex_trigger}" if self._reflex_wake_pending and self._last_reflex_trigger else "thalamus_ping"
            self._reflex_wake_pending = False
            self._dispatch_cortex_wake(wake_kind, None, pred_error, theta_deg, delta_p, thalamus_out.delta, thalamus_out.g_agc, sel_name)
            self._vis_event.set()
            curiosity_triggered = True
        elif self._foraging_fresh and self._cortex_queue.empty() and (t_now - self._last_human_chat_time) >= 12.0 and self.working_memory.foreground.goal_type != "CONVERSE":
            self._dispatch_cortex_wake("foraging_discovery", self._foraging_summary[:180], pred_error, theta_deg, delta_p, thalamus_out.delta, thalamus_out.g_agc, sel_name)
            curiosity_triggered = True
        elif (
            gate_rising_edge
            and dom_idx in (2, 3, 4)
            and float(maslow_snap[dom_idx]) >= self.curiosity_vacuum_threshold
            and (t_now - self._start_perf) >= 18.0
            and (t_now - self._last_human_chat_time) >= 12.0
            and (t_now - self._last_cortex_wake_time) >= 2.5
        ):
            self._dispatch_cortex_wake(f"maslow_drive_{NEED_NAMES[dom_idx]}", None, pred_error, theta_deg, delta_p, thalamus_out.delta, thalamus_out.g_agc, sel_name)
            curiosity_triggered = True

        if frame.is_sleep_requested:
            self._trigger_background_sleep(epochs=4)

        with self._lock:
            self._last_motor = motor_drive
            self._tick += 1
            self.identity_tracker.record_tick(novelty=pred_error)
            id_snap = self.identity_tracker.snapshot()
            sk_snap = self.skill_registry.snapshot()
            wm_snap = self.working_memory.snapshot()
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
                bus_packets=self.cdc_ring.total_pushed,
                dev_requests=list(self._dev_requests),
                active_strategy=str(wm_snap.get("active_strategy_id", "epistemic_forage")),
                identity_stage=str(id_snap.get("stage", "BOLCSODE")),
                active_skills_count=int(sk_snap.get("active_skills", 0)),
                safety_blocked=self.amygdala_gate.is_blocked(),
            )
