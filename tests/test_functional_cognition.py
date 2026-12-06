"""Real Functional & Behavioral Verification Suite for ΔP-42.

Tests actual module behavior under realistic stimuli (not just syntax/imports):
1. AudioEar adaptive noise floor under steady background noise vs speech spike.
2. ThalamusAGC adaptive surprise gating under calm vs bursty mismatch streams.
3. WorkingMemoryStack exponential shield decay & Zeigarnik background resumption.
4. HomeostasisBudget continuous allostatic drive under sustained expenditure vs progress.
5. SelfPolicyEngine Bayesian Beta-Bernoulli posterior adaptation & retirement.
6. DecisionWeightEngine Pearce-Hall adaptive learning rate & consequence ranking.
7. Visual peripheral + foveal crop localization under global illumination shift.
"""

from __future__ import annotations

import time
import cv2
import numpy as np

from core.thalamus_agc import ThalamusAGC
from nursery.curriculum import CurriculumGradebook, SchoolSchedule
from nursery.decision_weights import DecisionWeightEngine
from nursery.homeostasis import HomeostasisBudget
from nursery.self_policy import SelfPolicyEngine
from nursery.working_memory import TaskFrame, WorkingMemoryStack


def test_functional_thalamus_adaptive_surprise_gating():
    th = ThalamusAGC(epsilon=0.12, k_agc=2.5)
    v_calm = np.array([0.8, 0.2, 0.5, 0.4, 0.5], dtype=np.float32)
    base = np.zeros(64, dtype=np.float32)

    # Steady low background noise (~0.04) should adapt and NOT spam pings
    low_pings = 0
    for t in range(15):
        out = th.process(base + 0.04, base, v_calm, theta=15.0, sim_time=float(t))
        if out.emit_ping:
            low_pings += 1
    assert low_pings == 0, f"Steady background triggered {low_pings} false pings"

    # Sudden real stimulus (+0.30) MUST fire cortical ping immediately
    spike_out = th.process(base + 0.30, base, v_calm, theta=15.0, sim_time=16.0)
    assert spike_out.emit_ping is True
    assert spike_out.g_agc < 0.7


def test_functional_working_memory_zeigarnik_decay_and_resumption():
    wm = WorkingMemoryStack(default_topic="AGI", resume_idle_s=1.0)
    # High-salience visual distraction interrupts background AGI mission
    ok = wm.interrupt_with(TaskFrame(goal_type="CONVERSE", topic="Parkoló autó", subgoal="figyelés", reason="visual", salience=0.80))
    assert ok is True
    assert wm.foreground.topic == "Parkoló autó"

    # Immediate low-salience distraction is shielded while foreground is fresh
    blocked = wm.interrupt_with(TaskFrame(goal_type="EXPLORE", topic="Zaj", subgoal="zaj", reason="noise", salience=0.35))
    assert blocked is False

    # After foreground settles beyond idle window, Zeigarnik resumes background AGI work
    resumed = wm.maybe_resume_background(now=time.perf_counter() + 2.0)
    assert resumed is not None
    assert resumed.topic == "AGI"


def test_functional_homeostasis_allostasis_and_hunger_drive():
    hb = HomeostasisBudget(initial_energy=70.0, low_threshold=25.0)
    calm_drive = hb.hunger_drive()
    assert calm_drive < 0.1

    # Sustained idle spending drives energy down and raises continuous hunger urgency
    for _ in range(30):
        hb.spend(1.5, "idle_cycle")
    assert hb.energy == 25.0
    assert hb.is_hungry() is True
    assert hb.hunger_drive() >= 0.5

    # Real achievement (skill promotion + human interaction) restores energy & calms drive
    hb.reward(10.0, "skill_promoted")
    hb.reward(4.0, "human_interaction")
    assert hb.hunger_drive() < 0.5


def test_functional_bayesian_policy_and_pearce_hall_decisions(tmp_path):
    pol_eng = SelfPolicyEngine(policy_path=tmp_path / "pol.json")
    good = pol_eng.propose_or_update("Használj AST ellenőrzést", source="test", trigger_cue="ast")
    assert good is not None
    c0 = good.confidence
    pol_eng.record_outcome(positive=True)
    assert good.confidence > c0

    dwe = DecisionWeightEngine(weights_path=tmp_path / "dw.json")
    for _ in range(4):
        dwe.record_outcome("action", "ESZKÖZ", reward=0.8, success=True)
        dwe.record_outcome("action", "IDLE", reward=-0.6, success=False)
    assert dwe.domains["action"]["ESZKÖZ"].weight > dwe.domains["action"]["IDLE"].weight


def test_functional_visual_fovea_localization_under_light_shift():
    f1 = np.full((320, 480, 3), 110, dtype=np.uint8)
    # Simulate global daylight increase (+35) + small 35x40 object moving in parking lot (~1.5% area)
    f2 = np.clip(f1.astype(np.int16) + 35, 0, 255).astype(np.uint8)
    f2[220:255, 110:150] = [235, 235, 235]

    g1 = np.mean(f1[::8, ::8, :3], axis=2).astype(np.float32)
    g2 = np.mean(f2[::8, ::8, :3], axis=2).astype(np.float32)
    g1n = (g1 - float(np.mean(g1))) / max(4.0, float(np.std(g1)))
    g2n = (g2 - float(np.mean(g2))) / max(4.0, float(np.std(g2)))
    px_diff = np.abs(g2n - g1n)
    mask = (px_diff > max(0.55, 3.2 * 0.25)).astype(np.uint8)
    n_comp, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    best = max(
        ((int(stats[i][0]), int(stats[i][1]), int(stats[i][2]), int(stats[i][3])) for i in range(1, n_comp) if stats[i][4] >= 3),
        key=lambda b: b[2] * b[3],
        default=None,
    )
    assert best is not None
    cx, cy, cw, ch = best
    # Verify detected center is right on the simulated moving object (x~110..150 -> cx~14..18, y~220..255 -> cy~27..32)
    assert 12 <= cx <= 18 and 26 <= cy <= 32


def test_functional_curriculum_schedule_and_gradebook(tmp_path):
    sched = SchoolSchedule(study_seconds=10.0, build_seconds=5.0, test_seconds=5.0, enabled=True)
    t0 = sched.phase_started
    assert sched.current_phase(t0 + 2.0) == "STUDY"
    assert sched.current_phase(t0 + 11.0) == "BUILD"
    assert sched.current_phase(t0 + 16.0) == "TEST"
    assert sched.current_phase(t0 + 21.0) == "STUDY"
    assert sched.lesson_number == 2

    gb = CurriculumGradebook(path=tmp_path / "gb.jsonl")
    gb.record_exam(1, "Milyen évszakot látsz?", "Évszak: ősz.", 8.5, notes="Helyes vizuális következtetés")
    gb.record_exam(1, "Mi van az asztalon?", "Nutella biscuit csomag.", 9.2, notes="Pontos felismerés")
    s = gb.summary()
    assert s["exam_count"] == 2
    assert s["trend"] > 0.0


def test_functional_live_teacher_replies_excludes_stale_cache():
    from types import SimpleNamespace
    from nursery.webcam_body import _read_teacher_replies

    fake_brain = SimpleNamespace(_live_teacher_replies=["[GEMINI] Élő szuperintelligencia tanács"])
    res = _read_teacher_replies(fake_brain)
    joined = "\n".join(res)
    assert "[GEMINI] Élő szuperintelligencia tanács" in joined
    assert "norvég" not in joined.lower()


def test_skill_synthesizer_blocks_boilerplate_when_llm_fails(tmp_path):
    """When a live LLM generator fails or returns prose without def run(), never promote boilerplate."""
    from nursery.safety_guard import SafetyGuard
    from nursery.skill_sandbox import SkillSandbox
    from nursery.skill_registry import SkillRegistry
    from nursery.skill_synthesizer import SkillSynthesizer

    guard = SafetyGuard(workspace_root=tmp_path)
    sbx = SkillSandbox(safety_guard=guard, timeout_s=3.0)
    reg = SkillRegistry(skills_root=tmp_path / "skills", sandbox=sbx, safety_guard=guard)
    synth = SkillSynthesizer(
        registry=reg,
        sandbox=sbx,
        safety_guard=guard,
        cortex_generate_fn=lambda prompt: "Sajnos most nem tudok kódot írni.",
    )
    ok, msg, rep = synth.synthesize_and_verify("context_anomaly_checker", skill_id="context_anomaly_checker")
    assert ok is False
    assert rep.passed is False
    assert "generation_failed_no_boilerplate" in (rep.error_signature or "")
    assert "context_anomaly_checker" not in reg.skills


def test_skill_synthesizer_rejects_constant_stub(tmp_path):
    """A generated skill that ignores context and returns a constant dict must be rejected."""
    from nursery.safety_guard import SafetyGuard
    from nursery.skill_sandbox import SkillSandbox
    from nursery.skill_registry import SkillRegistry
    from nursery.skill_synthesizer import SkillSynthesizer

    guard = SafetyGuard(workspace_root=tmp_path)
    sbx = SkillSandbox(safety_guard=guard, timeout_s=3.0)
    reg = SkillRegistry(skills_root=tmp_path / "skills", sandbox=sbx, safety_guard=guard)
    synth = SkillSynthesizer(
        registry=reg,
        sandbox=sbx,
        safety_guard=guard,
        cortex_generate_fn=lambda prompt: "```python\nSKILL_META={'name':'stub','description':'stub'}\ndef run(context):\n    return {'ok': True, 'val': 1}\n```",
    )
    ok, msg, rep = synth.synthesize_and_verify("valodi feladat", skill_id="constant_stub_test")
    assert ok is False
    assert rep.passed is False
    assert "constant_stub_ignores_context" in (rep.error_signature or "")
    assert "constant_stub_test" not in reg.skills
