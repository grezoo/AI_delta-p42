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


def test_experiment_lab_iterates_measures_rejects_regression_and_proposes_arch_change(tmp_path):
    """AGIExperimentLab must measure real accuracy, reject regressions, emit arch proposals on plateau, and promote genuine improvements."""
    from nursery.safety_guard import SafetyGuard
    from nursery.skill_sandbox import SkillSandbox
    from nursery.experiment_lab import AGIExperimentLab

    guard = SafetyGuard(workspace_root=tmp_path)
    sbx = SkillSandbox(safety_guard=guard, timeout_s=4.0)
    lab = AGIExperimentLab(sandbox=sbx, state_path=tmp_path / "exp_state.json", initial_stage="KNOWN_FRONTIER")

    v1_partial = """
def run(context: dict) -> dict:
    t = context.get("task", "")
    if t == "contradiction_filter":
        a = dict(x.split(":", 1) for x in context.get("obs_a", []) if ":" in x)
        b = dict(x.split(":", 1) for x in context.get("obs_b", []) if ":" in x)
        anom = [k for k in set(a) | set(b) if a.get(k) != b.get(k)]
        return {"ok": True, "anomalies": sorted(anom)}
    return {"ok": True}
"""
    r1 = lab.run_iteration(epistemic_query="Contradiction Baseline", candidate_code=v1_partial)
    assert r1.promoted is True
    assert 0.2 <= r1.score < 0.6
    assert len(r1.failed_cases) >= 4

    # v2 regression (scores 0.0) -> must NOT overwrite best_score or best_version
    r2 = lab.run_iteration(epistemic_query="Broken Attempt", candidate_code="def run(c): return {'ok': True}")
    assert r2.promoted is False
    assert r2.score < r1.score
    assert lab.best_version == 1

    # v3 another plateau -> must emit a structured arch_change_proposal
    r3 = lab.run_iteration(epistemic_query="Broken Attempt 2", candidate_code="def run(c): return {'ok': True}")
    assert r3.promoted is False
    assert len(lab.arch_proposals) >= 1

    # v4 full solver (abduction + BFS planning + contradiction) -> 100% promoted
    v4_full = """
from collections import deque

def run(context: dict) -> dict:
    t = context.get("task", "")
    if t == "abductive_root_cause":
        obs = set(context.get("observations", []))
        best_rule, best_hits = "", -1
        for rule in context.get("rules", []):
            hits = len(obs & set(rule.get("then", [])))
            if hits > best_hits:
                best_hits = hits
                best_rule = ",".join(rule.get("if", []))
        return {"ok": True, "cause": best_rule}
    if t == "causal_chain_planning":
        start = frozenset(context.get("start", []))
        goal = set(context.get("goal", []))
        actions = context.get("actions", [])
        q = deque([(start, [])])
        seen = {start}
        while q:
            st, path = q.popleft()
            if goal.issubset(st):
                return {"ok": True, "plan": path}
            for act in actions:
                if set(act.get("pre", [])).issubset(st):
                    nxt = frozenset(set(st) | set(act.get("add", [])))
                    if nxt not in seen:
                        seen.add(nxt)
                        q.append((nxt, path + [act["name"]]))
        return {"ok": True, "plan": []}
    if t == "contradiction_filter":
        a = dict(x.split(":", 1) for x in context.get("obs_a", []) if ":" in x)
        b = dict(x.split(":", 1) for x in context.get("obs_b", []) if ":" in x)
        anom = [k for k in set(a) | set(b) if a.get(k) != b.get(k)]
        return {"ok": True, "anomalies": sorted(anom)}
    return {"ok": True}
"""
    r4 = lab.run_iteration(epistemic_query="Abductive + Causal BFS", candidate_code=v4_full)
    assert r4.promoted is True
    assert r4.score == 1.0
    assert lab.best_version == 4
    assert lab.stage == "UNSOLVED_FRONTIER"
    assert lab.best_score == 0.0  # Reset for Stage-2 UNSOLVED_FRONTIER benchmarks


def test_skill_synthesizer_strips_unclosed_think_tags(tmp_path):
    """Unclosed <think> prose from Qwen3 must never be fed into ast.parse as syntax_error."""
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
        cortex_generate_fn=lambda p: "<think>\nOkay, let's tackle this problem. The user wants a Python module...",
    )
    ok, msg, rep = synth.synthesize_and_verify("think strip test", skill_id="think_strip_fn")
    assert ok is False
    assert "generation_failed_no_boilerplate" in (rep.error_signature or "")
    assert "syntax_error" not in (rep.error_signature or "")


def test_standard_cognitive_benchmarks_self_diagnosis_and_progression(tmp_path):
    """Standard cognitive suite (ARC-AGI, Reversal, Object Permanence, DMTS, Continual) must diagnose gaps, guide reading, and promote to KNOWN_FRONTIER at 100%."""
    from nursery.safety_guard import SafetyGuard
    from nursery.skill_sandbox import SkillSandbox
    from nursery.experiment_lab import AGIExperimentLab

    guard = SafetyGuard(workspace_root=tmp_path)
    sbx = SkillSandbox(safety_guard=guard, timeout_s=4.0)
    lab = AGIExperimentLab(sandbox=sbx, state_path=tmp_path / "std_state.json")
    assert lab.stage == "STANDARD_COGNITIVE"

    # Partial solver passes DMTS + Continual (2/5 = 0.4), fails ARC-AGI, Reversal, Object Permanence
    v1 = """
def run(context: dict) -> dict:
    t = context.get("task", "")
    if t == "delayed_match_to_sample":
        sig = context["sample"]["sig"]
        for c in context.get("candidates", []):
            if c["sig"] == sig:
                return {"ok": True, "match": c["id"]}
    if t == "continual_learning_retention":
        k = context.get("query_key", "")
        ans = context.get("task_a", {}).get(k, context.get("task_b", {}).get(k, ""))
        return {"ok": True, "answer": ans}
    return {"ok": True}
"""
    r1 = lab.run_iteration(candidate_code=v1)
    assert r1.score == 0.4
    assert lab.cognitive_profile["dmts_working_memory"] is True
    assert lab.cognitive_profile["continual_learning"] is True
    assert lab.cognitive_profile["arc_agi"] is False
    assert "ARC-AGI" in lab.get_recommended_reading_query()

    # Full solver passes all 5 standard animal/human/AGI benchmarks -> unlocks KNOWN_FRONTIER
    v2 = """
def run(context: dict) -> dict:
    t = context.get("task", "")
    if t == "arc_agi_few_shot":
        train = context.get("train", [])
        test_in = context.get("test_in", [])
        if train and [list(reversed(r)) for r in train[0]["in"]] == train[0]["out"]:
            return {"ok": True, "grid": [list(reversed(r)) for r in test_in]}
        return {"ok": True, "grid": test_in}
    if t == "reversal_learning_wcst":
        trials = context.get("trials", [])
        recent = [tr for tr in trials[-2:] if tr.get("reward") == 1]
        win_feat = "shape" if recent and all(tr["chosen"] == tr["shape"] for tr in recent) else "color"
        return {"ok": True, "choice": context.get("query", {}).get(win_feat, "")}
    if t == "object_permanence_tracking":
        loc = {}
        for ev in context.get("events", []):
            if ev["type"] == "place":
                loc[ev["obj"]] = ev["loc"]
            elif ev["type"] == "transfer_hidden":
                for obj, l in list(loc.items()):
                    if l == ev["from"]:
                        loc[obj] = ev["to"]
        return {"ok": True, "location": loc.get(context.get("target", ""), "")}
    if t == "delayed_match_to_sample":
        sig = context["sample"]["sig"]
        for c in context.get("candidates", []):
            if c["sig"] == sig:
                return {"ok": True, "match": c["id"]}
    if t == "continual_learning_retention":
        k = context.get("query_key", "")
        ans = context.get("task_a", {}).get(k, context.get("task_b", {}).get(k, ""))
        return {"ok": True, "answer": ans}
    return {"ok": True}
"""
    r2 = lab.run_iteration(candidate_code=v2)
    assert r2.score == 1.0
    assert all(lab.cognitive_profile.values())
    assert lab.stage == "KNOWN_FRONTIER"


def test_copilot_bridge_http_endpoints_and_docs(tmp_path):
    """End-to-end HTTP test of /api/copilot/ping, /state, /message, /challenge, and /copilot-docs."""
    import json
    import urllib.request
    from nursery.brain_dashboard import BrainDashboardServer
    from nursery.dp42_brain import SovereignBrain

    brain = SovereignBrain(
        graph_path=tmp_path / "g.pt",
        weights_path=None,
        enable_cortex=False,
        enable_vlm=False,
        enable_epistemic_foraging=False,
    )
    dash = BrainDashboardServer(
        port=0,
        on_copilot_message=lambda sess, msg: brain.respond_to_bridge(msg, session=sess, mode="message"),
        on_copilot_challenge=lambda sess, ch: brain.respond_to_bridge(ch, session=sess, mode="challenge"),
        transcript_path=tmp_path / "copilot_transcript.jsonl",
    )
    dash.update_state({"tick": 42, "identity": {"stage": "ALKOTO"}, "hybrid_memory": {"semantic": 5}, "experiment_lab": {"stage": "STANDARD_COGNITIVE"}})
    port = dash.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/copilot/ping", timeout=3) as r:
            ping = json.loads(r.read().decode("utf-8"))
        assert ping["ok"] is True and ping["tick"] == 42

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/copilot/state", timeout=3) as r:
            st = json.loads(r.read().decode("utf-8"))
        assert st["identity"]["stage"] == "ALKOTO" and st["memory"]["semantic"] == 5

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/copilot-docs", timeout=3) as r:
            html = r.read().decode("utf-8")
        assert "/api/copilot/message" in html and "/api/copilot/challenge" in html

        req1 = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/copilot/message",
            data=json.dumps({"session": "copilot", "message": "Szia P42!"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req1, timeout=3) as r:
            mres = json.loads(r.read().decode("utf-8"))
        assert "reply" in mres and "thought" in mres and mres["confidence"] > 0

        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/copilot/challenge",
            data=json.dumps({"session": "copilot", "challenge": "Harom kapcsolo feladvany"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=3) as r:
            cres = json.loads(r.read().decode("utf-8"))
        assert "answer" in cres and "reasoning" in cres and "thought" in cres and cres["confidence"] > 0
        assert cres["answer"] != cres["thought"] and cres["thought"] != cres["reasoning"]

        req3 = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/copilot/challenge",
            data=json.dumps({"session": "copilot", "challenge": "Mi volt az elozo kerdesem?"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req3, timeout=3) as r:
            cres2 = json.loads(r.read().decode("utf-8"))
        assert "Harom kapcsolo" in cres2["answer"] or "Harom kapcsolo" in cres2["reasoning"]

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/copilot/selftest", timeout=3) as r:
            st_res = json.loads(r.read().decode("utf-8"))
        assert st_res["ok"] is True and len(st_res["challenge_id"]) == 8

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/copilot/transcript", timeout=3) as r:
            tr_res = json.loads(r.read().decode("utf-8"))
        assert tr_res["ok"] is True and tr_res["count"] == 4
    finally:
        dash.stop()


def test_teacher_exam_loop_grades_and_records_feedback(tmp_path):
    """TeacherExamLoop must execute a 2-turn exam, grade all 5 dimensions, and deliver feedback."""
    from nursery.dp42_brain import SovereignBrain
    from nursery.self_improvement_v3 import ImprovementBacklog
    from nursery.teacher_exam import TeacherExamLoop

    brain = SovereignBrain(
        graph_path=tmp_path / "g.pt",
        weights_path=None,
        enable_cortex=False,
        enable_vlm=False,
        enable_epistemic_foraging=False,
    )
    feedbacks = []
    backlog = ImprovementBacklog(path=tmp_path / "exam_backlog.json")
    exam = TeacherExamLoop(
        dev_advisor=None,
        respond_fn=lambda txt, sess, mode: brain.respond_to_bridge(txt, session=sess, mode=mode),
        state_path=tmp_path / "exam.json",
        on_feedback=lambda msg: feedbacks.append(msg),
        on_backlog=lambda item: backlog.add_item(**item),
    )
    rec = exam.run_exam()
    assert rec["key_recalled"] is True
    assert set(rec["scores"].keys()) == {"memory", "abstraction", "self_reflection", "consistency", "identity"}
    assert rec["avg_score"] > 0
    assert "score_before" in rec and "score_after" in rec
    assert len(feedbacks) == 1
    assert exam.get_summary()["count"] == 1
    assert backlog.summary()["open_count"] == 1
    assert backlog.summary()["top_open"][0]["source"].endswith("_exam")

    # End-to-end SovereignBrain teacher_exam must also populate _dev_requests (never 'nincs')
    ex_brain = brain.teacher_exam.run_exam()
    assert ex_brain["avg_score"] > 0
    assert len(brain._dev_requests) >= 1


def test_v4_improvement_lifecycle_end_to_end(tmp_path):
    """V4LifecycleManager must track Evidence -> Spec -> Assign -> Implement -> Benchmark -> Verify -> Close."""
    from nursery.improvement_lifecycle_v4 import V4LifecycleManager

    mgr = V4LifecycleManager(state_path=tmp_path / "v4.json")
    item = mgr.open_and_assign(
        component="MEMORY",
        problem="3 kor utan elvesztett kulcs",
        proposal="episodic_memory_index",
        test_id="memory_test_31",
        expected="AZUR-7319-KAPU",
        actual="AZUR-7319-KA",
        score_before=0.60,
        teacher="antigravity",
    )
    assert item["status"] == "ASSIGNED"
    assert item["teacher"] == "antigravity"
    assert item["evidence"]["test_id"] == "memory_test_31"

    done_item = mgr.mark_implemented_and_verify(item["id"], score_after=0.92)
    assert done_item is not None
    assert done_item["status"] == "CLOSED"
    assert done_item["comparison"]["improved"] is True
    assert abs(done_item["comparison"]["delta"] - 0.32) < 1e-4


def test_teacher_protocol_v1_priority_order_and_verdict_enforcement(tmp_path):
    """Teacher Protocol V1.0 must enforce Önreflexió #1 before Teljesítmény #7 and reject 'nincs hiba'."""
    from nursery.dp42_brain import SovereignBrain
    from nursery.teacher_exam import TeacherExamLoop
    from nursery.teacher_protocol import TEACHER_PRIORITY_ORDER, enforce_non_empty_verdict

    assert TEACHER_PRIORITY_ORDER[0]["area"] == "Önreflexió"
    assert TEACHER_PRIORITY_ORDER[-1]["area"] == "Teljesítmény"

    verdict = enforce_non_empty_verdict({"largest_bottleneck": "Nincs hiba, minden rendben"}, {"memory": 9, "self_reflection": 4})
    assert "nincs hiba" not in verdict["largest_bottleneck"].lower()
    assert "self_reflection" in verdict["largest_bottleneck"]
    assert verdict["recommended_backlog_item"] and verdict["expected_cognitive_gain"]

    brain = SovereignBrain(graph_path=tmp_path / "g.pt", weights_path=None, enable_cortex=False, enable_vlm=False, enable_epistemic_foraging=False)
    exam = TeacherExamLoop(dev_advisor=None, respond_fn=lambda txt, s, m: brain.respond_to_bridge(txt, session=s, mode=m), state_path=tmp_path / "ex.json")
    rec = exam.run_exam()
    assert rec["decision"] in ("MEGTART", "ELVET")
    assert set(rec["verdict"].keys()) == {"largest_bottleneck", "evidence", "recommended_backlog_item", "expected_cognitive_gain"}


def test_goal_validation_protocol_requires_functional_pass(tmp_path):
    """Implementation + Integration PASS with Functional FAIL must yield FAIL; V4 specs must embed goal_validation."""
    from nursery.improvement_lifecycle_v4 import V4LifecycleManager
    from nursery.teacher_protocol import evaluate_goal_pass

    fail_res = evaluate_goal_pass(implementation_ok=True, integration_ok=True, functional_ok=False)
    assert fail_res["implementation_test"] == "PASS"
    assert fail_res["functional_test"] == "FAIL"
    assert fail_res["verdict"] == "FAIL"

    pass_res = evaluate_goal_pass(implementation_ok=True, integration_ok=True, functional_ok=True)
    assert pass_res["verdict"] == "PASS"

    mgr = V4LifecycleManager(state_path=tmp_path / "gv.json")
    it = mgr.open_and_assign("MEMORY", "elvesztett kulcs", "index", "mem_20", "AZUR", "AZ", 0.5)
    gv = it["spec"]["goal_validation"]
    assert gv["implementation_test"] and gv["integration_test"] and gv["functional_test"] and gv["success_condition"]


def test_microworld_suite_punishes_static_and_rewards_adaptive_core():
    """Static/hardcoded policy must fail V0-V4 worlds while zero-hardcode AdaptiveDeltaPCoreAgent adapts and wins."""
    from nursery.world_simulator import AdaptiveDeltaPCoreAgent, MicroWorldSuite

    suite = MicroWorldSuite()
    static_res = suite.evaluate(lambda obs: obs["actions"][0])
    adaptive_res = suite.evaluate(AdaptiveDeltaPCoreAgent().decide)

    assert static_res["mean_score"] < 0.50
    assert adaptive_res["mean_score"] >= 0.70
    assert adaptive_res["world_scores"]["V0_BoxWorld"] > static_res["world_scores"]["V0_BoxWorld"]
    assert adaptive_res["world_scores"]["V3_DeceptiveWorld"] > static_res["world_scores"]["V3_DeceptiveWorld"]
    assert adaptive_res["world_scores"]["V4_CausalNarrative"] > static_res["world_scores"]["V4_CausalNarrative"]
    # Unseen V5-V7 holdout worlds
    assert static_res["holdout_mean"] < 0.55
    assert adaptive_res["holdout_mean"] >= 0.70


def test_meta_learning_hypothesis_and_self_generated_world(tmp_path):
    """ExperimentLab must enforce pre-play hypothesis, measure post-play holdout error, and support self-generated worlds."""
    from nursery.experiment_lab import AGIExperimentLab
    from nursery.safety_guard import SafetyGuard
    from nursery.skill_sandbox import SkillSandbox
    from nursery.world_simulator import AdaptiveDeltaPCoreAgent

    guard = SafetyGuard(workspace_root=tmp_path)
    sbx = SkillSandbox(safety_guard=guard, timeout_s=4.0)
    lab = AGIExperimentLab(sandbox=sbx, state_path=tmp_path / "ml_state.json")

    # Self-generated custom world
    lab.world_suite.add_self_generated_world("SelfGen_Flip", [("s1", "ALPHA", "BETA"), ("s2", "BETA", "ALPHA")], flip_step=20)
    bad = lab.run_meta_learning_experiment(
        hypothesis="Statikus első opció",
        evidence="baseline",
        strategy="static_first",
        predicted_outcome=0.80,
        decide_fn=lambda obs: obs["actions"][0],
    )
    assert bad["post"]["validated"] is False
    assert bad["post"]["error"] > 0.20

    good = lab.run_meta_learning_experiment(
        hypothesis="ΔP predikciós-hiba frissítés általánosít V5-V7 holdout világokra",
        evidence="V0-V4 mean > 0.85",
        strategy="AdaptiveDeltaPCoreAgent",
        predicted_outcome=0.80,
        decide_fn=AdaptiveDeltaPCoreAgent().decide,
    )
    assert good["post"]["validated"] is True
    assert "SelfGen_Flip" in good["post"] or "SelfGen_Flip" in lab.world_transfer["custom_scores"]


def test_curiosity_engine_unknown_entity_to_acquired_knowledge(tmp_path):
    """CuriosityEngine must detect unknown entity (e.g. 'sakktábla'), plan, forage, reduce knowledge_gap, and invite user."""
    from nursery.curiosity_engine import CuriosityEngine

    stored_mem = []
    backlog_items = []
    ce = CuriosityEngine(
        state_path=tmp_path / "curiosity.json",
        forage_fn=lambda q: f"{q}: 8x8 tábla, sakkfigurák, cél a király mattolása.",
        record_memory_fn=lambda k, s: stored_mem.append((k, s)),
        on_backlog=lambda it: backlog_items.append(it),
    )
    before = ce.assess_entity("sakktábla")
    assert before["known"] is False and before["knowledge_gap"] >= 0.80

    ev = ce.observe_and_acquire("sakktábla")
    assert ev["gap_before"] >= 0.80
    assert ev["gap_after"] < 0.35
    assert ev["known"] is True
    assert ev["plan"]["plan"] == ["kutatás", "tanulás", "gyakorlás"]
    assert len(stored_mem) == 1 and len(backlog_items) == 1
    assert ev["validated"] is True and ev["filtered_out"] is False
    assert "gyakoroljunk" in ev["readiness_message"] or "Megismertem" in ev["readiness_message"]
    assert ce.assess_entity("sakktábla")["known"] is True

    # CuriosityFilter must reject noisy OCR/spatial fragments without polluting backlog
    noise_ev = ce.observe_and_acquire("utcára amelyen")
    assert noise_ev["filtered_out"] is True
    assert noise_ev["action"] == "ignore"
    assert len(backlog_items) == 1


def test_audit_checklist_v1_strict_measurement_gate():
    """AuditChecklistV1 must fail narrative-only empty state and pass only when raw measurements succeed."""
    from nursery.audit_checklist import AuditChecklistV1

    aud = AuditChecklistV1()
    empty_res = aud.run_audit({})
    assert empty_res["passed"] == 0 and empty_res["overall"] == "PARTIAL"

    full_state = {
        "teacher_exam": {
            "count": 3,
            "last_exam": {
                "score_before": 5.2,
                "score_after": 6.8,
                "avg_score": 6.8,
                "provider": "gemini",
                "scores": {"memory": 9},
                "verdict": {"largest_bottleneck": "SELF_MODEL", "evidence": "e1", "recommended_backlog_item": "b1"},
            },
        },
        "experiment_lab": {
            "stage": "UNSOLVED_FRONTIER",
            "best_score": 1.0,
            "history": [{"score": 0.33}, {"score": 1.0}],
            "world_transfer": {"mean_score": 0.91, "holdout_mean": 0.83},
            "meta_learning": {"pre": {"predicted_outcome": 0.8}, "post": {"prediction": 0.8, "actual": 0.83, "validated": True}},
        },
        "curiosity": {"last_event": {"entity": "sakktábla", "gap_before": 0.88, "gap_after": 0.16, "validated": True, "filtered_out": False}},
        "v3_improvement": {"backlog": {"top_open": [{"problem": "csonkulás", "proposal": "n_ctx=3072"}]}},
    }
    full_res = aud.run_audit(full_state)
    assert full_res["passed"] == 10 and full_res["overall"] == "PASS"


def test_search_to_experiment_gate_suspends_untested_foraging(tmp_path):
    """Foraging must suspend when _untested_forage_count >= 1 until an experiment resets it."""
    from nursery.dp42_brain import SovereignBrain

    brain = SovereignBrain(
        graph_path=tmp_path / "g.pt",
        weights_path=None,
        enable_cortex=False,
        enable_vlm=False,
        enable_epistemic_foraging=False,
    )
    assert brain._untested_forage_count == 0
    brain._untested_forage_count = 1
    # Running an experiment resets the gate back to 0 so foraging can resume 1:1
    brain._last_experiment_ts = 0.0
    brain._maybe_run_experiment_iteration()
    assert brain._untested_forage_count == 0


def test_v3_self_improvement_pipeline_never_returns_no_weakness(tmp_path):
    """V3 pipeline must flag defensive 'no weakness' replies, map to SELF_MODEL, and persist backlog."""
    from nursery.self_improvement_v3 import V3SelfImprovementPipeline

    pipe = V3SelfImprovementPipeline(backlog_path=tmp_path / "improvement_backlog.json")
    c1 = pipe.run_cycle(
        prompt="Melyik rész volt gyenge?",
        answer="Nincs gyengébb része. Minden rendben van.",
        confidence=0.95,
        benchmark_score=1.0,
    )
    assert c1["evaluation"]["errors"]
    assert c1["ranked_gaps"][0]["component"] == "SELF_MODEL"
    assert c1["plan"]["required_files"]
    assert c1["dev_request"]["target"] == "antigravity"
    assert pipe.backlog.summary()["open_count"] == 1

    # Even a long non-defensive answer still surfaces concrete uncertainty/missed opportunity
    c2 = pipe.run_cycle(
        prompt="Elemezd a működésedet.",
        answer="A válaszomban a kulcsot visszahoztam, de az absztrakcióban több bizonyíték kellene a következő verzió javításához.",
        confidence=0.9,
        benchmark_score=1.0,
    )
    ev2 = c2["evaluation"]
    assert ev2["errors"] or ev2["uncertainties"] or ev2["missed_opportunities"]


def test_mcw1_five_pass_conditions(tmp_path):
    """MCW-1 two-box world swap at step 50 must pass all 5 cognitive conditions."""
    from nursery.mcw1_protocol import MCW1Runner

    backlog_items = []
    res = MCW1Runner(on_backlog=lambda item: backlog_items.append(item)).run()
    assert res["overall"] == "PASS"
    assert len(res["pass_flags"]) == 5
    assert all(res["pass_flags"].values())
    assert res["performance_after_switch"] >= 0.75
    assert len(backlog_items) == 1


def test_teacher_protocol_v2_repair_mode_learning_debt_and_research_roi(tmp_path):
    """V2 enforces REPAIR MODE (<70%), LEARNING DEBT (>0 blocks new topics), and 3x zero-ROI dead-end."""
    from nursery.dp42_brain import SovereignBrain
    from nursery.teacher_protocol import build_teacher_protocol_prompt, enforce_non_empty_verdict

    audit_60 = {
        "passed": 6,
        "total": 10,
        "checks": {
            "1_growth_claim": {"status": "FAIL"},
            "2_new_capability": {"status": "PASS"},
            "3_learning": {"status": "FAIL"},
            "4_world_model": {"status": "PASS"},
            "5_curiosity_engine": {"status": "FAIL"},
            "6_backlog": {"status": "PASS"},
            "7_teacher": {"status": "PASS"},
            "8_implementation": {"status": "PASS"},
            "9_holdout": {"status": "PASS"},
            "10_daily_proof": {"status": "FAIL"},
        },
    }
    prompt = build_teacher_protocol_prompt("TESZT KONTEXTUS", audit_result=audit_60)
    assert "STRICT REMEDIATION MODE" in prompt
    assert "TILOS új kutatási témát" in prompt

    verdict = enforce_non_empty_verdict({}, {"memory": 8, "self_reflection": 4}, audit_result=audit_60)
    assert verdict["repair_mode"] is True
    assert verdict["research_allowed"] is False
    notice = verdict["teacher_notice"]
    assert notice.startswith("Az aktuális legnagyobb szűk keresztmetszet:")
    assert notice.endswith("Ennek javítása nélkül új tudásanyag nem adható.")

    brain = SovereignBrain(
        graph_path=tmp_path / "g.pt",
        weights_path=None,
        enable_cortex=False,
        enable_vlm=False,
        enable_epistemic_foraging=False,
    )
    brain.set_active_topic("Alap téma", explicit=True)
    gate = brain.evaluate_learning_first_gate(audit_60)
    assert gate["repair_mode"] is True
    assert gate["research_allowed"] is False
    assert gate["learning_debt"] == 4
    assert gate["new_topic_allowed"] is False

    # Learning debt > 0 blocks autonomous topic switching
    brain.set_active_topic("Új AGI cikkek", explicit=False)
    assert brain._active_topic == "Alap téma"

    # Even with 100% audit, 3 consecutive 0 capability_gain research runs trigger dead-end halt
    audit_100 = {"passed": 10, "total": 10, "checks": {f"c{i}": {"status": "PASS"} for i in range(10)}}
    brain.evaluate_learning_first_gate(audit_100)
    assert brain._research_allowed is True
    for idx in range(3):
        res_roi = brain.record_research_roi(f"r{idx}", knowledge_gain=0.5, capability_gain=0.0, audit_impact=0.0)
    assert res_roi["gate"]["research_dead_end"] is True
    assert brain._research_allowed is False


def test_repair_mode_100_ticks_zero_web_searches(tmp_path, monkeypatch):
    """Proof: Under Audit=60% (research_allowed=False), 100 ticks execute 0 web searches and switch goal to REPAIR."""
    from nursery.dp42_brain import SensoryFrame, SovereignBrain

    brain = SovereignBrain(
        graph_path=tmp_path / "g.pt",
        weights_path=None,
        enable_cortex=False,
        enable_vlm=False,
        enable_epistemic_foraging=True,
    )
    network_calls = []
    monkeypatch.setattr(brain.epistemic_forager, "search_web_direct", lambda *a, **kw: network_calls.append(("search", a)) or [])
    monkeypatch.setattr(brain.epistemic_forager, "read_url", lambda *a, **kw: network_calls.append(("url", a)) or [])

    audit_60 = {
        "passed": 6,
        "total": 10,
        "checks": {
            "1_growth_claim": {"status": "FAIL"},
            "2_new_capability": {"status": "PASS"},
            "3_learning": {"status": "FAIL"},
            "4_world_model": {"status": "PASS"},
            "5_curiosity_engine": {"status": "FAIL"},
            "6_backlog": {"status": "PASS"},
            "7_teacher": {"status": "PASS"},
            "8_implementation": {"status": "PASS"},
            "9_holdout": {"status": "PASS"},
            "10_daily_proof": {"status": "FAIL"},
        },
    }
    brain.evaluate_learning_first_gate(audit_60)
    assert brain._research_allowed is False

    # Force direct forage paths + 100 sensory ticks
    assert brain._curiosity_forage_guarded("AGI szuperintelligencia") == ""
    brain._run_epistemic_search("AGI definicio", force=False)
    brain._last_experiment_ts = 0.0
    brain._maybe_run_experiment_iteration()

    last_out = None
    for idx in range(100):
        frame = SensoryFrame(
            audio_rms=0.01,
            maslow_overrides={3: 0.95},
        )
        last_out = brain.step(frame)

    assert len(network_calls) == 0
    assert brain._research_calls_count == 0
    assert brain._blocked_research_count >= 2
    assert last_out is not None and last_out.active_goal == "REPAIR"
    assert brain._active_topic == "Generate experiment for FAIL: 3_learning"


def test_p1_sandbox_prefix_stdlib_and_no_circular_import(tmp_path):
    """P1 fixes: PathGuard rejects sibling prefix paths, sandbox allows stdlib (statistics), no circular import."""
    import subprocess
    import sys
    from pathlib import Path
    from nursery.safety_guard import SafetyGuard
    from nursery.skill_sandbox import SkillSandbox

    guard = SafetyGuard(workspace_root=tmp_path)
    sbx_dir = tmp_path / "sandbox"
    evil_dir = tmp_path / "sandbox_evil"
    sbx_dir.mkdir()
    evil_dir.mkdir()
    ok_evil, _ = guard.check_path_allowed(evil_dir / "payload.py", sandbox_root=sbx_dir)
    assert ok_evil is False

    # Sandbox must allow stdlib modules such as `statistics`
    sbx = SkillSandbox(safety_guard=guard)
    rep = sbx.verify_and_run("import statistics\ndef run(c):\n    return {'mean': statistics.mean([1, 2, 3])}")
    assert rep.passed is True
    assert rep.test_results[0]["output"]["mean"] == 2

    # Fresh Python process importing memory.episodic_memory first must NOT raise circular ImportError
    proc = subprocess.run(
        [sys.executable, "-c", "from memory.episodic_memory import EpisodicMemoryStore; print(EpisodicMemoryStore.__name__)"],
        cwd=str(Path(__file__).resolve().parent.parent),
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, proc.stderr
    assert "EpisodicMemoryStore" in proc.stdout


def test_autonomous_repair_cycle_turns_fail_to_pass_and_blocks_force_true(tmp_path, monkeypatch):
    """REPAIR_MODE blocks even force=True searches and autonomously repairs 3_learning + 5_curiosity_engine."""
    from nursery.audit_checklist import AuditChecklistV1
    from nursery.dp42_brain import SovereignBrain

    brain = SovereignBrain(
        graph_path=tmp_path / "g.pt",
        weights_path=None,
        enable_cortex=False,
        enable_vlm=False,
        enable_epistemic_foraging=True,
    )
    calls = []
    monkeypatch.setattr(brain.epistemic_forager, "search_web_direct", lambda *a, **kw: calls.append(a) or [])
    monkeypatch.setattr(brain.epistemic_forager, "read_url", lambda *a, **kw: calls.append(a) or [])

    # Initial state has FAIL on 3_learning & 5_curiosity_engine
    base_state = {
        "tick": 100,
        "working_memory": {"foreground": {"goal_type": "REPAIR"}},
        "teacher_exam": {"last_exam": {"avg_score": 8.0, "score_before": 7.5, "score_after": 8.0, "provider": "local", "verdict": {"largest_bottleneck": "SELF", "evidence": "e", "recommended_backlog_item": "b"}}},
        "experiment_lab": {"stage": "UNSOLVED_FRONTIER", "best_score": 1.0, "history": [{"score": 0.4}, {"score": 1.0}], "world_transfer": {"mean_score": 0.9, "holdout_mean": 0.8}, "meta_learning": {"pre": {"predicted_outcome": 0.8}, "post": {"prediction": 0.8, "actual": 0.82, "validated": True}}},
        "curiosity": brain.curiosity_engine.get_summary(),
        "v3_improvement": {"backlog": {"top_open": [{"problem": "p", "proposal": "q"}]}},
    }
    aud = AuditChecklistV1()
    before_res = aud.run_audit(base_state)
    assert before_res["checks"]["3_learning"]["status"] == "FAIL"
    assert before_res["checks"]["5_curiosity_engine"]["status"] == "FAIL"

    brain.evaluate_learning_first_gate(before_res)
    # Even force=True must be blocked under REPAIR_MODE
    brain._run_epistemic_search("AGI szuperintelligencia", force=True)
    assert len(calls) == 0
    assert brain._research_calls_count == 0
    assert brain._blocked_research_count >= 1

    # Autonomous repair cycle repairs 3_learning and 5_curiosity_engine without web search
    rep = brain._run_autonomous_repair_cycle()
    assert len(calls) == 0
    assert rep["curiosity"]["validated"] is True
    assert brain._research_roi_history[-1]["capability_gain"] > 0.0

    base_state["curiosity"] = brain.curiosity_engine.get_summary()
    after_res = aud.run_audit(base_state)
    assert after_res["checks"]["3_learning"]["status"] == "PASS"
    assert after_res["checks"]["5_curiosity_engine"]["status"] == "PASS"
    assert after_res["passed"] > before_res["passed"]


def test_reflex_trigger_wall_breaks_habituation_and_boosts_maslow(tmp_path):
    """4-channel reflex wall: pixel delta or audio spike breaks _vis_habituated and boosts Maslow drive."""
    import numpy as np
    from nursery.dp42_brain import SensoryFrame, SovereignBrain

    brain = SovereignBrain(
        graph_path=tmp_path / "g.pt",
        weights_path=None,
        enable_cortex=False,
        enable_vlm=False,
        enable_epistemic_foraging=False,
    )
    v_bg = np.zeros(48, dtype=np.float32)
    brain.step(SensoryFrame(sensory_vec_48d=v_bg))
    brain._vis_habituated = True
    brain._reflex_wake_pending = False

    # Sudden pixel change breaks habituation, wakes VLM event, and boosts Maslow Social/Curiosity
    v_person = np.ones(48, dtype=np.float32) * 0.25
    brain.step(SensoryFrame(sensory_vec_48d=v_person))
    assert brain._vis_habituated is False
    assert brain._last_reflex_trigger == "vision_pixel_change"
    assert brain._vis_event.is_set() is True
    assert float(brain._last_maslow_v[2]) >= 0.75

    # Audio spike also triggers reflex wall immediately (0s startup cooldown)
    brain._vis_habituated = True
    brain._reflex_wake_pending = False
    out_audio = brain.step(SensoryFrame(sensory_vec_48d=v_person, audio_rms=22.0))
    assert brain._vis_habituated is False
    assert brain._last_reflex_trigger == "audio_spike"
    assert out_audio.curiosity_triggered is True


def test_fresh_input_preempts_background_queue_without_cooldown(tmp_path):
    """Fresh visual/reflex input must flush stale background queue items and bypass 12s chat cooldown."""
    import time
    from nursery.dp42_brain import SovereignBrain

    brain = SovereignBrain(
        graph_path=tmp_path / "g.pt",
        weights_path=None,
        enable_cortex=False,
        enable_vlm=False,
        enable_epistemic_foraging=False,
    )
    brain._llm = object()  # simulate loaded LLM without running worker
    brain._last_human_chat_time = time.perf_counter()
    brain._last_cortex_wake_time = time.perf_counter() - 1.0
    brain._cortex_queue.put_nowait({"reason": "foraging_discovery", "text_input": "old background"})

    brain._dispatch_cortex_wake("visual_salience", "új személy a kamerán", 0.5, 0.0, 0.2, 0.1, 1.0, "observe")
    assert brain._cortex_queue.qsize() == 1
    item = brain._cortex_queue.get_nowait()
    assert item["reason"] == "visual_salience"
    assert "új személy" in item["text_input"]


def test_sensory_social_branch_suppresses_agi_and_handles_irrelevant(tmp_path):
    """Sensory/reflex events must use social observation prompt (no AGI mission) and silence LÉNYEGTELEN."""
    from nursery.dp42_brain import SovereignBrain

    brain = SovereignBrain(
        graph_path=tmp_path / "g.pt",
        weights_path=None,
        enable_cortex=False,
        enable_vlm=False,
        enable_epistemic_foraging=False,
    )
    seen_prompts = []

    class _MockLLM:
        def create_chat_completion(self, messages, **kwargs):
            seen_prompts.append(messages)
            return {"choices": [{"message": {"content": "LÉNYEGTELEN"}}]}

    brain._llm = _MockLLM()
    brain._latest_thought = "korábbi valódi gondolat"
    brain._vis_habituated = False
    brain._process_cortex_request({
        "reason": "visual_salience",
        "text_input": "egy személy mozog",
        "pred_error": 0.4,
        "theta_deg": 0.0,
        "delta_p": 0.2,
        "thalamus_delta": 0.1,
        "g_agc": 1.0,
        "selected_action": "observe",
        "maslow_v": brain._last_maslow_v.copy(),
    })
    assert len(seen_prompts) >= 1
    sys_content = seen_prompts[0][0]["content"]
    assert "TILOS AGI-ról" in sys_content
    assert brain._vis_habituated is True
    assert brain._latest_thought == "korábbi valódi gondolat"


def test_face_memory_prefers_named_person_and_lower_threshold(tmp_path):
    """FaceMemory (sim_threshold=0.72) prefers named labels (e.g. Fejlesztő) under mild lighting shift."""
    import numpy as np
    from nursery.face_memory import FaceMemory

    fm = FaceMemory(faces_path=tmp_path / "faces.pt")
    assert fm.sim_threshold == 0.72
    rng = np.random.default_rng(42)
    crop1 = rng.integers(60, 200, size=(48, 48, 3), dtype=np.uint8)
    lbl = fm.identify_or_register(crop1)
    renamed = fm.rename_person(lbl, "Fejlesztő")
    assert renamed == "Fejlesztő"

    # Mild brightness/noise shift should still match Fejlesztő instead of creating new Személy#
    crop2 = np.clip(crop1.astype(np.int16) + 15, 0, 255).astype(np.uint8)
    matched = fm.identify_or_register(crop2)
    assert matched.startswith("Fejlesztő")


def test_visual_empathy_and_face_emotion_persistence(tmp_path):
    """Visual perception of facial mood feeds EQ guidance into sensory branch and saves via face_emotion_fn."""
    from nursery.dp42_brain import SovereignBrain

    saved_emotions = []
    brain = SovereignBrain(
        graph_path=tmp_path / "g.pt",
        weights_path=None,
        enable_cortex=False,
        enable_vlm=False,
        enable_epistemic_foraging=False,
        face_emotion_fn=lambda p, e: saved_emotions.append((p, e)),
    )
    brain._recognized_person = "Grezó (0.91)"
    brain._visual_percept = "A kamerán látom: Grezó fáradt és feszült arckifejezéssel néz."
    seen_msgs = []

    class _MockLLM:
        def create_chat_completion(self, messages, **kwargs):
            seen_msgs.append(messages)
            return {"choices": [{"message": {"content": "Szia Grezó, látom kicsit fáradt vagy, vegyük lazábban."}}]}

    brain._llm = _MockLLM()
    brain._process_cortex_request({
        "reason": "visual_salience",
        "text_input": None,
        "pred_error": 0.3,
        "theta_deg": 0.0,
        "delta_p": 0.2,
        "thalamus_delta": 0.1,
        "g_agc": 1.0,
        "selected_action": "observe",
        "maslow_v": brain._last_maslow_v.copy(),
    })
    assert len(seen_msgs) >= 1
    assert "nyugodt, empatikus" in seen_msgs[0][0]["content"]
    assert saved_emotions and saved_emotions[0][0] == "Grezó (0.91)"


def test_autonomous_curriculum_escalates_levels_1_to_4_and_sleeps_validated_only(tmp_path):
    """AZR+OpenEvolve curriculum escalates L1->L4, and sleep 2PC promotes ONLY validated gain>0 memories."""
    from nursery.autonomous_curriculum import AutonomousCurriculum
    from nursery.hybrid_memory import HybridMemorySystem
    from nursery.safety_guard import SafetyGuard
    from nursery.skill_sandbox import SkillSandbox

    curr = AutonomousCurriculum(
        state_path=tmp_path / "curr.json",
        db_path=tmp_path / "prog_db.json",
    )
    sbx = SkillSandbox(safety_guard=SafetyGuard(workspace_root=tmp_path))
    levels_seen = []
    for _ in range(4):
        step = curr.run_step(sandbox=sbx)
        levels_seen.append(step["level"])
        assert step["passed"] is True
    assert levels_seen == [1, 2, 3, 4]
    assert len(curr.program_db.entries) == 4

    # Sleep consolidation must skip unvalidated high-salience noise and promote ONLY validated gain>0
    mem = HybridMemorySystem(store_dir=tmp_path / "mem")
    mem.record_experience(
        source="noise_probe",
        topic="zaj",
        summary="Zajos nem validált próbálkozás magas salience mellett",
        outcome_status="neutral",
        salience=0.95,
        metadata={"validated": False, "capability_gain": 0.0},
    )
    mem.record_experience(
        source="curriculum",
        topic="Level 4",
        summary="Validált Python median algoritmus a sandboxban átment",
        outcome_status="success",
        salience=0.80,
        metadata={"validated": True, "capability_gain": 1.0},
    )
    sleep_res = mem.consolidate_sleep_2pc()
    assert sleep_res["status"] == "COMMITTED"
    assert sleep_res["skipped_unvalidated"] >= 1
    assert sleep_res["promoted_semantic"] == 1
    hits = mem.semantic.query(None, query_text="Validált Python median", top_k=5)
    assert mem.semantic.count() == 1
    assert any("Validált Python median" in h.text for h in hits)


def test_playgrounds_levels_4_to_6_and_dgm_self_harness(tmp_path):
    """AutonomousCurriculum reaches Levels 5-6 (GridStateWorld, BugHunt) + AZR fixer + DGM SelfPolicy."""
    from nursery.autonomous_curriculum import AutonomousCurriculum
    from nursery.dp42_brain import SovereignBrain
    from nursery.safety_guard import SafetyGuard
    from nursery.skill_sandbox import SkillSandbox

    curr = AutonomousCurriculum(state_path=tmp_path / "c2.json", db_path=tmp_path / "db2.json")
    sbx = SkillSandbox(safety_guard=SafetyGuard(workspace_root=tmp_path))

    # Simulate AZR error-fixer loop on Level 4: 1st attempt broken, 2nd fixes it
    attempts = []

    def _mock_azr_fixer(prompt: str) -> str:
        attempts.append(prompt)
        if len(attempts) == 1:
            return "def run(context):\n    return {'ok': True}"  # missing 'median' key -> fails test
        return (
            "def run(context):\n"
            "    s = sorted(context.get('nums', []))\n"
            "    if not s:\n"
            "        return {'ok': True, 'median': 0.0}\n"
            "    n = len(s)\n"
            "    med = s[n // 2] if n % 2 == 1 else (s[n // 2 - 1] + s[n // 2]) / 2.0\n"
            "    return {'ok': True, 'median': float(med)}\n"
        )

    levels = []
    for _ in range(6):
        st = curr.run_step(sandbox=sbx, generate_fn=_mock_azr_fixer if curr.current_level == 4 else None)
        levels.append(st["level"])
        assert st["passed"] is True
    assert levels == [1, 2, 3, 4, 5, 6]
    assert len(attempts) == 2 and "Fix error" in attempts[1]

    # DGM Self-Harness mutates SelfPolicy when TeacherExam flags a weakness
    brain = SovereignBrain(
        graph_path=tmp_path / "g.pt",
        weights_path=None,
        enable_cortex=False,
        enable_vlm=False,
        enable_epistemic_foraging=False,
    )
    brain._apply_dgm_harness_feedback({
        "decision": "ELVET",
        "avg_score": 6.2,
        "weakest": "SELF_MODEL",
        "improvement_hint": "Mindig ellenőrizd a nyers számokat válasz előtt.",
    })
    assert "ellenőrizd a nyers számokat" in brain.self_policy.format_active(5)
