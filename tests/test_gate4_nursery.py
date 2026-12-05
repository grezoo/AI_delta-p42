"""Gate 4 DVP Verification Tests: SovereignBrain, Thread-Safe ConceptGraph, Dashboard, 3-Arm DVP-12."""

import json
import threading
import urllib.request

import numpy as np

from nursery import ConceptGraph, SensoryFrame, SovereignBrain, run_three_arm_experiment
from nursery.brain_dashboard import BrainDashboardServer


def test_dvp12_three_arm_falsification():
    res = run_three_arm_experiment(steps=200, seed=42)
    assert res["arm_a_rate"] > res["arm_b_rate"]
    assert res["a_over_c_ratio"] >= 3.5


def test_concept_graph_thread_safety(tmp_path):
    cg = ConceptGraph(graph_path=tmp_path / "cg.pt")
    errors = []

    def writer():
        try:
            for i in range(60):
                cg.observe(f"kvantum fizika neurális hálózat kísérlet_{i}", valence=0.3)
        except Exception as exc:
            errors.append(exc)

    def reader():
        try:
            for _ in range(60):
                cg.query_associations("kvantum neurális", top_k=5)
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=writer)
    t2 = threading.Thread(target=reader)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert not errors


def test_sovereign_brain_full_parallel_step_and_pfc_gains(tmp_path):
    brain = SovereignBrain(
        graph_path=tmp_path / "g.pt",
        weights_path=tmp_path / "w.pt",
        enable_cortex=False,
        enable_epistemic_foraging=False,
    )
    try:
        for i in range(20):
            out = brain.step(
                SensoryFrame(
                    sensory_vec_48d=np.full(48, 0.1 * (i % 4), dtype=np.float32),
                    text_input="Teszt üzenet" if i == 15 else None,
                )
            )
        assert out.tick == 20
        assert out.active_goal in ("CONVERSE", "RESEARCH", "OBSERVE_WORLD", "CONSOLIDATE")
        assert 0.05 <= out.beta_synesthesia <= 0.85
        assert 0.2 <= out.language_temperature <= 1.2
        assert out.bus_packets >= 1

        # Amygdala thermal override in SovereignBrain
        out_hot = brain.step(SensoryFrame(thermal_c=85.0))
        assert out_hot.motor_drive == 0.0
        assert out_hot.grip_forces_n == [0.0] * 5
    finally:
        brain.stop()


def test_dashboard_http_api():
    received = []
    srv = BrainDashboardServer(port=0, on_say=lambda t: received.append(t))
    port = srv.start()
    try:
        srv.update_state({"tick": 42, "active_goal": "RESEARCH"})
        st = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=3).read().decode("utf-8"))
        assert st["tick"] == 42
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/say",
            data=json.dumps({"text": "Szia"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=3).read()
        assert received == ["Szia"]
    finally:
        srv.stop()


def test_adaptive_brightness_and_self_awareness():
    from nursery.self_awareness import SelfAwarenessModule
    from nursery.webcam_body import adapt_frame_brightness

    dark = np.full((60, 80, 3), 25, dtype=np.uint8)
    boosted, gamma_dark = adapt_frame_brightness(dark, prev_gamma=1.0)
    assert gamma_dark > 1.05
    assert float(np.mean(boosted)) > float(np.mean(dark))

    bright = np.full((60, 80, 3), 180, dtype=np.uint8)
    same, gamma_bright = adapt_frame_brightness(bright, prev_gamma=1.0)
    assert gamma_bright <= 1.04
    assert np.array_equal(same, bright)

    sa = SelfAwarenessModule()
    sa.observe_tick(
        pred_error=0.05,
        delta_p=0.3,
        vocab_count=12,
        concept_count=10,
        episode_count=6,
        has_vision=True,
        has_audio=True,
    )
    model = sa.get_self_model()
    assert 0.5 < model["confidence"] <= 0.98
    assert "Vizuális észlelés" in model["strengths"]
    assert "Önbizalom=" in sa.format_reflection()

    sa.observe_tick(
        pred_error=0.25,
        delta_p=0.8,
        vocab_count=12,
        concept_count=10,
        episode_count=6,
        dissonance_energy=0.85,
    )
    assert sa.get_self_model()["dissonance_events"] == 1
    assert "magas kognitív disszonancia" in sa.format_reflection()

    dev_q = SovereignBrain._detect_implicit_dev_request(
        "Tudományosan megalapozott ok-okozati modelleket szeretnék kidolgozni az AGI fejlesztéséhez."
    )
    assert "ok-okozati" in dev_q
    cur_q = SovereignBrain._detect_implicit_curiosity_query(
        "Nagyon érdekel a metakognitív intelligencia működése."
    )
    assert "metakognitív" in cur_q

    from pathlib import Path

    from modules.emotion_mapper import EmotionTracker
    from nursery.causal_planner import CausalPlanner
    from nursery.face_memory import FaceMemory

    cp = CausalPlanner(causal_path=None)
    added = cp.observe_text(
        "A rekurzív önfejlesztés lehetővé teszi az AGI gyorsabb tanulását, mert javítja a saját modelljét.",
        topic="AGI",
    )
    assert added >= 1
    plan = cp.build_plan("RESEARCH", topic="AGI", confidence=0.72)
    assert "1) Ok:" in plan and "láncok=1" in plan

    eq = EmotionTracker()
    g_eq = eq.format_eq_guidance("Személy#1", "lelkes/örömteli", 0.5)
    assert "EQ(Személy#1)" in g_eq and "hangnem=" in g_eq

    fm = FaceMemory(faces_path=Path(__file__).resolve().parent / "_tmp_faces.pt")
    try:
        fm.record_emotion("Személy#1 (0.95)", "lelkes/örömteli")
        assert fm.get_person_emotion("Személy#1 (0.95)") == "lelkes/örömteli"
    finally:
        for p in (fm.faces_path, getattr(fm, "meta_path", None)):
            if p is not None and p.exists():
                p.unlink()
    assert "modult" in SovereignBrain._detect_implicit_dev_request("Egy olyan modult kérek a tervezéshez.")

    from nursery.self_critique import SelfCritiqueModule

    sc = SelfCritiqueModule()
    c1 = sc.evaluate("Az AGI szuperintelligencia arXiv kutatása segít a tervezésben.", epistemic_summary="arXiv AGI kutatás")
    assert "jól megalapozott" in c1
    c2 = sc.evaluate("Az AGI szuperintelligencia arXiv kutatása segít a tervezésben.", epistemic_summary="arXiv AGI kutatás")
    assert "ismétlődés" in c2

    from nursery.epistemic_forager import EpistemicWebForager

    forager = EpistemicWebForager()
    exs = forager.collect_practical_examples(
        "agilis",
        "Az agilis szoftverfejlesztés iteratív módszer, például rövid sprintekkel és folyamatos teszteléssel.",
    )
    assert len(exs) >= 1 and "iteratív" in exs[0]

    assert "magas" in forager.assess_source_credibility("arXiv")
    assert "közösségi" in forager.assess_source_credibility("X/@scandallusia")

    called_queries = []
    forager.search_web_direct = lambda q: called_queries.append(q) or [{"title": f"Res:{q}", "snippet": "info", "source": "Test"}]
    res_sens = forager.browse_trending_when_bored(sensory_hints=["macska"])
    assert res_sens and called_queries[0] == "macska"
    res_agi = forager.browse_trending_when_bored(sensory_hints=["macska"])
    assert res_agi and called_queries[1] in forager._agi_topics


def test_human_brain_1to1_architecture(tmp_path):
    from core import DynamicNeuralCore
    from memory.hippocampus_nrem import HippocampusNREM
    from modules.emotion_mapper import analyze_partner_emotion
    from nursery.causal_planner import CausalPlanner
    from nursery.working_memory import GPUArbiter, TaskFrame, WorkingMemoryStack

    # 1. Working Memory Stack + Zeigarnik background task resumption
    wm = WorkingMemoryStack(default_topic="AGI és Szuperintelligencia", resume_idle_s=0.05)
    assert wm.foreground.topic == "AGI és Szuperintelligencia"
    assert wm.interrupt_with(TaskFrame(goal_type="CONVERSE", topic="Kérdés", subgoal="teszt", salience=0.90))
    assert wm.foreground.topic == "Kérdés"
    assert "AGI és Szuperintelligencia" in wm.snapshot()["suspended_topics"]
    import time
    time.sleep(0.07)
    resumed = wm.maybe_resume_background()
    assert resumed is not None and resumed.topic == "AGI és Szuperintelligencia"

    # 2. GPUArbiter yields cleanly between VLM & LLM
    arb = GPUArbiter()
    with arb.slot("LLM"):
        pass
    with arb.slot("VLM"):
        pass

    # 3. Negation- & word-boundary-aware partner emotion appraisal
    lbl_neg, val_neg = analyze_partner_emotion("Ez nem jó, sőt elégedetlen vagyok.")
    assert val_neg < 0.0 and ("elégedetlen" in lbl_neg or "feszült" in lbl_neg)
    lbl_file, val_file = analyze_partner_emotion("Küldök egy fájlt neked.")
    assert val_file == 0.0 and lbl_file == "nyugodt"

    # 4. Persistent CausalPlanner + empirical outcome induction
    c_path = tmp_path / "causal.json"
    cp = CausalPlanner(causal_path=c_path)
    cp.observe_text("A tiszta adat szükséges a pontos tervezéshez | A túlzott zaj hibát okoz")
    cp.observe_outcome("AGI kutatás", "focus", "sikeres szintézis", 0.75)
    cp.save()
    cp2 = CausalPlanner(causal_path=c_path)
    assert cp2.stats()["causal_links"] == cp.stats()["causal_links"] >= 2

    # 5. Hippocampus NREM SWR replay + SHY synaptic downscaling + 43,152 synapses intact
    core = DynamicNeuralCore(weights_path=tmp_path / "core_shy.pt", device="cpu")
    assert core.count_synapses() == 43152
    replayed = []
    nrem = HippocampusNREM()
    out_nrem = nrem.consolidate(
        ["ep_swr_1", "ep_swr_2"],
        persist_fn=core.save_weights,
        replay_fn=replayed.append,
        shy_fn=core.synaptic_homeostasis_downscale,
    )
    assert out_nrem["replayed_items"] == 2
    assert replayed == ["ep_swr_1", "ep_swr_2"]

    # 6. SovereignBrain topic protection against conversational verbs ('beszélsz')
    brain = SovereignBrain(
        graph_path=tmp_path / "g2.pt",
        weights_path=tmp_path / "w2.pt",
        enable_cortex=False,
        enable_epistemic_foraging=False,
    )
    try:
        brain.step(SensoryFrame(text_input="Miről beszélsz most?"))
        assert brain._active_topic != "beszélsz"
        # Deque slice safety regression guard
        with brain._lock:
            brain._dev_requests.append("Teszt modul")
            assert list(brain._dev_requests)[-5:] == ["Teszt modul"]
    finally:
        brain.stop()
