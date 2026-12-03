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
