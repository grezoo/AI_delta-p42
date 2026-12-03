"""Gate 3 DVP Verification Tests: Sleep Hysteresis, 2.0s Watchdog, NREM/REM Consolidation."""

import time

from core import DynamicNeuralCore
from memory import HippocampusNREM, NREMWatchdog, REMSandbox, SleepHysteresis


def test_dvp08_sleep_hysteresis_no_chattering():
    hyst = SleepHysteresis(sleep_threshold=0.85, wake_threshold=0.40)
    assert hyst.update(0.60) is False
    assert hyst.update(0.84) is False
    assert hyst.update(0.85) is True
    assert hyst.update(0.60) is True   # Still sleeping in hysteresis band
    assert hyst.update(0.41) is True
    assert hyst.update(0.40) is False


def test_dvp07_nrem_watchdog_aborts_at_timeout():
    wd = NREMWatchdog(timeout_s=0.15)
    rolled_back = []

    def stalled():
        time.sleep(0.5)
        return "too_late"

    res = wd.run_guarded(stalled, rollback_fn=lambda: rolled_back.append(True))
    assert res["status"] == "ABORTED_ROLLBACK"
    assert rolled_back == [True]
    assert 0.12 <= res["elapsed_s"] <= 0.35


def test_dvp06_hippocampus_nrem_and_rem_sandbox(tmp_path):
    buf = ["ep1", "ep2", "ep3"]
    saved = []
    nrem = HippocampusNREM()
    out = nrem.consolidate(buf, persist_fn=lambda: saved.append(True))
    assert out["cognitive_load"] == 0.0
    assert out["cleared_items"] == 3
    assert len(buf) == 0
    assert saved == [True]

    core = DynamicNeuralCore(weights_path=tmp_path / "rem_core.pt", device="cpu")
    import numpy as np
    for _ in range(20):
        core.step(np.array([0.2, 0.2, 0.3, 0.2, 0.5], dtype=np.float32), theta_deg=16.5)
    rem = REMSandbox().run_dream_cycle(core, epochs=6)
    assert rem["motor_locked"] is True
    assert rem["a_motor"] == 0.0
    assert rem["status"] == "consolidated"
