"""Gate 1 DVP Verification Tests: 50 Hz Core, Theta, Maslow, ThalamusAGC, BasalGangliaGate, V2 CTRNN."""

import numpy as np
import pytest

from core import (
    BasalGangliaGate,
    DynamicNeuralCore,
    MaslowIntegrator,
    ThalamusAGC,
    ThetaEngine,
)


def test_v2_synapse_count_exact(tmp_path):
    core = DynamicNeuralCore(weights_path=tmp_path / "w.pt", device="cpu")
    assert core.count_synapses() == 43152


def test_dvp01_limit_cycle_and_autonomous_initiation():
    theta = ThetaEngine()
    maslow = MaslowIntegrator()
    bg = BasalGangliaGate()
    peak_thetas = []
    cycles = 0
    was_fired = False

    for t in range(600):  # 12 seconds at 50 Hz
        if t % 5 == 0:
            snap = maslow.step(C=0.2, a_motor=0.0, E_env=np.zeros(5))
            theta.latch_maslow(snap)
        v_l1 = float(np.sum(maslow.v))
        tr, td, _ = theta.step(V_l1=v_l1, delta=0.05, a_motor=0.0)
        dec = bg.evaluate(theta_rad=tr, u=1.0, go_signal=1.0, nogo_signal=0.0)
        fired = dec.a_motor >= 0.05 and dec.go_winner and not dec.is_locked
        if fired and not was_fired:
            cycles += 1
        was_fired = fired
        if fired and td >= 19.5:
            peak_thetas.append(td)
            theta.reset(theta_deg=14.8)

    assert cycles >= 2
    assert len(peak_thetas) >= 2
    std_ratio = float(np.std(peak_thetas) / np.mean(peak_thetas))
    assert std_ratio <= 0.05


def test_dvp02_thalamus_agc_dirac_damping():
    agc = ThalamusAGC(epsilon=0.12, k_agc=2.5)
    v = np.array([0.2, 0.2, 0.2, 0.2, 0.2], dtype=np.float32)
    x0 = np.zeros(64, dtype=np.float32)
    out0 = agc.process(x0, x0, v, 0.27, 0.0)
    assert out0.delta == pytest.approx(0.0, abs=1e-9)
    assert out0.bypass_active is True
    assert out0.emit_ping is False

    x_spike = np.full(64, 1.5, dtype=np.float32)
    out1 = agc.process(x_spike, x0, v, 0.27, 0.02)
    assert out1.delta >= 0.12
    assert out1.emit_ping is True
    assert out1.g_agc < 0.35


def test_dvp04_basal_ganglia_interlocks():
    bg = BasalGangliaGate()
    rad_high = np.deg2rad(19.0)
    assert bg.evaluate(rad_high, sleep_lock=True).a_motor == 0.0
    assert bg.evaluate(rad_high, panic_amy=True).a_motor == 0.0
    assert bg.evaluate(rad_high, go_signal=0.2, nogo_signal=0.9).a_motor == 0.0
    assert bg.evaluate(np.deg2rad(16.0)).a_motor == 0.0
    assert bg.evaluate(rad_high).a_motor > 0.5


def test_v2_super_pid_and_rem_consolidation(tmp_path):
    core = DynamicNeuralCore(weights_path=tmp_path / "rem.pt", device="cpu")
    v = np.array([0.3, 0.2, 0.4, 0.3, 0.6], dtype=np.float32)
    for i in range(40):
        out = core.step(maslow_v=v, theta_deg=16.0 + (i % 5) * 0.5, reward_valence=0.4)
        assert all(0.1 <= f <= 8.0 for f in out["grip_forces_n"])
    res = core.consolidate_rem(epochs=12)
    assert res["status"] == "consolidated"
    assert res["variance_reduction_pct"] > 0.0
    assert (tmp_path / "rem.pt").exists()
