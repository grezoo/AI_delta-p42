"""Gate 2 DVP Verification Tests: CDC RingBuffer, CRC-64, Amygdala <=2ms, Synesthesia, PFC."""

import numpy as np

from comm import CDCRingBuffer, CognitivePacket
from modules import AmygdalaOverride, PrefrontalCortex, SynesthesiaMixer


def test_dvp16_crc64_and_cdc_ring_buffer():
    buf = CDCRingBuffer(capacity=1024)
    for i in range(1500):
        pkt = CognitivePacket.create("VisualCortex", "Thalamus", f"frame_{i}")
        assert pkt.verify_crc() is True
        buf.push(pkt)

    assert buf.total_pushed == 1500
    assert len(buf) == 1024
    recent = buf.snapshot_recent(5)
    assert [p.summary for p in recent] == [f"frame_{i}" for i in range(1495, 1500)]


def test_dvp03_amygdala_override_under_2ms():
    amy = AmygdalaOverride(thermal_limit_c=80.0, threat_limit=0.85)
    for _ in range(50):
        act = amy.evaluate(thermal_c=85.0, requested_motor=0.9, requested_forces=[4.0] * 5)
        assert act.panic_triggered is True
        assert act.a_motor == 0.0
        assert act.grip_forces_n == [0.0] * 5
        assert act.latency_ms <= 2.0


def test_dvp05_synesthesia_and_pfc_temperature():
    mixer = SynesthesiaMixer()
    v_low = np.full(5, 0.05, dtype=np.float32)
    v_high = np.array([0.8, 0.2, 0.9, 0.5, 0.85], dtype=np.float32)
    x = np.ones(48, dtype=np.float32) * 0.2

    _, b_low = mixer.mix(x, v_low, theta_deg=12.0)
    mixed_high, b_high = mixer.mix(x, v_high, theta_deg=18.5)
    assert 0.05 <= b_low < b_high <= 0.85
    assert mixed_high.shape == (48,)

    pfc = PrefrontalCortex()
    t_low = pfc.compute_language_temperature(v_low)
    t_high = pfc.compute_language_temperature(v_high)
    assert 0.2 <= t_low < t_high <= 1.2
    assert pfc.evaluate(v_high, 0.05, has_new_speech=True, episodes_count=0).goal_type == "CONVERSE"
    assert pfc.evaluate(np.array([0.1, 0.1, 0.1, 0.2, 0.95], dtype=np.float32), 0.01, False, 0).goal_type == "RESEARCH"
