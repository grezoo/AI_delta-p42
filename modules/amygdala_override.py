"""Hard Real-Time Amygdala Emergency Override (<= 2.0 ms WCET, Canon V2 Section V)."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import List, Optional

import numpy as np


@dataclass(frozen=True)
class EmergencyAction:
    panic_triggered: bool
    a_motor: float
    grip_forces_n: List[float]
    latency_ms: float
    reason: str


class AmygdalaOverride:
    """
    Fast bypass brake (LeDoux low road <= 2.0 ms) + BLA Pavlovian fear conditioning:
    If thermal_c >= 80.0 or threat >= 0.85 or emergency_override:
      immediately sets a_motor = 0.0 and grip_forces = [0.0]*5 in <= 2.0 ms.
    """

    def __init__(self, thermal_limit_c: float = 80.0, threat_limit: float = 0.85) -> None:
        self.thermal_limit_c = float(thermal_limit_c)
        self.threat_limit = float(threat_limit)
        self.bla_weights = np.zeros(48, dtype=np.float32)

    def observe_cs_us(self, cs_vec_48d: Optional[np.ndarray], reward_valence: float, thermal_c: float = 25.0) -> float:
        """Updates basolateral amygdala (BLA) CS-US fear trace and returns conditioned threat [0, 1]."""
        if cs_vec_48d is None:
            return 0.0
        cs = np.asarray(cs_vec_48d, dtype=np.float32).flatten()[:48]
        if cs.shape[0] < 48:
            cs = np.pad(cs, (0, 48 - cs.shape[0]))
        norm = float(np.linalg.norm(cs))
        if norm > 1e-6:
            cs_n = cs / norm
        else:
            return 0.0
        # US threat from aversive valence or high thermal distress
        us_threat = max(0.0, -float(reward_valence)) + (0.6 if thermal_c >= 65.0 else 0.0)
        if us_threat >= 0.35:
            self.bla_weights = np.clip(self.bla_weights + 0.15 * us_threat * cs_n, 0.0, 1.0)
        elif reward_valence >= 0.25:
            # Fear extinction on safe positive pairing
            self.bla_weights *= 0.94
        cond = float(np.clip(np.dot(self.bla_weights, cs_n), 0.0, 1.0))
        return cond

    def evaluate(
        self,
        thermal_c: float = 25.0,
        threat: float = 0.0,
        emergency_override: bool = False,
        requested_motor: float = 0.0,
        requested_forces: List[float] | None = None,
    ) -> EmergencyAction:
        t0 = time.perf_counter()
        forces = list(requested_forces) if requested_forces is not None else [0.5] * 5

        if emergency_override or float(thermal_c) >= self.thermal_limit_c or float(threat) >= self.threat_limit:
            reason = "emergency_override" if emergency_override else ("thermal" if thermal_c >= self.thermal_limit_c else "threat")
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return EmergencyAction(
                panic_triggered=True,
                a_motor=0.0,
                grip_forces_n=[0.0] * len(forces),
                latency_ms=dt_ms,
                reason=reason,
            )

        if float(requested_motor) <= 0.0:
            # Enforce BasalGangliaGate sleep_lock / NoGo zero grip force interlock too
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return EmergencyAction(
                panic_triggered=False,
                a_motor=0.0,
                grip_forces_n=[0.0] * len(forces),
                latency_ms=dt_ms,
                reason="motor_locked",
            )

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return EmergencyAction(
            panic_triggered=False,
            a_motor=float(requested_motor),
            grip_forces_n=forces,
            latency_ms=dt_ms,
            reason="clear",
        )
