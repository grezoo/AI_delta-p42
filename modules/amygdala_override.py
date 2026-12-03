"""Hard Real-Time Amygdala Emergency Override (<= 2.0 ms WCET, Canon V2 Section V)."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import List


@dataclass(frozen=True)
class EmergencyAction:
    panic_triggered: bool
    a_motor: float
    grip_forces_n: List[float]
    latency_ms: float
    reason: str


class AmygdalaOverride:
    """
    Fast bypass brake:
    If thermal_c >= 80.0 or threat >= 0.85 or emergency_override:
      immediately sets a_motor = 0.0 and grip_forces = [0.0]*5 in <= 2.0 ms.
    """

    def __init__(self, thermal_limit_c: float = 80.0, threat_limit: float = 0.85) -> None:
        self.thermal_limit_c = float(thermal_limit_c)
        self.threat_limit = float(threat_limit)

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

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return EmergencyAction(
            panic_triggered=False,
            a_motor=float(requested_motor),
            grip_forces_n=forces,
            latency_ms=dt_ms,
            reason="clear",
        )
