"""Bipolar Striatum Basal Ganglia Gate (C0 Smooth Ramp & Safety Interlocks)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

DEG_TO_RAD = math.pi / 180.0


@dataclass(frozen=True)
class GateDecision:
    timestamp_ns: int
    a_motor: float
    go_winner: bool
    is_locked: bool


class BasalGangliaGate:
    """
    C0 continuous Striatum Go/No-Go gate:
      a_gate(theta) = clip(2 * (sigmoid((theta_deg - theta_gate_deg) / dtheta) - 0.5), 0, 1)
    Unconditionally outputs a_motor = 0.0 on sleep_lock, panic_amy, or No-Go victory.
    """

    def __init__(
        self,
        theta_gate_deg: float = 18.0,
        dtheta_deg: float = 0.45,
    ) -> None:
        self.theta_gate_deg = float(theta_gate_deg)
        self.dtheta_deg = float(dtheta_deg)

    def evaluate(
        self,
        theta_rad: float,
        u: float = 1.0,
        go_signal: float = 1.0,
        nogo_signal: float = 0.0,
        sleep_lock: bool = False,
        panic_amy: bool = False,
        timestamp_ns: int = 0,
    ) -> GateDecision:
        ts = timestamp_ns or time.time_ns()
        if sleep_lock or panic_amy:
            return GateDecision(timestamp_ns=ts, a_motor=0.0, go_winner=False, is_locked=True)

        theta_deg = float(theta_rad) / DEG_TO_RAD
        go_winner = bool(float(go_signal) > float(nogo_signal))
        if not go_winner or theta_deg < self.theta_gate_deg:
            return GateDecision(timestamp_ns=ts, a_motor=0.0, go_winner=go_winner, is_locked=False)

        z = max(-20.0, min(20.0, (theta_deg - self.theta_gate_deg) / max(1e-4, self.dtheta_deg)))
        sig = 1.0 / (1.0 + math.exp(-z))
        a_motor = float(max(0.0, min(1.0, 2.0 * (sig - 0.5) * float(u))))
        return GateDecision(timestamp_ns=ts, a_motor=a_motor, go_winner=True, is_locked=False)
