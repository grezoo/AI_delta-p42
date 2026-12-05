"""Bipolar Striatum Basal Ganglia Gate (C0 Smooth Ramp & Safety Interlocks)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import List, Optional

import numpy as np

DEG_TO_RAD = math.pi / 180.0


@dataclass(frozen=True)
class GateDecision:
    timestamp_ns: int
    a_motor: float
    go_winner: bool
    is_locked: bool
    selected_channel: int = 0
    stn_brake: float = 1.0


class BasalGangliaGate:
    """
    C0 continuous Striatum D1(Go)/D2(No-Go) + STN hyperdirect conflict gate:
      a_gate(theta) = clip(2 * (sigmoid((theta_deg - theta_gate_deg) / dtheta) - 0.5), 0, 1)
    Unconditionally outputs a_motor = 0.0 on sleep_lock, panic_amy, or No-Go victory.
    """

    def __init__(
        self,
        theta_gate_deg: float = 18.0,
        dtheta_deg: float = 0.45,
        n_channels: int = 4,
    ) -> None:
        self.theta_gate_deg = float(theta_gate_deg)
        self.dtheta_deg = float(dtheta_deg)
        self.n_channels = int(n_channels)
        self.d1_weights = np.ones(self.n_channels, dtype=np.float32) * 0.65
        self.d2_weights = np.ones(self.n_channels, dtype=np.float32) * 0.25

    def update_striatal_rpe(self, action_idx: int, td_error: float) -> None:
        """Frank (2005) D1/D2 striatal plasticity: +TD boosts D1 Go, -TD boosts D2 NoGo."""
        k = int(action_idx) % self.n_channels
        rpe = float(max(-1.0, min(1.0, td_error)))
        if rpe >= 0.0:
            self.d1_weights[k] = float(min(1.5, self.d1_weights[k] + 0.05 * rpe))
            self.d2_weights[k] = float(max(0.05, self.d2_weights[k] - 0.02 * rpe))
        else:
            self.d2_weights[k] = float(min(1.5, self.d2_weights[k] + 0.05 * abs(rpe)))
            self.d1_weights[k] = float(max(0.10, self.d1_weights[k] - 0.02 * abs(rpe)))

    def evaluate(
        self,
        theta_rad: float,
        u: float = 1.0,
        go_signal: float = 1.0,
        nogo_signal: float = 0.0,
        sleep_lock: bool = False,
        panic_amy: bool = False,
        timestamp_ns: int = 0,
        action_probs: Optional[List[float]] = None,
    ) -> GateDecision:
        ts = timestamp_ns or time.time_ns()
        if sleep_lock or panic_amy:
            return GateDecision(timestamp_ns=ts, a_motor=0.0, go_winner=False, is_locked=True)

        sel_ch = 0
        stn_brake = 1.0
        eff_go = float(go_signal)
        eff_nogo = float(nogo_signal)
        if action_probs and len(action_probs) >= 2:
            p = np.clip(np.asarray(action_probs[: self.n_channels], dtype=np.float64), 1e-6, 1.0)
            p /= float(np.sum(p))
            # STN hyperdirect brake slows execution proportionally to action entropy (conflict)
            entropy = -float(np.sum(p * np.log(p))) / max(1e-6, math.log(len(p)))
            stn_brake = float(math.exp(-0.65 * entropy))
            net = p * self.d1_weights[: len(p)] - 0.5 * self.d2_weights[: len(p)]
            sel_ch = int(np.argmax(net))
            eff_go = float(go_signal) * float(self.d1_weights[sel_ch])
            eff_nogo = float(nogo_signal) + (0.0 if go_signal > nogo_signal else 0.0)

        theta_deg = float(theta_rad) / DEG_TO_RAD
        go_winner = bool(eff_go > eff_nogo)
        if not go_winner or theta_deg < self.theta_gate_deg:
            return GateDecision(timestamp_ns=ts, a_motor=0.0, go_winner=go_winner, is_locked=False, selected_channel=sel_ch, stn_brake=stn_brake)

        z = max(-20.0, min(20.0, (theta_deg - self.theta_gate_deg) / max(1e-4, self.dtheta_deg)))
        sig = 1.0 / (1.0 + math.exp(-z))
        a_motor = float(max(0.0, min(1.0, 2.0 * (sig - 0.5) * float(u) * stn_brake)))
        return GateDecision(timestamp_ns=ts, a_motor=a_motor, go_winner=True, is_locked=False, selected_channel=sel_ch, stn_brake=stn_brake)
