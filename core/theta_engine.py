"""50 Hz Relaxation-Oscillator Phase Engine (Canon Gate 1)."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from core.maslow_integrator import MaslowSnapshot

DEG2RAD = math.pi / 180.0
RAD2DEG = 180.0 / math.pi


class ThetaEngine:
    """
    Coupled cognitive phase oscillator running at 50 Hz (dt = 0.02 s).
    - theta_0 = 15.0 deg (basal tone)
    - theta_gate = 18.0 deg (Go threshold)
    - bootstrap theta(0) = 15.5 deg
    """

    def __init__(
        self,
        dt: float = 0.02,
        theta_0_deg: float = 15.0,
        theta_gate_deg: float = 18.0,
        bootstrap_deg: float = 15.5,
        k_drive: float = 3.2,
        k_restore: float = 0.45,
        k_delta: float = 2.4,
        k_motor_damp: float = 1.8,
    ) -> None:
        self.dt = float(dt)
        self.theta_0_deg = float(theta_0_deg)
        self.theta_gate_deg = float(theta_gate_deg)
        self.theta_deg = float(bootstrap_deg)
        self.theta_rad = self.theta_deg * DEG2RAD
        self.k_drive = float(k_drive)
        self.k_restore = float(k_restore)
        self.k_delta = float(k_delta)
        self.k_motor_damp = float(k_motor_damp)
        self.latched_maslow: Optional[MaslowSnapshot] = None

    def latch_maslow(self, snap: MaslowSnapshot) -> None:
        self.latched_maslow = snap

    def reset(self, theta_deg: float = 14.8) -> None:
        self.theta_deg = float(theta_deg)
        self.theta_rad = self.theta_deg * DEG2RAD

    def step(
        self,
        V_l1: float,
        delta: float = 0.0,
        a_motor: float = 0.0,
    ) -> Tuple[float, float, float]:
        """Advances phase by dt=0.02s and returns (theta_rad, theta_deg, dot_theta_deg_s)."""
        v_drive = max(0.0, float(V_l1))
        d_err = max(0.0, float(delta))
        motor = max(0.0, float(a_motor))

        dot_theta_deg = (
            self.k_drive * v_drive
            + self.k_delta * d_err
            - self.k_restore * (self.theta_deg - self.theta_0_deg)
            - self.k_motor_damp * motor
        )
        self.theta_deg = float(max(12.0, min(24.0, self.theta_deg + dot_theta_deg * self.dt)))
        self.theta_rad = self.theta_deg * DEG2RAD
        return self.theta_rad, self.theta_deg, float(dot_theta_deg)

    def get_subbands_rad(self) -> Tuple[float, float, float]:
        """Phase-shifted sub-bands (attention, memory, emotion) to prevent single-signal lock-in."""
        return (
            self.theta_rad,
            (self.theta_deg + 45.0) * DEG2RAD,
            (self.theta_deg - 30.0) * DEG2RAD,
        )
