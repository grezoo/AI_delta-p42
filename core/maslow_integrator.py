"""5D Maslow Deficiency Integrator (Exact Exponential Integrator, 10 Hz)."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Optional

import numpy as np

NEED_NAMES = ("metab", "safety", "social", "comp", "cog")


@dataclass(frozen=True)
class NeuromodulatorState:
    """4 orthogonal brain neuromodulators."""
    dopamine_rpe: float     # VTA/SNc: [-1, 1] TD prediction error
    noradrenaline_gain: float  # LC-NE: [0.5, 2.5] exploration / softmax inverse-T
    acetylcholine_enc: float   # Basal Forebrain: [0.15, 1.0] wake encoding vs sleep replay
    serotonin_gamma: float     # Raphe nuclei: [0.85, 0.99] temporal horizon / patience


@dataclass(frozen=True)
class MaslowSnapshot:
    timestamp_ns: int
    vector: np.ndarray
    dominant_idx: int


class MaslowIntegrator:
    """
    Exact exponential integrator for 5D Maslow needs V(t) in [0.02, 0.98]^5
    plus orthogonal neuromodulator computation (DA, NA, ACh, 5-HT).
    """

    def __init__(
        self,
        dt: float = 0.1,
        initial_v: Optional[np.ndarray] = None,
    ) -> None:
        self.dt = float(dt)
        if initial_v is not None:
            self.v = np.asarray(initial_v, dtype=np.float64).copy()
        else:
            self.v = np.array([0.22, 0.15, 0.35, 0.30, 0.42], dtype=np.float64)
        self.tau = np.array([8.0, 4.0, 12.0, 10.0, 9.0], dtype=np.float64)
        self.basal_growth = np.array([0.38, 0.18, 0.55, 0.50, 0.52], dtype=np.float64)
        self._na_err_ema: float = 0.05

    def step(
        self,
        C: float = 0.1,
        a_motor: float = 0.0,
        E_env: Optional[np.ndarray] = None,
    ) -> MaslowSnapshot:
        e = np.zeros(5, dtype=np.float64) if E_env is None else np.clip(np.asarray(E_env, dtype=np.float64), 0.0, 1.0)
        c_val = float(max(0.0, min(1.0, C)))
        m_val = float(max(0.0, min(1.0, a_motor)))

        drive = self.basal_growth.copy()
        drive[0] += 0.45 * c_val + 0.25 * m_val
        drive[4] += 0.28 * (1.0 - e[4])

        # Exact exponential relaxation toward equilibrium v_eq in (0, 1)
        v_eq = np.clip(drive * (1.0 - 0.85 * e), 0.02, 0.98)
        alpha = 1.0 - np.exp(-self.dt / self.tau)
        self.v = v_eq + (self.v - v_eq) * (1.0 - alpha)

        return MaslowSnapshot(
            timestamp_ns=time.time_ns(),
            vector=self.v.astype(np.float32),
            dominant_idx=int(np.argmax(self.v)),
        )

    def compute_neuromodulators(
        self,
        td_error: float = 0.0,
        thalamus_delta: float = 0.0,
        is_sleeping: bool = False,
    ) -> NeuromodulatorState:
        abs_td = float(abs(td_error))
        self._na_err_ema = 0.90 * self._na_err_ema + 0.10 * abs_td
        unexpected_unc = max(0.0, abs_td - self._na_err_ema)
        na_gain = float(max(0.5, min(2.5, 1.0 + 1.2 * unexpected_unc + 0.4 * float(self.v[1]))))
        ach = 0.15 if is_sleeping else float(max(0.45, min(1.0, 0.70 + 0.6 * float(thalamus_delta))))
        serotonin = float(max(0.85, min(0.99, 0.96 - 0.10 * float(self.v[1]))))
        da = float(max(-1.0, min(1.0, td_error)))
        return NeuromodulatorState(
            dopamine_rpe=round(da, 4),
            noradrenaline_gain=round(na_gain, 4),
            acetylcholine_enc=round(ach, 4),
            serotonin_gamma=round(serotonin, 4),
        )
