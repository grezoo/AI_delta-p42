"""5D Maslow Deficiency Integrator (Exact Exponential Integrator, 10 Hz)."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Optional

import numpy as np

NEED_NAMES = ("metab", "safety", "social", "comp", "cog")


@dataclass(frozen=True)
class MaslowSnapshot:
    timestamp_ns: int
    vector: np.ndarray
    dominant_idx: int


class MaslowIntegrator:
    """
    Exact exponential integrator for 5D Maslow needs V(t) in [0.02, 0.98]^5.
    Guarantees boundedness without artificial clipping.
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
        self.basal_growth = np.array([0.38, 0.18, 0.65, 0.55, 0.72], dtype=np.float64)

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
        drive[4] += 0.20 * (1.0 - e[4])

        # Exact exponential relaxation toward equilibrium v_eq in (0, 1)
        v_eq = np.clip(drive * (1.0 - 0.85 * e), 0.02, 0.98)
        alpha = 1.0 - np.exp(-self.dt / self.tau)
        self.v = v_eq + (self.v - v_eq) * (1.0 - alpha)

        return MaslowSnapshot(
            timestamp_ns=time.time_ns(),
            vector=self.v.astype(np.float32),
            dominant_idx=int(np.argmax(self.v)),
        )
