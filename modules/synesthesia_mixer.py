"""Cross-Channel Synesthesia & Dynamic Resonance (Canon Section VI.1)."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


class SynesthesiaMixer:
    """
    beta(t) = clip(beta_0 + delta_beta * sigma((theta - 15 deg)/dtheta) * ||V(t)||_2, 0.05, 0.85)
    S_mixed(t) = (1 - beta(t)) * x_ext + beta(t) * tanh(K_szin @ V(t))
    """

    def __init__(
        self,
        dim: int = 48,
        beta_0: float = 0.10,
        delta_beta: float = 0.75,
        dtheta_szin_deg: float = 1.5,
        seed: int = 42,
    ) -> None:
        self.dim = int(dim)
        self.beta_0 = float(beta_0)
        self.delta_beta = float(delta_beta)
        self.dtheta_szin_deg = float(dtheta_szin_deg)
        rng = np.random.default_rng(seed)
        self.K_szin = rng.standard_normal((self.dim, 5)).astype(np.float32) * 0.45

    def compute_beta(self, theta_deg: float, maslow_v: np.ndarray) -> float:
        v_norm = float(np.linalg.norm(maslow_v))
        z = max(-20.0, min(20.0, (float(theta_deg) - 15.0) / max(1e-4, self.dtheta_szin_deg)))
        sig = 1.0 / (1.0 + math.exp(-z))
        beta = self.beta_0 + self.delta_beta * sig * v_norm
        return float(max(0.05, min(0.85, beta)))

    def mix(self, x_ext_48d: np.ndarray, maslow_v: np.ndarray, theta_deg: float) -> Tuple[np.ndarray, float]:
        beta = self.compute_beta(theta_deg=theta_deg, maslow_v=maslow_v)
        syn_proj = np.tanh(self.K_szin @ np.asarray(maslow_v, dtype=np.float32))
        s_mixed = (1.0 - beta) * np.asarray(x_ext_48d, dtype=np.float32) + beta * syn_proj
        return np.clip(s_mixed, -1.5, 1.5).astype(np.float32), beta
