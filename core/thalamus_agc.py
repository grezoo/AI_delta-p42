"""Thalamus Automatic Gain Control (AGC) & Predictive Bypass (Canon Gate 1)."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class ThalamusOutput:
    timestamp_ns: int
    delta: float
    g_agc: float
    emit_ping: bool
    bypass_active: bool
    g_channels: np.ndarray = field(default_factory=lambda: np.ones(64, dtype=np.float32))


class ThalamusAGC:
    """
    Computes sensory prediction mismatch delta = RMS(x_ext - c_pred),
    applies TRN channel-selective attentional gain modulation (g_channels)
    and scalar AGC damping g_agc = 1 / (1 + k_agc * delta),
    and gates cortical pings via Tolmács Axiom (epsilon threshold).
    """

    def __init__(
        self,
        epsilon: float = 0.12,
        k_agc: float = 2.5,
    ) -> None:
        self.epsilon = float(epsilon)
        self.k_agc = float(k_agc)
        self._last_delta: float = 0.0
        self._last_g_channels = np.ones(64, dtype=np.float32)
        self._mu_delta: float = float(epsilon) * 0.5
        self._sigma_delta: float = float(epsilon) * 0.25

    def _compute_trn_mask(self, n: int, V: np.ndarray, theta: float, attention_mask: Optional[np.ndarray]) -> np.ndarray:
        """Thalamic Reticular Nucleus (TRN) top-down + Maslow-biased sensory gate."""
        mask = np.ones(n, dtype=np.float64)
        if attention_mask is not None:
            am = np.clip(np.asarray(attention_mask, dtype=np.float64).flatten()[:n], 0.15, 1.4)
            mask[: len(am)] = am
        if V is not None and len(V) >= 5:
            # High safety need amplifies nociceptive channels [7..15]; high cog/social amplifies semantic [16..64]
            safety_bias = float(V[1])
            cog_bias = float(max(V[2], V[4]))
            if n >= 16:
                mask[7:16] *= 0.85 + 0.55 * safety_bias
            if n > 16:
                # Theta phase gently gates cortical semantic flow (excitable near 18-20 deg)
                theta_deg = float(np.degrees(theta)) if abs(float(theta)) < 3.2 else float(theta)
                phase_mod = 0.90 + 0.20 * max(0.0, min(1.0, (theta_deg - 12.0) / 8.0))
                mask[16:n] *= (0.85 + 0.35 * cog_bias) * phase_mod
        return np.clip(mask, 0.15, 1.5)

    def process(
        self,
        x_ext: np.ndarray,
        c_pred: np.ndarray,
        V: np.ndarray,
        theta: float,
        sim_time: float,
        is_sleeping: bool = False,
        timestamp_ns: int = 0,
        attention_mask: Optional[np.ndarray] = None,
    ) -> ThalamusOutput:
        ts = timestamp_ns or time.time_ns()
        x = np.asarray(x_ext, dtype=np.float64).flatten()
        c = np.asarray(c_pred, dtype=np.float64).flatten()
        n = min(x.shape[0], c.shape[0])
        if n == 0:
            delta = 0.0
            g_chan = np.ones(64, dtype=np.float32)
        else:
            diff = x[:n] - c[:n]
            trn_mask = self._compute_trn_mask(n, V, theta, attention_mask)
            masked_diff = diff * trn_mask
            delta = float(np.sqrt(np.mean(masked_diff * masked_diff)))
            per_ch = trn_mask / (1.0 + self.k_agc * np.abs(diff))
            g_chan = np.ones(max(64, n), dtype=np.float32)
            g_chan[:n] = per_ch.astype(np.float32)

        # LC-NE / TRN adaptive surprise gate over running mismatch distribution
        self._mu_delta = 0.92 * self._mu_delta + 0.08 * delta
        self._sigma_delta = 0.92 * self._sigma_delta + 0.08 * max(1e-4, abs(delta - self._mu_delta))
        adaptive_eps = max(self.epsilon * 0.5, min(self.epsilon * 1.8, self._mu_delta + 1.8 * self._sigma_delta))
        g_agc = float(1.0 / (1.0 + self.k_agc * delta))
        emit_ping = bool((delta >= adaptive_eps) and not is_sleeping)
        bypass_active = not emit_ping
        self._last_delta = delta
        self._last_g_channels = g_chan

        return ThalamusOutput(
            timestamp_ns=ts,
            delta=delta,
            g_agc=g_agc,
            emit_ping=emit_ping,
            bypass_active=bypass_active,
            g_channels=g_chan,
        )
