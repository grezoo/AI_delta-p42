"""Thalamus Automatic Gain Control (AGC) & Predictive Bypass (Canon Gate 1)."""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np


@dataclass(frozen=True)
class ThalamusOutput:
    timestamp_ns: int
    delta: float
    g_agc: float
    emit_ping: bool
    bypass_active: bool


class ThalamusAGC:
    """
    Computes sensory prediction mismatch delta = RMS(x_ext - c_pred),
    applies AGC damping g_agc = 1 / (1 + k_agc * delta),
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

    def process(
        self,
        x_ext: np.ndarray,
        c_pred: np.ndarray,
        V: np.ndarray,
        theta: float,
        sim_time: float,
        is_sleeping: bool = False,
        timestamp_ns: int = 0,
    ) -> ThalamusOutput:
        ts = timestamp_ns or time.time_ns()
        x = np.asarray(x_ext, dtype=np.float64).flatten()
        c = np.asarray(c_pred, dtype=np.float64).flatten()
        n = min(x.shape[0], c.shape[0])
        if n == 0:
            delta = 0.0
        else:
            diff = x[:n] - c[:n]
            delta = float(np.sqrt(np.mean(diff * diff)))

        g_agc = float(1.0 / (1.0 + self.k_agc * delta))
        emit_ping = bool((delta >= self.epsilon) and not is_sleeping)
        bypass_active = not emit_ping
        self._last_delta = delta

        return ThalamusOutput(
            timestamp_ns=ts,
            delta=delta,
            g_agc=g_agc,
            emit_ping=emit_ping,
            bypass_active=bypass_active,
        )
