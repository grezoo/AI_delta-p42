"""Prefrontal Cortex (PFC) Executive Goal Formation & Dynamic Temperature T(t)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
import uuid

import numpy as np


@dataclass
class GoalStructure:
    goal_uuid: str
    goal_type: str      # "CONVERSE" | "RESEARCH" | "OBSERVE_WORLD" | "CONSOLIDATE"
    target_topic: str
    priority: float
    amygdala_threat_limit: float = 0.85
    drive_gain: float = 1.0
    explore_gain: float = 1.0
    novelty_weight: float = 1.0
    created_at: float = field(default_factory=time.perf_counter)


class PrefrontalCortex:
    """
    2-5 Hz Prefrontal Cortex (Canon Section I.3 & I.4):
      - Goal arbitration + slow-timescale gain scheduling (amygdala threshold, drive/explore gains)
      - T(t) = 0.2 + 1.0 * tanh(||V(t)||_2)
    """

    def __init__(self, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.W_pfc = np.array(
            [
                [0.2, 0.1, 0.95, 0.3, 0.2],   # CONVERSE
                [0.1, 0.1, 0.2, 0.4, 0.95],   # RESEARCH
                [0.1, 0.9, 0.1, 0.5, 0.6],    # OBSERVE_WORLD
                [0.85, 0.2, 0.1, 0.2, 0.2],   # CONSOLIDATE
            ],
            dtype=np.float32,
        ) + rng.normal(0.0, 0.03, (4, 5)).astype(np.float32)
        self.goal_types = ("CONVERSE", "RESEARCH", "OBSERVE_WORLD", "CONSOLIDATE")

    @staticmethod
    def compute_language_temperature(maslow_v: np.ndarray) -> float:
        v_norm = float(np.linalg.norm(maslow_v))
        return float(max(0.2, min(1.2, 0.2 + 1.0 * math.tanh(v_norm))))

    def evaluate(
        self,
        maslow_v: np.ndarray,
        thalamus_delta: float,
        has_new_speech: bool,
        episodes_count: int,
        dissonance_energy: float = 0.0,
    ) -> GoalStructure:
        v = np.asarray(maslow_v, dtype=np.float32)
        scores = self.W_pfc @ v
        if has_new_speech:
            scores[0] += 1.2
        if thalamus_delta >= 0.15:
            scores[2] += float(thalamus_delta) * 1.5
        if episodes_count >= 12:
            scores[3] += 1.0

        # Gain scheduling on slow PFC timescale
        safety_v = float(v[1]) if len(v) > 1 else 0.2
        cog_v = float(v[4]) if len(v) > 4 else 0.4
        amy_limit = float(max(0.65, min(0.95, 0.88 - 0.18 * safety_v)))
        explore_gain = float(1.0 + 0.8 * max(0.0, dissonance_energy - 0.4))
        novelty_w = float(0.8 + 0.6 * cog_v)
        drive_g = float(max(0.6, min(1.4, 1.0 - 0.25 * float(dissonance_energy))))

        best_idx = int(np.argmax(scores))
        return GoalStructure(
            goal_uuid=str(uuid.uuid4()),
            goal_type=self.goal_types[best_idx],
            target_topic="",
            priority=float(min(1.0, max(0.0, scores[best_idx]))),
            amygdala_threat_limit=round(amy_limit, 3),
            drive_gain=round(drive_g, 3),
            explore_gain=round(explore_gain, 3),
            novelty_weight=round(novelty_w, 3),
        )
