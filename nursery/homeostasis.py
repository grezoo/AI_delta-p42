"""Homeostatic energy & resource pressure for ΔP-42.

Real motivation requires real scarcity: cloud LLM advisor access and deep
autonomous foraging cost metabolic energy, while verified progress (skill
promotions, passing curriculum exams, and responsive human interaction)
replenishes it.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict


class HomeostasisBudget:
    """Tracks ΔP-42's metabolic energy and hunger pressure."""

    def __init__(self, initial_energy: float = 70.0, low_threshold: float = 25.0) -> None:
        self._lock = threading.Lock()
        self.energy: float = max(0.0, min(100.0, float(initial_energy)))
        self.low_threshold: float = float(low_threshold)
        self.last_event: str = "init"
        self.last_updated: float = time.time()
        self.total_earned: float = 0.0
        self.total_spent: float = 0.0

    def spend(self, amount: float, reason: str = "cycle") -> float:
        with self._lock:
            delta = max(0.0, float(amount))
            self.energy = max(0.0, round(self.energy - delta, 2))
            self.total_spent = round(self.total_spent + delta, 2)
            self.last_event = f"-{delta:.1f} ({reason})"
            self.last_updated = time.time()
            return self.energy

    def reward(self, amount: float, reason: str = "progress") -> float:
        with self._lock:
            delta = max(0.0, float(amount))
            self.energy = min(100.0, round(self.energy + delta, 2))
            self.total_earned = round(self.total_earned + delta, 2)
            self.last_event = f"+{delta:.1f} ({reason})"
            self.last_updated = time.time()
            return self.energy

    def is_hungry(self) -> bool:
        with self._lock:
            return self.energy < self.low_threshold

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "energy": self.energy,
                "hungry": self.energy < self.low_threshold,
                "low_threshold": self.low_threshold,
                "last_event": self.last_event,
                "total_earned": self.total_earned,
                "total_spent": self.total_spent,
            }
