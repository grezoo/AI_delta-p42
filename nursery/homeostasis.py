"""Homeostatic energy & resource pressure for ΔP-42.

Real motivation requires real scarcity: cloud LLM advisor access and deep
autonomous foraging cost metabolic energy, while verified progress (skill
promotions, passing curriculum exams, and responsive human interaction)
replenishes it.
"""

from __future__ import annotations

import math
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

    def hunger_drive(self) -> float:
        """Continuous hypothalamic allostatic urgency (0.0..1.0) around adaptive set-point."""
        with self._lock:
            demand_shift = min(15.0, max(0.0, (self.total_spent - self.total_earned) * 0.15))
            set_point = self.low_threshold + demand_shift
            return round(1.0 / (1.0 + math.exp((self.energy - set_point) / 8.0)), 4)

    def is_hungry(self) -> bool:
        return self.hunger_drive() >= 0.5

    def snapshot(self) -> Dict[str, Any]:
        drive = self.hunger_drive()
        with self._lock:
            return {
                "energy": self.energy,
                "hungry": drive >= 0.5,
                "hunger_drive": drive,
                "low_threshold": self.low_threshold,
                "last_event": self.last_event,
                "total_earned": self.total_earned,
                "total_spent": self.total_spent,
            }
