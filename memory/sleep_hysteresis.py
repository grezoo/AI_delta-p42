"""Sleep/Wake Hysteresis Controller (C >= 0.85 sleep, C <= 0.40 wake, zero chattering)."""

from __future__ import annotations


class SleepHysteresis:
    def __init__(self, sleep_threshold: float = 0.85, wake_threshold: float = 0.40) -> None:
        self.sleep_threshold = float(sleep_threshold)
        self.wake_threshold = float(wake_threshold)
        self.is_sleeping: bool = False

    def update(self, cognitive_load: float) -> bool:
        c = float(cognitive_load)
        if not self.is_sleeping and c >= self.sleep_threshold:
            self.is_sleeping = True
        elif self.is_sleeping and c <= self.wake_threshold:
            self.is_sleeping = False
        return self.is_sleeping
