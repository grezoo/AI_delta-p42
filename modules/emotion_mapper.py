"""Emotional Recognition & Valence Mapping for ΔP-42 (P42 self-evolution module)."""

from __future__ import annotations

from collections import deque
from typing import Deque, Tuple

_POS_WORDS = ("köszön", "szuper", "jó", "ügyes", "remek", "kíváncsi", "örül", "szeret", "szép", "érdekes", "brávó")
_NEG_WORDS = ("szar", "rossz", "hiba", "elbasz", "ideges", "fáj", "szomorú", "unom", "harag", "baj", "lassú")
_URGENT_WORDS = ("gyors", "azonnal", "figyelj", "miért", "segíts", "fontos", "stop")


def analyze_partner_emotion(text: str) -> Tuple[str, float]:
    """Maps Hungarian partner text into (emotion_label, valence in [-1, 1])."""
    if not text:
        return "semleges", 0.0
    low = text.lower()
    pos = sum(1 for w in _POS_WORDS if w in low)
    neg = sum(1 for w in _NEG_WORDS if w in low)
    urg = sum(1 for w in _URGENT_WORDS if w in low)

    val = float(max(-1.0, min(1.0, 0.35 * pos - 0.45 * neg)))
    if neg > pos:
        label = "feszült/frusztrált" if urg else "elégedetlen/szomorú"
    elif pos > neg:
        label = "lelkes/örömteli"
    elif urg > 0 or "?" in text:
        label = "kíváncsi/fókuszált"
    else:
        label = "nyugodt"
    return label, round(val, 3)


class EmotionTracker:
    """Advanced EQ tracker: rolling partner mood trend and empathy guidance."""

    def __init__(self, window: int = 12) -> None:
        self._history: Deque[float] = deque(maxlen=int(window))
        self._last_label: str = "semleges"

    def update(self, label: str, valence: float) -> str:
        self._last_label = label or "semleges"
        self._history.append(float(max(-1.0, min(1.0, valence))))
        if len(self._history) < 2:
            return "stabil"
        diff = self._history[-1] - self._history[0]
        if diff >= 0.2:
            return "javuló"
        if diff <= -0.2:
            return "romló"
        return "stabil"

    def format_eq_guidance(self, person_id: str, label: str, valence: float) -> str:
        trend = self.update(label, valence)
        if valence <= -0.25:
            tone = "nyugodt, empatikus és támogató"
        elif valence >= 0.25:
            tone = "lelkes, közvetlen és együttműködő"
        else:
            tone = "kiegyensúlyozott, figyelmes"
        p_txt = person_id if person_id and person_id != "nincs" else "partner"
        return f"EQ({p_txt}): {label} ({valence:+.2f}, trend={trend}) -> hangnem={tone}"
