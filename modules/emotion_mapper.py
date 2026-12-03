"""Emotional Recognition & Valence Mapping for ΔP-42 (P42 self-evolution module)."""

from __future__ import annotations

from typing import Tuple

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
