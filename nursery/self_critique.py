"""
================================================================================
ΔP-42 SELF-CRITIQUE & HYPOTHESIS VERIFIER (Önellenőrző kritika modul)
================================================================================
Zero-SQL metacognitive critique module for ΔP-42:
- Checks whether each generated thought is grounded in sensory/epistemic input
- Flags repetitive generic phrasing and encourages concrete AGI hypothesis testing
- Feeds a concise [Önkritika: ...] signal back into the next reasoning cycle
================================================================================
"""

from __future__ import annotations

from collections import deque
from typing import Deque


class SelfCritiqueModule:
    """Evaluates thought grounding, novelty, and AGI specificity."""

    def __init__(self, history_len: int = 8) -> None:
        self._recent_thoughts: Deque[str] = deque(maxlen=int(history_len))
        self._last_critique: str = "induló ellenőrzés: törekedj konkrét AGI-hipotézisre"

    def evaluate(self, thought: str, epistemic_summary: str = "", visual_percept: str = "") -> str:
        t_clean = (thought or "").strip()
        if not t_clean:
            self._last_critique = "üres gondolat — fogalmazz meg konkrét állítást"
            return self._last_critique

        low = t_clean.lower()
        prefix = low[:42]
        repeated = any(prev[:42] == prefix for prev in self._recent_thoughts)
        self._recent_thoughts.append(low)

        has_grounding = bool(
            (epistemic_summary and any(w in low for w in epistemic_summary.lower().split()[:6] if len(w) > 4))
            or (visual_percept and any(w in low for w in visual_percept.lower().split()[:6] if len(w) > 4))
            or any(k in low for k in ("arxiv", "wikipedia", "bostrom", "bach", "rsi", "modul", "hipotézis"))
        )

        if repeated:
            self._last_critique = "ismétlődés észlelve — válts új nézőpontra vagy kérj konkrét modult"
        elif not has_grounding:
            self._last_critique = "kevés forrás-kapcsolat — kösd a gondolatot olvasmányhoz vagy látványhoz"
        elif len(t_clean) < 45:
            self._last_critique = "túl rövid — fejts ki ok-okozati összefüggést"
        else:
            self._last_critique = "jól megalapozott, forráshoz kötött gondolat"
        return self._last_critique

    @property
    def last_critique(self) -> str:
        return self._last_critique
