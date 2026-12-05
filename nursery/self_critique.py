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
import re
import threading
from typing import Deque, Set


class SelfCritiqueModule:
    """Evaluates thought grounding, semantic novelty (token-Jaccard), and AGI specificity."""

    def __init__(self, history_len: int = 8) -> None:
        self._lock = threading.RLock()
        self._recent_token_sets: Deque[Set[str]] = deque(maxlen=int(history_len))
        self._last_critique: str = "induló ellenőrzés: törekedj konkrét AGI-hipotézisre"

    @staticmethod
    def _content_tokens(text: str) -> Set[str]:
        skip = {"a", "az", "egy", "és", "hogy", "mert", "kamerán", "látom", "vagyok", "nagyon", "szeretném", "kíváncsi"}
        return {w for w in re.findall(r"[a-záéíóöőúüű]{4,}", (text or "").lower()) if w not in skip}

    def evaluate(self, thought: str, epistemic_summary: str = "", visual_percept: str = "") -> str:
        t_clean = (thought or "").strip()
        if not t_clean:
            with self._lock:
                self._last_critique = "üres gondolat — fogalmazz meg konkrét állítást"
                return self._last_critique

        t_toks = self._content_tokens(t_clean)
        epi_toks = self._content_tokens(epistemic_summary)
        vis_toks = self._content_tokens(visual_percept)
        low = t_clean.lower()

        with self._lock:
            repeated = False
            for prev in self._recent_token_sets:
                union = len(t_toks | prev)
                if union > 0 and (len(t_toks & prev) / union) >= 0.55:
                    repeated = True
                    break
            if t_toks:
                self._recent_token_sets.append(t_toks)

            has_grounding = bool(
                len(t_toks & epi_toks) >= 1
                or len(t_toks & vis_toks) >= 1
                or any(
                    k in low
                    for k in (
                        "arxiv", "wikipedia", "github", "openalex", "huggingface",
                        "bostrom", "bach", "rsi", "hipotézis", "ok-okozat", "tanulmány", "készség",
                    )
                )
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
        with self._lock:
            return self._last_critique
