"""
================================================================================
ΔP-42 LONG-HORIZON CAUSAL PLANNER (Hosszú távú ok-okozati tervező)
================================================================================
Zero-SQL causal reasoning & multi-step planning module built directly in
response to ΔP-42's repeated AGI evolution requests:
- Extracts (cause -> effect) relations from Hungarian & English texts
- Builds grounded 3-step long-horizon plans for the active AGI goal
- Accelerates synthesis across read articles and episodic experiences
================================================================================
"""

from __future__ import annotations

from collections import deque
import re
from typing import Deque, Dict, List, Tuple


_CAUSAL_SPLITTERS = (
    r"\bmert\b",
    r"\bezért\b",
    r"\bmiatt\b",
    r"\blehetővé teszi\b",
    r"\bvezet(?:\s+el)?\b",
    r"\bokozza\b",
    r"\beredményezi\b",
    r"\bsegít(?:i|het)?\b",
    r"\bnöveli\b",
    r"\bjavítja\b",
    r"\bszükséges\b",
    r"\bbecause\b",
    r"\bleads to\b",
)
_CAUSAL_RE = re.compile(r"|".join(_CAUSAL_SPLITTERS), re.IGNORECASE)


class CausalPlanner:
    """Extracts causal chains and builds 3-step long-horizon AGI plans."""

    def __init__(self, max_edges: int = 240) -> None:
        self.edges: Deque[Tuple[str, str, str]] = deque(maxlen=int(max_edges))

    def observe_text(self, text: str, topic: str = "") -> int:
        if not text:
            return 0
        added = 0
        for sent in re.split(r"(?<=[.!?])\s+", text.strip()):
            m = _CAUSAL_RE.search(sent)
            if not m:
                continue
            left = sent[: m.start()].strip(" ,;:-")
            right = sent[m.end() :].strip(" ,;:-")
            if len(left) < 8 or len(right) < 8:
                continue
            cue = m.group(0).lower()
            if cue in ("mert", "because"):
                cause, effect = right[:80], left[:80]
            else:
                cause, effect = left[:80], right[:80]
            edge = (cause, effect, (topic or "AGI")[:40])
            if edge not in self.edges:
                self.edges.append(edge)
                added += 1
        return added

    def query_chain(self, topic: str = "", limit: int = 2) -> List[Tuple[str, str]]:
        t_low = (topic or "").lower().strip()
        matched: List[Tuple[str, str]] = []
        for cause, effect, tag in reversed(self.edges):
            if not t_low or t_low in cause.lower() or t_low in effect.lower() or t_low in tag.lower():
                matched.append((cause, effect))
                if len(matched) >= limit:
                    break
        if not matched:
            for cause, effect, _ in list(self.edges)[-limit:]:
                matched.append((cause, effect))
        return matched

    def build_plan(self, goal: str, topic: str = "", confidence: float = 0.5) -> str:
        chains = self.query_chain(topic, limit=2)
        t_lbl = topic or "AGI és Szuperintelligencia"
        if chains:
            c0, e0 = chains[0]
            step1 = f"1) Ok: {c0[:45]}"
            step2 = f"2) Hatás: {e0[:45]}"
        else:
            step1 = f"1) Alapok feltárása ({t_lbl[:32]})"
            step2 = "2) Összefüggések és források ellenőrzése"
        step3 = (
            "3) Képesség-bővítés és önbizalom növelése"
            if confidence < 0.65
            else "3) Önálló szintézis és új AGI-hipotézis"
        )
        return f"Cél={goal} | {step1} -> {step2} -> {step3} (láncok={len(self.edges)})"

    def stats(self) -> Dict[str, int]:
        return {"causal_links": len(self.edges)}
