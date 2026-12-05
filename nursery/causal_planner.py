"""
================================================================================
ΔP-42 LONG-HORIZON CAUSAL PLANNER (Hosszú távú ok-okozati tervező)
================================================================================
Zero-SQL causal reasoning, empirical outcome induction & atomic persistence:
- Extracts (cause -> effect) relations across ., !, ?, |, ;, \n boundaries
- Handles Hungarian reversed cues ('mert', 'szükséges', 'alapja', 'because')
- Supports empirical sensorimotor learning: observe_outcome(ctx, action, outcome, val)
- Thread-safe with atomic JSON persistence (data/synapses/dp42_causal.json)
================================================================================
"""

from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import re
import threading
from typing import Deque, Dict, List, Optional, Sequence, Tuple

DEFAULT_CAUSAL_FILE = Path(__file__).resolve().parent.parent / "data" / "synapses" / "dp42_causal.json"

_CAUSAL_SPLITTERS = (
    r"\bmert\b",
    r"\bmivel\b",
    r"\bezért\b",
    r"\bmiatt\b",
    r"\bkövetkeztében\b",
    r"\bhatására\b",
    r"\brévén\b",
    r"\blehetővé teszi\b",
    r"\bvezet(?:het|\s+el)?\b",
    r"\bokoz(?:za|hat)?\b",
    r"\beredményez(?:i|het)?\b",
    r"\bsegít(?:i|het)?\b",
    r"\bnövel(?:i|het)?\b",
    r"\bjavít(?:ja|hat)?\b",
    r"\bcsökkent(?:i|het)?\b",
    r"\bszükséges\b",
    r"\balapja\b",
    r"\bbecause\b",
    r"\bcauses\b",
    r"\bleads to\b",
    r"\benables\b",
)
_CAUSAL_RE = re.compile(r"|".join(_CAUSAL_SPLITTERS), re.IGNORECASE)
_REVERSED_CUES = ("mert", "mivel", "szükséges", "alapja", "because")


class CausalPlanner:
    """Thread-safe causal reasoner + persistent long-horizon AGI planner."""

    def __init__(self, max_edges: int = 240, causal_path: Optional[Path] = DEFAULT_CAUSAL_FILE) -> None:
        self._lock = threading.RLock()
        self.causal_path = Path(causal_path) if causal_path else None
        self.edges: Deque[Tuple[str, str, str]] = deque(maxlen=int(max_edges))
        self.empirical_outcomes: Dict[str, Dict[str, float]] = {}
        self._load()

    def _load(self) -> None:
        if self.causal_path is None or not self.causal_path.exists():
            return
        try:
            data = json.loads(self.causal_path.read_text(encoding="utf-8"))
            for item in data.get("edges", []):
                if isinstance(item, list) and len(item) == 3:
                    self.edges.append((str(item[0]), str(item[1]), str(item[2])))
            self.empirical_outcomes = dict(data.get("empirical_outcomes", {}))
        except Exception:
            pass

    def save(self) -> None:
        if self.causal_path is None:
            return
        try:
            self.causal_path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                payload = {
                    "edges": [list(e) for e in self.edges],
                    "empirical_outcomes": dict(self.empirical_outcomes),
                }
            tmp = self.causal_path.with_name(f".{self.causal_path.name}.{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.causal_path)
        except Exception:
            pass

    def observe_text(self, text: str, topic: str = "") -> int:
        if not text:
            return 0
        added = 0
        clauses = re.split(r"(?:(?<=[.!?])\s+|\s*\|\s*|;\s+|\n+)", text.strip())
        with self._lock:
            for sent in clauses:
                m = _CAUSAL_RE.search(sent)
                if not m:
                    continue
                left = sent[: m.start()].strip(" ,;:-()")
                right = sent[m.end() :].strip(" ,;:-()")
                if len(left) < 5 or len(right) < 5:
                    continue
                cue = m.group(0).lower()
                if cue in _REVERSED_CUES:
                    cause, effect = right[:80], left[:80]
                else:
                    cause, effect = left[:80], right[:80]
                edge = (cause, effect, (topic or "AGI")[:40])
                if edge not in self.edges:
                    self.edges.append(edge)
                    added += 1
        return added

    def observe_outcome(self, context: str, action: str, outcome: str, valence: float) -> None:
        """Empirical sensorimotor causal learning: (context + action) -> outcome value."""
        key = f"{context[:28]} + {action[:20]}"
        val = float(max(-1.0, min(1.0, valence)))
        with self._lock:
            rec = self.empirical_outcomes.setdefault(key, {"val": 0.0, "n": 0.0})
            n = rec["n"] + 1.0
            rec["val"] = rec["val"] + (val - rec["val"]) / n
            rec["n"] = n
            edge = (key[:60], f"{outcome[:50]} (r={val:+.2f})", "tapasztalat")
            if len(self.edges) == 0 or self.edges[-1] != edge:
                self.edges.append(edge)

    def query_chain(
        self,
        topic: str = "",
        limit: int = 2,
        avoid_keys: Optional[Sequence[str]] = None,
    ) -> List[Tuple[str, str]]:
        toks = [w for w in re.findall(r"[a-záéíóöőúüű]{4,}", (topic or "").lower()) if w not in ("téma", "beszélsz")]
        avoid_low = [a.lower().strip() for a in (avoid_keys or []) if a and len(a.strip()) >= 3]
        with self._lock:
            snapshot = list(self.edges)
        matched: List[Tuple[str, str]] = []
        for cause, effect, tag in reversed(snapshot):
            hay = f"{cause} {effect} {tag}".lower()
            if avoid_low and any(a in hay for a in avoid_low):
                continue
            if not toks or any(t in hay for t in toks):
                matched.append((cause, effect))
                if len(matched) >= limit:
                    break
        if not matched:
            for cause, effect, tag in reversed(snapshot):
                hay = f"{cause} {effect} {tag}".lower()
                if avoid_low and any(a in hay for a in avoid_low):
                    continue
                matched.append((cause, effect))
                if len(matched) >= limit:
                    break
        return matched

    def build_plan(
        self,
        goal: str,
        topic: str = "",
        confidence: float = 0.5,
        avoid_keys: Optional[Sequence[str]] = None,
    ) -> str:
        chains = self.query_chain(topic, limit=2, avoid_keys=avoid_keys)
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
        with self._lock:
            n_links = len(self.edges)
        return f"Cél={goal} | {step1} -> {step2} -> {step3} (láncok={n_links})"

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {"causal_links": len(self.edges)}
