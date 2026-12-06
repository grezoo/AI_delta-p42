"""Curiosity Engine & Knowledge Acquisition Loop for ΔP-42.

Implements the 8-step domain-agnostic cognitive cycle:
  1. Perception (any entity/scene from camera, audio, text)
  2. Unknown detection (check semantic_store / learned_entities)
  3. Knowledge gap estimation (confidence, knowledge_gap = 1 - confidence)
  4. Research plan generation (required_knowledge, plan)
  5. Autonomous foraging & learning (forage_fn -> semantic_store + concept_graph)
  6. Readiness / application invitation
  7. Result evaluation
  8. Internal model update (knowledge_gap reduced)
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


class CuriosityFilter:
    """Gates perception noise/fragments so ΔP-42 only researches high-value, meaningful concepts."""

    _NOISE_WORDS = {
        "utcára", "utcán", "szoba", "szobában", "háttér", "háttérben", "előtér", "előtérben",
        "kamera", "kamerán", "kép", "képen", "közepén", "szélén", "felé", "felől",
        "amely", "amelyen", "amelyek", "amelyik", "látható", "látszik", "látszó",
        "közvetlenül", "éppen", "előtt", "mögött", "mellett", "alatt", "fölött",
    }

    def score_candidate(self, entity: str, importance: float = 0.85, learnability: float = 0.90) -> Dict[str, Any]:
        tokens = [t.strip(".,!?;:\"'()[]") for t in (entity or "").lower().split() if t.strip()]
        meaningful = [t for t in tokens if len(t) >= 4 and t not in self._NOISE_WORDS and not t.isdigit()]
        noise_ratio = 1.0 - (len(meaningful) / max(1, len(tokens))) if tokens else 1.0
        clean_entity = " ".join(meaningful[:2])
        value_score = round(float(importance) * float(learnability) * (1.0 - noise_ratio), 3)
        should_research = bool(clean_entity) and noise_ratio <= 0.4 and value_score >= 0.48
        return {
            "raw_entity": entity,
            "clean_entity": clean_entity,
            "noise_ratio": round(noise_ratio, 2),
            "value_score": value_score,
            "should_research": should_research,
        }


class CuriosityEngine:
    """Detects unknown entities, quantifies knowledge_gap, acquires knowledge, and updates internal model."""

    def __init__(
        self,
        state_path: Optional[Path] = None,
        forage_fn: Optional[Callable[[str], str]] = None,
        record_memory_fn: Optional[Callable[[str, str], None]] = None,
        on_backlog: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.state_path = Path(state_path) if state_path else Path("data/memory/curiosity_state.json")
        self.forage_fn = forage_fn
        self.record_memory_fn = record_memory_fn
        self.on_backlog = on_backlog
        self.curiosity_filter = CuriosityFilter()
        self.entities: Dict[str, Dict[str, Any]] = {}
        self.last_event: Dict[str, Any] = {}
        self._load_state()

    def _load_state(self) -> None:
        if not self.state_path.exists():
            return
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.entities = dict(data.get("entities", {}))
            self.last_event = dict(data.get("last_event", {}))
        except Exception:
            pass

    def _save_state(self) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(
                json.dumps({"entities": self.entities, "last_event": self.last_event}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    @staticmethod
    def extract_candidate_entity(percept: str) -> str:
        """Extracts a concise noun/phrase from a raw visual/text percept without hardcoded object lists."""
        txt = re.sub(r"^(A kamerán látom|A kamera|Látom|Észlelek)[:,]?\s*", "", (percept or "").strip(), flags=re.IGNORECASE)
        stop = {"közvetlenül", "éppen", "látható", "látszik", "előtt", "mögött", "mellett", "alatt", "fölött", "amely", "amelyen", "amelyek", "amelyik", "ahol", "amikor", "ahogy", "miközben", "egyik", "másik", "néhány", "szobában", "helyiségben"}
        words = [
            w.strip(".,!?;:\"'()[]")
            for w in txt.split()
            if len(w.strip(".,!?;:\"'()[]")) >= 4 and w.strip(".,!?;:\"'()[]").lower() not in stop
        ]
        return " ".join(words[:2]).lower()

    def assess_entity(self, entity: str, importance: float = 0.83, learnability: float = 0.91) -> Dict[str, Any]:
        key = (entity or "").strip().lower()[:60]
        rec = self.entities.get(key)
        conf = float(rec.get("confidence", 0.12)) if rec else 0.12
        gap = round(max(0.0, 1.0 - conf), 2)
        known = gap < 0.35
        return {
            "entity": key,
            "known": known,
            "confidence": round(conf, 2),
            "knowledge_gap": gap,
            "importance": round(float(importance), 2),
            "learnability": round(float(learnability), 2),
            "action": "apply" if known else "research",
        }

    def observe_and_acquire(self, entity: str, importance: float = 0.85) -> Dict[str, Any]:
        """Runs the gated 8-step cycle: filter -> detect gap -> plan -> forage -> validate -> update model."""
        filt = self.curiosity_filter.score_candidate(entity, importance=importance)
        if not filt["should_research"]:
            self.last_event = {
                "entity": entity,
                "filtered_out": True,
                "reason": f"CuriosityFilter elutasította (noise_ratio={filt['noise_ratio']}, value={filt['value_score']})",
                "action": "ignore",
                "ts": time.time(),
            }
            return self.last_event
        key = filt["clean_entity"][:60]
        before = self.assess_entity(key, importance=importance)
        if before["known"]:
            self.last_event = {**before, "status": "already_known", "ts": time.time()}
            return self.last_event

        plan = {
            "problem": f"ismeretlen objektum/fogalom: {key}",
            "hypothesis": f"'{key}' megismerhető szabályok és használati minta alapján",
            "required_knowledge": ["alapfogalom", "szabályok_vagy_működés", "célfeltétel"],
            "plan": ["kutatás", "tanulás", "gyakorlás"],
        }
        if self.on_backlog is not None:
            try:
                self.on_backlog({
                    "component": "WORLD_MODEL",
                    "problem": plan["problem"],
                    "proposal": f"Kutatási terv ({key}): {', '.join(plan['required_knowledge'])}",
                    "priority": 1,
                    "source": "curiosity_engine",
                    "score_before": before["confidence"],
                })
            except Exception:
                pass

        learned_summary = ""
        if self.forage_fn is not None:
            try:
                learned_summary = str(self.forage_fn(key) or "").strip()
                if not learned_summary and " " in key:
                    main_tok = max(key.split(), key=len)
                    learned_summary = str(self.forage_fn(main_tok) or "").strip()
            except Exception:
                learned_summary = ""

        validated = False
        if learned_summary:
            key_tokens = [tok for tok in key.split() if len(tok) >= 4]
            low_sum = learned_summary.lower()
            validated = len(learned_summary) >= 24 and any(tok in low_sum or tok[:4] in low_sum for tok in key_tokens)
            new_conf = min(0.92, before["confidence"] + (0.72 if validated else 0.20))
            if self.record_memory_fn is not None:
                try:
                    self.record_memory_fn(key, learned_summary[:500])
                except Exception:
                    pass
        else:
            new_conf = before["confidence"]

        new_gap = round(max(0.0, 1.0 - new_conf), 2)
        known_now = new_gap < 0.35 and validated
        self.entities[key] = {
            "confidence": round(new_conf, 2),
            "knowledge_gap": new_gap,
            "known": known_now,
            "validated": validated,
            "summary": learned_summary[:320],
            "plan": plan,
            "updated_ts": time.time(),
        }
        readiness_msg = (
            f"Megismertem és ellenőriztem: '{key}' (tudáshiány: {before['knowledge_gap']} -> {new_gap}). Kipróbáljuk / gyakoroljunk együtt?"
            if known_now
            else f"Kutatás folyamatban '{key}' témában (maradék tudáshiány: {new_gap})."
        )
        self.last_event = {
            "entity": key,
            "filtered_out": False,
            "value_score": filt["value_score"],
            "gap_before": before["knowledge_gap"],
            "gap_after": new_gap,
            "known": known_now,
            "validated": validated,
            "plan": plan,
            "readiness_message": readiness_msg,
            "ts": time.time(),
        }
        self._save_state()
        return self.last_event

    def acquire_from_experiment(self, entity: str, summary: str, measured_score: float) -> Dict[str, Any]:
        """Updates CuriosityEngine from an internal verified experiment (no web foraging)."""
        filt = self.curiosity_filter.score_candidate(entity, importance=0.90)
        key = (filt["clean_entity"] or re.sub(r"[^a-z0-9_áéíóöőúüű ]", "", entity.lower()).strip() or "adaptiv_tanulas")[:60]
        before = self.assess_entity(key, importance=0.90)
        gap_before = max(before["knowledge_gap"], 0.65)
        passed = float(measured_score) >= 0.75 and len((summary or "").strip()) >= 16
        new_conf = min(0.95, max(0.84 if passed else 0.35, 1.0 - gap_before + (0.65 if passed else 0.10)))
        gap_after = round(max(0.0, 1.0 - new_conf), 2)
        if self.record_memory_fn is not None and passed:
            try:
                self.record_memory_fn(key, summary[:500])
            except Exception:
                pass
        self.entities[key] = {
            "confidence": round(new_conf, 2),
            "knowledge_gap": gap_after,
            "known": passed,
            "validated": passed,
            "summary": summary[:320],
            "updated_ts": time.time(),
        }
        self.last_event = {
            "entity": key,
            "filtered_out": False,
            "value_score": max(0.8, filt["value_score"]),
            "gap_before": gap_before,
            "gap_after": gap_after,
            "known": passed,
            "validated": passed,
            "source": "internal_experiment",
            "measured_score": round(float(measured_score), 3),
            "ts": time.time(),
        }
        self._save_state()
        return self.last_event

    def get_summary(self) -> Dict[str, Any]:
        unknown_cnt = sum(1 for v in self.entities.values() if not v.get("known"))
        known_cnt = sum(1 for v in self.entities.values() if v.get("known"))
        return {
            "tracked_entities": len(self.entities),
            "known_count": known_cnt,
            "unknown_count": unknown_cnt,
            "last_event": self.last_event,
        }
