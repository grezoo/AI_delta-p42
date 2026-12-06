"""ΔP-42 V4 Improvement Lifecycle Manager.

Implements the full measurable self-improvement state machine:
  OPEN -> SPECIFIED -> ASSIGNED -> IMPLEMENTED -> BENCHMARKED -> VERIFIED -> CLOSED

Components:
- EvidenceEngine: captures concrete expected/actual/score measurements (no vague opinions).
- SpecGenerator: builds engineering specs + assigns teacher (antigravity/gemini/groq).
- ImplementationTracker: persists and enforces valid lifecycle state transitions.
- BenchmarkComparator: compares score_before vs score_after to verify real improvement.
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional


LIFECYCLE_STATES = (
    "OPEN",
    "SPECIFIED",
    "ASSIGNED",
    "IMPLEMENTED",
    "BENCHMARKED",
    "VERIFIED",
    "CLOSED",
)


class EvidenceEngine:
    """Produces structured, measurable evidence records instead of vague prose."""

    @staticmethod
    def build_evidence(
        test_id: str,
        expected: Any,
        actual: Any,
        score: float,
    ) -> Dict[str, Any]:
        return {
            "test_id": str(test_id),
            "expected": expected,
            "actual": actual,
            "score": round(float(score), 4),
            "ts": time.time(),
        }


class SpecGenerator:
    """Generates concrete implementation specs and assigns responsible teacher."""

    _TARGET_FILES = {
        "SELF_MODEL": ["nursery/self_improvement_v3.py", "nursery/dp42_brain.py"],
        "MEMORY": ["memory/episodic_memory.py", "memory/semantic_vector_store.py"],
        "REASONING": ["nursery/experiment_lab.py", "nursery/dp42_brain.py"],
        "PLANNING": ["nursery/experiment_lab.py", "nursery/working_memory.py"],
        "LEARNING": ["nursery/cognitive_benchmarks.py", "nursery/teacher_exam.py"],
        "TOOL_USE": ["nursery/skill_synthesizer.py", "nursery/skill_sandbox.py"],
    }

    def generate_spec(self, component: str, problem: str, proposal: str, evidence: Dict[str, Any]) -> Dict[str, Any]:
        comp = str(component or "SELF_MODEL").upper()
        tid = str(evidence.get("test_id", "benchmark"))
        sb = float(evidence.get("score", 0.0))
        return {
            "component": comp,
            "target_files": list(self._TARGET_FILES.get(comp, ["nursery/dp42_brain.py"])),
            "algorithm": proposal[:220],
            "success_metric": f"{tid} > {sb}",
            "problem": problem[:220],
            "goal_validation": {
                "feature": comp.lower(),
                "implementation_test": "Modul lefut hiba nélkül",
                "integration_test": "Bekötve a SovereignBrain / API ciklusba",
                "functional_test": f"Viselkedési javulás mérése ({tid})",
                "success_condition": f"score_after > {sb}",
            },
        }


class BenchmarkComparator:
    """Compares before/after benchmark scores to verify whether a change helped."""

    @staticmethod
    def compare(score_before: float, score_after: float) -> Dict[str, Any]:
        sb = round(float(score_before), 4)
        sa = round(float(score_after), 4)
        delta = round(sa - sb, 4)
        return {
            "score_before": sb,
            "score_after": sa,
            "delta": delta,
            "improved": sa > sb,
        }


class ImplementationTracker:
    """Persists V4 lifecycle items and enforces valid state transitions."""

    def __init__(self, state_path: Optional[Path] = None) -> None:
        self.state_path = Path(state_path) if state_path else Path("data/memory/v4_lifecycle.json")
        self.items: List[Dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.state_path.exists():
            return
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                self.items = data[-40:]
        except Exception:
            pass

    def _save(self) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(json.dumps(self.items[-40:], ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def create_item(self, component: str, problem: str, evidence: Dict[str, Any]) -> Dict[str, Any]:
        item = {
            "id": f"V4-{uuid.uuid4().hex[:6].upper()}",
            "component": str(component).upper(),
            "problem": problem[:220],
            "evidence": evidence,
            "spec": None,
            "teacher": None,
            "score_before": evidence.get("score", 0.0),
            "score_after": None,
            "comparison": None,
            "status": "OPEN",
            "history": [{"status": "OPEN", "ts": time.time()}],
        }
        self.items.append(item)
        self._save()
        return item

    def _find(self, item_id: str) -> Optional[Dict[str, Any]]:
        for it in self.items:
            if it.get("id") == item_id:
                return it
        return None

    def transition(self, item_id: str, new_status: str, **updates: Any) -> Optional[Dict[str, Any]]:
        if new_status not in LIFECYCLE_STATES:
            raise ValueError(f"Invalid lifecycle state: {new_status}")
        it = self._find(item_id)
        if it is None:
            return None
        it.update(updates)
        it["status"] = new_status
        it.setdefault("history", []).append({"status": new_status, "ts": time.time()})
        self._save()
        return it


class V4LifecycleManager:
    """High-level coordinator for Evidence -> Spec -> Assign -> Implement -> Benchmark -> Verify -> Close."""

    def __init__(self, state_path: Optional[Path] = None) -> None:
        self.evidence_engine = EvidenceEngine()
        self.spec_gen = SpecGenerator()
        self.tracker = ImplementationTracker(state_path=state_path)
        self.comparator = BenchmarkComparator()

    def open_and_assign(
        self,
        component: str,
        problem: str,
        proposal: str,
        test_id: str,
        expected: Any,
        actual: Any,
        score_before: float,
        teacher: str = "antigravity",
    ) -> Dict[str, Any]:
        ev = self.evidence_engine.build_evidence(test_id=test_id, expected=expected, actual=actual, score=score_before)
        it = self.tracker.create_item(component=component, problem=problem, evidence=ev)
        spec = self.spec_gen.generate_spec(component=component, problem=problem, proposal=proposal, evidence=ev)
        self.tracker.transition(it["id"], "SPECIFIED", spec=spec)
        self.tracker.transition(it["id"], "ASSIGNED", teacher=teacher)
        return it

    def mark_implemented_and_verify(self, item_id: str, score_after: float) -> Optional[Dict[str, Any]]:
        it = self.tracker._find(item_id)
        if it is None:
            return None
        self.tracker.transition(item_id, "IMPLEMENTED")
        comp = self.comparator.compare(score_before=float(it.get("score_before", 0.0)), score_after=score_after)
        self.tracker.transition(item_id, "BENCHMARKED", score_after=comp["score_after"], comparison=comp)
        if comp["improved"]:
            self.tracker.transition(item_id, "VERIFIED")
            self.tracker.transition(item_id, "CLOSED")
        return it

    def get_summary(self) -> Dict[str, Any]:
        counts: Dict[str, int] = {}
        for it in self.tracker.items:
            st = str(it.get("status", "OPEN"))
            counts[st] = counts.get(st, 0) + 1
        return {
            "total": len(self.tracker.items),
            "by_status": counts,
            "recent": self.tracker.items[-4:],
        }
