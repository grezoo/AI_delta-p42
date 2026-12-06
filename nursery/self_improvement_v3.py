"""ΔP-42 V3 Self-Improvement System.

Implements the full closed-loop self-improvement pipeline:
  SelfEvaluator -> GapDetector -> ImprovementPlanner ->
  DeveloperRequestGenerator -> ImprovementBacklog (+ BenchmarkManager link).

Hard invariant: NEVER emits "no errors / no weaknesses"; always surfaces at least
one concrete uncertainty, missed opportunity, or architectural gap.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


COMPONENTS = (
    "MEMORY",
    "REASONING",
    "PLANNING",
    "SELF_MODEL",
    "LEARNING",
    "WORLD_MODEL",
    "GOAL_SYSTEM",
    "TOOL_USE",
)

_DEFENSIVE_PHRASES = (
    "nincs gyengébb",
    "nincs hibám",
    "minden rendben van",
    "minden tökéletes",
    "nem módosítanám",
)


@dataclass
class EvaluationReport:
    errors: List[str] = field(default_factory=list)
    uncertainties: List[str] = field(default_factory=list)
    missed_opportunities: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "errors": list(self.errors),
            "uncertainties": list(self.uncertainties),
            "missed_opportunities": list(self.missed_opportunities),
        }


class SelfEvaluator:
    """Evaluates every output for errors, uncertainties, and missed opportunities (never 'no weakness')."""

    def evaluate(
        self,
        prompt: str,
        answer: str,
        confidence: float = 0.7,
        benchmark_score: Optional[float] = None,
    ) -> EvaluationReport:
        ans_low = (answer or "").lower()
        p_low = (prompt or "").lower()
        errors: List[str] = []
        uncertainties: List[str] = []
        missed: List[str] = []

        if any(dp in ans_low for dp in _DEFENSIVE_PHRASES):
            errors.append("defensive_self_evaluation: elutasította a gyengeség keresését ('nincs gyengébb / nem módosítanám')")
        if not answer or "[helyi llm hiba" in ans_low or "offline válasz" in ans_low:
            errors.append("execution_fallback: nem teljes értékű LLM-válasz született")
        if len(answer.strip()) < 60:
            uncertainties.append("túl rövid vagy hiányos válasz, kevés bizonyítékkal")
        if confidence < 0.75:
            uncertainties.append(f"alacsony magabiztosság ({confidence:.2f} < 0.75)")
        if benchmark_score is not None and benchmark_score < 1.0:
            uncertainties.append(f"aktív benchmark pontszám még nem 100% ({benchmark_score:.0%})")
        if "előrejelz" in p_low and "kulcs" not in ans_low and "memóri" not in ans_low:
            missed.append("előrejelzés nem használta ki a közvetlen kontextus-előzményt")
        if "hib" not in ans_low and "módosít" not in ans_low and "javít" not in ans_low:
            missed.append("hiányzik a konkrét javítási vagy mérési javaslat")

        # Hard invariant: never return empty evaluation
        if not errors and not uncertainties and not missed:
            uncertainties.append("a válasz nem tartalmazott számszerűsített validációs mérőszámot vagy ellenpróbát")
            missed.append("érdemes következő körben automatikus benchmark-ellenőrzést csatolni")

        return EvaluationReport(errors=errors, uncertainties=uncertainties, missed_opportunities=missed)


class GapDetector:
    """Maps evaluation findings to ranked cognitive architecture components."""

    _MODULE_MAP = {
        "SELF_MODEL": ["nursery/self_improvement_v3.py", "nursery/dp42_brain.py"],
        "MEMORY": ["memory/episodic_memory.py", "memory/semantic_vector_store.py"],
        "REASONING": ["nursery/experiment_lab.py", "nursery/dp42_brain.py"],
        "PLANNING": ["nursery/experiment_lab.py", "nursery/working_memory.py"],
        "LEARNING": ["nursery/cognitive_benchmarks.py", "nursery/teacher_exam.py"],
        "WORLD_MODEL": ["nursery/dp42_brain.py", "nursery/video_forager.py"],
        "GOAL_SYSTEM": ["nursery/working_memory.py", "nursery/self_policy.py"],
        "TOOL_USE": ["nursery/skill_synthesizer.py", "nursery/skill_sandbox.py"],
    }

    def detect(self, report: EvaluationReport, prompt: str = "") -> List[Dict[str, Any]]:
        blob = " ".join(report.errors + report.uncertainties + report.missed_opportunities + [prompt]).lower()
        hits: Dict[str, int] = {}

        def _bump(comp: str, w: int) -> None:
            hits[comp] = hits.get(comp, 0) + w

        if any(k in blob for k in ("defensive", "önkritik", "önreflex", "gyengeség", "hibám")):
            _bump("SELF_MODEL", 3)
        if any(k in blob for k in ("memóri", "kulcs", "felidéz", "kontextus")):
            _bump("MEMORY", 2)
        if any(k in blob for k in ("absztrak", "ok-okozat", "hipotézis", "bizonyíték")):
            _bump("REASONING", 2)
        if any(k in blob for k in ("terv", "előrejelz", "lépés", "plan")):
            _bump("PLANNING", 2)
        if any(k in blob for k in ("benchmark", "vizsga", "pontszám", "tanul")):
            _bump("LEARNING", 2)
        if any(k in blob for k in ("eszköz", "sandbox", "skill", "kód")):
            _bump("TOOL_USE", 2)
        if not hits:
            _bump("SELF_MODEL", 1)

        ranked = sorted(hits.items(), key=lambda kv: kv[1], reverse=True)
        return [
            {
                "component": comp,
                "severity": sev,
                "required_files": list(self._MODULE_MAP.get(comp, ["nursery/dp42_brain.py"])),
            }
            for comp, sev in ranked
        ]


class ImprovementPlanner:
    """Turns top detected gap into an actionable engineering specification."""

    def plan(self, ranked_gaps: List[Dict[str, Any]], report: EvaluationReport) -> Dict[str, Any]:
        top = ranked_gaps[0] if ranked_gaps else {"component": "SELF_MODEL", "severity": 1, "required_files": ["nursery/dp42_brain.py"]}
        comp = top["component"]
        reason = "; ".join((report.errors + report.uncertainties + report.missed_opportunities)[:2]) or "folyamatos V3 finomhangolás"
        proposals = {
            "SELF_MODEL": ("Kötelező idézet-alapú önkritikai ellenőrzés minden válasz előtt", ["Idézd a saját előző gyenge állításodat", "Mérd a defenzív kifejezések arányát", "Csatolj javított verziót"]),
            "MEMORY": ("Epizodikus + szemantikus kulcsvisszahívás súlyozása időbélyeggel", ["Indexeld a session-kulcsokat", "Ellenőrizd 10+ kör után a visszahívást"]),
            "REASONING": ("Strukturált bizonyíték -> hipotézis -> ellenpróba séma kikényszerítése", ["Válaszd szét az állítást és bizonyítékot", "Futtass ellenpélda-tesztet"]),
            "PLANNING": ("Kontextus-vezérelt több-lépéses előrejelzés", ["Kösd az előrejelzést az aktív memóriához", "Mérd a találati arányt"]),
            "LEARNING": ("Automatikus benchmark-összehasonlítás minden kódmódosítás előtt/után", ["Futtasd a standard teszteket", "Csak jobb pontszámnál léptess elő"]),
            "TOOL_USE": ("Sandbox-alapú feladat-ellenőrzés minden új Python eszközhöz", ["Írj dedikált bemenet/kimenet tesztet", "Ellenőrizd a nem-triviális viselkedést"]),
        }
        prop_txt, steps = proposals.get(comp, proposals["SELF_MODEL"])
        return {
            "component": comp,
            "reason": reason[:220],
            "proposal": prop_txt,
            "required_files": list(top.get("required_files", [])),
            "implementation_steps": steps,
        }


class DeveloperRequestGenerator:
    """Produces delegation tasks for Antigravity / Gemini / Groq from an upgrade plan."""

    def build_request(self, plan: Dict[str, Any], target: str = "antigravity") -> Dict[str, Any]:
        return {
            "ts": time.time(),
            "target": target,
            "component": plan.get("component", "SELF_MODEL"),
            "task": f"[{plan.get('component')}] {plan.get('proposal')} — ok: {plan.get('reason')}",
            "required_files": plan.get("required_files", []),
            "implementation_steps": plan.get("implementation_steps", []),
        }


class ImprovementBacklog:
    """Persistent improvement_backlog.json storing prioritized open/done engineering items."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else Path("data/memory/improvement_backlog.json")
        self.items: List[Dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                self.items = data[-40:]
        except Exception:
            pass

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.items[-40:], ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def add_item(
        self,
        component: str,
        problem: str,
        proposal: str,
        priority: int = 1,
        source: str = "v3_pipeline",
        score_before: Optional[float] = None,
    ) -> Dict[str, Any]:
        for existing in self.items:
            if existing.get("status") == "open" and existing.get("component") == component and existing.get("proposal") == proposal:
                existing["hits"] = int(existing.get("hits", 1)) + 1
                existing["problem"] = problem[:220]
                if score_before is not None:
                    existing["score_after"] = score_before
                self._save()
                return existing
        item = {
            "id": uuid.uuid4().hex[:8],
            "source": source,
            "priority": int(priority),
            "component": component,
            "problem": problem[:220],
            "proposal": proposal[:220],
            "score_before": score_before,
            "status": "open",
            "hits": 1,
            "ts": time.time(),
        }
        self.items.append(item)
        self.items.sort(key=lambda x: (x.get("status") != "open", int(x.get("priority", 9)), -int(x.get("hits", 1))))
        self._save()
        return item

    def summary(self) -> Dict[str, Any]:
        open_items = [x for x in self.items if x.get("status") == "open"]
        return {
            "total": len(self.items),
            "open_count": len(open_items),
            "top_open": open_items[:5],
        }


class V3SelfImprovementPipeline:
    """Orchestrates SelfEvaluator -> GapDetector -> ImprovementPlanner -> DeveloperRequestGenerator -> ImprovementBacklog."""

    def __init__(self, backlog_path: Optional[Path] = None) -> None:
        self.evaluator = SelfEvaluator()
        self.gap_detector = GapDetector()
        self.planner = ImprovementPlanner()
        self.request_gen = DeveloperRequestGenerator()
        self.backlog = ImprovementBacklog(path=backlog_path)
        self.last_cycle: Dict[str, Any] = {}

    def run_cycle(
        self,
        prompt: str,
        answer: str,
        confidence: float = 0.7,
        benchmark_score: Optional[float] = None,
    ) -> Dict[str, Any]:
        report = self.evaluator.evaluate(prompt=prompt, answer=answer, confidence=confidence, benchmark_score=benchmark_score)
        gaps = self.gap_detector.detect(report, prompt=prompt)
        plan = self.planner.plan(gaps, report)
        dev_req = self.request_gen.build_request(plan, target="antigravity")
        prio = 1 if report.errors else 2
        bl_item = self.backlog.add_item(
            component=plan["component"],
            problem=plan["reason"],
            proposal=plan["proposal"],
            priority=prio,
        )
        self.last_cycle = {
            "evaluation": report.to_dict(),
            "ranked_gaps": gaps[:3],
            "plan": plan,
            "dev_request": dev_req,
            "backlog_item": bl_item,
        }
        return self.last_cycle

    def get_summary(self) -> Dict[str, Any]:
        return {
            "last_cycle": self.last_cycle,
            "backlog": self.backlog.summary(),
        }
