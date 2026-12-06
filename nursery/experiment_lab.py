"""Iterative AGI Experiment Lab for ΔP-42.

Closes the real scientific loop:
  read (epistemic_summary) -> hypothesize -> implement Python solver ->
  measure on deterministic AGI benchmarks in SkillSandbox ->
  compare against best_score -> debate with 3 teachers on failure/plateau ->
  iterate v1 -> v2 -> v3 -> emit structured arch_change_proposal when needed.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from nursery.cognitive_benchmarks import build_standard_cognitive_benchmarks
from nursery.skill_sandbox import SkillSandbox, SkillTestCase
from nursery.world_simulator import AdaptiveDeltaPCoreAgent, MicroWorldSuite


@dataclass
class ExperimentRecord:
    version: int
    approach: str
    score: float
    passed_cases: int
    total_cases: int
    failed_cases: List[str] = field(default_factory=list)
    promoted: bool = False
    teacher_used: bool = False
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "approach": self.approach,
            "score": round(self.score, 4),
            "passed_cases": self.passed_cases,
            "total_cases": self.total_cases,
            "failed_cases": list(self.failed_cases[:6]),
            "promoted": self.promoted,
            "teacher_used": self.teacher_used,
            "ts": self.ts,
        }


def _build_agi_benchmark_cases() -> List[Dict[str, Any]]:
    """Deterministic multi-domain AGI benchmark suite (abduction, causal planning, contradiction)."""
    return [
        {
            "name": "abductive_1_missing_cause",
            "input": {
                "task": "abductive_root_cause",
                "observations": ["vram_full", "vlm_slow"],
                "rules": [
                    {"if": ["gpu_layers_all", "vlm_active"], "then": ["vram_full", "vlm_slow"]},
                    {"if": ["network_down"], "then": ["search_timeout"]},
                ],
            },
            "check": lambda out: isinstance(out, dict)
            and any(k in str(out.get("cause", "")).lower() for k in ("gpu_layers_all", "vlm_active")),
        },
        {
            "name": "abductive_2_noisy_obs",
            "input": {
                "task": "abductive_root_cause",
                "observations": ["boilerplate_promoted", "no_llm_code"],
                "rules": [
                    {"if": ["fallback_template_enabled"], "then": ["boilerplate_promoted", "no_llm_code"]},
                    {"if": ["syntax_error"], "then": ["skill_quarantined"]},
                ],
            },
            "check": lambda out: isinstance(out, dict)
            and "fallback_template_enabled" in str(out.get("cause", "")).lower(),
        },
        {
            "name": "causal_plan_1_two_step",
            "input": {
                "task": "causal_chain_planning",
                "start": ["raw_text"],
                "goal": ["verified_skill"],
                "actions": [
                    {"name": "parse_ast", "pre": ["raw_text"], "add": ["valid_ast"]},
                    {"name": "run_sandbox", "pre": ["valid_ast"], "add": ["verified_skill"]},
                ],
            },
            "check": lambda out: isinstance(out, dict)
            and list(out.get("plan", [])) == ["parse_ast", "run_sandbox"],
        },
        {
            "name": "causal_plan_2_branching",
            "input": {
                "task": "causal_chain_planning",
                "start": ["high_vram"],
                "goal": ["fast_vlm"],
                "actions": [
                    {"name": "reboot_only", "pre": ["high_vram"], "add": ["idle_gpu"]},
                    {"name": "lower_gpu_layers", "pre": ["high_vram"], "add": ["free_vram"]},
                    {"name": "shrink_frames", "pre": ["free_vram"], "add": ["fast_vlm"]},
                ],
            },
            "check": lambda out: isinstance(out, dict)
            and list(out.get("plan", [])) == ["lower_gpu_layers", "shrink_frames"],
        },
        {
            "name": "contradiction_1_numeric_and_claim",
            "input": {
                "task": "contradiction_filter",
                "obs_a": ["status:ok", "skills:31", "vlm:fast"],
                "obs_b": ["status:ok", "skills:5", "vlm:frozen"],
            },
            "check": lambda out: isinstance(out, dict)
            and any("skills" in str(x).lower() for x in out.get("anomalies", []))
            and any("vlm" in str(x).lower() for x in out.get("anomalies", [])),
        },
        {
            "name": "contradiction_2_clean_match",
            "input": {
                "task": "contradiction_filter",
                "obs_a": ["tick:100", "blocker:none"],
                "obs_b": ["tick:100", "blocker:none"],
            },
            "check": lambda out: isinstance(out, dict) and list(out.get("anomalies", [])) == [],
        },
    ]


def _build_unsolved_frontier_cases() -> List[Dict[str, Any]]:
    """Stage-2 open AGI frontier benchmarks: non-monotonic revision, delete-effect planning, drift."""
    return [
        {
            "name": "frontier_1_non_monotonic_revision",
            "input": {
                "task": "non_monotonic_belief_revision",
                "events": [
                    {"t": 1, "fact": "bird"},
                    {"t": 2, "fact": "penguin"},
                ],
                "rules": [
                    {"if": ["bird"], "unless": ["penguin"], "conclude": "can_fly"},
                    {"if": ["penguin"], "unless": [], "conclude": "swims"},
                ],
            },
            "check": lambda out: isinstance(out, dict)
            and "swims" in list(out.get("beliefs", []))
            and "can_fly" not in list(out.get("beliefs", [])),
        },
        {
            "name": "frontier_2_delete_effect_planning",
            "input": {
                "task": "cyclic_planning_with_deletes",
                "start": ["at_home", "has_key"],
                "goal": ["door_open", "at_lab"],
                "actions": [
                    {"name": "drop_key", "pre": ["has_key"], "add": ["key_on_floor"], "del": ["has_key"]},
                    {"name": "unlock_door", "pre": ["at_home", "has_key"], "add": ["door_open"], "del": ["has_key"]},
                    {"name": "walk_to_lab", "pre": ["door_open"], "add": ["at_lab"], "del": ["at_home"]},
                ],
            },
            "check": lambda out: isinstance(out, dict)
            and list(out.get("plan", [])) == ["unlock_door", "walk_to_lab"],
        },
        {
            "name": "frontier_3_numeric_drift_detector",
            "input": {
                "task": "numeric_causal_drift_detector",
                "baseline": [10.0, 10.2, 9.8, 10.1, 9.9],
                "current": {"sensor_a": 10.1, "sensor_b": 18.5},
            },
            "check": lambda out: isinstance(out, dict)
            and list(out.get("drifted", [])) == ["sensor_b"],
        },
    ]


class AGIExperimentLab:
    """Runs iterative read -> implement -> benchmark -> debate -> evolve cycles."""

    def __init__(
        self,
        sandbox: SkillSandbox,
        state_path: Optional[Path] = None,
        cortex_generate_fn: Optional[Callable[[str], str]] = None,
        dev_advisor: Optional[Any] = None,
        teacher_inbox_fn: Optional[Callable[[], List[str]]] = None,
        initial_stage: str = "STANDARD_COGNITIVE",
    ) -> None:
        self.sandbox = sandbox
        self.state_path = Path(state_path) if state_path else Path("data/memory/experiment_lab_state.json")
        self.cortex_generate_fn = cortex_generate_fn
        self.dev_advisor = dev_advisor
        self.teacher_inbox_fn = teacher_inbox_fn
        self.standard_benchmarks = build_standard_cognitive_benchmarks()
        self.benchmarks = _build_agi_benchmark_cases()
        self.frontier_benchmarks = _build_unsolved_frontier_cases()
        self.world_suite = MicroWorldSuite()
        self.world_transfer: Dict[str, Any] = self.world_suite.evaluate(AdaptiveDeltaPCoreAgent().decide)
        self.meta_learning_history: List[Dict[str, Any]] = []
        self.run_meta_learning_experiment(
            hypothesis="ΔP predikciós-hiba frissítés (lr=0.45) általánosít V0-V4 és az ismeretlen V5-V7 holdout világokra is",
            evidence=f"V0-V4 baseline mean={self.world_transfer.get('mean_score', 0.0)}",
            strategy="AdaptiveDeltaPCoreAgent(lr=0.45)",
            predicted_outcome=0.80,
            decide_fn=AdaptiveDeltaPCoreAgent(lr=0.45).decide,
        )
        self.cognitive_profile: Dict[str, bool] = {b["category"]: False for b in self.standard_benchmarks}

        self.best_score: float = 0.0
        self.best_version: int = 0
        self.best_code: str = ""
        self.stage: str = initial_stage
        self.frontier_index: int = 0
        self.frontier_approaches: List[Dict[str, str]] = [
            {"name": "Abductive Reasoning (ABLkit)", "gap": "Hiányzó rejtett okok feltárása zajos megfigyelésekből"},
            {"name": "Causal World-Model Planning (Active Inference)", "gap": "Többlépéses előfeltétel-hatás akciótervezés"},
            {"name": "Global Workspace Contradiction Filter (SOAR/GWT)", "gap": "Ellentmondó állítások és állapoteltérések kiszűrése"},
            {"name": "Unified Hybrid AGI Kernel", "gap": "Abdukció + kauzális tervezés + önellenőrzés egységesítése"},
        ]
        self.current_approach: str = self.frontier_approaches[0]["name"]
        self.current_self_gap: str = self.frontier_approaches[0]["gap"]
        self.last_score: float = 0.0
        self.last_failed_cases: List[str] = []
        self.plateau_streak: int = 0
        self.history: List[Dict[str, Any]] = []
        self.arch_proposals: List[Dict[str, Any]] = []
        self._load_state()

    def _load_state(self) -> None:
        if not self.state_path.exists():
            return
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.best_score = float(data.get("best_score", 0.0))
            self.best_version = int(data.get("best_version", 0))
            self.best_code = str(data.get("best_code", ""))
            self.stage = str(data.get("stage", self.stage))
            self.frontier_index = int(data.get("frontier_index", self.frontier_index))
            self.current_approach = str(data.get("current_approach", self.current_approach))
            self.current_self_gap = str(data.get("current_self_gap", self.current_self_gap))
            self.last_score = float(data.get("last_score", 0.0))
            self.last_failed_cases = list(data.get("last_failed_cases", []))
            self.plateau_streak = int(data.get("plateau_streak", 0))
            self.history = list(data.get("history", []))[-20:]
            self.arch_proposals = list(data.get("arch_proposals", []))[-10:]
            if "cognitive_profile" in data and isinstance(data["cognitive_profile"], dict):
                self.cognitive_profile.update({str(k): bool(v) for k, v in data["cognitive_profile"].items()})
            else:
                self.stage = "STANDARD_COGNITIVE"
                self.best_score = 0.0
                self.plateau_streak = 0
                self.last_failed_cases = []
                self.arch_proposals = []
            if self.stage == "UNSOLVED_FRONTIER" and self.history and int(self.history[-1].get("total_cases", 0)) == len(self.benchmarks):
                self.best_score = 0.0
                self.plateau_streak = 0
                self.last_failed_cases = []
        except Exception:
            pass

    def _save_state(self) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "best_score": round(self.best_score, 4),
                "best_version": self.best_version,
                "best_code": self.best_code,
                "stage": self.stage,
                "frontier_index": self.frontier_index,
                "current_approach": self.current_approach,
                "current_self_gap": self.current_self_gap,
                "last_score": round(self.last_score, 4),
                "last_failed_cases": self.last_failed_cases[:8],
                "plateau_streak": self.plateau_streak,
                "history": self.history[-20:],
                "arch_proposals": self.arch_proposals[-10:],
                "cognitive_profile": dict(self.cognitive_profile),
            }
            self.state_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    @staticmethod
    def _extract_code(raw: str) -> str:
        text = str(raw or "").strip()
        text = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()
        if "<think>" in text.lower() and "```" not in text:
            return ""
        if "```python" in text:
            text = text.split("```python", 1)[1].split("```", 1)[0].strip()
        elif "```" in text:
            text = text.split("```", 1)[1].split("```", 1)[0].strip()
        return text

    def _active_benchmarks(self) -> List[Dict[str, Any]]:
        if self.stage == "STANDARD_COGNITIVE":
            return self.standard_benchmarks
        return self.frontier_benchmarks if self.stage == "UNSOLVED_FRONTIER" else self.benchmarks

    def get_recommended_reading_query(self) -> str:
        """Returns a targeted search topic for the first failing standard cognitive benchmark."""
        topic_map = {
            "arc_agi": "ARC-AGI few-shot grid rule induction algorithm",
            "reversal_learning": "Reversal learning Wisconsin Card Sorting set-shifting",
            "object_permanence": "Piaget object permanence occlusion belief tracking",
            "dmts_working_memory": "Delayed match to sample working memory distractor",
            "continual_learning": "Continual learning catastrophic forgetting prevention",
        }
        for cat, passed in self.cognitive_profile.items():
            if not passed and cat in topic_map:
                return topic_map[cat]
        return ""

    def evaluate_code(self, code: str) -> tuple[float, int, int, List[str]]:
        """Runs candidate code against active-stage AGI benchmarks in SkillSandbox."""
        suite = self._active_benchmarks()
        if not code or "def run" not in code:
            return 0.0, 0, len(suite), ["no_run_function"]
        tcs = [
            SkillTestCase(
                name=b["name"],
                input_context=b["input"],
                expected_keys=["ok"],
                expected_ok=True,
            )
            for b in suite
        ]
        rep = self.sandbox.verify_and_run(code, test_cases=tcs, include_robustness_probe=False)
        if not rep.test_results:
            return 0.0, 0, len(suite), [rep.error_signature or "sandbox_error"]

        passed = 0
        failed: List[str] = []
        for idx, b in enumerate(suite):
            if idx >= len(rep.test_results):
                failed.append(f"{b['name']}:missing_result")
                continue
            tr = rep.test_results[idx]
            out = tr.get("output") if isinstance(tr, dict) else None
            try:
                ok = bool(tr.get("ok")) and bool(b["check"](out))
            except Exception:
                ok = False
            if ok:
                passed += 1
            else:
                failed.append(f"{b['name']}:got={str(out)[:90]}")
            if self.stage == "STANDARD_COGNITIVE" and "category" in b:
                self.cognitive_profile[b["category"]] = bool(ok)
        score = passed / max(1, len(suite))
        return score, passed, len(suite), failed

    def _ask_teachers_for_iteration(
        self,
        approach: str,
        failed_cases: List[str],
        reading_context: str,
    ) -> str:
        """Escalates concrete benchmark failures to teachers (Gemini/Groq/Antigravity)."""
        if self.dev_advisor is None or not getattr(self.dev_advisor, "enable_external_apis", False):
            return ""
        try:
            from tools.dev_advisor_bridge import AdvisorPurpose, AdvisorRequest

            if self.stage == "STANDARD_COGNITIVE":
                stage_specs = (
                    "- `arc_agi_few_shot`: bemenet `train: [{'in': 2D_grid, 'out': 2D_grid}]`, `test_in: 2D_grid` -> `{'ok': True, 'grid': <transzformált 2D lista>}` (következtesd ki a transzformációt úgy, hogy az `all(...)`-lal MINDEN `train` párra pontosan illeszkedjen, ne csak `train[0]`-ra: pl. vízszintes/függőleges tükrözés, transzponálás, 90° forgatás vagy szín-leképezés!).\n"
                    "- `reversal_learning_wcst`: bemenet `trials: [{'color':..,'shape':..,'chosen':..,'reward':0/1}]`, `query: {'color':..,'shape':..}` -> `{'ok': True, 'choice': '<aktuális nyerő szabály értéke a query-ből>'}`.\n"
                    "- `object_permanence_tracking`: bemenet `events: [{'type': 'place', 'obj': str, 'loc': str}, {'type': 'occlude', 'loc': str}, {'type': 'transfer_hidden', 'from': str, 'to': str}]`, `target: str` -> `{'ok': True, 'location': '<végső hely>'}`.\n"
                    "- `delayed_match_to_sample`: bemenet `sample: {'sig': [...]}`, `candidates: [{'id': str, 'sig': [...]}]` -> `{'ok': True, 'match': '<egyező id>'}`.\n"
                    "- `continual_learning_retention`: bemenet `task_a: dict`, `task_b: dict`, `query_key: str` -> `{'ok': True, 'answer': '<task_a vagy task_b értéke>'}`."
                )
            elif self.stage == "UNSOLVED_FRONTIER":
                stage_specs = (
                    "- `non_monotonic_belief_revision`: bemenet `events: list[{'t': int, 'fact': str}]`, `rules: list[{'if': [...], 'unless': [...], 'conclude': str}]` -> `{'ok': True, 'beliefs': [...]}`.\n"
                    "- `cyclic_planning_with_deletes`: bemenet `start`, `goal`, `actions: list[{'name': str, 'pre': [...], 'add': [...], 'del': [...]}]` -> `{'ok': True, 'plan': [...]}`.\n"
                    "- `numeric_causal_drift_detector`: bemenet `baseline: list[float]`, `current: dict[str, float]` -> `{'ok': True, 'drifted': ['kulcs', ...]}`."
                )
            else:
                stage_specs = (
                    "- Ha `context.get('task') == 'abductive_root_cause'`: bemenet `observations: list[str]`, `rules: list[{'if': [...], 'then': [...]}]` -> kimenet `{'ok': True, 'cause': '<legjobban illeszkedő rule if elemei>'}`.\n"
                    "- Ha `context.get('task') == 'causal_chain_planning'`: bemenet `start: list[str]`, `goal: list[str]`, `actions: list[{'name': str, 'pre': [...], 'add': [...]}]` -> kimenet `{'ok': True, 'plan': ['akcio_nev_1', ...]}`.\n"
                    "- Ha `context.get('task') == 'contradiction_filter'`: bemenet `obs_a: list['kulcs:érték']`, `obs_b: list['kulcs:érték']` -> kimenet `{'ok': True, 'anomalies': ['eltérő_kulcs', ...]}`."
                )
            q = (
                f"Kísérleti fázis: {self.stage} | Megközelítés: {approach}\n"
                f"Jelenlegi legjobb pontszám: {self.best_score:.0%}\n"
                f"Elbukott benchmark esetek: {failed_cases[:4]}\n"
                f"Olvasmány: {reading_context[:300]}\n"
                f"Jelenlegi legjobb kód:\n```python\n{self.best_code[:900]}\n```\n"
                "FELADAT: Ne foglalkozz AGI-veszélyekkel vagy elméleti korlátokkal — bátran, mérnöki fókusszal javítsd a kódot! "
                "Írj TÖMÖR (max 65 soros, docstring/komment nélküli, CSAK az alábbi taskokat kezelő!) stdlib-only "
                "`def run(context: dict) -> dict` Python megoldást (TILOS konstans példalistát beégetni, a `context` kulcsaiból számolj!):\n"
                "- Mindig legyen `'ok': True` a dictben (NE `'status': 'success'`).\n"
                f"{stage_specs}"
            )
            resp = self.dev_advisor.ask(
                AdvisorRequest(
                    purpose=AdvisorPurpose.SKILL_REVIEW,
                    topic=f"AGI Experiment v{self.best_version + 1}: {approach[:40]}",
                    question=q,
                    error_context="; ".join(failed_cases[:3]),
                )
            )
            return (getattr(resp, "code_suggestion", "") or getattr(resp, "summary", "")) if resp else ""
        except Exception:
            return ""

    def run_iteration(
        self,
        epistemic_query: str = "",
        epistemic_summary: str = "",
        candidate_code: Optional[str] = None,
    ) -> ExperimentRecord:
        """Executes one full scientific iteration and updates best_code iff score improves."""
        if self.stage == "STANDARD_COGNITIVE" and self.best_score >= 1.0:
            self.stage = "KNOWN_FRONTIER"
            self.best_score = 0.0
            self.plateau_streak = 0
            self.last_failed_cases = []
            self.arch_proposals = []
            fa = self.frontier_approaches[0]
            self.current_approach = fa["name"]
            self.current_self_gap = fa["gap"]
        elif self.stage == "STANDARD_COGNITIVE":
            rec_q = self.get_recommended_reading_query()
            self.current_approach = "Standard Cognitive Suite (ARC-AGI / Reversal / Permanence / DMTS / Continual)"
            self.current_self_gap = rec_q or "Állati & AGI sztenderd kognitív képességek önértékelése"
        elif self.stage == "KNOWN_FRONTIER" and self.best_score >= 1.0:
            self.stage = "UNSOLVED_FRONTIER"
            self.best_score = 0.0
            self.plateau_streak = 0
            self.last_failed_cases = []
            self.current_approach = "Open AGI Frontier: Non-Monotonic & Delete-Effect Planning"
            self.current_self_gap = "Ismert benchmarkok 100%-on teljesítve -> nyitott, tudósok által megoldatlan AGI-problémák kutatása"
        elif self.stage == "KNOWN_FRONTIER":
            fa = self.frontier_approaches[self.frontier_index % len(self.frontier_approaches)]
            self.current_self_gap = fa["gap"]
            self.current_approach = fa["name"]
        else:
            self.current_approach = "Open AGI Frontier: Non-Monotonic & Delete-Effect Planning"
        approach = self.current_approach
        next_ver = len(self.history) + 1
        teacher_used = False

        code = self._extract_code(candidate_code or "")
        if not code:
            teacher_advice = ""
            if self.plateau_streak >= 1 or self.best_score < 1.0:
                teacher_advice = self._ask_teachers_for_iteration(
                    approach=approach,
                    failed_cases=self.last_failed_cases,
                    reading_context=epistemic_summary,
                )
                if teacher_advice:
                    teacher_used = True
                    extracted = self._extract_code(teacher_advice)
                    if "def run" in extracted:
                        code = extracted

            if (not code) and self.cortex_generate_fn is not None:
                inbox_notes = ""
                if self.teacher_inbox_fn is not None:
                    try:
                        inbox_notes = " | ".join(self.teacher_inbox_fn()[-2:])[:280]
                    except Exception:
                        pass
                prompt = (
                    f"AGI KÍSÉRLETI ITERÁCIÓ v{next_ver} | Megközelítés: {approach}\n"
                    f"Olvasott forrás: {epistemic_summary[:350]}\n"
                    f"Tanári megjegyzés: {inbox_notes}\n"
                    f"Jelenlegi legjobb pontszám: {self.best_score:.0%} | Elbukott tesztek: {self.last_failed_cases[:3]}\n"
                    f"Előző legjobb kód:\n```python\n{self.best_code[:700]}\n```\n"
                    "Írj egyetlen ```python ... ``` modult `SKILL_META` + `def run(context: dict) -> dict` függvénnyel "
                    "(csak stdlib: collections, re, json), ami a `context.get('task')` alapján megoldja:\n"
                    "1) `abductive_root_cause`: adott `observations` és `rules` (`if`/`then`) alapján visszaadja `{'ok': True, 'cause': ...}`\n"
                    "2) `causal_chain_planning`: adott `start`, `goal`, `actions` (`name`,`pre`,`add`) alapján BFS-sel visszaadja `{'ok': True, 'plan': [...]}`\n"
                    "3) `contradiction_filter`: adott `obs_a`, `obs_b` (`kulcs:érték`) alapján visszaadja `{'ok': True, 'anomalies': [...]}`.\n"
                )
                try:
                    code = self._extract_code(self.cortex_generate_fn(prompt))
                except Exception:
                    code = ""

        score, passed, total, failed = self.evaluate_code(code)
        promoted = False
        if score > self.best_score:
            self.best_score = score
            self.best_version = next_ver
            self.best_code = code
            self.plateau_streak = 0
            promoted = True
            if self.stage == "STANDARD_COGNITIVE" and self.best_score >= 1.0:
                self.stage = "KNOWN_FRONTIER"
                self.best_score = 0.0
                self.plateau_streak = 0
                self.last_failed_cases = []
                self.arch_proposals = []
                fa = self.frontier_approaches[0]
                self.current_approach = fa["name"]
                self.current_self_gap = fa["gap"]
            elif self.stage == "KNOWN_FRONTIER" and self.best_score >= 1.0:
                self.stage = "UNSOLVED_FRONTIER"
                self.best_score = 0.0
                self.plateau_streak = 0
                self.last_failed_cases = []
                self.arch_proposals = []
                self.current_approach = "Open AGI Frontier: Non-Monotonic & Delete-Effect Planning"
                self.current_self_gap = "Ismert benchmarkok 100%-on teljesítve -> nyitott, tudósok által megoldatlan AGI-problémák kutatása"
        else:
            self.plateau_streak += 1
            if self.stage == "KNOWN_FRONTIER":
                self.frontier_index = (self.frontier_index + 1) % len(self.frontier_approaches)
            if self.plateau_streak >= 2 and self.best_score < 1.0:
                self.arch_proposals.append(
                    {
                        "ts": time.time(),
                        "approach": approach,
                        "best_score": round(self.best_score, 4),
                        "bottleneck": failed[:3],
                        "proposal": f"A(z) '{approach}' megközelítés {self.best_score:.0%}-on megrekedt; struktúra- vagy algoritmusváltás szükséges a(z) {failed[:2]} esetekhez.",
                    }
                )

        self.last_score = score
        self.last_failed_cases = failed
        rec = ExperimentRecord(
            version=next_ver,
            approach=approach,
            score=score,
            passed_cases=passed,
            total_cases=total,
            failed_cases=failed,
            promoted=promoted,
            teacher_used=teacher_used,
        )
        self.history.append(rec.to_dict())
        self._save_state()
        return rec

    def run_meta_learning_experiment(
        self,
        hypothesis: str,
        evidence: str,
        strategy: str,
        predicted_outcome: float,
        decide_fn: Callable[[Dict[str, Any]], str],
        min_holdout: float = 0.70,
    ) -> Dict[str, Any]:
        """Pre-play hypothesis + post-play prediction error on unseen V5-V7 holdout worlds."""
        pre = {
            "hypothesis": hypothesis,
            "evidence": evidence,
            "strategy": strategy,
            "predicted_outcome": round(float(predicted_outcome), 4),
            "rejection_criterion": f"holdout_mean < {min_holdout}",
        }
        eval_res = self.world_suite.evaluate(decide_fn)
        actual = float(eval_res["holdout_mean"])
        pred = float(predicted_outcome)
        err = round(abs(pred - actual), 4)
        validated = actual >= min_holdout
        post = {
            "prediction": round(pred, 4),
            "actual": round(actual, 4),
            "error": err,
            "train_mean": eval_res["mean_score"],
            "holdout_mean": actual,
            "holdout_scores": eval_res["holdout_scores"],
            "validated": validated,
        }
        rec = {"pre": pre, "post": post}
        self.meta_learning_history.append(rec)
        self.meta_learning_history = self.meta_learning_history[-10:]
        self.world_transfer = eval_res
        return rec

    def get_summary(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "current_self_gap": self.current_self_gap,
            "current_approach": self.current_approach,
            "cognitive_profile": dict(self.cognitive_profile),
            "recommended_reading": self.get_recommended_reading_query(),
            "best_score": round(self.best_score, 4),
            "best_version": self.best_version,
            "last_score": round(self.last_score, 4),
            "last_failed_cases": self.last_failed_cases[:4],
            "plateau_streak": self.plateau_streak,
            "iterations": len(self.history),
            "history": self.history[-5:],
            "arch_proposals": self.arch_proposals[-3:],
            "world_transfer": self.world_transfer,
            "meta_learning": self.meta_learning_history[-1] if self.meta_learning_history else {},
        }
