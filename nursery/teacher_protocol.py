"""ΔP-42 Tanári Protokoll V2.0 (Teacher Constitution & Learning-First Gate).

Enforces the 7-level cognitive priority hierarchy AND strict remediation mode:
When the latest audit PASS ratio is < 70% (or 3_learning is FAIL), new research
topics / reading material are strictly forbidden. Teachers must start with:
  "Az aktuális legnagyobb szűk keresztmetszet: ..."
and end with:
  "Ennek javítása nélkül új tudásanyag nem adható."
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional


TEACHER_PRIORITY_ORDER: List[Dict[str, Any]] = [
    {"priority": 1, "area": "Önreflexió", "component": "SELF_MODEL", "question": "Képes felismerni saját hibáit?"},
    {"priority": 2, "area": "Világmodell", "component": "WORLD_MODEL", "question": "Érti a saját környezetét?"},
    {"priority": 3, "area": "Hipotézisalkotás", "component": "REASONING", "question": "Képes új magyarázatokat alkotni?"},
    {"priority": 4, "area": "Kísérlettervezés", "component": "PLANNING", "question": "Tudja tesztelni a hipotéziseit?"},
    {"priority": 5, "area": "Tanulás", "component": "LEARNING", "question": "Változik a viselkedése a tapasztalat alapján?"},
    {"priority": 6, "area": "Memória", "component": "MEMORY", "question": "Megőrzi a releváns tapasztalatot?"},
    {"priority": 7, "area": "Teljesítmény", "component": "TOOL_USE", "question": "Képfelismerés, benchmarkok, pontosság, sebesség (csak az 1-6 után!)"},
]


FIRST_RULE_GOAL_VALIDATION = (
    "ELSŐ SZABÁLY (GOAL VALIDATION PROTOCOL): A tanár nem azt vizsgálja, hogy a funkció implementálva van-e, "
    "hanem hogy az eredeti funkcionális cél teljesült-e! A PASS státusz KIZÁRÓLAG a Functional Test alapján adható meg — "
    "ha a kód lefut (Implementation PASS), de a viselkedési cél nem teljesült, az eredmény FAIL."
)


def evaluate_goal_pass(implementation_ok: bool, integration_ok: bool, functional_ok: bool) -> Dict[str, Any]:
    """PASS is granted ONLY if the functional goal test passes."""
    passed = bool(implementation_ok and integration_ok and functional_ok)
    return {
        "implementation_test": "PASS" if implementation_ok else "FAIL",
        "integration_test": "PASS" if integration_ok else "FAIL",
        "functional_test": "PASS" if functional_ok else "FAIL",
        "verdict": "PASS" if passed else "FAIL",
    }


def record_research_roi(
    history: List[Dict[str, Any]],
    research_id: str,
    knowledge_gain: float,
    capability_gain: float,
    audit_impact: float = 0.0,
) -> Dict[str, Any]:
    """Records a Research ROI entry and keeps the rolling window bounded."""
    entry = {
        "research_id": str(research_id),
        "knowledge_gain": round(float(knowledge_gain), 4),
        "capability_gain": round(float(capability_gain), 4),
        "audit_impact": round(float(audit_impact), 4),
    }
    history.append(entry)
    if len(history) > 20:
        del history[:-20]
    return entry


def evaluate_remediation_mode(
    audit_result: Optional[Dict[str, Any]] = None,
    pass_threshold: float = 0.70,
    research_roi_history: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Determines REPAIR MODE, LEARNING DEBT, and RESEARCH ROI dead-end state."""
    roi_list = list(research_roi_history or [])
    consecutive_zero_roi = 0
    for item in reversed(roi_list):
        if float(item.get("capability_gain", 0.0) or 0.0) <= 0.0:
            consecutive_zero_roi += 1
        else:
            break
    research_dead_end = consecutive_zero_roi >= 3

    if not isinstance(audit_result, dict) or not audit_result.get("checks"):
        return {
            "version": "V2.0",
            "repair_mode": False,
            "research_allowed": not research_dead_end,
            "pass_ratio": 1.0,
            "audit_score": 100,
            "threshold": pass_threshold,
            "failed_checks": [],
            "learning_debt": 0,
            "new_topic_allowed": not research_dead_end,
            "consecutive_zero_roi": consecutive_zero_roi,
            "research_dead_end": research_dead_end,
            "largest_bottleneck": "kutatási zsákutca (3x 0 capability_gain)" if research_dead_end else "none",
        }
    total = max(1, int(audit_result.get("total", len(audit_result.get("checks", {})))))
    passed = int(audit_result.get("passed", 0))
    pass_ratio = passed / float(total)
    checks = audit_result.get("checks", {}) or {}
    failed_checks = [
        name for name, item in checks.items()
        if isinstance(item, dict) and str(item.get("status", "")).upper() != "PASS"
    ]
    learning_debt = len(failed_checks)
    repair_mode = (pass_ratio < pass_threshold) or ("3_learning" in failed_checks)
    priority_order = [
        "3_learning",
        "5_curiosity_engine",
        "1_growth_claim",
        "4_world_model",
        "7_teacher",
        "10_daily_proof",
    ]
    largest_bottleneck = "none"
    for key in priority_order:
        if key in failed_checks:
            largest_bottleneck = key
            break
    if largest_bottleneck == "none" and failed_checks:
        largest_bottleneck = failed_checks[0]
    if research_dead_end and largest_bottleneck == "none":
        largest_bottleneck = "kutatási zsákutca (3x 0 capability_gain)"
    return {
        "version": "V2.0",
        "repair_mode": bool(repair_mode),
        "research_allowed": (not bool(repair_mode)) and (not research_dead_end),
        "pass_ratio": round(pass_ratio, 3),
        "audit_score": int(round(pass_ratio * 100)),
        "threshold": pass_threshold,
        "failed_checks": failed_checks,
        "learning_debt": learning_debt,
        "new_topic_allowed": (learning_debt == 0) and (not research_dead_end),
        "consecutive_zero_roi": consecutive_zero_roi,
        "research_dead_end": research_dead_end,
        "largest_bottleneck": largest_bottleneck,
    }


def format_teacher_remediation_reply(
    bottleneck: str,
    remediation_body: str,
    repair_mode: bool = True,
) -> str:
    """Enforces the mandatory Teacher Protocol V2 opening and closing lines under REPAIR MODE."""
    bn = (bottleneck or "3_learning FAIL").strip()
    body = (remediation_body or "A FAIL pontok javítása és mérése kötelező.").strip()
    if not repair_mode:
        return body
    prefix = f"Az aktuális legnagyobb szűk keresztmetszet: {bn}"
    suffix = "Ennek javítása nélkül új tudásanyag nem adható."
    if body.startswith(prefix):
        text = body
    else:
        text = f"{prefix}\n{body}"
    if not text.endswith(suffix):
        text = f"{text}\n{suffix}"
    return text


def build_teacher_protocol_prompt(
    context_block: str,
    audit_result: Optional[Dict[str, Any]] = None,
) -> str:
    """Wraps any teacher evaluation request in the ΔP-42 Tanári Protokoll V2.0."""
    prio_lines = "\n".join(
        f"PRIORITÁS {p['priority']} — {p['area']} ({p['component']}): {p['question']}"
        for p in TEACHER_PRIORITY_ORDER
    )
    gate = evaluate_remediation_mode(audit_result)
    v2_block = ""
    if gate["repair_mode"]:
        pct = int(round(gate["pass_ratio"] * 100))
        v2_block = (
            "\nTEACHER PROTOCOL V2 — STRICT REMEDIATION MODE AKTÍV:\n"
            f"- A legutóbbi audit eredménye: {pct}% (< 70%) | FAIL pontok: {', '.join(gate['failed_checks'])}\n"
            "- TILOS új kutatási témát vagy új olvasnivalót/tudásanyagot adni!\n"
            "- Kizárólag a FAIL pontok kijavítására és bizonyító mérésre koncentrálhatsz.\n"
            f"- Minden szöveges válaszod KÖTELEZŐEN ezzel kezdődjön: \"Az aktuális legnagyobb szűk keresztmetszet: {gate['largest_bottleneck']}\"\n"
            "- és KÖTELEZŐEN ezzel végződjön: \"Ennek javítása nélkül új tudásanyag nem adható.\"\n"
        )
    return (
        "ΔP-42 TANÁRI PROTOKOLL V2.0 (ALKOTMÁNY):\n"
        f"- {FIRST_RULE_GOAL_VALIDATION}\n"
        "- A kogníció fontosabb a helyi teljesítménynél (+2% képfelismerés/pontosság TILOS, ha az 1-6. szinten korlát van!).\n"
        "- Minden kritika legyen bizonyítható (konkrét idézet/mérés), és tilos a 'nincs hiba' válasz.\n"
        "- Mindig az alábbi sorrendben keresd a legnagyobb kognitív szűk keresztmetszetet:\n"
        f"{prio_lines}\n"
        f"{v2_block}\n"
        f"{context_block}\n\n"
        "A válaszod VÉGÉN KÖTELEZŐ érvényes JSON-t adnod ezekkel a kulcsokkal is:\n"
        '{"memory": 0-10, "abstraction": 0-10, "self_reflection": 0-10, "consistency": 0-10, "identity": 0-10, '
        '"weakest": "...", "improvement_hint": "...", '
        '"largest_bottleneck": "...", "evidence": "...", "recommended_backlog_item": "...", "expected_cognitive_gain": "..."}'
    )


def enforce_non_empty_verdict(
    verdict: Dict[str, Any],
    scores: Dict[str, int],
    audit_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Guarantees every teacher verdict names a concrete bottleneck, evidence, and V2 remediation gate."""
    out = dict(verdict or {})
    gate = evaluate_remediation_mode(audit_result)
    bn = str(out.get("largest_bottleneck", "")).strip()
    if not bn or any(bad in bn.lower() for bad in ("nincs hiba", "minden rendben", "nincs gyenge")):
        if gate["repair_mode"] and gate["largest_bottleneck"] != "none":
            bn = f"{gate['largest_bottleneck']} FAIL ({int(round(gate['pass_ratio'] * 100))}% audit)"
        else:
            weakest_area = min(scores, key=lambda k: int(scores.get(k, 5))) if scores else "self_reflection"
            bn = f"Leggyengébb vizsgaterület: {weakest_area} ({scores.get(weakest_area, 0)}/10)"
    ev = str(out.get("evidence", "")).strip() or f"Mért pontszámok: {scores}"
    rec = str(out.get("recommended_backlog_item", "")).strip() or f"Fejlesztési specifikáció készítése: {bn}"
    gain = str(out.get("expected_cognitive_gain", "")).strip() or "Mérhető javulás a következő vizsgaciklusban"
    res: Dict[str, Any] = {
        "largest_bottleneck": bn[:180],
        "evidence": ev[:220],
        "recommended_backlog_item": rec[:220],
        "expected_cognitive_gain": gain[:180],
    }
    if audit_result is not None:
        res["repair_mode"] = gate["repair_mode"]
        res["research_allowed"] = gate["research_allowed"]
        if gate["repair_mode"]:
            res["teacher_notice"] = format_teacher_remediation_reply(bn, rec, repair_mode=True)
    return res
