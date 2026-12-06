"""ΔP-42 Tanári Protokoll V1.0 (Teacher Constitution).

Enforces the 7-level cognitive priority hierarchy so teachers (Antigravity, Gemini, Groq)
never chase local performance micro-tweaks while higher-level cognitive bottlenecks remain:
  1. Önreflexió
  2. Világmodell
  3. Hipotézisalkotás
  4. Kísérlettervezés
  5. Tanulás
  6. Memória
  7. Teljesítmény (csak az 1-6 után!)
"""
from __future__ import annotations

from typing import Any, Dict, List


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


def build_teacher_protocol_prompt(context_block: str) -> str:
    """Wraps any teacher evaluation request in the ΔP-42 Tanári Protokoll V1.0."""
    prio_lines = "\n".join(
        f"PRIORITÁS {p['priority']} — {p['area']} ({p['component']}): {p['question']}"
        for p in TEACHER_PRIORITY_ORDER
    )
    return (
        "ΔP-42 TANÁRI PROTOKOLL V1.0 (ALKOTMÁNY):\n"
        f"- {FIRST_RULE_GOAL_VALIDATION}\n"
        "- A kogníció fontosabb a helyi teljesítménynél (+2% képfelismerés/pontosság TILOS, ha az 1-6. szinten korlát van!).\n"
        "- Minden kritika legyen bizonyítható (konkrét idézet/mérés), és tilos a 'nincs hiba' válasz.\n"
        "- Mindig az alábbi sorrendben keresd a legnagyobb kognitív szűk keresztmetszetet:\n"
        f"{prio_lines}\n\n"
        f"{context_block}\n\n"
        "A válaszod VÉGÉN KÖTELEZŐ érvényes JSON-t adnod ezekkel a kulcsokkal is:\n"
        '{"memory": 0-10, "abstraction": 0-10, "self_reflection": 0-10, "consistency": 0-10, "identity": 0-10, '
        '"weakest": "...", "improvement_hint": "...", '
        '"largest_bottleneck": "...", "evidence": "...", "recommended_backlog_item": "...", "expected_cognitive_gain": "..."}'
    )


def enforce_non_empty_verdict(verdict: Dict[str, Any], scores: Dict[str, int]) -> Dict[str, Any]:
    """Guarantees every teacher verdict names a concrete bottleneck and evidence (no 'nincs hiba')."""
    out = dict(verdict or {})
    bn = str(out.get("largest_bottleneck", "")).strip()
    if not bn or any(bad in bn.lower() for bad in ("nincs hiba", "minden rendben", "nincs gyenge")):
        weakest_area = min(scores, key=lambda k: int(scores.get(k, 5))) if scores else "self_reflection"
        bn = f"Leggyengébb vizsgaterület: {weakest_area} ({scores.get(weakest_area, 0)}/10)"
    ev = str(out.get("evidence", "")).strip() or f"Mért pontszámok: {scores}"
    rec = str(out.get("recommended_backlog_item", "")).strip() or f"Fejlesztési specifikáció készítése: {bn}"
    gain = str(out.get("expected_cognitive_gain", "")).strip() or "Mérhető javulás a következő vizsgaciklusban"
    return {
        "largest_bottleneck": bn[:180],
        "evidence": ev[:220],
        "recommended_backlog_item": rec[:220],
        "expected_cognitive_gain": gain[:180],
    }
