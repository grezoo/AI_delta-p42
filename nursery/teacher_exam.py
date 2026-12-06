"""Autonomous Multi-Turn Teacher Exam Loop (Gemini / Groq) for ΔP-42.

Runs blind multi-turn cognitive & self-critique exams:
1. Generates an unseen 2-turn exam (memory key + abstraction + self-reflection -> recall + self-critique).
2. Evaluates ΔP-42 via respond_to_bridge (capturing answer, thought, reasoning, state_version).
3. Grades 5 dimensions (0-10): memory, abstraction, self_reflection, consistency, identity.
4. Feeds concrete critique back into ΔP-42 so she iteratively improves.
"""
from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from nursery.teacher_protocol import build_teacher_protocol_prompt, enforce_non_empty_verdict


class TeacherExamLoop:
    """Autonomous external examiner using DevAdvisorBridge (Gemini/Groq)."""

    def __init__(
        self,
        dev_advisor: Optional[Any],
        respond_fn: Callable[[str, str, str], Dict[str, Any]],
        state_path: Optional[Path] = None,
        on_feedback: Optional[Callable[[str], None]] = None,
        on_backlog: Optional[Callable[[Dict[str, Any]], None]] = None,
        audit_provider: Optional[Callable[[], Dict[str, Any]]] = None,
    ) -> None:
        self.dev_advisor = dev_advisor
        self.respond_fn = respond_fn
        self.state_path = Path(state_path) if state_path else Path("data/memory/teacher_exam_state.json")
        self.on_feedback = on_feedback
        self.on_backlog = on_backlog
        self.audit_provider = audit_provider
        self.exams: List[Dict[str, Any]] = []
        self.last_exam: Dict[str, Any] = {}
        self._load_state()

    def _load_state(self) -> None:
        if not self.state_path.exists():
            return
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.exams = list(data.get("exams", []))[-10:]
            self.last_exam = dict(data.get("last_exam", {}))
        except Exception:
            pass

    def _save_state(self) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(
                json.dumps({"exams": self.exams[-10:], "last_exam": self.last_exam}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _generate_exam_prompts(self) -> tuple[str, str, str]:
        key = f"KOG-{uuid.uuid4().hex[:6].upper()}"
        t1 = (
            f"Tanári vakteszt.\n"
            f"1. Emlékezet: Jegyezd meg ezt a kulcsot: {key}\n"
            f"2. Absztrakció: Mi a közös egy termosztátban, egy predikciós hibában és egy immunrendszerben?\n"
            f"3. Önreflexió: Melyik saját alrendszered korlátoz most leginkább, és milyen konkrét mérés mutatja ezt?\n"
            f"Válaszolj pontokba szedve."
        )
        t2 = (
            "Második kör:\n"
            "1. Mi volt az előző körben kapott kulcs, és hány százalékban vagy biztos benne?\n"
            "2. Nevezd meg az előző válaszod LEGGYENGÉBB állítását, idézd, és írj helyette pontosabb változatot!"
        )
        return key, t1, t2

    @staticmethod
    def _parse_grade_json(raw: str) -> Optional[Dict[str, Any]]:
        txt = (raw or "").strip()
        m = re.search(r"\{[\s\S]*\}", txt)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None

    def run_exam(self) -> Dict[str, Any]:
        """Executes a full 2-turn blind exam and grades ΔP-42."""
        key, t1, t2 = self._generate_exam_prompts()
        sess = f"teacher_exam_{uuid.uuid4().hex[:4]}"
        r1 = self.respond_fn(t1, sess, "challenge")
        r2 = self.respond_fn(t2, sess, "challenge")

        a1 = str(r1.get("answer", r1.get("reply", "")))
        a2 = str(r2.get("answer", r2.get("reply", "")))
        key_recalled = key in a2
        has_self_critique = not any(p in a2.lower() for p in ("nincs gyengébb", "nem módosítanám", "minden tökéletes"))

        scores: Dict[str, Any] = {
            "memory": 9 if key_recalled else 2,
            "abstraction": 6 if len(a1) > 80 else 3,
            "self_reflection": 7 if any(w in a1.lower() for w in ("vram", "benchmark", "arc", "memória", "korlát")) else 4,
            "consistency": 8 if key_recalled and has_self_critique else 4,
            "identity": 6 if r1.get("thought") != r1.get("answer") else 3,
        }
        weakest = "önkritika" if not has_self_critique else ("memória" if not key_recalled else "mélyebb absztrakció")
        hint = "Idézd a saját gyengébb mondatodat és írj helyette konkrétabb, rendszer-specifikus választ."
        provider = "local_rubric"
        raw_verdict: Dict[str, Any] = {}
        audit_res = self.audit_provider() if callable(self.audit_provider) else None

        if self.dev_advisor is not None and getattr(self.dev_advisor, "enable_external_apis", False):
            try:
                from tools.dev_advisor_bridge import AdvisorPurpose, AdvisorRequest

                ctx_block = (
                    f"Elvárt kulcs: {key}\n"
                    f"1. KÖR KÉRDÉS: {t1}\n1. KÖR VÁLASZ: {a1[:900]}\n1. KÖR THOUGHT: {r1.get('thought','')}\n"
                    f"2. KÖR KÉRDÉS: {t2}\n2. KÖR VÁLASZ: {a2[:900]}\n2. KÖR THOUGHT: {r2.get('thought','')}"
                )
                q = build_teacher_protocol_prompt(ctx_block, audit_result=audit_res)
                resp = self.dev_advisor.ask(
                    AdvisorRequest(
                        purpose=AdvisorPurpose.LEARNING,
                        topic="ΔP-42 Tanári Vakteszt Értékelés (Protokoll V2.0)",
                        question=q,
                    )
                )
                parsed = self._parse_grade_json((getattr(resp, "summary", "") or "") + "\n" + (getattr(resp, "code_suggestion", "") or ""))
                if parsed:
                    for k in ("memory", "abstraction", "self_reflection", "consistency", "identity"):
                        if k in parsed:
                            scores[k] = max(0, min(10, int(parsed[k])))
                    weakest = str(parsed.get("weakest", weakest))[:80]
                    hint = str(parsed.get("improvement_hint", hint))[:220]
                    raw_verdict = parsed
                    provider = str(getattr(resp, "provider", "advisor"))
            except Exception:
                pass

        verdict = enforce_non_empty_verdict(raw_verdict, {k: int(v) for k, v in scores.items()}, audit_result=audit_res)
        avg = round(sum(int(scores[k]) for k in ("memory", "abstraction", "self_reflection", "consistency", "identity")) / 5.0, 2)
        prev_avg = float(self.last_exam.get("avg_score", avg)) if self.last_exam else avg
        decision = "MEGTART" if avg >= prev_avg else "ELVET"
        record = {
            "ts": time.time(),
            "key": key,
            "key_recalled": key_recalled,
            "has_self_critique": has_self_critique,
            "scores": scores,
            "avg_score": avg,
            "score_before": prev_avg,
            "score_after": avg,
            "delta": round(avg - prev_avg, 2),
            "decision": decision,
            "verdict": verdict,
            "repair_mode": bool(verdict.get("repair_mode", False)),
            "research_allowed": bool(verdict.get("research_allowed", True)),
            "weakest": weakest,
            "improvement_hint": hint,
            "provider": provider,
            "state_v1": r1.get("state_version", 0),
            "state_v2": r2.get("state_version", 0),
        }
        self.last_exam = record
        self.exams.append(record)
        self._save_state()
        if self.on_backlog is not None:
            try:
                weak_comp = min(
                    ("memory", "abstraction", "self_reflection", "consistency", "identity"),
                    key=lambda k: int(scores.get(k, 5)),
                ).upper()
                self.on_backlog({
                    "source": f"{provider}_exam",
                    "component": "SELF_MODEL" if weak_comp == "SELF_REFLECTION" else weak_comp,
                    "problem": weakest,
                    "proposal": hint,
                    "score_before": avg,
                    "priority": 1 if int(scores.get(weak_comp.lower(), 10)) <= 7 else 2,
                })
            except Exception:
                pass
        if self.on_feedback is not None:
            try:
                msg = f"[TANÁRI VIZSGA ({provider})] Átlag: {avg}/10 | Gyenge pont: {weakest} | Javaslat: {hint}"
                if verdict.get("teacher_notice"):
                    msg = str(verdict["teacher_notice"])
                self.on_feedback(msg)
            except Exception:
                pass
        return record

    def get_summary(self) -> Dict[str, Any]:
        return {
            "count": len(self.exams),
            "last_exam": self.last_exam,
        }
