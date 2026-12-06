"""ΔP-42 Iskolai Tanterv és Számonkérési Napló (Curriculum & Gradebook)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List


CURRICULUM_GRADES: Dict[int, Dict[str, Any]] = {
    1: {
        "name": "1. osztály – Érzékelés és Tárgyismeret",
        "goal": "A kamerán látott és hallott tárgyak/személyek összekötése a használatukkal.",
        "pass_score": 7.0,
    },
    2: {
        "name": "2. osztály – Kontextus és Világkép",
        "goal": "A látott szoba, hallott beszéd és olvasott/videózott ismeretek összekapcsolása.",
        "pass_score": 7.5,
    },
    3: {
        "name": "3. osztály – Párbeszéd és Kezdeményezés",
        "goal": "Természetes magyar megszólalás és kíváncsi kérdezés sablonok nélkül.",
        "pass_score": 8.0,
    },
    4: {
        "name": "4. osztály – Önálló Kutatás és Eszközalkotás",
        "goal": "Olvasott tudásból működő Python-skillek és szabályok önálló építése.",
        "pass_score": 8.5,
    },
}


class CurriculumGradebook:
    """Tracks ΔP-42's current grade and longitudinal exam scores."""

    def __init__(self, path: str | Path = "data/curriculum_gradebook.jsonl") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record_exam(
        self,
        grade: int,
        prompt: str,
        answer: str,
        score: float,
        notes: str = "",
    ) -> Dict[str, Any]:
        entry = {
            "ts": round(time.time(), 2),
            "grade": int(grade),
            "prompt": str(prompt)[:300],
            "answer": str(answer)[:500],
            "score": round(max(0.0, min(10.0, float(score))), 2),
            "notes": str(notes)[:300],
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def history(self, grade: int | None = None) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        rows: List[Dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if grade is None or int(obj.get("grade", 0)) == int(grade):
                    rows.append(obj)
            except Exception:
                continue
        return rows

    def summary(self) -> Dict[str, Any]:
        rows = self.history()
        if not rows:
            return {"current_grade": 1, "exam_count": 0, "avg_score": 0.0, "trend": 0.0}
        scores = [float(r.get("score", 0.0)) for r in rows]
        avg = round(sum(scores) / len(scores), 2)
        trend = round(scores[-1] - scores[0], 2) if len(scores) >= 2 else 0.0
        current_grade = int(rows[-1].get("grade", 1))
        return {
            "current_grade": current_grade,
            "exam_count": len(rows),
            "avg_score": avg,
            "latest_score": scores[-1],
            "trend": trend,
        }


class SchoolSchedule:
    """Iskolai tanóra-ciklus: STUDY (olvasás) -> BUILD (fejlesztés) -> TEST (tesztelés)."""

    PHASES = ("STUDY", "BUILD", "TEST")

    def __init__(
        self,
        study_seconds: float = 20 * 60.0,
        build_seconds: float = 10 * 60.0,
        test_seconds: float = 5 * 60.0,
        enabled: bool = True,
    ) -> None:
        self.enabled: bool = bool(enabled)
        self.durations = {
            "STUDY": float(study_seconds),
            "BUILD": float(build_seconds),
            "TEST": float(test_seconds),
        }
        self.lesson_number: int = 1
        self.phase: str = "STUDY"
        self.phase_started: float = time.time()

    def current_phase(self, now: float | None = None) -> str:
        if not self.enabled:
            return "FREE"
        t = time.time() if now is None else float(now)
        while (t - self.phase_started) >= self.durations[self.phase]:
            self.phase_started += self.durations[self.phase]
            idx = self.PHASES.index(self.phase)
            if idx + 1 >= len(self.PHASES):
                self.phase = self.PHASES[0]
                self.lesson_number += 1
            else:
                self.phase = self.PHASES[idx + 1]
        return self.phase

    def snapshot(self) -> Dict[str, Any]:
        if not self.enabled:
            return {"enabled": False, "lesson": self.lesson_number, "phase": "FREE", "remaining_s": 0.0}
        ph = self.current_phase()
        elapsed = max(0.0, time.time() - self.phase_started)
        remaining = max(0.0, self.durations[ph] - elapsed)
        return {
            "enabled": True,
            "lesson": self.lesson_number,
            "phase": ph,
            "remaining_s": round(remaining, 1),
        }
