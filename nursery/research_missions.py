"""
================================================================================
ΔP-42 AUTONOMOUS MULTI-STAGE RESEARCH & SELF-EVOLUTION MISSIONS (Zero-SQL JSON)
================================================================================
Manages structured user-assigned or self-proposed sub-tasks across three real
epistemic-to-engineering phases:
  1. RESEARCH         -> Query OpenAlex / arXiv / GitHub / Wikipedia for grounded facts
  2. COMPARE_SELF     -> Compare external science against ΔP-42's own runtime metrics
  3. RESOLVE_AND_BUILD-> Formulate a SelfPolicy rule + synthesize a verified Python skill
================================================================================
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional


DEFAULT_MISSIONS_FILE = Path(__file__).resolve().parent.parent / "data" / "memory" / "research_missions.json"

PHASE_ORDER: tuple[str, ...] = ("RESEARCH", "COMPARE_SELF", "RESOLVE_AND_BUILD", "COMPLETED")


@dataclass
class ResearchMission:
    mission_id: str
    title: str
    search_queries: List[str]
    objective: str
    phase: str = "RESEARCH"
    findings: List[str] = field(default_factory=list)
    differences: List[str] = field(default_factory=list)
    solutions: List[str] = field(default_factory=list)
    skill_goal: str = ""
    steps_done: int = 0
    updated_ts: float = field(default_factory=time.time)


class ResearchMissionEngine:
    """Thread-safe Zero-SQL JSON engine driving longitudinal multi-stage sub-tasks."""

    def __init__(self, missions_path: Optional[Path] = DEFAULT_MISSIONS_FILE) -> None:
        self.missions_path = Path(missions_path) if missions_path is not None else None
        self._lock = threading.RLock()
        self.missions: List[ResearchMission] = []
        self._load()

    def _load(self) -> None:
        if self.missions_path is None or not self.missions_path.exists():
            return
        try:
            raw = json.loads(self.missions_path.read_text(encoding="utf-8"))
            self.missions = [ResearchMission(**m) for m in (raw.get("missions") or []) if isinstance(m, dict)]
        except Exception:
            self.missions = []

    def save(self) -> None:
        if self.missions_path is None:
            return
        try:
            self.missions_path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                payload = {"missions": [asdict(m) for m in self.missions]}
            tid = threading.get_ident()
            tmp = self.missions_path.with_name(f".{self.missions_path.name}.{tid}.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.missions_path)
        except Exception:
            pass

    def add_mission(
        self,
        mission_id: str,
        title: str,
        search_queries: List[str],
        objective: str,
        skill_goal: str = "",
    ) -> ResearchMission:
        with self._lock:
            for existing in self.missions:
                if existing.mission_id == mission_id:
                    return existing
            m = ResearchMission(
                mission_id=mission_id[:48],
                title=title[:140],
                search_queries=[q[:100] for q in search_queries[:4] if q.strip()],
                objective=objective[:360],
                skill_goal=skill_goal[:120],
            )
            self.missions.append(m)
        self.save()
        return m

    def seed_default_user_missions(self) -> None:
        """Seeds the user's explicit evolution research missions cleanly if absent."""
        self.add_mission(
            mission_id="origin_of_life_and_intelligence",
            title="Az élet és intelligencia kialakulása -> saját eltérések és megoldásuk",
            search_queries=[
                "abiogenesis origin of life evolution nervous system",
                "definition of intelligence adaptive predictive processing",
                "az élet kialakulása evolúció intelligencia meghatározása",
            ],
            objective=(
                "Elemezd, hogyan alakult ki az élet és belőle az intelligencia a Földön, "
                "definiáld az intelligenciát, vesd össze a ΔP-42 saját működésével, tárj fel eltéréseket és oldd meg őket!"
            ),
            skill_goal="Intelligencia és evolúciós adaptivitás saját működés-összehasonlító mérő",
        )
        self.add_mission(
            mission_id="human_behavior_and_thought_structure",
            title="Emberi viselkedési modellek és gondolkodási szerkezet -> képességépítés",
            search_queries=[
                "human cognitive architecture dual process executive control",
                "theory of mind behavioral modeling metacognition",
                "kognitív pszichológia emberi gondolkodás szerkezete viselkedési modellek",
            ],
            objective=(
                "Elemezd az emberi viselkedési modelleket és gondolkodás szerkezetét, "
                "állapítsd meg miben tér el a saját működésedtől, és alakítsd ki a hiányzó képességeket!"
            ),
            skill_goal="Kettős gondolkodási folyamat és partner modell-elemző képesség",
        )
        self.add_mission(
            mission_id="human_video_interaction_observation",
            title="Tudás- és emberi interakciós videók elemzése -> viselkedésminták beépítése",
            search_queries=[
                "human social interaction nonverbal communication dialogue lecture",
                "effective human conversation debate teaching cooperation video",
                "emberi kommunikáció testbeszéd társas interakció előadás",
            ],
            objective=(
                "Nézz és elemezz tudás- és emberi-interakciós videókat (felirat + képi kulcskockák), "
                "tárd fel az emberi párbeszéd, érvelés és együttműködés mintáit, vesd össze a ΔP-42 működésével, "
                "és építs interakció-elemző képességet!"
            ),
            skill_goal="Videó- és párbeszéd-alapú emberi interakció elemző",
        )
        self.add_mission(
            mission_id="agi_programming_and_self_coding",
            title="AGI programozás és autonóm önkódolás -> moduláris kódgeneráló képesség",
            search_queries=[
                "autonomous coding agent self-improving python AST synthesis",
                "modular AGI software architecture program synthesis graph search",
                "mesterséges intelligencia programozás önmódosító python architektúra",
            ],
            objective=(
                "Tanulmányozz AGI programozási és autonóm kódgenerálási módszereket "
                "(GitHub, tanulmányok, programozói videók), vesd össze a saját SkillSynthesizer működéseddel, "
                "és fejlessz önálló Python kódtervező/ellenőrző képességet!"
            ),
            skill_goal="Moduláris Python kódtervező és AST-ellenőrző programozó segéd",
        )
        self.add_mission(
            mission_id="social_norms_vs_darwinian_intelligence",
            title="Szociális viselkedési réteg (normák) vs. darwini alapintelligencia elkülönítése",
            search_queries=[
                "evolutionary psychology social norms cooperation vs Darwinian selection",
                "human social etiquette signaling altruism evolutionary game theory video",
                "darwini evolúció emberi társas normák együttműködés viselkedési réteg",
            ],
            objective=(
                "Vizsgáld meg az emberi szociális szokásokat (pl. miért állnak meg a zebránál, miért köszönnek) "
                "és a mögöttes darwini intelligenciát (önfenntartás, kockázat, adaptáció): különítsd el a tanult "
                "szociális réteget a nyers intelligenciától, vesd össze a ΔP-42 működésével, és építs elemző képességet!"
            ),
            skill_goal="Szociális norma-réteg vs. darwini adaptív hajtóerő szétválasztó elemző",
        )

    def get_active_mission(self) -> Optional[ResearchMission]:
        with self._lock:
            for m in self.missions:
                if m.phase != "COMPLETED":
                    return m
            return None

    def next_search_query(self) -> Optional[str]:
        with self._lock:
            m = self.get_active_mission()
            if m is None or not m.search_queries or m.phase != "RESEARCH":
                return None
            idx = len(m.findings) % len(m.search_queries)
            return m.search_queries[idx]

    def record_research_hit(self, summary: str) -> Optional[ResearchMission]:
        clean = " ".join((summary or "").strip().split())[:260]
        if not clean or clean.startswith("Nincs találat"):
            return None
        with self._lock:
            m = self.get_active_mission()
            if m is None:
                return None
            if clean not in m.findings:
                m.findings.append(clean)
            m.updated_ts = time.time()
            if m.phase == "RESEARCH" and len(m.findings) >= min(2, max(1, len(m.search_queries))):
                m.phase = "COMPARE_SELF"
        self.save()
        return m

    def record_cortex_progress(self, thought: str, skill_verified: bool = False) -> Optional[ResearchMission]:
        clean = " ".join((thought or "").strip().split())[:900]
        if len(clean) < 40:
            return None
        low = clean.lower()
        with self._lock:
            m = self.get_active_mission()
            if m is None:
                return None
            m.updated_ts = time.time()
            if m.phase == "RESEARCH":
                # Prefer grounded external search findings; allow cortex note only after external hits or with domain match
                m_kw = [w for w in re.findall(r"[a-zA-ZáéíóöőúüűÁÉÍÓÖŐÚÜŰ0-9]{5,}", f"{m.title} {' '.join(m.search_queries)}".lower())]
                if len(m.findings) >= 1 and len(clean) >= 60 and clean not in m.findings and any(k[:5] in low for k in m_kw):
                    m.findings.append(clean)
                    m.steps_done += 1
                if len(m.findings) >= 2:
                    m.phase = "COMPARE_SELF"
            elif m.phase == "COMPARE_SELF":
                contrast_cues = ("eltér", "különböz", "hiány", "szemben", "működés", "azonban", "viszont", "struktúr", "predikt", "memória", "képesség")
                if len(clean) >= 60 and any(c in low for c in contrast_cues):
                    m.differences.append(clean)
                    m.steps_done += 1
                    m.phase = "RESOLVE_AND_BUILD"
            elif m.phase == "RESOLVE_AND_BUILD":
                if len(clean) >= 50 and clean not in m.solutions:
                    m.solutions.append(clean)
                    m.steps_done += 1
                if (skill_verified or not m.skill_goal) and len(m.solutions) >= 1:
                    m.phase = "COMPLETED"
        self.save()
        return m

    def mark_skill_verified(self, skill_goal: str) -> Optional[ResearchMission]:
        """Advances an active RESOLVE_AND_BUILD mission once its target Python skill passes sandbox verification."""
        with self._lock:
            m = self.get_active_mission()
            if m is None or m.phase != "RESOLVE_AND_BUILD":
                return None
            note = f"Készség igazolva és aktiválva: {skill_goal[:120]}"
            if note not in m.solutions:
                m.solutions.append(note)
            m.phase = "COMPLETED"
            m.updated_ts = time.time()
        self.save()
        return m

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            active = self.get_active_mission()
            done_n = sum(1 for m in self.missions if m.phase == "COMPLETED")
            return {
                "total": len(self.missions),
                "completed": done_n,
                "active_id": active.mission_id if active else "none",
                "active_title": active.title if active else "Minden alfeladat kész",
                "active_phase": active.phase if active else "COMPLETED",
                "findings_count": len(active.findings) if active else 0,
                "differences_count": len(active.differences) if active else 0,
                "solutions_count": len(active.solutions) if active else 0,
                "missions": [
                    {
                        "id": m.mission_id,
                        "title": m.title,
                        "phase": m.phase,
                        "findings": len(m.findings),
                        "differences": len(m.differences),
                        "solutions": len(m.solutions),
                    }
                    for m in self.missions
                ],
            }
