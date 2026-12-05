"""
================================================================================
ΔP-42 AUTONOMOUS IDENTITY & PERSONALITY TRACKER (Zero-SQL JSON, Phase 4.4)
================================================================================
Tracks ΔP-42's developmental evolution across authentic grounded metrics:
  BOLCSODE -> OVODA -> ISKOLA
without fabricated milestones: personality emerges measurably from verified skills,
self-reflection pivots, NREM/REM sleep consolidations, epistemic topic weights,
and longitudinal human-partner emotional trust.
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

from nursery.concept_graph import is_valid_topic

DEFAULT_IDENTITY_FILE = Path(__file__).resolve().parent.parent / "data" / "synapses" / "dp42_identity.json"


@dataclass
class ArchetypeWeights:
    curiosity: float = 0.65
    caution: float = 0.45
    empathy: float = 0.55
    autonomy: float = 0.40
    rigor: float = 0.50
    creativity: float = 0.50


@dataclass
class IdentityProfile:
    stage: str = "BOLCSODE"
    maturity_score: float = 0.0
    total_ticks: int = 0
    total_experiences: int = 0
    verified_skills_count: int = 0
    successful_reflections: int = 0
    sleep_consolidations: int = 0
    active_policies_count: int = 0
    signature_interests: Dict[str, float] = field(default_factory=dict)
    partner_trust: Dict[str, float] = field(default_factory=dict)
    archetype: ArchetypeWeights = field(default_factory=ArchetypeWeights)
    personality_formed: bool = False
    personality_summary_hu: str = "Korai fejlődési fázis: kíváncsi, észlelő állapot."
    updated_ts: float = field(default_factory=time.time)


class PersonalityTracker:
    """Zero-SQL persistent personality & developmental maturity tracker."""

    def __init__(self, identity_path: Path = DEFAULT_IDENTITY_FILE) -> None:
        self.identity_path = Path(identity_path)
        self._lock = threading.RLock()
        self.profile = IdentityProfile()
        self._load()

    def _load(self) -> None:
        if not self.identity_path.exists():
            return
        try:
            raw = json.loads(self.identity_path.read_text(encoding="utf-8"))
            arch_raw = raw.get("archetype", {})
            arch = ArchetypeWeights(**arch_raw) if isinstance(arch_raw, dict) else ArchetypeWeights()
            self.profile = IdentityProfile(
                stage=str(raw.get("stage", "BOLCSODE")),
                maturity_score=float(raw.get("maturity_score", 0.0)),
                total_ticks=int(raw.get("total_ticks", 0)),
                total_experiences=int(raw.get("total_experiences", 0)),
                verified_skills_count=int(raw.get("verified_skills_count", 0)),
                successful_reflections=int(raw.get("successful_reflections", 0)),
                sleep_consolidations=int(raw.get("sleep_consolidations", 0)),
                active_policies_count=int(raw.get("active_policies_count", 0)),
                signature_interests={str(k): float(v) for k, v in raw.get("signature_interests", {}).items() if is_valid_topic(str(k))},
                partner_trust={str(k): float(v) for k, v in raw.get("partner_trust", {}).items()},
                archetype=arch,
                personality_formed=bool(raw.get("personality_formed", False)),
                personality_summary_hu=str(raw.get("personality_summary_hu", "")),
                updated_ts=float(raw.get("updated_ts", time.time())),
            )
        except Exception:
            pass

    def save(self) -> None:
        try:
            self.identity_path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                self.profile.updated_ts = time.time()
                payload = asdict(self.profile)
            tid = threading.get_ident()
            tmp = self.identity_path.with_name(f".{self.identity_path.name}.{tid}.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.identity_path)
        except Exception:
            pass

    @staticmethod
    def _clip01(v: float) -> float:
        return round(float(max(0.05, min(0.99, v))), 4)

    def _recompute_stage_locked(self) -> None:
        p = self.profile
        score = (
            min(25.0, p.total_experiences * 0.45)
            + min(30.0, p.verified_skills_count * 10.0)
            + min(20.0, p.successful_reflections * 2.5)
            + min(15.0, p.sleep_consolidations * 5.0)
            + min(10.0, len(p.signature_interests) * 2.0)
        )
        p.maturity_score = round(score, 2)

        if (
            p.verified_skills_count >= 10
            and p.sleep_consolidations >= 30
            and p.successful_reflections >= 15
            and p.active_policies_count >= 3
        ):
            p.stage = "ALKOTO"
            p.personality_formed = True
        elif p.verified_skills_count >= 5 and p.sleep_consolidations >= 10 and p.successful_reflections >= 10:
            p.stage = "KUTATO"
            p.personality_formed = True
        elif score >= 65.0 and p.verified_skills_count >= 2 and p.sleep_consolidations >= 1 and len(p.signature_interests) >= 3:
            p.stage = "ISKOLA"
            p.personality_formed = True
        elif score >= 25.0 or (p.total_experiences >= 12 and p.sleep_consolidations >= 1):
            p.stage = "OVODA"
        else:
            p.stage = "BOLCSODE"

        top_int = sorted(p.signature_interests.items(), key=lambda x: x[1], reverse=True)[:3]
        int_txt = ", ".join(k for k, _ in top_int) if top_int else "általános világészlelés"
        a = p.archetype
        traits = sorted(
            [
                ("kíváncsiság", a.curiosity),
                ("önállóság", a.autonomy),
                ("precizitás", a.rigor),
                ("empátia", a.empathy),
                ("óvatosság", a.caution),
                ("kreativitás", a.creativity),
            ],
            key=lambda x: x[1],
            reverse=True,
        )[:3]
        trait_txt = ", ".join(f"{n} ({v:.2f})" for n, v in traits)
        pol_part = f" | Szabályok={p.active_policies_count}" if p.active_policies_count > 0 else ""
        p.personality_summary_hu = (
            f"Fázis={p.stage} ({p.maturity_score:.1f}/100){pol_part} | Fő vonások: {trait_txt} | "
            f"Fő érdeklődés: {int_txt}"
        )

    def record_tick(self, novelty: float = 0.0) -> None:
        with self._lock:
            self.profile.total_ticks += 1
            if novelty > 0.3:
                self.profile.archetype.curiosity = self._clip01(self.profile.archetype.curiosity + 0.001)

    def record_experience(
        self,
        topic: str,
        valence: float = 0.0,
        dissonance: float = 0.0,
        partner_label: str = "",
    ) -> IdentityProfile:
        clean_t = (topic or "").strip(" .!?,:;\t\n")[:48]
        low_t = clean_t.lower()
        if not is_valid_topic(clean_t):
            clean_t = ""
        with self._lock:
            p = self.profile
            p.total_experiences += 1
            if p.total_experiences % 10 == 0 and p.signature_interests:
                decayed = {k: round(v * 0.94, 3) for k, v in p.signature_interests.items() if (v * 0.94) >= 0.45}
                p.signature_interests = decayed
            if clean_t:
                # Merge case-insensitively with existing canonical interest key
                canon_key = clean_t
                for existing_k in list(p.signature_interests.keys()):
                    if existing_k.lower() == low_t:
                        canon_key = existing_k
                        break
                p.signature_interests[canon_key] = round(p.signature_interests.get(canon_key, 0.0) + 1.0 + max(0.0, valence), 2)
                if len(p.signature_interests) > 24:
                    keep = sorted(p.signature_interests.items(), key=lambda x: x[1], reverse=True)[:24]
                    p.signature_interests = dict(keep)

            a = p.archetype
            a.curiosity = self._clip01(a.curiosity + (0.015 if dissonance > 0.4 else 0.004))
            a.autonomy = self._clip01(a.autonomy + (0.010 if valence > 0.1 else -0.004 if valence < -0.1 else 0.002))
            if dissonance > 0.65 or valence < -0.1:
                a.caution = self._clip01(a.caution + 0.012)
            elif valence > 0.3:
                a.creativity = self._clip01(a.creativity + 0.006)

            if partner_label and partner_label not in ("nincs", "Ismeretlen személy", ""):
                base = partner_label.split(" (")[0].replace("Új ", "").strip()
                if base:
                    prev = p.partner_trust.get(base, 0.5)
                    delta = 0.03 if valence >= 0.0 else -0.02
                    p.partner_trust[base] = round(float(max(0.05, min(0.99, prev + delta))), 3)
                    a.empathy = self._clip01(a.empathy + 0.01)

            self._recompute_stage_locked()
            return self.profile

    def record_skill_mastered(self, skill_id: str, verified_count: int) -> None:
        with self._lock:
            self.profile.verified_skills_count = max(self.profile.verified_skills_count, int(verified_count))
            a = self.profile.archetype
            a.rigor = self._clip01(a.rigor + 0.03)
            a.autonomy = self._clip01(a.autonomy + 0.04)
            a.creativity = self._clip01(a.creativity + 0.025)
            self._recompute_stage_locked()
        self.save()

    def record_reflection(self, pivoted: bool, active_policies_count: Optional[int] = None) -> None:
        with self._lock:
            if pivoted:
                self.profile.successful_reflections += 1
                self.profile.archetype.rigor = self._clip01(self.profile.archetype.rigor + 0.015)
                self.profile.archetype.caution = self._clip01(self.profile.archetype.caution + 0.01)
            if active_policies_count is not None:
                self.profile.active_policies_count = max(0, int(active_policies_count))
            self._recompute_stage_locked()

    def record_policy_update(self, active_count: int) -> None:
        with self._lock:
            self.profile.active_policies_count = max(0, int(active_count))
            self.profile.archetype.rigor = self._clip01(self.profile.archetype.rigor + 0.008)
            self._recompute_stage_locked()
        self.save()

    def record_sleep_consolidation(self) -> None:
        with self._lock:
            self.profile.sleep_consolidations += 1
            self._recompute_stage_locked()
        self.save()

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            p = self.profile
            top_int = [k for k, _ in sorted(p.signature_interests.items(), key=lambda x: x[1], reverse=True)[:4]]
            return {
                "stage": p.stage,
                "maturity_score": p.maturity_score,
                "personality_formed": p.personality_formed,
                "verified_skills_count": p.verified_skills_count,
                "sleep_consolidations": p.sleep_consolidations,
                "successful_reflections": p.successful_reflections,
                "active_policies_count": p.active_policies_count,
                "top_interests": top_int,
                "archetype": asdict(p.archetype),
                "summary_hu": p.personality_summary_hu,
            }
