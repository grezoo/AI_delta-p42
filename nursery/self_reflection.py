"""
================================================================================
ΔP-42 SELF-REFLECTION & ERROR RECOVERY ENGINE (Phase 4.4)
================================================================================
Models anterior cingulate (ACC) + dorsolateral prefrontal error monitoring:
1. `FailureAnalyzer`: diagnoses failed sandbox tests, stalled cognitive plans,
   chronically high dissonance, low-confidence loops, or safety blocks.
2. `StrategyMutator`: performs non-trivial strategy pivots (preventing fixation
   on failing actions) and updates the active `TaskFrame` + `avoid_keys`.
3. `SelfReflectionEngine`: closes the continuous Perceiving -> Planning -> Acting
   -> Evaluating -> Memory Update loop with concrete adaptation rules.
================================================================================
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple


class FailureCategory(str, Enum):
    SANDBOX_ERROR = "sandbox_error"
    LOW_CONFIDENCE = "low_confidence"
    HIGH_DISSONANCE = "high_dissonance"
    PLAN_STALL = "plan_stall"
    STRATEGY_EXHAUSTION = "strategy_exhaustion"
    VALIDATION_ERROR = "validation_error"
    SAFETY_BLOCK = "safety_block"


@dataclass
class FailureSignal:
    source: str
    topic: str
    strategy_id: str
    error_signature: str = ""
    dissonance: float = 0.0
    confidence: float = 0.5
    attempt_count: int = 1


@dataclass
class RootCauseDiagnosis:
    category: FailureCategory
    root_cause: str
    avoid_key: str
    should_switch_strategy: bool
    recommended_action: str
    learned_coding_rule: str = ""


@dataclass
class StrategyMutation:
    old_strategy_id: str
    new_strategy_id: str
    reason: str
    preferred_goal: str
    subgoal_hint: str
    ts: float = field(default_factory=time.time)


STRATEGY_PALETTE: Dict[str, Dict[str, str]] = {
    "epistemic_forage": {
        "goal": "RESEARCH",
        "subgoal": "külső ellenőrzött tudományos és webes forrásgyűjtés",
    },
    "causal_decomposition": {
        "goal": "PLANNING",
        "subgoal": "probléma ok-okozati láncokra bontása és tervezés",
    },
    "skill_synthesis": {
        "goal": "TOOL_BUILD",
        "subgoal": "saját Python segédeszköz írása és tesztelése sandboxban",
    },
    "hybrid_recall": {
        "goal": "MEMORY_RECALL",
        "subgoal": "korábbi epizodikus/szemantikus tapasztalatok és készségek előhívása",
    },
    "peer_learning_bridge": {
        "goal": "LEARNING",
        "subgoal": "fejlődési/kódolási tanács kérése fejlesztői hídon át",
    },
}


class FailureAnalyzer:
    """Classifies execution/cognitive failures into actionable root-cause diagnoses."""

    def diagnose(self, sig: FailureSignal) -> RootCauseDiagnosis:
        err_low = (sig.error_signature or "").lower()
        strat = (sig.strategy_id or "epistemic_forage").strip()

        if any(tok in err_low for tok in ("dlp", "safety", "tiltott", "blocked", "ssrf")):
            return RootCauseDiagnosis(
                category=FailureCategory.SAFETY_BLOCK,
                root_cause="Biztonsági vagy pénzügyi korlát lépett életbe",
                avoid_key=sig.error_signature[:80] or strat,
                should_switch_strategy=True,
                recommended_action="causal_decomposition",
            )

        if sig.source == "sandbox" or any(tok in err_low for tok in ("syntax", "error", "timeout", "traceback", "exception")):
            m_mod = re.search(r"no module named ['\"]([^'\"]+)['\"]", sig.error_signature or "", re.IGNORECASE)
            if m_mod:
                mod = m_mod.group(1).strip()
                learned = f"Csak ténylegesen használt modult importálj; ha '{mod}' nem érhető el a sandboxban, váltsd ki math/statistics-szal."
            elif "policy_violation" in err_low:
                learned = f"Tartsd be a sandbox korlátot: {sig.error_signature[:75]}"
            else:
                learned = f"Kódhiba elkerülése: {sig.error_signature[:75]}" if sig.error_signature else ""
            return RootCauseDiagnosis(
                category=FailureCategory.SANDBOX_ERROR,
                root_cause=f"Kód/sandbox futási hiba: {sig.error_signature[:100]}",
                avoid_key=sig.error_signature[:80] or f"sandbox_{strat}",
                should_switch_strategy=sig.attempt_count >= 2,
                recommended_action="peer_learning_bridge" if sig.attempt_count >= 2 else "skill_synthesis",
                learned_coding_rule=learned,
            )

        if sig.dissonance >= 0.72:
            return RootCauseDiagnosis(
                category=FailureCategory.HIGH_DISSONANCE,
                root_cause="Tartósan magas kognitív disszonancia (modell-valóság eltérés)",
                avoid_key=strat,
                should_switch_strategy=True,
                recommended_action="hybrid_recall" if strat != "hybrid_recall" else "causal_decomposition",
            )

        if sig.attempt_count >= 3:
            return RootCauseDiagnosis(
                category=FailureCategory.STRATEGY_EXHAUSTION,
                root_cause=f"A(z) '{strat}' stratégia {sig.attempt_count} próba után elakadt",
                avoid_key=strat,
                should_switch_strategy=True,
                recommended_action="skill_synthesis" if strat != "skill_synthesis" else "causal_decomposition",
            )

        if sig.confidence < 0.35:
            return RootCauseDiagnosis(
                category=FailureCategory.LOW_CONFIDENCE,
                root_cause="Alacsony bizonyossági szint külső/belső megerősítés nélkül",
                avoid_key=strat,
                should_switch_strategy=sig.attempt_count >= 2,
                recommended_action="epistemic_forage" if strat != "epistemic_forage" else "hybrid_recall",
            )

        return RootCauseDiagnosis(
            category=FailureCategory.PLAN_STALL,
            root_cause=f"Terv elakadás: {sig.error_signature[:100] or sig.topic[:60]}",
            avoid_key=strat,
            should_switch_strategy=True,
            recommended_action="causal_decomposition" if strat != "causal_decomposition" else "epistemic_forage",
        )


class StrategyMutator:
    """Selects non-repeating fallback strategies with per-topic cooldown tracking."""

    def __init__(self, strategy_cooldown_s: float = 45.0) -> None:
        self._lock = threading.RLock()
        self.strategy_cooldown_s = float(strategy_cooldown_s)
        self._failed_until: Dict[Tuple[str, str], float] = {}

    def mark_failed(self, topic: str, strategy_id: str) -> None:
        key = ((topic or "").lower()[:60], strategy_id)
        with self._lock:
            self._failed_until[key] = time.time() + self.strategy_cooldown_s

    def mutate(
        self,
        topic: str,
        current_strategy: str,
        diagnosis: RootCauseDiagnosis,
    ) -> StrategyMutation:
        t_key = (topic or "").lower()[:60]
        now = time.time()
        self.mark_failed(topic, current_strategy)

        candidates = [
            diagnosis.recommended_action,
            "hybrid_recall",
            "causal_decomposition",
            "epistemic_forage",
            "skill_synthesis",
            "peer_learning_bridge",
        ]
        chosen = "causal_decomposition"
        with self._lock:
            for cand in candidates:
                if cand == current_strategy or cand not in STRATEGY_PALETTE:
                    continue
                exp = self._failed_until.get((t_key, cand), 0.0)
                if now >= exp:
                    chosen = cand
                    break
            else:
                for cand in STRATEGY_PALETTE:
                    if cand != current_strategy:
                        chosen = cand
                        break

        meta = STRATEGY_PALETTE[chosen]
        return StrategyMutation(
            old_strategy_id=current_strategy,
            new_strategy_id=chosen,
            reason=diagnosis.root_cause[:140],
            preferred_goal=meta["goal"],
            subgoal_hint=meta["subgoal"],
        )


class SelfReflectionEngine:
    """Unified ACC/dlPFC reflection loop: analyze failure -> record avoid_key -> mutate strategy."""

    def __init__(self, self_critique: Optional[Any] = None) -> None:
        self._lock = threading.RLock()
        self.analyzer = FailureAnalyzer()
        self.mutator = StrategyMutator()
        self.self_critique = self_critique
        self.recent_mutations: Deque[StrategyMutation] = deque(maxlen=24)
        self.avoid_keys: Deque[str] = deque(maxlen=32)
        self.total_reflections: int = 0
        self.total_pivots: int = 0
        self.last_diagnosis: Optional[RootCauseDiagnosis] = None

    def analyze_and_adapt(
        self,
        signal: FailureSignal,
        working_memory: Optional[Any] = None,
        episodic_store: Optional[Any] = None,
        vec_48d: Optional[Any] = None,
    ) -> Tuple[RootCauseDiagnosis, Optional[StrategyMutation]]:
        diag = self.analyzer.diagnose(signal)
        mutation: Optional[StrategyMutation] = None

        with self._lock:
            self.total_reflections += 1
            self.last_diagnosis = diag
            if diag.avoid_key and diag.avoid_key not in self.avoid_keys:
                self.avoid_keys.append(diag.avoid_key)

            if diag.should_switch_strategy:
                mutation = self.mutator.mutate(signal.topic, signal.strategy_id, diag)
                self.recent_mutations.append(mutation)
                self.total_pivots += 1

        if working_memory is not None:
            try:
                fg = working_memory.foreground
                fg.record_attempt(success=False, error_signature=diag.avoid_key)
                if mutation is not None:
                    fg.update_strategy(mutation.new_strategy_id)
                    fg.subgoal = mutation.subgoal_hint
            except Exception:
                pass

        if episodic_store is not None and vec_48d is not None:
            try:
                episodic_store.record(
                    source="reflection",
                    topic=signal.topic,
                    vec_48d=vec_48d,
                    goal_type=mutation.preferred_goal if mutation else "RESEARCH",
                    action_taken=f"reflect:{diag.category.value}",
                    strategy_id=mutation.new_strategy_id if mutation else signal.strategy_id,
                    outcome_status="failure",
                    dissonance=signal.dissonance,
                    valence=-0.35,
                    salience=0.80,
                    summary=f"Önreflexió ({diag.category.value}): {diag.root_cause}" + (
                        f" -> váltás: {mutation.old_strategy_id} -> {mutation.new_strategy_id}"
                        if mutation else ""
                    ),
                    error_signature=diag.avoid_key,
                )
            except Exception:
                pass

        return diag, mutation

    def get_avoid_keys(self) -> List[str]:
        with self._lock:
            return list(self.avoid_keys)

    def format_guidance(self) -> str:
        with self._lock:
            if not self.last_diagnosis:
                return ""
            txt = f"Önreflexió ({self.last_diagnosis.category.value}): {self.last_diagnosis.root_cause[:110]}"
            if self.recent_mutations:
                m = self.recent_mutations[-1]
                txt += f" | Stratégia-váltás: {m.old_strategy_id}->{m.new_strategy_id}"
            return txt

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            last_mut = self.recent_mutations[-1] if self.recent_mutations else None
            return {
                "total_reflections": self.total_reflections,
                "total_pivots": self.total_pivots,
                "last_category": self.last_diagnosis.category.value if self.last_diagnosis else "none",
                "last_mutation": (
                    f"{last_mut.old_strategy_id}->{last_mut.new_strategy_id}" if last_mut else "none"
                ),
                "avoid_keys_count": len(self.avoid_keys),
            }
