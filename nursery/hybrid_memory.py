"""
================================================================================
ΔP-42 HYBRID 3-TIER MEMORY SYSTEM & 2PC NREM/REM SLEEP COORDINATOR (Phase 4.2)
================================================================================
Unifies the biological memory hierarchy under Zero-SQL PyTorch + JSON/JSONL:
  1. Short-Term Working Memory (`WorkingMemoryStack`)
  2. Structured Episodic Memory (`EpisodicMemoryStore` + `TransientEpisodeBuffer`)
  3. Long-Term Semantic Vector Store (`SemanticVectorStore`, 8192 x 48D tensors)
  + Associative `ConceptGraph`, `CausalPlanner`, and verified `SkillRegistry`.
Implements Two-Phase Commit (2PC) NREM/REM sleep consolidation with `NREMWatchdog`
and `.bak` rollback verification (`verify_readback >= 0.99`).
================================================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from memory.episodic_memory import EpisodeRecord, EpisodicMemoryStore
from memory.nrem_watchdog import NREMWatchdog
from memory.semantic_vector_store import SemanticHit, SemanticVectorStore
from nursery.causal_planner import CausalPlanner
from nursery.concept_graph import ConceptGraph, embed_48d
from nursery.working_memory import WorkingMemoryStack


@dataclass
class MemoryBundle:
    topic: str
    semantic_hits: List[SemanticHit] = field(default_factory=list)
    episodic_hits: List[Tuple[EpisodeRecord, float]] = field(default_factory=list)
    recent_failures: List[EpisodeRecord] = field(default_factory=list)
    causal_chains: List[Tuple[str, str]] = field(default_factory=list)
    matching_skills: List[Any] = field(default_factory=list)
    avoid_keys: List[str] = field(default_factory=list)
    working_snapshot: Dict[str, Any] = field(default_factory=dict)

    def format_prompt_block(self) -> str:
        parts: List[str] = []
        if self.semantic_hits:
            sem_txt = "; ".join(f"[{h.source}] {h.text[:140]}" for h in self.semantic_hits[:2])
            parts.append(f"Szemantikus memória: {sem_txt}")
        if self.episodic_hits:
            ep_txt = "; ".join(
                f"{ep.topic} ({ep.outcome_status}, {ep.strategy_id}): {ep.summary[:100]}"
                for ep, _sim in self.episodic_hits[:2]
            )
            parts.append(f"Epizodikus emlék: {ep_txt}")
        if self.recent_failures:
            fail_txt = "; ".join(
                f"Kerülendő({f.strategy_id}): {f.error_signature or f.summary[:80]}"
                for f in self.recent_failures[:2]
            )
            parts.append(f"Múltbeli hibatanulságok: {fail_txt}")
        if self.matching_skills:
            sk_txt = ", ".join(getattr(s, "skill_id", str(s)) for s in self.matching_skills[:3])
            parts.append(f"Beépített Python készségek: {sk_txt}")
        return " | ".join(parts)


class HybridMemorySystem:
    """Orchestrates Working + Episodic + Semantic + Causal memory and 2PC sleep consolidation."""

    def __init__(
        self,
        working_memory: Optional[WorkingMemoryStack] = None,
        semantic_store: Optional[SemanticVectorStore] = None,
        episodic_store: Optional[EpisodicMemoryStore] = None,
        concept_graph: Optional[ConceptGraph] = None,
        causal_planner: Optional[CausalPlanner] = None,
        watchdog: Optional[NREMWatchdog] = None,
        skill_registry: Optional[Any] = None,
        store_dir: Optional[Path] = None,
    ) -> None:
        self.working = working_memory or WorkingMemoryStack()
        self.semantic = semantic_store or (
            SemanticVectorStore(store_dir=store_dir) if store_dir else SemanticVectorStore()
        )
        self.episodic = episodic_store or (
            EpisodicMemoryStore(store_dir=store_dir) if store_dir else EpisodicMemoryStore()
        )
        self.concepts = concept_graph or ConceptGraph()
        self.causal = causal_planner or CausalPlanner()
        self.watchdog = watchdog or NREMWatchdog(timeout_s=2.0)
        self.skill_registry = skill_registry

    def recall_context(
        self,
        topic: str,
        query_vec: Optional[np.ndarray] = None,
        top_k: int = 4,
    ) -> MemoryBundle:
        vec = query_vec if query_vec is not None else embed_48d(topic or "AGI")
        sem_hits = self.semantic.query(vec, query_text=topic, top_k=top_k)
        ep_hits = self.episodic.query_similar(vec, top_k=top_k)
        fails = self.episodic.get_recent_failures(topic=topic, limit=4)
        avoid = [
            f.error_signature or f.action_taken or f.strategy_id
            for f in fails
            if (f.error_signature or f.action_taken or f.strategy_id)
        ]
        chains = self.causal.query_chain(topic=topic, limit=2, avoid_keys=avoid)
        skills: List[Any] = []
        if self.skill_registry is not None and hasattr(self.skill_registry, "match_skills"):
            try:
                skills = self.skill_registry.match_skills(topic, top_k=3)
            except Exception:
                skills = []

        return MemoryBundle(
            topic=topic,
            semantic_hits=sem_hits,
            episodic_hits=ep_hits,
            recent_failures=fails,
            causal_chains=chains,
            matching_skills=skills,
            avoid_keys=avoid,
            working_snapshot=self.working.snapshot(),
        )

    def record_experience(
        self,
        source: str,
        topic: str,
        summary: str,
        vec_48d: Optional[np.ndarray] = None,
        goal_type: str = "RESEARCH",
        action_taken: str = "observe",
        strategy_id: str = "epistemic_forage",
        outcome_status: str = "neutral",
        dissonance: float = 0.0,
        valence: float = 0.0,
        salience: float = 0.5,
        error_signature: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        promote_semantic: bool = False,
    ) -> Optional[EpisodeRecord]:
        vec = vec_48d if vec_48d is not None else embed_48d(f"{topic} {summary}")
        ep = self.episodic.record(
            source=source,
            topic=topic,
            vec_48d=vec,
            goal_type=goal_type,
            action_taken=action_taken,
            strategy_id=strategy_id,
            outcome_status=outcome_status,
            dissonance=dissonance,
            valence=valence,
            salience=salience,
            summary=summary,
            error_signature=error_signature,
            metadata=metadata,
        )
        if ep is not None and promote_semantic and outcome_status != "failure":
            if len((summary or "").strip()) >= 16:
                self.semantic.add(
                    text=summary,
                    vec_48d=vec,
                    source=source,
                    topic=topic,
                    salience=salience,
                    valence=valence,
                    consolidated=False,
                )
        return ep

    def consolidate_sleep_2pc(
        self,
        replay_fn: Optional[Callable[[], Dict[str, Any]]] = None,
        shy_fn: Optional[Callable[[], None]] = None,
    ) -> Dict[str, Any]:
        """2-Phase Commit NREM/REM sleep: promotes ONLY validated / gain>0 memories to SemanticStore."""
        drained = self.episodic.transient.drain()
        promoted = 0
        skipped_unvalidated = 0
        consolidated_ids: List[str] = []

        for ep, vec in drained:
            consolidated_ids.append(ep.episode_id)
            meta = getattr(ep, "metadata", None) or {}
            cap_gain = float(meta.get("capability_gain", 0.0) or 0.0)
            is_validated = bool(meta.get("validated")) or ep.outcome_status == "success" or cap_gain > 0.0
            if ep.summary and ep.outcome_status != "failure" and is_validated:
                _, is_new = self.semantic.add(
                    text=ep.summary,
                    vec_48d=vec,
                    source=ep.source,
                    topic=ep.topic,
                    salience=max(ep.salience, 0.6),
                    valence=ep.valence,
                    tags=[ep.goal_type, ep.strategy_id],
                    consolidated=True,
                )
                if is_new:
                    promoted += 1
            else:
                skipped_unvalidated += 1

        self.semantic.stage_backup()
        self.episodic.stage_backup()

        def _commit() -> Dict[str, Any]:
            sem_res = self.semantic.commit_atomic()
            ep_res = self.episodic.commit_atomic()
            if not self.semantic.verify_readback() or not self.episodic.verify_readback():
                raise RuntimeError("2PC readback verification failed")
            return {"semantic": sem_res, "episodic": ep_res}

        def _rollback() -> None:
            self.semantic.rollback_backup()
            self.episodic.rollback_backup()

        wd_res = self.watchdog.run_guarded(_commit, rollback_fn=_rollback)
        if wd_res.get("status") != "COMMITTED":
            return {
                "status": "ABORTED_ROLLBACK",
                "promoted_semantic": 0,
                "consolidated_episodes": 0,
                "watchdog": wd_res,
            }

        marked = self.episodic.mark_consolidated(consolidated_ids)
        rem_res: Dict[str, Any] = {}
        if replay_fn is not None:
            try:
                rem_res = replay_fn() or {}
            except Exception as exc:
                rem_res = {"status": f"error: {exc}"}
        if shy_fn is not None:
            try:
                shy_fn()
            except Exception:
                pass
        try:
            self.causal.save()
        except Exception:
            pass

        return {
            "status": "COMMITTED",
            "promoted_semantic": promoted,
            "skipped_unvalidated": skipped_unvalidated,
            "consolidated_episodes": marked,
            "semantic_total": self.semantic.count(),
            "episodic_total": self.episodic.count(),
            "rem": rem_res,
            "watchdog": wd_res,
        }
