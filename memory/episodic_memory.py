"""
================================================================================
ΔP-42 STRUCTURED EPISODIC MEMORY & TRANSIENT BUFFER (Zero-SQL Tensors + JSONL)
================================================================================
Stores structured experiential episodes across two tiers:
- Fast daytime ring buffer (`TransientEpisodeBuffer`) preventing blocking disk I/O
- Hot PyTorch tensor store (`dp42_episodes_hot.pt`, 2048 x 48D, weights_only=True)
  + JSON metadata + append-only JSONL cold archive (`dp42_episodes_archive.jsonl`).
================================================================================
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple
import uuid

import numpy as np
import torch

from nursery.safety_guard import FinancialDLPFilter

DEFAULT_EPISODE_DIR = Path(__file__).resolve().parent.parent / "data" / "memory"


@dataclass
class EpisodeRecord:
    episode_id: str
    ts: float
    source: str
    topic: str
    goal_type: str
    action_taken: str
    strategy_id: str
    outcome_status: str  # "success" | "failure" | "neutral"
    dissonance: float
    valence: float
    salience: float
    consolidated: bool = False
    summary: str = ""
    error_signature: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


def _l2_vec(vec: np.ndarray | torch.Tensor) -> torch.Tensor:
    if isinstance(vec, torch.Tensor):
        t = vec.detach().cpu().to(dtype=torch.float32).flatten()
    else:
        t = torch.from_numpy(np.asarray(vec, dtype=np.float32).flatten())
    if t.numel() < 48:
        out = torch.zeros(48, dtype=torch.float32)
        out[: t.numel()] = t
        t = out
    elif t.numel() > 48:
        t = t[:48]
    n = float(torch.linalg.vector_norm(t).item())
    return (t / n) if n > 1e-6 else t


class TransientEpisodeBuffer:
    """Thread-safe RAM staging queue drained during NREM sleep consolidation."""

    def __init__(self, maxlen: int = 128) -> None:
        self._lock = threading.RLock()
        self._items: Deque[Tuple[EpisodeRecord, torch.Tensor]] = deque(maxlen=maxlen)

    def push(self, ep: EpisodeRecord, vec_48d: np.ndarray | torch.Tensor) -> None:
        with self._lock:
            self._items.append((ep, _l2_vec(vec_48d)))

    def snapshot(self) -> List[Tuple[EpisodeRecord, torch.Tensor]]:
        with self._lock:
            return list(self._items)

    def drain(self) -> List[Tuple[EpisodeRecord, torch.Tensor]]:
        with self._lock:
            out = list(self._items)
            self._items.clear()
            return out


class EpisodicMemoryStore:
    """Zero-SQL experiential memory with 48D vector similarity & cold JSONL archive."""

    def __init__(
        self,
        store_dir: Path = DEFAULT_EPISODE_DIR,
        hot_capacity: int = 2048,
        dim: int = 48,
    ) -> None:
        self.store_dir = Path(store_dir)
        self.pt_path = self.store_dir / "dp42_episodes_hot.pt"
        self.meta_path = self.store_dir / "dp42_episodes_hot.json"
        self.archive_path = self.store_dir / "dp42_episodes_archive.jsonl"
        self.pt_bak_path = self.store_dir / "dp42_episodes_hot.pt.bak"
        self.meta_bak_path = self.store_dir / "dp42_episodes_hot.json.bak"
        self.hot_capacity = int(max(32, hot_capacity))
        self.dim = int(dim)
        self._lock = threading.RLock()
        self._vectors = torch.zeros((self.hot_capacity, self.dim), dtype=torch.float32)
        self._episodes: List[EpisodeRecord] = []
        self.transient = TransientEpisodeBuffer(maxlen=128)
        self._load()

    def count(self) -> int:
        with self._lock:
            return len(self._episodes)

    def _load(self) -> None:
        if not (self.pt_path.exists() and self.meta_path.exists()):
            return
        try:
            raw = json.loads(self.meta_path.read_text(encoding="utf-8"))
            recs = [EpisodeRecord(**r) for r in raw.get("episodes", [])]
            tens = torch.load(str(self.pt_path), map_location="cpu", weights_only=True)
            if not isinstance(tens, torch.Tensor) or tens.ndim != 2 or tens.shape[1] != self.dim:
                return
            n = min(len(recs), int(tens.shape[0]), self.hot_capacity)
            with self._lock:
                self._vectors.zero_()
                if n > 0:
                    self._vectors[:n] = tens[:n].to(dtype=torch.float32)
                self._episodes = recs[:n]
        except Exception:
            pass

    def _archive_record_locked(self, ep: EpisodeRecord) -> None:
        try:
            self.store_dir.mkdir(parents=True, exist_ok=True)
            with open(self.archive_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(ep), ensure_ascii=False) + "\n")
        except Exception:
            pass

    def record(
        self,
        source: str,
        topic: str,
        vec_48d: np.ndarray | torch.Tensor,
        goal_type: str = "RESEARCH",
        action_taken: str = "observe",
        strategy_id: str = "epistemic_forage",
        outcome_status: str = "neutral",
        dissonance: float = 0.0,
        valence: float = 0.0,
        salience: float = 0.5,
        summary: str = "",
        error_signature: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        consolidated: bool = False,
    ) -> Optional[EpisodeRecord]:
        clean_sum = (summary or "")[:400]
        clean_topic = (topic or "")[:120]
        if FinancialDLPFilter.scan(clean_sum) or FinancialDLPFilter.scan(clean_topic):
            return None

        ep = EpisodeRecord(
            episode_id=str(uuid.uuid4()),
            ts=time.time(),
            source=(source or "internal")[:32],
            topic=clean_topic,
            goal_type=(goal_type or "RESEARCH")[:24],
            action_taken=(action_taken or "observe")[:64],
            strategy_id=(strategy_id or "epistemic_forage")[:48],
            outcome_status=outcome_status if outcome_status in ("success", "failure", "neutral") else "neutral",
            dissonance=float(dissonance),
            valence=float(max(-1.0, min(1.0, valence))),
            salience=float(max(0.0, min(1.0, salience))),
            consolidated=bool(consolidated),
            summary=clean_sum,
            error_signature=(error_signature or "")[:160],
            metadata=dict(metadata or {}),
        )
        v = _l2_vec(vec_48d)
        self.transient.push(ep, v)

        with self._lock:
            n = len(self._episodes)
            if n >= self.hot_capacity:
                # Prune oldest consolidated record (or index 0) to JSONL cold archive
                evict_idx = 0
                for idx, item in enumerate(self._episodes):
                    if item.consolidated:
                        evict_idx = idx
                        break
                self._archive_record_locked(self._episodes[evict_idx])
                if evict_idx < n - 1:
                    self._vectors[evict_idx : n - 1] = self._vectors[evict_idx + 1 : n].clone()
                self._episodes.pop(evict_idx)
                n -= 1
            self._vectors[n] = v
            self._episodes.append(ep)
        return ep

    def query_similar(
        self,
        vec_48d: np.ndarray | torch.Tensor,
        top_k: int = 5,
        outcome_filter: Optional[str] = None,
        min_sim: float = 0.15,
    ) -> List[Tuple[EpisodeRecord, float]]:
        v = _l2_vec(vec_48d)
        with self._lock:
            n = len(self._episodes)
            if n == 0:
                return []
            sims = torch.mv(self._vectors[:n], v).tolist()
            matches: List[Tuple[EpisodeRecord, float]] = []
            for ep, sim in zip(self._episodes, sims):
                if sim < min_sim:
                    continue
                if outcome_filter and ep.outcome_status != outcome_filter:
                    continue
                matches.append((ep, round(float(sim), 4)))
            matches.sort(key=lambda x: x[1], reverse=True)
            return matches[: max(1, top_k)]

    def get_recent_failures(self, topic: str = "", limit: int = 10) -> List[EpisodeRecord]:
        t_low = (topic or "").lower().strip()
        with self._lock:
            fails = [
                ep for ep in reversed(self._episodes)
                if ep.outcome_status == "failure"
                and (not t_low or t_low in ep.topic.lower() or t_low in ep.summary.lower())
            ]
            return fails[: max(1, limit)]

    def mark_consolidated(self, episode_ids: Sequence[str]) -> int:
        id_set = set(episode_ids)
        changed = 0
        with self._lock:
            for ep in self._episodes:
                if ep.episode_id in id_set and not ep.consolidated:
                    ep.consolidated = True
                    changed += 1
        return changed

    def stage_backup(self) -> None:
        self.store_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            if self.pt_path.exists():
                shutil.copy2(self.pt_path, self.pt_bak_path)
            if self.meta_path.exists():
                shutil.copy2(self.meta_path, self.meta_bak_path)

    def commit_atomic(self) -> Dict[str, Any]:
        self.store_dir.mkdir(parents=True, exist_ok=True)
        tid = threading.get_ident()
        with self._lock:
            n = len(self._episodes)
            tens_slice = self._vectors[:n].clone()
            payload = {"episodes": [asdict(ep) for ep in self._episodes], "dim": self.dim}

        tmp_pt = self.pt_path.with_name(f".{self.pt_path.name}.{tid}.tmp")
        tmp_meta = self.meta_path.with_name(f".{self.meta_path.name}.{tid}.tmp")
        torch.save(tens_slice, str(tmp_pt))
        os.replace(tmp_pt, self.pt_path)
        tmp_meta.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_meta, self.meta_path)
        return {"count": n}

    def verify_readback(self) -> bool:
        try:
            if not (self.pt_path.exists() and self.meta_path.exists()):
                return False
            raw = json.loads(self.meta_path.read_text(encoding="utf-8"))
            meta_n = len(raw.get("episodes", []))
            tens = torch.load(str(self.pt_path), map_location="cpu", weights_only=True)
            if not isinstance(tens, torch.Tensor):
                return False
            with self._lock:
                cur_n = len(self._episodes)
                if meta_n != cur_n or int(tens.shape[0]) != cur_n:
                    return False
            return True
        except Exception:
            return False

    def rollback_backup(self) -> None:
        with self._lock:
            try:
                if self.pt_bak_path.exists():
                    os.replace(self.pt_bak_path, self.pt_path)
                if self.meta_bak_path.exists():
                    os.replace(self.meta_bak_path, self.meta_path)
                self._load()
            except Exception:
                pass
