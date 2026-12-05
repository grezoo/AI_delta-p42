"""
================================================================================
ΔP-42 LONG-TERM SEMANTIC VECTOR STORE (Zero-SQL PyTorch Tensor + Atomic JSON)
================================================================================
Stores consolidated long-term semantic concepts in an (8192 x 48) L2-normalized
PyTorch tensor paired with crash-safe atomic JSON metadata and 2PC .bak rollback.
================================================================================
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

import numpy as np
import torch

from nursery.safety_guard import FinancialDLPFilter

DEFAULT_SEMANTIC_DIR = Path(__file__).resolve().parent.parent / "data" / "memory"


@dataclass
class SemanticEntryMeta:
    entry_id: str
    text: str
    source: str
    topic: str
    created_ts: float
    last_accessed_ts: float
    access_count: int = 1
    salience: float = 0.5
    valence: float = 0.0
    tags: List[str] = field(default_factory=list)
    consolidated: bool = False


@dataclass
class SemanticHit:
    entry_id: str
    text: str
    source: str
    topic: str
    similarity: float
    score: float
    salience: float
    valence: float
    tags: List[str]


def _l2_normalize_48d(vec: np.ndarray | torch.Tensor) -> torch.Tensor:
    if isinstance(vec, torch.Tensor):
        t = vec.detach().cpu().to(dtype=torch.float32).flatten()
    else:
        t = torch.from_numpy(np.asarray(vec, dtype=np.float32).flatten())
    if t.numel() < 48:
        padded = torch.zeros(48, dtype=torch.float32)
        padded[: t.numel()] = t
        t = padded
    elif t.numel() > 48:
        t = t[:48]
    norm = float(torch.linalg.vector_norm(t).item())
    if norm > 1e-6:
        t = t / norm
    return t


class SemanticVectorStore:
    """Zero-SQL 8192x48D L2 tensor semantic memory with deduplication & 2PC persistence."""

    def __init__(
        self,
        store_dir: Path = DEFAULT_SEMANTIC_DIR,
        capacity: int = 8192,
        dim: int = 48,
        dedup_threshold: float = 0.94,
    ) -> None:
        self.store_dir = Path(store_dir)
        self.pt_path = self.store_dir / "dp42_semantic_vectors.pt"
        self.meta_path = self.store_dir / "dp42_semantic_meta.json"
        self.pt_bak_path = self.store_dir / "dp42_semantic_vectors.pt.bak"
        self.meta_bak_path = self.store_dir / "dp42_semantic_meta.json.bak"
        self.capacity = int(max(32, capacity))
        self.dim = int(dim)
        self.dedup_threshold = float(dedup_threshold)
        self._lock = threading.RLock()
        self._vectors = torch.zeros((self.capacity, self.dim), dtype=torch.float32)
        self._meta: List[SemanticEntryMeta] = []
        self._load()

    def count(self) -> int:
        with self._lock:
            return len(self._meta)

    def _load(self) -> None:
        if not (self.pt_path.exists() and self.meta_path.exists()):
            return
        try:
            raw_meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            items = [SemanticEntryMeta(**m) for m in raw_meta.get("entries", [])]
            tens = torch.load(str(self.pt_path), map_location="cpu", weights_only=True)
            if not isinstance(tens, torch.Tensor) or tens.ndim != 2 or tens.shape[1] != self.dim:
                return
            n = min(len(items), int(tens.shape[0]), self.capacity)
            with self._lock:
                self._vectors.zero_()
                if n > 0:
                    self._vectors[:n] = tens[:n].to(dtype=torch.float32)
                self._meta = items[:n]
        except Exception:
            pass

    def _evict_lowest_priority_locked(self) -> int:
        now = time.time()
        worst_idx = 0
        worst_score = float("inf")
        for i, m in enumerate(self._meta):
            age_h = max(0.0, (now - m.last_accessed_ts) / 3600.0)
            bonus = 0.25 if m.consolidated else 0.0
            prio = float(m.salience) + 0.10 * math.log1p(m.access_count) + bonus - 0.01 * age_h
            if prio < worst_score:
                worst_score = prio
                worst_idx = i
        return worst_idx

    def add(
        self,
        text: str,
        vec_48d: np.ndarray | torch.Tensor,
        source: str = "forage",
        topic: str = "",
        salience: float = 0.5,
        valence: float = 0.0,
        tags: Optional[List[str]] = None,
        consolidated: bool = False,
    ) -> Tuple[str, bool]:
        """Inserts or deduplicates a semantic entry. Returns (entry_id, is_new)."""
        clean_text = (text or "").strip()[:800]
        if not clean_text or FinancialDLPFilter.scan(clean_text):
            return "", False
        clean_topic = (topic or "").strip()[:120]
        if FinancialDLPFilter.scan(clean_topic):
            return "", False

        v = _l2_normalize_48d(vec_48d)
        now = time.time()

        with self._lock:
            n = len(self._meta)
            if n > 0:
                sims = torch.mv(self._vectors[:n], v)
                best_val, best_idx_t = torch.max(sims, dim=0)
                best_sim = float(best_val.item())
                best_idx = int(best_idx_t.item())
                if best_sim >= self.dedup_threshold:
                    existing = self._meta[best_idx]
                    existing.access_count += 1
                    existing.last_accessed_ts = now
                    existing.salience = max(existing.salience, float(salience))
                    existing.consolidated = existing.consolidated or bool(consolidated)
                    if tags:
                        merged = list(dict.fromkeys(existing.tags + [t[:32] for t in tags]))[:8]
                        existing.tags = merged
                    return existing.entry_id, False

            entry = SemanticEntryMeta(
                entry_id=str(uuid.uuid4()),
                text=clean_text,
                source=(source or "forage")[:48],
                topic=clean_topic,
                created_ts=now,
                last_accessed_ts=now,
                access_count=1,
                salience=float(max(0.0, min(1.0, salience))),
                valence=float(max(-1.0, min(1.0, valence))),
                tags=[t[:32] for t in (tags or [])][:8],
                consolidated=bool(consolidated),
            )
            if n < self.capacity:
                self._vectors[n] = v
                self._meta.append(entry)
            else:
                slot = self._evict_lowest_priority_locked()
                self._vectors[slot] = v
                self._meta[slot] = entry
            return entry.entry_id, True

    def query(
        self,
        vec_48d: np.ndarray | torch.Tensor,
        query_text: str = "",
        top_k: int = 5,
        min_sim: float = 0.20,
    ) -> List[SemanticHit]:
        """Vectorized cosine + keyword hybrid search."""
        v = _l2_normalize_48d(vec_48d)
        q_tokens = {w.lower() for w in (query_text or "").split() if len(w) >= 4}
        now = time.time()

        with self._lock:
            n = len(self._meta)
            if n == 0:
                return []
            sims = torch.mv(self._vectors[:n], v).tolist()
            scored: List[Tuple[int, float, float]] = []
            for idx, sim in enumerate(sims):
                if sim < min_sim:
                    continue
                m = self._meta[idx]
                kw_bonus = 0.0
                if q_tokens:
                    hay = (m.topic + " " + m.text).lower()
                    hits = sum(1 for tok in q_tokens if tok in hay)
                    kw_bonus = min(0.20, 0.06 * hits)
                score = 0.72 * float(sim) + 0.18 * float(m.salience) + kw_bonus
                scored.append((idx, float(sim), score))

            scored.sort(key=lambda x: x[2], reverse=True)
            results: List[SemanticHit] = []
            for idx, sim, sc in scored[: max(1, top_k)]:
                m = self._meta[idx]
                m.access_count += 1
                m.last_accessed_ts = now
                results.append(
                    SemanticHit(
                        entry_id=m.entry_id,
                        text=m.text,
                        source=m.source,
                        topic=m.topic,
                        similarity=round(sim, 4),
                        score=round(sc, 4),
                        salience=m.salience,
                        valence=m.valence,
                        tags=list(m.tags),
                    )
                )
            return results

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
            n = len(self._meta)
            tens_slice = self._vectors[:n].clone()
            meta_payload = {"entries": [asdict(m) for m in self._meta], "dim": self.dim}

        tmp_pt = self.pt_path.with_name(f".{self.pt_path.name}.{tid}.tmp")
        tmp_meta = self.meta_path.with_name(f".{self.meta_path.name}.{tid}.tmp")
        torch.save(tens_slice, str(tmp_pt))
        os.replace(tmp_pt, self.pt_path)
        tmp_meta.write_text(json.dumps(meta_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_meta, self.meta_path)
        return {"count": n}

    def verify_readback(self, min_cos: float = 0.99) -> bool:
        try:
            if not (self.pt_path.exists() and self.meta_path.exists()):
                return False
            raw_meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            meta_n = len(raw_meta.get("entries", []))
            tens = torch.load(str(self.pt_path), map_location="cpu", weights_only=True)
            if not isinstance(tens, torch.Tensor):
                return False
            with self._lock:
                cur_n = len(self._meta)
                if meta_n != cur_n or int(tens.shape[0]) != cur_n:
                    return False
                if cur_n == 0:
                    return True
                check_idx = [0, cur_n - 1]
                for idx in check_idx:
                    cos = float(torch.dot(tens[idx], self._vectors[idx]).item())
                    if cos < min_cos:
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
