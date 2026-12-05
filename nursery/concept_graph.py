"""Thread-Safe Weighted Hebbian Concept & Value Graph (Zero SQL, PyTorch Tensors)."""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch

logger = logging.getLogger("dp42.concept_graph")
DEFAULT_GRAPH_FILE = Path(__file__).resolve().parent.parent / "data" / "synapses" / "dp42_concept_graph.pt"

_STOPWORDS = frozenset({
    "hogy", "egy", "nem", "van", "volt", "lesz", "vagy", "mert", "mint", "csak",
    "már", "még", "ezt", "azt", "ami", "aki", "ahol", "amikor", "miért", "hogyan",
    "milyen", "kell", "lehet", "tudok", "tudsz", "szia", "kérlek", "most", "itt",
    "ott", "meg", "fel", "be", "ki", "el", "rá", "is", "és", "de", "ha", "a", "az",
    "beszélsz", "beszél", "beszélj", "mondsz", "mondd", "mondj", "gondolsz", "miről",
    "erről", "arról", "velem", "nekem", "neked", "tudod", "látsz", "hallod", "szóval",
    "téma", "témának", "témáról", "témát", "indítása", "vélemény", "véleményed",
    "olvass", "keress", "nézz", "új", "jól", "igen", "persze", "nagyon", "kicsit",
    "minden", "egyik", "mindegyik", "valamelyik", "különböző", "más", "olyan", "különösen",
    "szívesen", "bizonyos", "mellett", "tulajdonosa", "személy", "első", "második", "középső",
    "balra", "jobbra", "fogalom", "fogalmak", "például", "többek", "amely", "kérdés", "feladvány",
    "van", "azt", "ezen", "mesélj", "röviden", "rövid", "látom", "kamerán", "ismeretlen", "néven",
    "mire", "kíváncsi", "honnan", "merre", "hova", "mikor", "kiről", "miről", "arról",
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "have",
})


def is_valid_topic(topic: str) -> bool:
    """Returns False if candidate topic is empty or consists solely of stopwords/quantifiers."""
    clean = (topic or "").strip(" .!?,:;\t\n")
    low = clean.lower()
    if len(clean) < 4 or low in _STOPWORDS:
        return False
    if low.startswith(("arra ", "erre ", "hogy ", "milyen ", "különösen ", "olyan ")):
        return False
    words = re.findall(r"[a-záéíóöőúüű0-9]+", low)
    return bool(words) and any(w not in _STOPWORDS and len(w) >= 4 for w in words)


def embed_48d(text: str) -> np.ndarray:
    """Deterministic 48D semantic hash projection."""
    vec = np.zeros(48, dtype=np.float32)
    if not text:
        return vec
    tokens = re.findall(r"[a-záéíóöőúüű0-9]+", text.lower())
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        for i in range(48):
            vec[i] += ((digest[i % len(digest)] / 255.0) * 2.0 - 1.0)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return vec


def extract_concepts(text: str) -> List[str]:
    if not text:
        return []
    raw_tokens = re.findall(r"[a-záéíóöőúüű0-9]{3,}", text.lower())
    out: List[str] = []
    seen = set()
    for tok in raw_tokens:
        if tok in _STOPWORDS:
            continue
        stem = re.sub(
            r"(okat|eket|öket|akat|ságok|ségek|ról|ről|ból|ből|nak|nek|val|vel|ban|ben|hoz|hez|höz|től|tól|kor|ért|edet|adat|sz|ok|ek|ök|ak)$",
            "",
            tok,
        )
        if len(stem) < 3:
            stem = tok
        if stem not in seen and stem not in _STOPWORDS:
            seen.add(stem)
            out.append(stem)
    return out


class ConceptGraph:
    """Thread-safe Hebbian concept association graph."""

    def __init__(
        self,
        max_nodes: int = 512,
        graph_path: Optional[Path] = DEFAULT_GRAPH_FILE,
        eta_assoc: float = 0.18,
        eta_valence: float = 0.25,
        decay: float = 0.995,
    ) -> None:
        self.max_nodes = int(max_nodes)
        self.graph_path = Path(graph_path) if graph_path else None
        self.eta_assoc = float(eta_assoc)
        self.eta_valence = float(eta_valence)
        self.decay = float(decay)
        self._lock = threading.RLock()
        self._last_decay_ts: float = time.perf_counter()

        self.vocab: Dict[str, int] = {}
        self.inv_vocab: List[str] = []
        self.W_assoc = torch.zeros((self.max_nodes, self.max_nodes), dtype=torch.float32)
        self.node_valence = torch.zeros(self.max_nodes, dtype=torch.float32)
        self.node_salience = torch.zeros(self.max_nodes, dtype=torch.float32)

        if self.graph_path is not None and self.graph_path.exists():
            self.load(self.graph_path)

    def _get_or_add_node(self, concept: str) -> Optional[int]:
        if concept in self.vocab:
            return self.vocab[concept]
        if len(self.inv_vocab) >= self.max_nodes:
            evict_idx = int(torch.argmin(self.node_salience[: self.max_nodes]).item())
            old_word = self.inv_vocab[evict_idx]
            self.vocab.pop(old_word, None)
            self.inv_vocab[evict_idx] = concept
            self.vocab[concept] = evict_idx
            self.W_assoc[evict_idx, :].zero_()
            self.W_assoc[:, evict_idx].zero_()
            self.node_valence[evict_idx] = 0.0
            self.node_salience[evict_idx] = 0.5
            return evict_idx
        idx = len(self.inv_vocab)
        self.inv_vocab.append(concept)
        self.vocab[concept] = idx
        return idx

    def observe(self, text: str, valence: float = 0.0) -> List[str]:
        concepts = extract_concepts(text)
        if not concepts:
            return []
        with self._lock:
            n = len(self.inv_vocab)
            now = time.perf_counter()
            dt = now - self._last_decay_ts
            if n > 0 and dt >= 0.5:
                step_decay = float(self.decay ** min(15.0, dt))
                self.W_assoc[:n, :n].mul_(step_decay)
                self.node_salience[:n].mul_(step_decay)
                self._last_decay_ts = now
            indices: List[int] = []
            for c in concepts:
                idx = self._get_or_add_node(c)
                if idx is not None:
                    indices.append(idx)
            val_clamped = float(max(-1.0, min(1.0, valence)))
            for idx in indices:
                self.node_salience[idx] = min(10.0, float(self.node_salience[idx]) + 1.0)
                if abs(val_clamped) > 1e-4:
                    old_v = float(self.node_valence[idx])
                    self.node_valence[idx] = float(max(-1.0, min(1.0, old_v + self.eta_valence * (val_clamped - old_v))))
            for i in range(len(indices)):
                u = indices[i]
                for j in range(i + 1, len(indices)):
                    v = indices[j]
                    if u == v:
                        continue
                    cur_w = float(self.W_assoc[u, v])
                    updated = min(1.0, cur_w + self.eta_assoc * (1.0 - cur_w))
                    self.W_assoc[u, v] = updated
                    self.W_assoc[v, u] = updated
        return concepts

    def query_associations(self, text: str, top_k: int = 8) -> Dict[str, Any]:
        concepts = extract_concepts(text)
        with self._lock:
            n = len(self.inv_vocab)
            if n == 0 or not concepts:
                return {"seed_concepts": concepts, "associations": [], "net_valence": 0.0, "activation_vec_48d": np.zeros(48, dtype=np.float32)}
            act0 = torch.zeros(n, dtype=torch.float32)
            for c in concepts:
                if c in self.vocab:
                    act0[self.vocab[c]] = 1.0
                else:
                    for word, idx in list(self.vocab.items()):
                        if len(c) >= 4 and (word.startswith(c[:4]) or c.startswith(word[:4])):
                            act0[idx] = max(float(act0[idx]), 0.6)
            if float(act0.sum().item()) <= 0.0:
                return {"seed_concepts": concepts, "associations": [], "net_valence": 0.0, "activation_vec_48d": np.zeros(48, dtype=np.float32)}
            W = self.W_assoc[:n, :n]
            act1 = torch.matmul(W, act0)
            act2 = torch.matmul(W, act1) * 0.45
            scored = (act0 * 0.5 + act1 + act2) * torch.clamp(self.node_salience[:n] / 3.0, min=0.2, max=2.0)
            seed_set = set(concepts)
            top_vals, top_idxs = torch.topk(scored, k=min(top_k + len(concepts) + 12, n))
            associations: List[Dict[str, Any]] = []
            vec_48d = np.zeros(48, dtype=np.float32)
            w_val_sum = 0.0
            w_sum = 0.0
            for score_t, idx_t in zip(top_vals.tolist(), top_idxs.tolist()):
                if score_t <= 0.05:
                    continue
                word = self.inv_vocab[idx_t]
                if word in _STOPWORDS:
                    continue
                val = float(self.node_valence[idx_t])
                sal = float(self.node_salience[idx_t])
                w_val_sum += float(score_t) * val
                w_sum += float(score_t)
                vec_48d += float(score_t) * embed_48d(word)
                if word in seed_set:
                    continue
                associations.append({"concept": word, "activation": round(float(score_t), 3), "valence": round(val, 3), "salience": round(sal, 2)})
                if len(associations) >= top_k:
                    break
        norm = float(np.linalg.norm(vec_48d))
        if norm > 1e-6:
            vec_48d /= norm
        net_val = (w_val_sum / w_sum) if w_sum > 1e-6 else 0.0
        return {"seed_concepts": concepts, "associations": associations, "net_valence": round(float(net_val), 3), "activation_vec_48d": vec_48d}

    def save(self, path: Optional[Path] = None) -> None:
        target = Path(path) if path else self.graph_path
        if target is None:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            n = len(self.inv_vocab)
            payload = {
                "max_nodes": self.max_nodes,
                "inv_vocab": list(self.inv_vocab),
                "W_assoc": self.W_assoc[:n, :n].clone(),
                "node_valence": self.node_valence[:n].clone(),
                "node_salience": self.node_salience[:n].clone(),
            }
        tmp = target.with_name(f".{target.name}.{threading.get_ident()}.tmp")
        torch.save(payload, str(tmp))
        os.replace(tmp, target)

    def load(self, path: Optional[Path] = None) -> None:
        target = Path(path) if path else self.graph_path
        if target is None or not target.exists():
            return
        try:
            state = torch.load(str(target), map_location="cpu", weights_only=True)
            with self._lock:
                inv = list(state.get("inv_vocab", []))
                n = min(len(inv), self.max_nodes)
                self.inv_vocab = inv[:n]
                self.vocab = {w: i for i, w in enumerate(self.inv_vocab)}
                self.W_assoc.zero_()
                self.node_valence.zero_()
                self.node_salience.zero_()
                if n > 0:
                    self.W_assoc[:n, :n].copy_(state["W_assoc"][:n, :n])
                    self.node_valence[:n].copy_(state["node_valence"][:n])
                    self.node_salience[:n].copy_(state["node_salience"][:n])
        except Exception as exc:
            logger.warning(f"Failed to load ConceptGraph: {exc}")
