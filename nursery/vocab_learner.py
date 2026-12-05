"""Automated Vocabulary & Expression Learner for ΔP-42 (Zero SQL, JSON persistence)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import threading
from typing import Dict, List

from nursery.concept_graph import _STOPWORDS

DEFAULT_VOCAB_FILE = Path(__file__).resolve().parent.parent / "data" / "synapses" / "dp42_vocab.json"


class VocabLearner:
    """Learns novel terms and 2-word expressions from conversations and read articles."""

    def __init__(self, vocab_path: Path = DEFAULT_VOCAB_FILE) -> None:
        self.vocab_path = Path(vocab_path)
        self._lock = threading.RLock()
        self.terms: Dict[str, Dict[str, object]] = {}
        self._load()

    def _load(self) -> None:
        if not self.vocab_path.exists():
            return
        try:
            self.terms = json.loads(self.vocab_path.read_text(encoding="utf-8"))
        except Exception:
            self.terms = {}

    def save(self) -> None:
        try:
            self.vocab_path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                txt = json.dumps(self.terms, ensure_ascii=False, indent=2)
            tmp = self.vocab_path.with_name(f".{self.vocab_path.name}.{threading.get_ident()}.tmp")
            tmp.write_text(txt, encoding="utf-8")
            os.replace(tmp, self.vocab_path)
        except Exception:
            pass

    def learn_from_text(self, text: str, source: str = "dialogue") -> List[str]:
        if not text:
            return []
        words = [w for w in re.findall(r"[a-záéíóöőúüű]{5,}", text.lower()) if w not in _STOPWORDS]
        bigrams = [f"{words[i]} {words[i+1]}" for i in range(len(words) - 1)]
        newly_learned: List[str] = []
        with self._lock:
            for item in words[:8] + bigrams[:4]:
                if item not in self.terms:
                    self.terms[item] = {"count": 1, "source": source, "sample": text[:100]}
                    newly_learned.append(item)
                else:
                    self.terms[item]["count"] = int(self.terms[item].get("count", 1)) + 1
            if len(self.terms) > 400:
                oldest = sorted(self.terms.items(), key=lambda kv: int(kv[1].get("count", 1)))[:50]
                for k, _ in oldest:
                    self.terms.pop(k, None)
        return newly_learned

    def get_recent_learned(self, n: int = 5) -> List[str]:
        with self._lock:
            return list(self.terms.keys())[-n:]
