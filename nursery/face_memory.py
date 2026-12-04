"""Zero-SQL Face Embedding Memory for ΔP-42 Person Recognition (PyTorch Tensors)."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Dict, List

import cv2
import numpy as np
import torch

DEFAULT_FACES_FILE = Path(__file__).resolve().parent.parent / "data" / "synapses" / "dp42_faces.pt"


class FaceMemory:
    """Computes normalized 64D face-crop descriptors and matches/registers person IDs."""

    def __init__(self, faces_path: Path = DEFAULT_FACES_FILE, sim_threshold: float = 0.88) -> None:
        self.faces_path = Path(faces_path)
        self.sim_threshold = float(sim_threshold)
        self._lock = threading.RLock()
        self.labels: List[str] = []
        self.embeddings: List[np.ndarray] = []
        self.person_emotions: Dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        if not self.faces_path.exists():
            return
        try:
            data = torch.load(str(self.faces_path), map_location="cpu", weights_only=False)
            self.labels = list(data.get("labels", []))
            self.embeddings = [np.asarray(v, dtype=np.float32) for v in data.get("embeddings", [])]
            self.person_emotions = dict(data.get("person_emotions", {}))
        except Exception:
            pass

    def save(self) -> None:
        try:
            self.faces_path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                payload = {
                    "labels": list(self.labels),
                    "embeddings": [e.copy() for e in self.embeddings],
                    "person_emotions": dict(self.person_emotions),
                }
            torch.save(payload, str(self.faces_path))
        except Exception:
            pass

    def record_emotion(self, person_label: str, emotion_label: str) -> None:
        clean = (person_label or "").split(" (")[0].replace("Új ", "").strip()
        if not clean or clean in ("nincs", "Ismeretlen személy"):
            return
        with self._lock:
            self.person_emotions[clean] = emotion_label or "semleges"
            self.save()

    def get_person_emotion(self, person_label: str) -> str:
        clean = (person_label or "").split(" (")[0].replace("Új ", "").strip()
        return self.person_emotions.get(clean, "ismeretlen")

    @staticmethod
    def _embed_crop(bgr_crop: np.ndarray) -> np.ndarray:
        gray = cv2.resize(cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY), (8, 8)).astype(np.float32).flatten()
        gray -= float(np.mean(gray))
        norm = float(np.linalg.norm(gray))
        if norm > 1e-6:
            gray /= norm
        return gray

    def identify_or_register(self, bgr_crop: np.ndarray) -> str:
        if bgr_crop.size == 0:
            return "nincs"
        emb = self._embed_crop(bgr_crop)
        with self._lock:
            best_sim = -1.0
            best_label = ""
            for lbl, ref in zip(self.labels, self.embeddings):
                sim = float(np.dot(emb, ref))
                if sim > best_sim:
                    best_sim = sim
                    best_label = lbl
            if best_sim >= self.sim_threshold and best_label:
                return f"{best_label} ({best_sim:.2f})"
            if len(self.labels) < 32:
                new_lbl = f"Személy#{len(self.labels) + 1}"
                self.labels.append(new_lbl)
                self.embeddings.append(emb)
                self.save()
                return f"Új {new_lbl}"
            return "Ismeretlen személy"
