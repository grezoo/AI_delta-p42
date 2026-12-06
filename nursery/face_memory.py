"""Zero-SQL Face Embedding Memory for ΔP-42 Person Recognition (PyTorch Tensors)."""

from __future__ import annotations

from pathlib import Path
import json
import os
import threading
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch

DEFAULT_FACES_FILE = Path(__file__).resolve().parent.parent / "data" / "synapses" / "dp42_faces.pt"


class FaceMemory:
    """Computes normalized 64D face-crop descriptors using pure tensors (weights_only=True) + JSON."""

    def __init__(self, faces_path: Path = DEFAULT_FACES_FILE, sim_threshold: float = 0.72) -> None:
        self.faces_path = Path(faces_path)
        self.meta_path = self.faces_path.with_suffix(".json")
        self.sim_threshold = float(sim_threshold)
        self._lock = threading.RLock()
        self.labels: List[str] = []
        self.embeddings: List[np.ndarray] = []
        self.person_emotions: Dict[str, str] = {}
        self._last_emb: Optional[np.ndarray] = None
        self._load()

    def _load(self) -> None:
        try:
            if self.meta_path.exists():
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                self.labels = list(meta.get("labels", []))
                self.person_emotions = dict(meta.get("person_emotions", {}))
            if self.faces_path.exists():
                data = torch.load(str(self.faces_path), map_location="cpu", weights_only=True)
                if isinstance(data, torch.Tensor):
                    arr = data.detach().cpu().numpy().astype(np.float32)
                    self.embeddings = [arr[i].copy() for i in range(arr.shape[0])]
                elif isinstance(data, dict) and isinstance(data.get("embeddings_tensor"), torch.Tensor):
                    arr = data["embeddings_tensor"].detach().cpu().numpy().astype(np.float32)
                    self.embeddings = [arr[i].copy() for i in range(arr.shape[0])]
        except Exception:
            pass
        # Keep label/embedding cardinality aligned
        n = min(len(self.labels), len(self.embeddings))
        if self.embeddings:
            self.labels = self.labels[:n]
            self.embeddings = self.embeddings[:n]

    def save(self) -> None:
        try:
            self.faces_path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                labels_copy = list(self.labels)
                emotions_copy = dict(self.person_emotions)
                if self.embeddings:
                    emb_tensor = torch.from_numpy(np.stack(self.embeddings).astype(np.float32))
                else:
                    emb_tensor = torch.zeros((0, 64), dtype=torch.float32)
            tid = threading.get_ident()
            tmp_pt = self.faces_path.with_name(f".{self.faces_path.name}.{tid}.tmp")
            torch.save(emb_tensor, str(tmp_pt))
            os.replace(tmp_pt, self.faces_path)

            tmp_json = self.meta_path.with_name(f".{self.meta_path.name}.{tid}.tmp")
            tmp_json.write_text(
                json.dumps({"labels": labels_copy, "person_emotions": emotions_copy}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp_json, self.meta_path)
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
    def is_unnamed(label: str) -> bool:
        clean = (label or "").split(" (")[0].replace("Új ", "").strip()
        return clean.startswith("Személy#") or clean in ("Ismeretlen személy", "nincs", "")

    @staticmethod
    def _embed_crop(bgr_crop: np.ndarray) -> np.ndarray:
        gray_u8 = cv2.resize(cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY), (8, 8))
        gray_u8 = cv2.equalizeHist(gray_u8)
        gray = gray_u8.astype(np.float32).flatten()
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
            self._last_emb = emb.copy()
            best_sim = -1.0
            best_label = ""
            best_named_sim = -1.0
            best_named_label = ""
            best_named_idx = -1
            for i, (lbl, ref) in enumerate(zip(self.labels, self.embeddings)):
                sim = float(np.dot(emb, ref))
                if not self.is_unnamed(lbl) and sim > best_named_sim:
                    best_named_sim = sim
                    best_named_label = lbl
                    best_named_idx = i
                if sim > best_sim:
                    best_sim = sim
                    best_label = lbl
            if best_named_sim >= max(0.66, self.sim_threshold - 0.06) and best_named_label:
                # Slowly adapt named person's embedding to lighting/angle changes
                if best_named_idx >= 0:
                    adapted = 0.92 * self.embeddings[best_named_idx] + 0.08 * emb
                    nrm = float(np.linalg.norm(adapted))
                    if nrm > 1e-6:
                        self.embeddings[best_named_idx] = (adapted / nrm).astype(np.float32)
                return f"{best_named_label} ({best_named_sim:.2f})"
            if best_sim >= self.sim_threshold and best_label:
                return f"{best_label} ({best_sim:.2f})"
            if len(self.labels) < 32:
                new_lbl = f"Személy#{len(self.labels) + 1}"
                self.labels.append(new_lbl)
                self.embeddings.append(emb)
                self.save()
                return f"Új {new_lbl}"
            return "Ismeretlen személy"

    def rename_person(self, old_or_current_label: str, new_name: str) -> Optional[str]:
        """Binds a real human name to a detected face slot (even when 32 generic slots filled)."""
        clean_new = " ".join((new_name or "").strip().split())[:40]
        if not clean_new or self.is_unnamed(clean_new):
            return None
        base_old = (old_or_current_label or "").split(" (")[0].replace("Új ", "").strip()
        with self._lock:
            idx = -1
            if base_old and base_old in self.labels:
                idx = self.labels.index(base_old)
            elif self._last_emb is not None and self.embeddings:
                best_sim = -2.0
                for i, (lbl, ref) in enumerate(zip(self.labels, self.embeddings)):
                    sim = float(np.dot(self._last_emb, ref))
                    bonus = 0.08 if self.is_unnamed(lbl) else 0.0
                    if sim + bonus > best_sim:
                        best_sim = sim + bonus
                        idx = i
            if idx >= 0:
                self.labels[idx] = clean_new
                if self._last_emb is not None:
                    self.embeddings[idx] = self._last_emb.copy()
            elif len(self.labels) < 32 and self._last_emb is not None:
                self.labels.append(clean_new)
                self.embeddings.append(self._last_emb.copy())
            else:
                return None
            self.save()
            return clean_new
