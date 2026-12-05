"""
================================================================================
ΔP-42 SELF-AWARENESS & METACOGNITIVE MODULE (Önismereti modul)
================================================================================
Pure-Python / NumPy metacognitive state tracker (ZERO SQL) built directly in
response to ΔP-42's autonomous AGI evolution request. Tracks:
- Prediction-error confidence & uncertainty calibration
- Active multimodal & cognitive competencies
- Knowledge growth (vocabulary, concept graph nodes, episodic memories)
- Explicit developmental gaps to guide future FEJLESZTÉS requests
================================================================================
"""

from __future__ import annotations

from collections import deque
import threading
from typing import Any, Deque, Dict, List


class SelfAwarenessModule:
    """Thread-safe metacognitive self-model combining sensor, causal & grounding confidence."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._pred_errors: Deque[float] = deque(maxlen=100)
        self._delta_ps: Deque[float] = deque(maxlen=100)
        self._confidence: float = 0.5
        self._uncertainty: float = 0.5
        self._vocab_count: int = 0
        self._concept_count: int = 0
        self._episode_count: int = 0
        self._recognized_person: str = "nincs"
        self._has_vision: bool = False
        self._has_audio: bool = False
        self._dissonance_energy: float = 0.0
        self._dissonance_events: int = 0
        self._dissonance_alert: str = "stabil"
        self._causal_links: int = 0

    def observe_tick(
        self,
        pred_error: float,
        delta_p: float,
        vocab_count: int,
        concept_count: int,
        episode_count: int,
        recognized_person: str = "nincs",
        has_vision: bool = False,
        has_audio: bool = False,
        dissonance_energy: float = 0.0,
        causal_links: int = 0,
    ) -> None:
        with self._lock:
            self._pred_errors.append(float(max(0.0, pred_error)))
            self._delta_ps.append(float(max(0.0, min(1.0, delta_p))))
            self._vocab_count = int(vocab_count)
            self._concept_count = int(concept_count)
            self._episode_count = int(episode_count)
            self._recognized_person = recognized_person or "nincs"
            self._has_vision = self._has_vision or bool(has_vision)
            self._has_audio = self._has_audio or bool(has_audio)
            self._causal_links = int(causal_links)
            self._dissonance_energy = float(max(0.0, min(1.0, dissonance_energy)))
            if self._dissonance_energy >= 0.72:
                self._dissonance_events += 1
                self._dissonance_alert = "magas kognitív disszonancia (cél-észlelés ütközés)"
            elif self._dissonance_energy >= 0.45:
                self._dissonance_alert = "enyhe belső feszültség"
            else:
                self._dissonance_alert = "stabil"

            mean_err = sum(self._pred_errors) / len(self._pred_errors)
            sensor_conf = max(0.05, min(0.98, 1.0 - min(0.95, mean_err * 3.0)))
            causal_factor = min(1.0, (self._causal_links + 2) / 10.0)
            concept_factor = min(1.0, (self._concept_count + 5) / 30.0)
            self._confidence = float(max(0.08, min(0.98, 0.55 * sensor_conf + 0.25 * causal_factor + 0.20 * concept_factor)))
            self._uncertainty = float(max(0.02, min(0.92, 1.0 - self._confidence)))

    def get_self_model(self) -> Dict[str, Any]:
        with self._lock:
            strengths: List[str] = ["Magyar NLP", "Web/Wiki/X kutatás"]
            if self._has_vision:
                strengths.append("Vizuális észlelés")
            if self._has_audio:
                strengths.append("Akusztikus hallás")
            if self._episode_count >= 5:
                strengths.append("Epizodikus emlékezet")
            if self._causal_links >= 1:
                strengths.append("Ok-okozati tervező")

            gaps: List[str] = []
            if self._confidence < 0.60:
                gaps.append("szenzoros stabilitás növelése")
            if self._concept_count < 25:
                gaps.append("fogalmi háló bővítése")
            if self._causal_links < 2:
                gaps.append("ok-okozati láncok bővítése")
            if not gaps:
                gaps.append("mélyebb több-lépéses analógia és önellenőrzés")

            return {
                "confidence": round(self._confidence, 3),
                "uncertainty": round(self._uncertainty, 3),
                "vocab_count": self._vocab_count,
                "concept_count": self._concept_count,
                "episode_count": self._episode_count,
                "recognized_person": self._recognized_person,
                "strengths": strengths,
                "growth_gaps": gaps,
                "dissonance_energy": round(self._dissonance_energy, 3),
                "dissonance_events": self._dissonance_events,
                "dissonance_alert": self._dissonance_alert,
            }

    def format_reflection(self) -> str:
        m = self.get_self_model()
        return (
            f"Önbizalom={m['confidence']:.2f}, Bizonytalanság={m['uncertainty']:.2f}, "
            f"Disszonancia={m['dissonance_alert']} ({m['dissonance_energy']:.2f}), "
            f"Szókincs={m['vocab_count']}, Fogalmak={m['concept_count']}, "
            f"Erősség={'+'.join(m['strengths'][:3])}, Fejlődési cél={m['growth_gaps'][0]}"
        )
