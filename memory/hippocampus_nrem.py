"""Hippocampus NREM Consolidation: clears transient RAM load C(t)->0 & persists graph/weights."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional


class HippocampusNREM:
    """NREM SWR replay & synaptic homeostasis (transfers transient experiences to neocortical graph)."""

    def consolidate(
        self,
        transient_buffer: List[Any],
        persist_fn: Callable[[], Any],
        replay_fn: Optional[Callable[[Any], None]] = None,
        shy_fn: Optional[Callable[[], None]] = None,
    ) -> Dict[str, Any]:
        snapshot = list(transient_buffer)
        replayed = 0
        if replay_fn is not None:
            for item in snapshot:
                try:
                    replay_fn(item)
                    replayed += 1
                except Exception:
                    continue
        persist_fn()
        if shy_fn is not None:
            try:
                shy_fn()
            except Exception:
                pass
        transient_buffer.clear()
        return {
            "status": "NREM_DONE",
            "cleared_items": len(snapshot),
            "replayed_items": replayed,
            "cognitive_load": 0.0,
        }
