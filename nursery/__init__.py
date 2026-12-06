"""ΔP-42 Gate 4: Parallel Embodied Brain, ConceptGraph, Forager, 3-Arm Experiment."""

from importlib import import_module
from typing import Any

_EXPORTS = {
    "ConceptGraph": ("nursery.concept_graph", "ConceptGraph"),
    "embed_48d": ("nursery.concept_graph", "embed_48d"),
    "extract_concepts": ("nursery.concept_graph", "extract_concepts"),
    "EpistemicWebForager": ("nursery.epistemic_forager", "EpistemicWebForager"),
    "SensoryFrame": ("nursery.dp42_brain", "SensoryFrame"),
    "BrainOutput": ("nursery.dp42_brain", "BrainOutput"),
    "SovereignBrain": ("nursery.dp42_brain", "SovereignBrain"),
    "run_three_arm_experiment": ("nursery.three_arm_experiment", "run_three_arm_experiment"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr_name = _EXPORTS[name]
        return getattr(import_module(mod_name), attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
