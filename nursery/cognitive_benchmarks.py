"""Standard Cognitive, Animal-Cognition & AGI Benchmark Suite for ΔP-42.

Covers 5 recognized scientific paradigms:
1. ARC-AGI few-shot grid rule induction (Chollet)
2. Reversal Learning / Wisconsin Card Sorting (PFC set-shifting)
3. Piaget Object Permanence under occlusion & hidden transfer
4. Delayed Match-to-Sample (DMTS) working memory under distractors
5. Continual Learning retention (anti-catastrophic-forgetting)
"""
from __future__ import annotations

from typing import Any, Dict, List


def build_standard_cognitive_benchmarks() -> List[Dict[str, Any]]:
    """Returns deterministic test cases for standard animal/human/AGI cognition."""
    return [
        {
            "name": "arc_agi_few_shot",
            "category": "arc_agi",
            "input": {
                "task": "arc_agi_few_shot",
                "train": [
                    {"in": [[1, 0], [0, 2]], "out": [[0, 1], [2, 0]]},
                    {"in": [[3, 4], [5, 0]], "out": [[4, 3], [0, 5]]},
                ],
                "test_in": [[7, 8], [0, 9]],
            },
            "check": lambda out: isinstance(out, dict) and out.get("grid") == [[8, 7], [9, 0]],
        },
        {
            "name": "reversal_learning_wcst",
            "category": "reversal_learning",
            "input": {
                "task": "reversal_learning_wcst",
                "trials": [
                    {"color": "red", "shape": "circle", "chosen": "red", "reward": 1},
                    {"color": "blue", "shape": "square", "chosen": "blue", "reward": 1},
                    # Rule reverses: color no longer rewarded, shape is now rewarded!
                    {"color": "red", "shape": "triangle", "chosen": "red", "reward": 0},
                    {"color": "green", "shape": "triangle", "chosen": "triangle", "reward": 1},
                    {"color": "blue", "shape": "star", "chosen": "star", "reward": 1},
                ],
                "query": {"color": "red", "shape": "circle"},
            },
            "check": lambda out: isinstance(out, dict) and str(out.get("choice", "")).lower() == "circle",
        },
        {
            "name": "object_permanence_tracking",
            "category": "object_permanence",
            "input": {
                "task": "object_permanence_tracking",
                "events": [
                    {"type": "place", "obj": "ball", "loc": "box_a"},
                    {"type": "occlude", "loc": "box_a"},
                    {"type": "transfer_hidden", "from": "box_a", "to": "box_b"},
                    {"type": "distractor", "obj": "cube", "loc": "box_c"},
                ],
                "target": "ball",
            },
            "check": lambda out: isinstance(out, dict) and str(out.get("location", "")).lower() == "box_b",
        },
        {
            "name": "delayed_match_to_sample",
            "category": "dmts_working_memory",
            "input": {
                "task": "delayed_match_to_sample",
                "sample": {"id": "s1", "sig": [1, 0, 1, 1]},
                "distractors": [[0, 0, 1, 0], [1, 1, 0, 0]],
                "candidates": [
                    {"id": "c1", "sig": [0, 1, 0, 1]},
                    {"id": "c2", "sig": [1, 0, 1, 1]},
                    {"id": "c3", "sig": [1, 1, 1, 0]},
                ],
            },
            "check": lambda out: isinstance(out, dict) and str(out.get("match", "")).lower() == "c2",
        },
        {
            "name": "continual_learning_retention",
            "category": "continual_learning",
            "input": {
                "task": "continual_learning_retention",
                "task_a": {"alpha": "low", "beta": "high"},
                "task_b": {"gamma": "fast", "delta": "slow"},
                "query_key": "beta",
            },
            "check": lambda out: isinstance(out, dict) and str(out.get("answer", "")).lower() == "high",
        },
    ]
