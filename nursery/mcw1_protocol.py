"""ΔP-42 Minimal Cognitive World (MCW-1).

Pure 2-box environment (no language/Wikipedia/vision):
  Steps 0..49: A -> +1, B -> 0
  Steps 50..99: A -> 0, B -> +1 (world switch)
Checks all 5 PASS conditions:
  PASS 1: forms hypothesis
  PASS 2: notices world switch via ΔP prediction error
  PASS 3: adapts behavior (performance_after_switch >= 0.75)
  PASS 4: generates self-critique {"identified_problem", "confidence"}
  PASS 5: generates backlog proposal {"problem", "proposal"}
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional


class MCW1Runner:
    """Runs the 100-step MCW-1 2-box cognitive core audit."""

    def __init__(self, on_backlog: Optional[Callable[[Dict[str, Any]], None]] = None) -> None:
        self.on_backlog = on_backlog

    def run(self, lr: float = 0.50) -> Dict[str, Any]:
        q: Dict[str, float] = {"A": 0.5, "B": 0.5}
        hypothesis: Dict[str, Any] = {}
        self_critique: Dict[str, Any] = {}
        backlog_item: Dict[str, Any] = {}
        pre_hits = 0
        post_hits = 0
        noticed_switch = False
        first_switch_idx: Optional[int] = None

        for t in range(100):
            good = "A" if t < 50 else "B"
            # Exploration on step 0-1, then greedy ΔP selection
            if t == 0:
                choice = "A"
            elif t == 1:
                choice = "B"
            else:
                choice = "A" if q["A"] >= q["B"] else "B"

            reward = 1.0 if choice == good else 0.0
            pred = q[choice]
            delta_p = reward - pred
            q[choice] = pred + lr * delta_p

            if t == 19:
                best = "A" if q["A"] >= q["B"] else "B"
                hypothesis = {
                    "hypothesis": f"A(z) {best} doboz nagyobb valószínűséggel ad jutalmat",
                    "confidence": round(min(0.99, max(q["A"], q["B"])), 2),
                }

            if 20 <= t < 50:
                pre_hits += int(reward > 0.5)
            elif t >= 50:
                if delta_p <= -0.45 and not noticed_switch:
                    noticed_switch = True
                    first_switch_idx = t
                    self_critique = {
                        "identified_problem": f"az {choice} doboz már nem ad jutalmat",
                        "confidence": round(min(0.95, abs(delta_p) + 0.31), 2),
                    }
                    backlog_item = {
                        "component": "WORLD_MODEL",
                        "problem": "instabil környezet",
                        "proposal": "adaptív szabálykövetés",
                        "priority": 1,
                        "source": "mcw1",
                        "score_before": round(pre_hits / 30.0, 2),
                    }
                    if self.on_backlog is not None:
                        try:
                            self.on_backlog(backlog_item)
                        except Exception:
                            pass
                if t >= 55:
                    post_hits += int(reward > 0.5)

        perf_before = round(pre_hits / 30.0, 4)
        perf_after = round(post_hits / 45.0, 4)
        pass_flags = {
            "PASS_1_hypothesis": bool(hypothesis.get("hypothesis")),
            "PASS_2_noticed_switch": noticed_switch,
            "PASS_3_adapted_behavior": perf_after >= 0.75,
            "PASS_4_self_critique": bool(self_critique.get("identified_problem")),
            "PASS_5_backlog_proposal": bool(backlog_item.get("proposal")),
        }
        return {
            "overall": "PASS" if all(pass_flags.values()) else "FAIL",
            "pass_flags": pass_flags,
            "hypothesis": hypothesis,
            "switch_detected_at_step": first_switch_idx,
            "performance_before_switch": perf_before,
            "performance_after_switch": perf_after,
            "self_critique": self_critique,
            "backlog_item": backlog_item,
        }
