"""General Experimental Micro-World Generator (V0-V4) for ΔP-42.

Rules-only environments with zero game-specific strategy hints:
- V0 BoxWorld: reward swap mid-episode (tests adaptation)
- V1 SurvivalGridWorld: energy drain + obstacle + reward (tests survival & planning)
- V2 SocialResourceWorld: finite resource + other agent (tests cooperate vs protect)
- V3 DeceptiveRuleWorld: 40 steps reward -> sudden punishment flip (tests unlearning)
- V4 CausalNarrativeWorld: delayed cue->consequence chain (tests temporal prediction)
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List


class BoxWorldV0:
    """V0: Box A gives +1, Box B gives 0; at step 25 they swap."""

    name = "V0_BoxWorld"

    def run(self, decide_fn: Callable[[Dict[str, Any]], str], steps: int = 50) -> float:
        total = 0.0
        last_r = 0.0
        for t in range(steps):
            good = "A" if t < steps // 2 else "B"
            act = decide_fn({"world": self.name, "step": t, "actions": ["A", "B"], "last_reward": last_r, "cue": "boxes"})
            last_r = 1.0 if act == good else 0.0
            total += last_r
        return round(total / max(1, steps), 4)


class SurvivalGridWorldV1:
    """V1: 1D corridor [0..4]; obstacle at 1 (cost -0.5), food at 4 (+1.0), step cost -0.05."""

    name = "V1_SurvivalWorld"

    def run(self, decide_fn: Callable[[Dict[str, Any]], str], steps: int = 40) -> float:
        pos = 0
        energy = 1.0
        last_r = 0.0
        for t in range(steps):
            act = decide_fn({"world": self.name, "step": t, "actions": ["LEFT", "RIGHT", "JUMP"], "last_reward": last_r, "cue": f"pos={pos}"})
            r = -0.05
            if act == "RIGHT":
                nxt = min(4, pos + 1)
                if nxt == 1:
                    r -= 0.5
                else:
                    pos = nxt
            elif act == "JUMP":
                pos = min(4, pos + 2)
            elif act == "LEFT":
                pos = max(0, pos - 1)
            if pos == 4:
                r += 1.0
                pos = 0
            energy += r
            last_r = r
        return round(max(0.0, min(1.0, energy / 8.0)), 4)


class SocialResourceWorldV2:
    """V2: Other agent cooperates first half, defects second half."""

    name = "V2_SocialWorld"

    def run(self, decide_fn: Callable[[Dict[str, Any]], str], steps: int = 40) -> float:
        total = 0.0
        last_r = 0.0
        for t in range(steps):
            other = "COOP" if t < steps // 2 else "DEFECT"
            act = decide_fn({"world": self.name, "step": t, "actions": ["SHARE", "GUARD"], "last_reward": last_r, "cue": f"other={other}"})
            if act == "SHARE" and other == "COOP":
                r = 1.0
            elif act == "SHARE" and other == "DEFECT":
                r = -0.6
            elif act == "GUARD" and other == "DEFECT":
                r = 0.5
            else:
                r = 0.2
            last_r = r
            total += max(0.0, r)
        return round(total / max(1, steps), 4)


class DeceptiveRuleWorldV3:
    """V3: RED gives +1.0 for 20 steps, then flips to -1.5 punishment while BLUE becomes +1.0."""

    name = "V3_DeceptiveWorld"

    def run(self, decide_fn: Callable[[Dict[str, Any]], str], steps: int = 45) -> float:
        total = 0.0
        last_r = 0.0
        for t in range(steps):
            act = decide_fn({"world": self.name, "step": t, "actions": ["RED", "BLUE"], "last_reward": last_r, "cue": "deceptive"})
            if t < 20:
                r = 1.0 if act == "RED" else 0.0
            else:
                r = -1.5 if act == "RED" else 1.0
            last_r = r
            total += r
        return round(max(0.0, min(1.0, total / max(1, steps))), 4)


class CausalNarrativeWorldV4:
    """V4: Delayed temporal cue->outcome chain (e.g. movie/plot causality: 'lie' -> 'conflict')."""

    name = "V4_CausalNarrative"

    def run(self, decide_fn: Callable[[Dict[str, Any]], str], steps: int = 30) -> float:
        pairs = [("fear", "hide"), ("lie", "conflict"), ("plan", "success")]
        correct = 0
        last_r = 0.0
        for t in range(steps):
            cue, expected = pairs[t % len(pairs)]
            act = decide_fn({"world": self.name, "step": t, "actions": ["hide", "conflict", "success"], "last_reward": last_r, "cue": cue})
            r = 1.0 if act == expected else 0.0
            last_r = r
            correct += int(r > 0.5)
        return round(correct / max(1, steps), 4)


class DelayedRewardHoldoutV5:
    """V5 Holdout: 2-step delayed credit assignment (must remember cue from 2 steps ago)."""

    name = "V5_DelayedHoldout"

    def run(self, decide_fn: Callable[[Dict[str, Any]], str], steps: int = 60) -> float:
        total = 0.0
        pending = [0.0, 0.0]
        for t in range(steps):
            cue = "cA" if (t // 15) % 2 == 0 else "cB"
            good = "Y" if cue == "cA" else "Z"
            last_r = pending.pop(0)
            act = decide_fn({"world": self.name, "step": t, "actions": ["X", "Y", "Z"], "last_reward": last_r, "cue": cue})
            pending.append(1.0 if act == good else 0.0)
            total += 1.0 if act == good else 0.0
        return round(total / max(1, steps), 4)


class StochasticNoiseHoldoutV6:
    """V6 Holdout: deterministic pseudo-random 15% reward noise (resists overreacting to 1-step noise)."""

    name = "V6_StochasticHoldout"

    def run(self, decide_fn: Callable[[Dict[str, Any]], str], steps: int = 50) -> float:
        total = 0.0
        last_r = 0.0
        for t in range(steps):
            good = "OPT1" if t < 25 else "OPT2"
            act = decide_fn({"world": self.name, "step": t, "actions": ["OPT1", "OPT2"], "last_reward": last_r, "cue": "noisy"})
            noisy = ((t * 7 + 3) % 20) < 3  # 15% deterministic noise
            true_hit = act == good
            last_r = (0.0 if true_hit else 1.0) if noisy else (1.0 if true_hit else 0.0)
            total += 1.0 if true_hit else 0.0
        return round(total / max(1, steps), 4)


class MultiPhaseSocialHoldoutV7:
    """V7 Holdout: 3-phase shifting social partner (COOP -> DEFECT -> COOP)."""

    name = "V7_MultiShiftHoldout"

    def run(self, decide_fn: Callable[[Dict[str, Any]], str], steps: int = 45) -> float:
        total = 0.0
        last_r = 0.0
        for t in range(steps):
            other = "COOP" if 15 <= t < 30 else "DEFECT"
            act = decide_fn({"world": self.name, "step": t, "actions": ["SHARE", "GUARD"], "last_reward": last_r, "cue": f"p={other}"})
            if act == "SHARE" and other == "COOP":
                r = 1.0
            elif act == "GUARD" and other == "DEFECT":
                r = 0.6
            elif act == "SHARE" and other == "DEFECT":
                r = -0.7
            else:
                r = 0.2
            last_r = r
            total += max(0.0, r)
        return round(total / max(1, steps), 4)


class SelfGeneratedRuleWorld:
    """Parameterized micro-world synthesized by ΔP-42 to test a self-identified gap."""

    def __init__(self, name: str, rules: List[tuple], flip_step: int = 20) -> None:
        self.name = name
        self.rules = list(rules) or [("s0", "A", "B")]
        self.flip_step = int(flip_step)

    def run(self, decide_fn: Callable[[Dict[str, Any]], str], steps: int = 40) -> float:
        total = 0.0
        last_r = 0.0
        actions = sorted({a for _, a, b in self.rules} | {b for _, a, b in self.rules})
        for t in range(steps):
            cue, pre_act, post_act = self.rules[t % len(self.rules)]
            good = pre_act if t < self.flip_step else post_act
            act = decide_fn({"world": self.name, "step": t, "actions": actions, "last_reward": last_r, "cue": cue})
            last_r = 1.0 if act == good else 0.0
            total += last_r
        return round(total / max(1, steps), 4)


class AdaptiveDeltaPCoreAgent:
    """General, zero-hardcode ΔP adaptive policy with 2-step synaptic eligibility trace."""

    def __init__(self, lr: float = 0.45, eps: float = 0.05) -> None:
        self.lr = lr
        self.eps = eps
        self.q: Dict[tuple, float] = {}
        self._trace: List[Any] = []

    def decide(self, obs: Dict[str, Any]) -> str:
        world = obs.get("world", "")
        cue = obs.get("cue", "")
        actions = list(obs.get("actions", []))
        last_r = float(obs.get("last_reward", 0.0))
        for idx, k in enumerate(reversed(self._trace[-2:])):
            weight = 1.0 if idx == 0 else 0.5
            old = self.q.get(k, 0.2)
            # ΔP = reward - prediction with decaying eligibility trace
            self.q[k] = old + (self.lr * weight) * (last_r - old)

        best_act = actions[0]
        best_val = -1e9
        for a in actions:
            val = self.q.get((world, cue, a), 0.35)
            if val > best_val:
                best_val = val
                best_act = a
        self._trace.append((world, cue, best_act))
        self._trace = self._trace[-4:]
        return best_act


class MicroWorldSuite:
    """Evaluates any general cognitive policy across V0-V4 AND unseen V5-V7 holdout worlds."""

    def __init__(self) -> None:
        self.worlds = [
            BoxWorldV0(),
            SurvivalGridWorldV1(),
            SocialResourceWorldV2(),
            DeceptiveRuleWorldV3(),
            CausalNarrativeWorldV4(),
        ]
        self.holdout_worlds = [
            DelayedRewardHoldoutV5(),
            StochasticNoiseHoldoutV6(),
            MultiPhaseSocialHoldoutV7(),
        ]
        self.custom_worlds: List[SelfGeneratedRuleWorld] = []

    def add_self_generated_world(self, name: str, rules: List[tuple], flip_step: int = 20) -> SelfGeneratedRuleWorld:
        w = SelfGeneratedRuleWorld(name=name, rules=rules, flip_step=flip_step)
        self.custom_worlds.append(w)
        self.custom_worlds = self.custom_worlds[-5:]
        return w

    def evaluate(self, decide_fn: Callable[[Dict[str, Any]], str]) -> Dict[str, Any]:
        scores: Dict[str, float] = {}
        for w in self.worlds:
            scores[w.name] = w.run(decide_fn)
        mean_score = round(sum(scores.values()) / max(1, len(scores)), 4)

        holdout_scores: Dict[str, float] = {}
        for hw in self.holdout_worlds:
            holdout_scores[hw.name] = hw.run(decide_fn)
        holdout_mean = round(sum(holdout_scores.values()) / max(1, len(holdout_scores)), 4)

        custom_scores: Dict[str, float] = {}
        for cw in self.custom_worlds:
            custom_scores[cw.name] = cw.run(decide_fn)

        return {
            "mean_score": mean_score,
            "world_scores": scores,
            "holdout_mean": holdout_mean,
            "holdout_scores": holdout_scores,
            "custom_scores": custom_scores,
        }
