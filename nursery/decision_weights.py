"""
================================================================================
ΔP-42 CONSEQUENCE-DRIVEN DECISION WEIGHT ENGINE (Zero-Hardcode Adaptive Policy)
================================================================================
Learns empirical weights across repeated decisions purely from measured
consequences (cognitive health delta + task/tool outcome) in two domains:
1. `action`: KERESÉS, BÖNGÉSZŐ, ESZKÖZ, SZABÁLY, ANTIGRAVITY
2. `task`:   RESEARCH, TOOL_BUILD, REFLECT, BROWSE, ASK_MENTOR

No hardcoded "always use X for Y" rules: weights evolve via exponential moving
average (EMA) + UCB exploration bonus, persisted atomically to Zero-SQL JSON.
================================================================================
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import random
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_WEIGHTS_FILE = Path(__file__).resolve().parent.parent / "data" / "synapses" / "dp42_decision_weights.json"

DEFAULT_ACTIONS: tuple[str, ...] = ("KERESÉS", "BÖNGÉSZŐ", "ESZKÖZ", "SZABÁLY", "ANTIGRAVITY")
DEFAULT_TASKS: tuple[str, ...] = ("RESEARCH", "TOOL_BUILD", "REFLECT", "BROWSE", "ASK_MENTOR")


@dataclass
class ArmStats:
    weight: float = 0.5
    ema_reward: float = 0.0
    uses: int = 0
    wins: int = 0
    last_ts: float = 0.0


class DecisionWeightEngine:
    """Adaptive consequence-weighted decision learner for actions and task goals."""

    def __init__(self, weights_path: Path = DEFAULT_WEIGHTS_FILE, lr: float = 0.18) -> None:
        self.weights_path = Path(weights_path)
        self.lr = float(max(0.02, min(0.6, lr)))
        self._lock = threading.RLock()
        self.domains: Dict[str, Dict[str, ArmStats]] = {
            "action": {k: ArmStats() for k in DEFAULT_ACTIONS},
            "task": {k: ArmStats() for k in DEFAULT_TASKS},
        }
        self._load()

    def _load(self) -> None:
        if not self.weights_path.exists():
            return
        try:
            raw = json.loads(self.weights_path.read_text(encoding="utf-8"))
            with self._lock:
                for dom in ("action", "task"):
                    dom_raw = raw.get(dom, {})
                    if isinstance(dom_raw, dict):
                        for k, v in dom_raw.items():
                            if isinstance(v, dict):
                                self.domains[dom][k] = ArmStats(
                                    weight=float(v.get("weight", 0.5)),
                                    ema_reward=float(v.get("ema_reward", 0.0)),
                                    uses=int(v.get("uses", 0)),
                                    wins=int(v.get("wins", 0)),
                                    last_ts=float(v.get("last_ts", 0.0)),
                                )
        except Exception:
            pass

    def save(self) -> None:
        try:
            self.weights_path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                payload = {
                    dom: {k: asdict(st) for k, st in arms.items()}
                    for dom, arms in self.domains.items()
                }
            tid = threading.get_ident()
            tmp = self.weights_path.with_name(f".{self.weights_path.name}.{tid}.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.weights_path)
        except Exception:
            pass

    def record_outcome(self, domain: str, choice: str, reward: float, success: Optional[bool] = None) -> ArmStats:
        """Updates learned weight from measured consequence `reward` in [-1.0, +1.0]."""
        r = float(max(-1.0, min(1.0, reward)))
        won = (r > 0.0) if success is None else bool(success)
        with self._lock:
            arms = self.domains.setdefault(domain, {})
            st = arms.setdefault(choice, ArmStats())
            st.uses += 1
            if won:
                st.wins += 1
            # Pearce-Hall associability: adaptive learning rate scales with surprise |r - ema_reward|
            surprise = abs(r - st.ema_reward)
            eff_lr = max(0.06, min(0.55, self.lr * (0.6 + 1.2 * surprise)))
            st.ema_reward = round((1.0 - eff_lr) * st.ema_reward + eff_lr * r, 4)
            # Map ema_reward [-1, 1] + small win-rate prior into bounded weight [0.08, 0.98]
            win_rate = st.wins / max(1, st.uses)
            target_w = 0.5 + 0.35 * st.ema_reward + 0.12 * (win_rate - 0.5)
            st.weight = round(float(max(0.08, min(0.98, target_w))), 4)
            st.last_ts = time.time()
            res = ArmStats(**asdict(st))
        self.save()
        return res

    def select(self, domain: str, candidates: Optional[List[str]] = None, explore_eps: float = 0.12) -> str:
        """Selects an option using learned weights + UCB bonus + controlled exploration."""
        with self._lock:
            arms = self.domains.get(domain, {})
            keys = [k for k in (candidates or list(arms.keys())) if k]
            if not keys:
                return ""
            total_uses = sum(arms[k].uses for k in keys if k in arms) + 1
            # Uncertainty-driven exploration scales naturally as experience accumulates
            adaptive_eps = max(0.04, min(float(explore_eps) * 1.5, float(explore_eps) / (1.0 + 0.04 * total_uses)))
            if random.random() < adaptive_eps:
                return random.choice(keys)
            best_k = keys[0]
            best_score = -1e9
            for k in keys:
                st = arms.get(k, ArmStats())
                ucb = 0.14 * math.sqrt(math.log(total_uses + 1.0) / (st.uses + 1.0))
                score = st.weight + ucb
                if score > best_score:
                    best_score = score
                    best_k = k
            return best_k

    def format_prompt_summary(self, domain: str = "action", top_k: int = 4) -> str:
        with self._lock:
            arms = self.domains.get(domain, {})
            ranked = sorted(arms.items(), key=lambda x: x[1].weight, reverse=True)[:top_k]
            return ", ".join(f"{k}={st.weight:.2f}({st.wins}/{st.uses})" for k, st in ranked)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                dom: {
                    k: {"weight": st.weight, "ema_reward": st.ema_reward, "uses": st.uses, "wins": st.wins}
                    for k, st in sorted(arms.items(), key=lambda x: x[1].weight, reverse=True)
                }
                for dom, arms in self.domains.items()
            }
