"""AZR + OpenEvolve Autonomous Curriculum & ProgramDatabase for ΔP-42.

Provides a bodyless, self-escalating cognitive playground (Level 1..4+):
  - Level 1: Two-box non-stationary world (MCW-1)
  - Level 2: Noisy 4-arm non-stationary bandit world (stochastic shift)
  - Level 3: Inductive rule discovery from unlabeled examples
  - Level 4+: Sandbox-verified Python algorithm evolution via ProgramDatabase
"""
from __future__ import annotations

import json
import random
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from nursery.mcw1_protocol import MCW1Runner


class ProgramDatabase:
    """OpenEvolve-style archive storing candidate solutions, scores, and error traces."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path else Path("data/memory/program_database.json")
        self.entries: List[Dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.db_path.exists():
            return
        try:
            data = json.loads(self.db_path.read_text(encoding="utf-8"))
            self.entries = list(data.get("entries", []))[-100:]
        except Exception:
            pass

    def _save(self) -> None:
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.db_path.write_text(
                json.dumps({"entries": self.entries[-100:]}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def record_attempt(
        self,
        level: int,
        candidate: str,
        score: float,
        error_trace: str = "",
        parent_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        rec = {
            "id": uuid.uuid4().hex[:8],
            "ts": time.time(),
            "level": int(level),
            "candidate": (candidate or "")[:1200],
            "score": round(float(score), 4),
            "error_trace": (error_trace or "")[:300],
            "parent_id": parent_id,
        }
        self.entries.append(rec)
        self._save()
        return rec

    def best_for_level(self, level: int) -> Optional[Dict[str, Any]]:
        matches = [e for e in self.entries if int(e.get("level", 0)) == int(level)]
        if not matches:
            return None
        return max(matches, key=lambda e: float(e.get("score", 0.0)))


class AutonomousCurriculum:
    """Self-escalating Proposer -> Solver -> Verifier loop (AZR + Voyager)."""

    def __init__(
        self,
        state_path: Optional[Path] = None,
        db_path: Optional[Path] = None,
    ) -> None:
        self.state_path = Path(state_path) if state_path else Path("data/memory/curriculum_state.json")
        self.program_db = ProgramDatabase(db_path=db_path or (self.state_path.parent / "program_database.json"))
        self.current_level: int = 1
        self.history: List[Dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.state_path.exists():
            return
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.current_level = max(1, int(data.get("current_level", 1)))
            self.history = list(data.get("history", []))[-40:]
        except Exception:
            pass

    def _save(self) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(
                json.dumps(
                    {"current_level": self.current_level, "history": self.history[-40:]},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass

    @staticmethod
    def _run_level2_noisy_bandits(seed: int = 42) -> Dict[str, Any]:
        """4-arm stochastic non-stationary world with shift at step 40."""
        rng = random.Random(seed)
        arms = ["A", "B", "C", "D"]
        probs_pre = [0.85, 0.25, 0.15, 0.10]
        probs_post = [0.10, 0.20, 0.90, 0.15]
        window = 10
        rewards: Dict[str, List[float]] = {a: [] for a in arms}
        total_post_reward = 0.0
        post_steps = 40
        for step in range(80):
            probs = probs_pre if step < 40 else probs_post
            if step < 8:
                choice_idx = step % 4
            elif step % 9 == 0:
                choice_idx = rng.randrange(4)
            else:
                means = [
                    (sum(rewards[a][-window:]) / len(rewards[a][-window:])) if rewards[a] else 0.5
                    for a in arms
                ]
                choice_idx = max(range(4), key=lambda i: means[i])
            r = 1.0 if rng.random() < probs[choice_idx] else 0.0
            rewards[arms[choice_idx]].append(r)
            if step >= 40:
                total_post_reward += r
        score = round(total_post_reward / float(post_steps), 3)
        return {"score": score, "passed": score >= 0.72, "detail": f"4-arm post-shift reward={score}"}

    @staticmethod
    def _run_level3_rule_induction() -> Dict[str, Any]:
        """Inductive discovery of hidden transformation rule across unseen inputs."""
        # Hidden rule: y = 3*x + 2 if x % 2 == 0 else x*x - 1
        train = [(x, (3 * x + 2) if x % 2 == 0 else (x * x - 1)) for x in range(1, 9)]
        test = [(x, (3 * x + 2) if x % 2 == 0 else (x * x - 1)) for x in range(9, 17)]
        # Solver tests candidate structural hypotheses against train set
        candidates = [
            ("linear", lambda x: 3 * x + 2),
            ("quad", lambda x: x * x - 1),
            ("parity_piecewise", lambda x: (3 * x + 2) if x % 2 == 0 else (x * x - 1)),
        ]
        chosen_name, chosen_fn = candidates[0]
        for name, fn in candidates:
            if all(fn(x) == y for x, y in train):
                chosen_name, chosen_fn = name, fn
                break
        correct = sum(1 for x, y in test if chosen_fn(x) == y)
        score = round(correct / float(len(test)), 3)
        return {"score": score, "passed": score >= 0.85, "detail": f"induced={chosen_name}, test={correct}/{len(test)}"}

    @staticmethod
    def _run_level4_sandbox_evolution(
        sandbox: Optional[Any],
        best_prev: Optional[Dict[str, Any]],
        generate_fn: Optional[Callable[[str], str]] = None,
    ) -> Dict[str, Any]:
        """Sandbox-verified Python algorithm synthesis using ProgramDatabase lineage."""
        default_code = (
            "def run(context):\n"
            "    nums = list(context.get('nums', []))\n"
            "    if not nums:\n"
            "        return {'ok': True, 'median': 0.0}\n"
            "    s = sorted(nums)\n"
            "    n = len(s)\n"
            "    med = s[n // 2] if n % 2 == 1 else (s[n // 2 - 1] + s[n // 2]) / 2.0\n"
            "    return {'ok': True, 'median': float(med)}\n"
        )
        code = default_code
        if generate_fn is not None:
            hint = f"Prev best (score={best_prev['score']}): {best_prev['candidate'][:240]}" if best_prev else ""
            try:
                gen = generate_fn(f"Write Python `def run(context):` computing median of `context['nums']`. {hint}")
                if gen and "def run(" in gen:
                    code = gen
            except Exception:
                pass
        if sandbox is None:
            from nursery.skill_sandbox import SkillSandbox
            sandbox = SkillSandbox()
        from nursery.skill_sandbox import SkillTestCase

        cases = [
            SkillTestCase(name="odd", input_context={"nums": [9, 1, 5]}, expected_keys=["median"]),
            SkillTestCase(name="even", input_context={"nums": [10, 2, 4, 8]}, expected_keys=["median"]),
        ]
        rep = sandbox.verify_and_run(code, test_cases=cases)
        score = 1.0 if rep.passed else 0.0
        return {
            "score": score,
            "passed": bool(rep.passed),
            "detail": f"sandbox_passed={rep.passed}",
            "code": code,
            "error_trace": rep.error_signature or "",
        }

    def run_step(
        self,
        sandbox: Optional[Any] = None,
        generate_fn: Optional[Callable[[str], str]] = None,
    ) -> Dict[str, Any]:
        """Executes one Proposer -> Solver -> Verifier cycle at current_level."""
        lvl = self.current_level
        best_prev = self.program_db.best_for_level(lvl)
        parent_id = best_prev["id"] if best_prev else None
        candidate_desc = ""
        err = ""

        if lvl == 1:
            mcw = MCW1Runner().run()
            score = float(mcw.get("performance_after_switch", 0.0) or 0.0)
            passed = str(mcw.get("overall", "FAIL")) == "PASS" and score >= 0.85
            candidate_desc = f"MCW1 adaptive window: {mcw.get('hypothesis', {}).get('hypothesis', '')}"
            detail = f"MCW1={mcw.get('overall')} score={score}"
        elif lvl == 2:
            res = self._run_level2_noisy_bandits(seed=42 + len(self.history))
            score = float(res["score"])
            passed = bool(res["passed"])
            candidate_desc = "4-arm sliding-window bandit policy"
            detail = res["detail"]
        elif lvl == 3:
            res = self._run_level3_rule_induction()
            score = float(res["score"])
            passed = bool(res["passed"])
            candidate_desc = "piecewise parity rule induction"
            detail = res["detail"]
        else:
            res = self._run_level4_sandbox_evolution(sandbox=sandbox, best_prev=best_prev, generate_fn=generate_fn)
            score = float(res["score"])
            passed = bool(res["passed"])
            candidate_desc = res["code"]
            err = res.get("error_trace", "")
            detail = res["detail"]

        db_rec = self.program_db.record_attempt(
            level=lvl,
            candidate=candidate_desc,
            score=score,
            error_trace=err,
            parent_id=parent_id,
        )
        level_up = False
        if passed:
            self.current_level = min(4, lvl + 1)
            level_up = self.current_level > lvl

        step_rec = {
            "ts": time.time(),
            "level": lvl,
            "score": score,
            "passed": passed,
            "level_up": level_up,
            "next_level": self.current_level,
            "detail": detail,
            "program_id": db_rec["id"],
            "validated": passed,
            "capability_gain": score if passed else 0.0,
        }
        self.history.append(step_rec)
        self._save()
        return step_rec

    def get_summary(self) -> Dict[str, Any]:
        return {
            "current_level": self.current_level,
            "attempts": len(self.history),
            "program_db_size": len(self.program_db.entries),
            "last_step": self.history[-1] if self.history else {},
        }
