"""
================================================================================
ΔP-42 AUTONOMOUS PYTHON SKILL SYNTHESIZER (TDD + Self-Repair Loop, Phase 4.3)
================================================================================
Enables ΔP-42 to autonomously write reusable Python tools:
1. Synthesizes `SKILL_META` + `def run(context: dict) -> dict` offline using local GGUF
   or clean deterministic algorithmic templates when local LLM is absent.
2. Validates strictly via `SkillSandbox` (AST + DLP + isolated `python -I` subprocess).
3. Runs an up-to-3-iteration self-repair feedback loop on failing tests/syntax.
4. Registers passing skills into `SkillRegistry` (SHA-256 locked) or quarantines failures.
================================================================================
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from nursery.safety_guard import FinancialDLPFilter, SafetyGuard
from nursery.skill_registry import SkillRegistry
from nursery.skill_sandbox import SandboxReport, SkillSandbox, SkillTestCase


class SkillSynthesizer:
    """Test-driven autonomous Python skill writer & self-repair engine."""

    def __init__(
        self,
        registry: SkillRegistry,
        sandbox: Optional[SkillSandbox] = None,
        safety_guard: Optional[SafetyGuard] = None,
        cortex_generate_fn: Optional[Callable[[str], str]] = None,
        dev_advisor_bridge: Optional[Any] = None,
        max_repairs: int = 3,
        policy_hints_fn: Optional[Callable[[], str]] = None,
    ) -> None:
        self.registry = registry
        self.guard = safety_guard or SafetyGuard()
        self.sandbox = sandbox or SkillSandbox(safety_guard=self.guard)
        self.cortex_generate_fn = cortex_generate_fn
        self.dev_advisor = dev_advisor_bridge
        self.max_repairs = int(max(1, max_repairs))
        self.policy_hints_fn = policy_hints_fn

    @staticmethod
    def _extract_python_block(raw: str) -> str:
        text = (raw or "").strip()
        text = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()
        if "<think>" in text.lower() and "```" not in text:
            return ""
        m = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
        if m:
            return m.group(1).strip()
        text = re.sub(r"^```(?:python)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"```\s*$", "", text)
        return text.strip()

    @staticmethod
    def _sanitize_skill_id(goal: str) -> str:
        raw = re.sub(r"[^a-z0-9]+", "_", (goal or "custom_skill").lower()).strip("_")
        if not raw or not raw[0].isalpha():
            raw = "skill_" + (raw or "tool")
        raw = raw[:36].strip("_") or "skill_tool"
        if len(raw) < 3:
            raw = raw + "_fn"
        return raw

    def _deterministic_template(self, goal: str, skill_id: str) -> str:
        safe_goal = re.sub(r"[\"'\\\r\n]", " ", goal or "elemzes")[:100]
        return f'''import math
import statistics

SKILL_META = {{
    "name": "{skill_id}",
    "description": "Onallo szerszam: {safe_goal}",
    "triggers": ["{skill_id.replace('_', ' ')}", "{safe_goal.lower()[:32]}"],
}}

def run(context: dict) -> dict:
    nums = [float(x) for x in context.get("values", []) if isinstance(x, (int, float))]
    text = str(context.get("query", context.get("text", "")) or "")
    words = [w for w in text.split() if w]
    summary = {{
        "ok": True,
        "goal": "{safe_goal}",
        "word_count": len(words),
        "char_count": len(text),
    }}
    if nums:
        mean_v = statistics.mean(nums)
        std_v = statistics.pstdev(nums) if len(nums) > 1 else 0.0
        summary.update({{
            "count": len(nums),
            "mean": round(mean_v, 6),
            "std": round(std_v, 6),
            "min": min(nums),
            "max": max(nums),
            "energy": round(math.sqrt(sum(v * v for v in nums)), 6),
        }})
    return summary
'''

    def _generate_candidate(self, goal: str, skill_id: str, error_feedback: str = "", existing_code: str = "") -> str:
        prompt = (
            "FELADAT: Írj egy TÖMÖR (max 28 sor, rövid docstring nélkül!), futtatható Python készség-modult.\n"
            "SZIGORÚ SZABÁLYOK:\n"
            "- KIZÁRÓLAG ezek importálhatók: math, statistics, re, json, collections, itertools, numpy.\n"
            "- CSAK azt a modult importáld a fenti listából, amelyet a `run()` ténylegesen használ is (ne másolj be felesleges importokat!).\n"
            "- SZIGORÚAN TILOS bármilyen más modul vagy dinamikus builtin (TILOS: os, sys, ast, traceback, textwrap, pathlib, typing, socket, urllib, requests, httpx, matplotlib, pandas, scipy, PIL, eval, exec, compile, open, getattr, setattr, __import__; és még szöveges listákban/kommentekben se írd le a 'subprocess', 'user data', 'login data' szavakat!). Kód-/szintaxis-elemzéshez is tiszta `re` és sztring/sor-elemzést használj `ast`/`compile` nélkül!\n"
            "- Kötelező: `SKILL_META = {'name': ..., 'description': ...}` és `def run(context: dict) -> dict`.\n"
            "- FONTOS: A `run(context)` valóban dolgozza fel a `context` bemenetet (pl. `obs_a`, `obs_b`, `text`, `query`, `items`, `values`), és adjon vissza tartalmas, a feladathoz illő számított eredménykulcsokat az `'ok': True` mellett! Üres `{}` bemeneten is fusson le hiba nélkül.\n"
            "- CSAK egyetlen ```python ... ``` kódblokkot írj, magyarázat nélkül!\n"
            f"Cél: {goal}\nSkill ID: {skill_id}\n"
        )
        if self.policy_hints_fn is not None:
            try:
                p_hints = str(self.policy_hints_fn() or "").strip()
                if p_hints:
                    prompt += f"Korábban tanult saját szabályaid (tartsd be!): {p_hints[:320]}\n"
            except Exception:
                pass
        if existing_code:
            prompt += f"MEGLÉVŐ MODUL KÓDJA (Ezt bővítsd/javítsd, tartsd meg a működő részeket!):\n```python\n{existing_code[:900]}\n```\n"
        if error_feedback:
            prompt += f"Előző sandbox hiba (KÖTELEZŐ JAVÍTANI!): {error_feedback}\n"

        if (error_feedback or self.cortex_generate_fn is None or not getattr(self, "prefer_local_first", False)) and self.dev_advisor is not None and getattr(self.dev_advisor, "enable_external_apis", False):
            try:
                from tools.dev_advisor_bridge import AdvisorPurpose, AdvisorRequest

                resp = self.dev_advisor.ask(
                    AdvisorRequest(
                        purpose=AdvisorPurpose.SKILL_REVIEW,
                        topic=f"Python skill modul: {skill_id}",
                        question=prompt,
                        error_context=error_feedback,
                    )
                )
                raw_adv = (getattr(resp, "code_suggestion", "") or getattr(resp, "summary", "")) if resp else ""
                if raw_adv:
                    code = self._extract_python_block(raw_adv)
                    if "def run" in code:
                        return code
            except Exception:
                pass

        if self.cortex_generate_fn is not None:
            try:
                raw = self.cortex_generate_fn(prompt)
                code = self._extract_python_block(raw)
                if "def run" in code:
                    return code
            except Exception:
                pass
            return ""

        if self.dev_advisor is not None and getattr(self.dev_advisor, "enable_external_apis", False):
            return ""

        return self._deterministic_template(goal, skill_id)

    @staticmethod
    def _prune_unused_missing_import(code: str, error_sig: str) -> str:
        """If ModuleNotFoundError occurred on an unused import line, strip that dead import cleanly."""
        m_mod = re.search(r"No module named ['\"]([^'\"]+)['\"]", error_sig or "", re.IGNORECASE)
        if not m_mod:
            return ""
        mod = m_mod.group(1).split(".")[0].strip()
        if not mod:
            return ""
        lines = code.splitlines()
        kept: List[str] = []
        aliases: List[str] = [mod]
        removed = False
        for ln in lines:
            m_imp = re.match(rf"^\s*import\s+{re.escape(mod)}(?:\s+as\s+([A-Za-z_]\w*))?\s*$", ln)
            m_from = re.match(rf"^\s*from\s+{re.escape(mod)}(?:\.\S*)?\s+import\s+(.+)$", ln)
            if m_imp:
                if m_imp.group(1):
                    aliases.append(m_imp.group(1))
                removed = True
                continue
            if m_from:
                removed = True
                for part in m_from.group(1).split(","):
                    tok = part.strip().split(" as ")[-1].strip()
                    if tok:
                        aliases.append(tok)
                continue
            kept.append(ln)
        if not removed:
            return ""
        body = "\n".join(kept)
        if any(re.search(rf"\b{re.escape(a)}\b", body) for a in aliases if a):
            return ""
        return body + "\n"

    def synthesize_and_verify(
        self,
        goal: str,
        skill_id: Optional[str] = None,
        test_cases: Optional[List[SkillTestCase]] = None,
        candidate_code: Optional[str] = None,
        existing_code: str = "",
    ) -> Tuple[bool, str, SandboxReport]:
        """Synthesizes, tests in sandbox (with up to max_repairs self-repairs), and registers."""
        dlp = FinancialDLPFilter.scan(goal)
        if dlp:
            rep = SandboxReport(passed=False, violations=[dlp], error_signature="dlp_blocked_goal")
            return False, dlp, rep

        sid = self._sanitize_skill_id(skill_id or goal)
        if not self.guard.validate_skill_name(sid):
            sid = f"skill_{sid[:28]}"

        tcs = test_cases or [
            SkillTestCase(
                name="empty_context_resilience",
                input_context={},
                expected_keys=["ok"],
                expected_ok=True,
            ),
            SkillTestCase(
                name="domain_context_smoke",
                input_context={
                    "query": goal[:60],
                    "text": goal[:80],
                    "values": [1.0, 2.0, 3.0],
                    "obs_a": ["alpha", "beta"],
                    "obs_b": ["alpha", "gamma"],
                },
                expected_keys=["ok"],
                expected_ok=True,
            ),
        ]

        last_err = ""
        last_report = SandboxReport(passed=False, error_signature="not_run")
        code = candidate_code or ""
        explicit_candidate = candidate_code is not None

        for attempt in range(self.max_repairs):
            if attempt > 0 or not code:
                if attempt > 0 and code and "no module named" in last_err.lower():
                    pruned = self._prune_unused_missing_import(code, last_err)
                    if pruned:
                        code = pruned
                    elif explicit_candidate and self.cortex_generate_fn is None:
                        break
                    else:
                        code = self._generate_candidate(goal, sid, error_feedback=last_err, existing_code=existing_code)
                elif explicit_candidate and self.cortex_generate_fn is None:
                    break
                else:
                    code = self._generate_candidate(goal, sid, error_feedback=last_err, existing_code=existing_code)
            if not code:
                last_err = last_err or "generation_failed_no_boilerplate"
                last_report = SandboxReport(passed=False, error_signature=last_err)
                break
            rep = self.sandbox.verify_and_run(code, test_cases=tcs, include_robustness_probe=True)
            if rep.passed and test_cases is None and self.cortex_generate_fn is not None:
                if "Onallo szerszam:" in code and "statistics.pstdev" in code:
                    rep = SandboxReport(passed=False, error_signature="boilerplate_template_rejected")
                elif len(rep.test_results) >= 2 and rep.test_results[0].get("output") == rep.test_results[1].get("output"):
                    rep = SandboxReport(passed=False, error_signature="constant_stub_ignores_context")
            last_report = rep
            if rep.passed:
                ok_reg, reg_msg = self.registry.register_skill(
                    skill_id=sid,
                    code=code,
                    report=rep,
                    origin="autonomous_local",
                )
                return ok_reg, reg_msg, rep
            last_err = rep.error_signature or "; ".join(rep.violations)
            err_low = last_err.lower()
            severe_sec = any(k in err_low for k in ("dlp", "socket", "subprocess", "urllib", "ctypes", "shutil", "eval", "exec"))
            if severe_sec or ("policy_violation" in err_low and explicit_candidate):
                break

        if code:
            self.registry.quarantine_skill(sid, code, reason=last_err or "max_repairs_exhausted")
        return False, f"Készség karanténba helyezve ({last_err})", last_report
