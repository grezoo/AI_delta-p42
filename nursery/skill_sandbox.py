"""
================================================================================
ΔP-42 ISOLATED PYTHON SKILL SANDBOX (Phase 4.3)
================================================================================
Runs self-synthesized and registered skills strictly out-of-process:
1. Static AST + Bytecode + FinancialDLPFilter gate via `SafetyGuard`
2. Stripped environment (`python -I`, no API keys, no GPU `CUDA_VISIBLE_DEVICES=""`)
3. Isolated temporary working directory + Win32 Job Object + `sys.addaudithook`
4. Hard wall-clock timeout + robustness smoke test before SkillRegistry admission.
================================================================================
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional

from nursery.safety_guard import FinancialDLPFilter, SafetyGuard

RUNNER_PATH = Path(__file__).resolve().parent / "_sandbox_runner.py"


@dataclass
class SkillTestCase:
    name: str
    input_context: Dict[str, Any] = field(default_factory=dict)
    expected_keys: Optional[List[str]] = None
    expected_ok: bool = True


@dataclass
class SandboxReport:
    passed: bool
    violations: List[str] = field(default_factory=list)
    test_results: List[Dict[str, Any]] = field(default_factory=list)
    duration_ms: float = 0.0
    error_signature: str = ""
    stdout: str = ""
    stderr: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)


class SkillSandbox:
    """Hardened out-of-process sandbox for verifying and executing ΔP-42 Python skills."""

    def __init__(
        self,
        safety_guard: Optional[SafetyGuard] = None,
        timeout_s: float = 5.0,
        max_mem_mb: int = 128,
    ) -> None:
        self.guard = safety_guard or SafetyGuard()
        self.timeout_s = float(max(0.5, timeout_s))
        self.max_mem_mb = int(max(32, max_mem_mb))

    def _clean_env(self, sandbox_dir: Path) -> Dict[str, str]:
        py_dir = str(Path(sys.executable).resolve().parent)
        sys_root = os.environ.get("SystemRoot", r"C:\Windows")
        return {
            "PATH": f"{py_dir};{sys_root}\\System32",
            "SystemRoot": sys_root,
            "TEMP": str(sandbox_dir),
            "TMP": str(sandbox_dir),
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONNOUSERSITE": "1",
        }

    def verify_and_run(
        self,
        code: str,
        test_cases: Optional[List[SkillTestCase]] = None,
        include_robustness_probe: bool = True,
    ) -> SandboxReport:
        t0 = time.perf_counter()
        violations = self.guard.inspect_code(code)
        if violations:
            is_syntax = violations[0].startswith("Szintaxishiba")
            prefix = "syntax_error" if is_syntax else "policy_violation"
            return SandboxReport(
                passed=False,
                violations=violations,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error_signature=f"{prefix}: {violations[0][:100]}",
            )

        cases = list(test_cases or [SkillTestCase(name="smoke", input_context={"query": "test"})])
        if include_robustness_probe:
            cases.append(SkillTestCase(name="robust_empty_ctx", input_context={}, expected_ok=True))

        with tempfile.TemporaryDirectory(prefix="dp42_sbx_") as tmp_dir:
            sbx_dir = Path(tmp_dir).resolve()
            code_path = sbx_dir / "skill_impl.py"
            req_path = sbx_dir / "sandbox_req.json"
            numpy_dir = ""
            if "numpy" in code:
                try:
                    import importlib.util

                    spec = importlib.util.find_spec("numpy")
                    if spec and spec.origin:
                        numpy_dir = str(Path(spec.origin).resolve().parent.parent)
                except Exception:
                    numpy_dir = ""
            code_path.write_text(code, encoding="utf-8")
            req_path.write_text(
                json.dumps(
                    {
                        "sandbox_dir": str(sbx_dir),
                        "code_path": str(code_path),
                        "max_mem_mb": self.max_mem_mb,
                        "numpy_dir": numpy_dir,
                        "test_cases": [asdict(tc) for tc in cases],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            try:
                proc = subprocess.run(
                    [sys.executable, "-I", str(RUNNER_PATH), str(req_path)],
                    cwd=str(sbx_dir),
                    env=self._clean_env(sbx_dir),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.timeout_s,
                )
            except subprocess.TimeoutExpired:
                return SandboxReport(
                    passed=False,
                    violations=["Sandbox timeout túllépés"],
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    error_signature="sandbox_timeout",
                )
            except Exception as exc:
                return SandboxReport(
                    passed=False,
                    violations=[f"Sandbox indítási hiba: {exc}"],
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    error_signature=f"sandbox_launch_error: {exc}",
                )

            dur = round((time.perf_counter() - t0) * 1000.0, 2)
            out_raw = (proc.stdout or "")[:8192]
            err_raw = (proc.stderr or "")[:4096]
            try:
                parsed = json.loads(out_raw) if out_raw.strip() else {}
            except Exception:
                parsed = {}

            # Ensure sandbox output cannot exfiltrate sensitive keywords
            if FinancialDLPFilter.scan(out_raw):
                return SandboxReport(
                    passed=False,
                    violations=["Pénzügyi DLP találat a sandbox kimenetben"],
                    duration_ms=dur,
                    error_signature="dlp_output_blocked",
                )

            ok = bool(proc.returncode == 0 and parsed.get("ok"))
            err_sig = parsed.get("error", "")
            if not err_sig and not ok:
                failed = [r for r in parsed.get("results", []) if not r.get("ok")]
                if failed:
                    err_sig = failed[0].get("error", "test_case_failed")
                else:
                    err_sig = err_raw.splitlines()[-1][:120] if err_raw else f"exit_{proc.returncode}"

            return SandboxReport(
                passed=ok,
                violations=[] if ok else [err_sig or "sandbox_execution_failed"],
                test_results=parsed.get("results", []),
                duration_ms=dur,
                error_signature=err_sig[:160],
                stdout=out_raw[:1024],
                stderr=err_raw[:1024],
                meta=parsed.get("meta", {}) if isinstance(parsed.get("meta"), dict) else {},
            )

    def execute_isolated(self, code_path: Path, context: Dict[str, Any]) -> Dict[str, Any]:
        """Executes an already-registered skill inside an isolated OS sandbox for a live context."""
        if not code_path.exists():
            return {"ok": False, "error": "skill_file_missing"}
        code = code_path.read_text(encoding="utf-8")
        rep = self.verify_and_run(
            code,
            test_cases=[SkillTestCase(name="live", input_context=context, expected_ok=True)],
            include_robustness_probe=False,
        )
        if not rep.passed or not rep.test_results:
            return {"ok": False, "error": rep.error_signature or "execution_failed"}
        res0 = rep.test_results[0]
        if not res0.get("ok"):
            return {"ok": False, "error": res0.get("error", "case_failed")}
        out = res0.get("output", {})
        if isinstance(out, dict):
            out.setdefault("ok", True)
            return out
        return {"ok": True, "result": out}
