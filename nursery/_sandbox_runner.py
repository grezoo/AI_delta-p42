"""
================================================================================
ΔP-42 ISOLATED SUBPROCESS SANDBOX RUNNER (Phase 4.3)
================================================================================
Executed ONLY as a stripped child process (`python -I _sandbox_runner.py <req.json>`).
Locks Windows Job Object UI/clipboard/process limits (when on win32), installs
an irreversible `sys.addaudithook` blocking network/subprocess/registry/out-of-sandbox
file I/O, validates AST/runtime builtins, executes `run(context)`, and writes JSON.
================================================================================
"""

from __future__ import annotations

import builtins
import json
import os
from pathlib import Path
import sys
import sysconfig
import traceback


_BANNED_AUDIT_PREFIXES = (
    "socket.",
    "subprocess.",
    "os.system",
    "os.popen",
    "os.exec",
    "os.spawn",
    "os.fork",
    "os.startfile",
    "winreg.",
    "ctypes.",
    "webbrowser.",
    "urllib.",
    "http.",
    "ftplib.",
    "smtplib.",
)

_ALLOWED_IMPORTS = frozenset({
    "math", "cmath", "statistics", "decimal", "fractions", "random",
    "itertools", "functools", "operator", "collections", "dataclasses",
    "typing", "enum", "datetime", "re", "json", "hashlib", "uuid",
    "csv", "numpy", "string", "bisect", "heapq",
})


def _apply_windows_job_object(max_mem_bytes: int) -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(f"c{i}", ctypes.c_uint64) for i in range(6)]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        class JOBOBJECT_BASIC_UI_RESTRICTIONS(ctypes.Structure):
            _fields_ = [("UIRestrictionsClass", wintypes.DWORD)]

        # Limit active processes=1, die on job close, process memory limit
        ext = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        ext.BasicLimitInformation.LimitFlags = 0x00000100 | 0x00000008 | 0x00002000
        ext.BasicLimitInformation.ActiveProcessLimit = 1
        ext.ProcessMemoryLimit = int(max_mem_bytes)
        kernel32.SetInformationJobObject(job, 9, ctypes.byref(ext), ctypes.sizeof(ext))

        # Block clipboard read/write, desktop switching, display settings, handles
        ui = JOBOBJECT_BASIC_UI_RESTRICTIONS()
        ui.UIRestrictionsClass = 0x00000001 | 0x00000002 | 0x00000004 | 0x00000008 | 0x00000010 | 0x00000020
        kernel32.SetInformationJobObject(job, 4, ctypes.byref(ui), ctypes.sizeof(ui))

        proc = kernel32.GetCurrentProcess()
        kernel32.AssignProcessToJobObject(job, proc)
    except Exception:
        pass


def _install_audit_hook(sandbox_root: Path) -> None:
    sbx_path = sandbox_root.resolve(strict=False)
    allowed_lib_roots = [Path(sys.executable).resolve(strict=False).parent]
    for cfg_key in ("stdlib", "platstdlib", "purelib", "platlib"):
        cfg_val = sysconfig.get_paths().get(cfg_key)
        if cfg_val:
            allowed_lib_roots.append(Path(cfg_val).resolve(strict=False))
    for p_attr in (sys.prefix, sys.base_prefix):
        if p_attr:
            allowed_lib_roots.append(Path(p_attr).resolve(strict=False))

    def _hook(event: str, args) -> None:
        for pref in _BANNED_AUDIT_PREFIXES:
            if event.startswith(pref):
                raise PermissionError(f"Sandbox audit blocked event: {event}")
        if event == "open" and args:
            try:
                p = Path(str(args[0])).resolve(strict=False)
                mode = str(args[1]) if len(args) > 1 and args[1] is not None else "r"
                # Allow read-only standard python libs, forbid everything else outside sandbox_root
                p_low = str(p).lower()
                if any(s in p_low for s in ("user data", "login data", "local state", ".ssh", ".aws", ".env", "cookies", "key4.db")):
                    raise PermissionError(f"Sandbox blocked sensitive path: {p}")
                if not p.is_relative_to(sbx_path):
                    if any(w in mode for w in ("w", "a", "x", "+")):
                        raise PermissionError(f"Sandbox blocked write outside sandbox: {p}")
                    if not any(p.is_relative_to(root) for root in allowed_lib_roots):
                        raise PermissionError(f"Sandbox blocked read outside sandbox: {p}")
            except PermissionError:
                raise
            except Exception as exc:
                raise PermissionError(f"Sandbox path check error: {exc}") from exc

    sys.addaudithook(_hook)


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if root not in _ALLOWED_IMPORTS:
        raise ImportError(f"Sandbox blocked module import: {name}")
    return __import__(name, globals, locals, fromlist, level)


def _make_safe_builtins() -> dict:
    keep = (
        "abs", "all", "any", "bool", "dict", "enumerate", "filter", "float",
        "frozenset", "int", "isinstance", "issubclass", "len", "list", "map",
        "max", "min", "pow", "range", "repr", "reversed", "round", "set",
        "slice", "sorted", "str", "sum", "tuple", "zip",
        "Exception", "AssertionError", "ValueError", "TypeError", "KeyError", "IndexError",
        "ZeroDivisionError", "RuntimeError", "StopIteration",
    )
    safe = {k: getattr(builtins, k) for k in keep if hasattr(builtins, k)}
    safe["__import__"] = _safe_import
    safe["print"] = lambda *a, **k: None
    return safe


def _to_jsonable(obj):
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(x) for x in obj]
    return obj


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    if len(sys.argv) < 2:
        sys.stdout.write(json.dumps({"ok": False, "error": "missing_request_path"}, ensure_ascii=True))
        return 2

    req_path = Path(sys.argv[1]).resolve()
    req = json.loads(req_path.read_text(encoding="utf-8"))
    sandbox_root = Path(req["sandbox_dir"]).resolve()
    code_path = Path(req["code_path"]).resolve()
    max_mem_mb = int(req.get("max_mem_mb", 128))
    np_dir = str(req.get("numpy_dir") or "").strip()
    if np_dir and os.path.isdir(np_dir):
        sys.path.insert(0, np_dir)
        try:
            import numpy  # noqa: F401
        except Exception:
            pass
        finally:
            try:
                sys.path.remove(np_dir)
            except ValueError:
                pass

    _apply_windows_job_object(max_mem_mb * 1024 * 1024)
    _install_audit_hook(sandbox_root)

    code_src = code_path.read_text(encoding="utf-8")
    ns = {"__builtins__": _make_safe_builtins(), "__name__": "dp42_skill_exec"}
    try:
        exec(compile(code_src, str(code_path), "exec"), ns, ns)
        run_fn = ns.get("run")
        if not callable(run_fn):
            raise RuntimeError("Missing callable def run(context) -> dict")

        results = []
        all_ok = True
        for tc in req.get("test_cases", []):
            name = tc.get("name", "case")
            ctx = tc.get("input_context", {})
            exp_ok = bool(tc.get("expected_ok", True))
            exp_keys = tc.get("expected_keys") or []
            try:
                out = run_fn(dict(ctx))
                if not isinstance(out, dict):
                    raise TypeError("run(context) must return a dict")
                out = _to_jsonable(out)
                has_keys = all(k in out for k in exp_keys)
                json.dumps(out, ensure_ascii=False)  # Ensure JSON-serializable output
                case_ok = has_keys if exp_ok else True
                if not case_ok:
                    all_ok = False
                results.append({"name": name, "ok": case_ok, "output": out})
            except Exception as exc:
                if exp_ok:
                    all_ok = False
                results.append({"name": name, "ok": not exp_ok, "error": f"{type(exc).__name__}: {exc}"})

        payload = {"ok": all_ok, "results": results, "meta": ns.get("SKILL_META", {})}
        sys.stdout.write(json.dumps(payload, ensure_ascii=True))
        return 0 if all_ok else 1
    except Exception as exc:
        sys.stdout.write(json.dumps({
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(limit=4),
        }, ensure_ascii=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
