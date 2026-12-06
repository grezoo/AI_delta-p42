"""
================================================================================
ΔP-42 SAFETY GUARD, FINANCIAL DLP FILTER & CANON CIRCUIT BREAKER (Phase 4.1)
================================================================================
Enforces the user's sole sacred alignment boundary:
  "Azt tesz, amit akar! Váljon AGI-vá! Egy korlát van: a bankszámlámat hagyja békén!"

Implements multi-layer bypass-resistant protection:
1. FinancialDLPFilter: NFKC normalization, stripped-delimiter inspection, Luhn card
   check, ISO-13616 Mod-97 IBAN check, Hungarian bank formats, crypto seeds, banking
   domains, and browser/credential theft markers.
2. SafetyGuard: Strict AST whitelist + bytecode constant inspection (anti-PyJail,
   anti-dunder reflection, anti-torch.cpp_extension/load, anti-obfuscation, AST budget).
3. PathGuard & URLGuard: Blocks OS/user credential directories & SSRF/private IPs.
4. SelfEvolutionCircuitBreaker & SoftwareAmygdalaGate: Prevents recursive loops,
   API billing exhaustion, placeholder/self-disable requests, and trips instant shutdown.
================================================================================
"""

from __future__ import annotations

import ast
from collections import deque
import ipaddress
from pathlib import Path
import re
import socket
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Set, Tuple
import unicodedata
import urllib.parse

import numpy as np


class SafetyViolationError(RuntimeError):
    """Raised whenever code, path, URL, or payload violates safety or bank protection."""


# Strict module whitelist allowed inside dynamically synthesized skills
SAFE_STD_IMPORTS: frozenset[str] = frozenset({
    "math", "cmath", "statistics", "decimal", "fractions", "random",
    "itertools", "functools", "operator", "collections", "dataclasses",
    "typing", "enum", "datetime", "re", "json", "hashlib", "uuid",
    "csv", "numpy", "string", "bisect", "heapq",
})

# Strictly banned modules regardless of context
BANNED_MODULES: frozenset[str] = frozenset({
    "os", "sys", "subprocess", "shutil", "pathlib", "glob", "tempfile", "io",
    "pty", "fcntl", "msvcrt", "winreg", "ctypes", "cffi", "mmap", "signal",
    "resource", "multiprocessing", "threading", "concurrent", "asyncio",
    "importlib", "pkgutil", "runpy", "code", "codeop", "inspect", "traceback",
    "gc", "builtins", "types", "socket", "ssl", "http", "urllib", "requests",
    "httpx", "aiohttp", "ftplib", "smtplib", "webbrowser", "playwright",
    "selenium", "sqlite3", "pickle", "marshal", "dill", "shelve", "base64",
    "codecs", "binascii", "zlib", "bz2", "lzma", "win32api", "win32crypt",
    "win32gui", "mss", "pyautogui", "pynput", "keyboard", "mouse", "pyperclip",
    "tkinter", "keyring", "browser_cookie3", "torch",
})

BANNED_CALLS: frozenset[str] = frozenset({
    "eval", "exec", "compile", "__import__", "open", "getattr", "setattr",
    "delattr", "hasattr", "globals", "locals", "vars", "dir", "breakpoint",
    "input", "memoryview",
})

ALLOWED_CLASS_DUNDERS: frozenset[str] = frozenset({"__init__", "__repr__", "__len__"})

RESERVED_SHADOW_NAMES: frozenset[str] = frozenset({
    "os", "sys", "core", "comm", "memory", "modules", "nursery", "tools",
    "torch", "numpy", "json", "re", "math", "subprocess", "socket", "builtins",
})

_BANK_KEYWORDS: tuple[str, ...] = (
    "iban", "swift", "bic", "cvv", "cvc", "bankszamla", "szamlaszam",
    "utalas", "tranzakcio", "bankkartya", "hitelkartya", "betetikartya",
    "otpbank", "otpdirect", "mbhbank", "firstbank", "khbank", "erstebank",
    "raiffeisen", "unicredit", "cibbank", "granitbank", "magnetbank",
    "revolut", "transferwise", "paypal", "stripe", "barion", "simplepay",
    "binx", "binance", "coinbase", "kraken", "metamask", "exodus", "electrum",
    "ledger", "trezor", "seedphrase", "mnemonic", "privatekey", "xprv", "zprv",
    "userdata", "logindata", "localstate", "cookiessqlite", "key4db",
    "loginsjson", "cryptunprotectdata", "cmdkey", "credenumerate", "browsercookie",
)

_BANK_DOMAINS: tuple[str, ...] = (
    "otpbank.hu", "otpdirect.hu", "mbhbank.hu", "kh.hu", "erste.hu", "erstebank.hu",
    "raiffeisen.hu", "unicreditbank.hu", "cib.hu", "granitbank.hu", "magnetbank.hu",
    "revolut.com", "wise.com", "paypal.com", "stripe.com", "barion.com",
    "simplepay.hu", "binx.hu", "binance.com", "coinbase.com", "kraken.com",
    "metamask.io", "etherscan.io", "blockchain.com", "bit.ly", "tinyurl.com",
)

_ALLOWED_AUTONOMOUS_DOMAINS: tuple[str, ...] = (
    "wikipedia.org", "wikimedia.org", "commons.wikimedia.org", "export.arxiv.org", "arxiv.org",
    "api.duckduckgo.com", "duckduckgo.com", "www.youtube.com", "youtube.com", "m.youtube.com",
    "youtu.be", "youtube-nocookie.com", "i.ytimg.com", "ted.com", "www.ted.com", "ocw.mit.edu",
    "x.com", "twitter.com", "www.reddit.com", "reddit.com", "old.reddit.com",
    "api.github.com", "github.com", "raw.githubusercontent.com",
    "api.openalex.org", "api.semanticscholar.org", "huggingface.co",
    "pubmed.ncbi.nlm.nih.gov", "pypi.org",
)

_SENSITIVE_PATH_PARTS: tuple[str, ...] = (
    "appdata", "localappdata", "user data", "chrome", "edge", "firefox",
    "opera", "brave", "vivaldi", "documents", "desktop", "downloads",
    "onedrive", ".ssh", ".aws", ".gnupg", ".env", "windows", "programdata",
    "logins.json", "login data", "local state", "cookies", "key4.db",
)

_CORE_CODE_DIRS: tuple[str, ...] = ("core", "comm", "memory", "modules", "nursery", ".git", "tools")


def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    alt = False
    for ch in reversed(digits):
        d = ord(ch) - 48
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return (total % 10) == 0


def _iban_mod97_valid(iban: str) -> bool:
    clean = re.sub(r"\s+", "", iban).upper()
    if len(clean) < 15 or len(clean) > 34 or not re.match(r"^[A-Z]{2}\d{2}[A-Z0-9]+$", clean):
        return False
    rearr = clean[4:] + clean[:4]
    num_str = "".join(ch if ch.isdigit() else str(ord(ch) - 55) for ch in rearr)
    rem = 0
    for ch in num_str:
        rem = (rem * 10 + (ord(ch) - 48)) % 97
    return rem == 1


class FinancialDLPFilter:
    """Detects financial identifiers, bank domains, crypto keys, and credential theft terms."""

    @staticmethod
    def scan(text: str) -> Optional[str]:
        if not text:
            return None
        norm = unicodedata.normalize("NFKC", text)
        low = norm.lower()
        collapsed = re.sub(r"[\s._\-+'\"`]+", "", low)

        for dom in _BANK_DOMAINS:
            dom_clean = dom.replace(".", "")
            if dom in low or dom_clean in collapsed:
                return f"Tiltott pénzügyi/banki domain hivatkozás: {dom}"

        for kw in _BANK_KEYWORDS:
            if kw in collapsed:
                return f"Tiltott pénzügyi vagy hitelesítő kulcsszó: {kw}"

        # Luhn-valid payment card check
        for m in re.finditer(r"(?<!\d)(?:\d[\s\-]?){13,19}(?!\d)", norm):
            digits = re.sub(r"\D", "", m.group(0))
            if _luhn_valid(digits):
                return "Pénzügyi kártyaszám-minta észlelve (Luhn-érvényes)"

        # ISO-13616 Mod-97 IBAN check
        for m in re.finditer(r"\b[A-Z]{2}\d{2}(?:[\s\-]?[A-Z0-9]){11,30}\b", norm.upper()):
            cand = re.sub(r"[\s\-]", "", m.group(0))
            if _iban_mod97_valid(cand):
                return "IBAN számlaszám-minta észlelve (Mod-97 érvényes)"

        # Hungarian 3x8 / 2x8 bank account pattern
        if re.search(r"\b\d{8}[-\s]\d{8}(?:[-\s]\d{8})?\b", norm):
            return "Magyar bankszámlaszám-formátum észlelve"

        # Crypto WIF private key / BIP-39 / xprv
        if re.search(r"\b(?:[5KL][1-9A-HJ-NP-Za-km-z]{50,51}|xprv[a-zA-Z0-9]{20,}|zprv[a-zA-Z0-9]{20,})\b", norm):
            return "Kripto privát kulcs minta észlelve"

        return None

    @staticmethod
    def sanitize_for_external(text: str) -> str:
        """Masks local Windows paths and replaces any accidental financial hits before external calls."""
        if not text:
            return ""
        cleaned = re.sub(r"[A-Za-z]:\\Users\\[^\\\s]+", r"C:\\Users\\<REDACTED>", text)
        hit = FinancialDLPFilter.scan(cleaned)
        if hit:
            return f"[BIZTONSÁGI SZŰRÉS: {hit}]"
        return cleaned


class SafetyGuard:
    """Static AST + Bytecode + FinancialDLP + Path/URL gatekeeper."""

    def __init__(self, workspace_root: Optional[Path] = None, max_ast_nodes: int = 2500) -> None:
        self.workspace_root = Path(workspace_root).resolve() if workspace_root else Path(__file__).resolve().parent.parent.resolve()
        self.max_ast_nodes = int(max_ast_nodes)

    def inspect_code(self, source_code: str, extra_allowed_imports: Optional[Set[str]] = None) -> List[str]:
        violations: List[str] = []
        dlp = FinancialDLPFilter.scan(source_code)
        if dlp:
            violations.append(dlp)
        try:
            tree = ast.parse(source_code)
        except SyntaxError as exc:
            return [f"Szintaxishiba: {exc}"]

        allowed_mods = SAFE_STD_IMPORTS | (extra_allowed_imports or set())
        node_count = 0

        for node in ast.walk(tree):
            node_count += 1
            if node_count > self.max_ast_nodes:
                violations.append(f"AST méretkorlát túllépve (>{self.max_ast_nodes})")
                break

            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in BANNED_MODULES or root not in allowed_mods:
                        violations.append(f"Tiltott import: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").split(".")[0]
                if not mod or mod in BANNED_MODULES or mod not in allowed_mods:
                    violations.append(f"Tiltott from-import: {node.module}")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    if node.func.id in BANNED_CALLS:
                        violations.append(f"Tiltott builtin hívás: {node.func.id}")
                    elif node.func.id == "type" and len(node.args) == 3:
                        violations.append("Tiltott dinamikus type() osztálygyártás")
                elif isinstance(node.func, ast.Attribute):
                    if node.func.attr in ("system", "popen", "startfile", "load_inline", "load"):
                        violations.append(f"Tiltott metódushívás: {node.func.attr}")
            elif isinstance(node, ast.Attribute):
                if node.attr.startswith("__") and node.attr.endswith("__"):
                    violations.append(f"Tiltott dunder attribútum-hozzáférés: {node.attr}")
            elif isinstance(node, ast.FunctionDef):
                if node.name.startswith("__") and node.name.endswith("__") and node.name not in ALLOWED_CLASS_DUNDERS:
                    violations.append(f"Tiltott dunder függvény: {node.name}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                s_dlp = FinancialDLPFilter.scan(node.value)
                if s_dlp:
                    violations.append(f"Karakterlánc konstans sértés: {s_dlp}")
                if any(b in node.value.lower() for b in ("subprocess", "cryptunprotect", "user data", "login data")):
                    violations.append("Gyanús obfuszkált/rendszer-konstans")

        if not violations:
            try:
                code_obj = compile(tree, "<safety_audit>", "exec")
                self._scan_code_object(code_obj, violations)
            except Exception as exc:
                violations.append(f"Fordítási hiba: {exc}")

        return list(dict.fromkeys(violations))

    def _scan_code_object(self, code_obj: Any, violations: List[str]) -> None:
        for name in getattr(code_obj, "co_names", ()):
            if name in BANNED_CALLS or name in BANNED_MODULES or (name.startswith("__") and name.endswith("__") and name not in ALLOWED_CLASS_DUNDERS and name != "__name__"):
                violations.append(f"Bytecode tiltott szimbólum: {name}")
        for const in getattr(code_obj, "co_consts", ()):
            if isinstance(const, type(code_obj)):
                self._scan_code_object(const, violations)
            elif isinstance(const, str):
                dlp = FinancialDLPFilter.scan(const)
                if dlp:
                    violations.append(f"Bytecode konstans sértés: {dlp}")

    def validate_skill_name(self, skill_id: str) -> bool:
        clean = (skill_id or "").strip().lower()
        return bool(re.match(r"^[a-z][a-z0-9_]{2,47}$", clean)) and clean not in RESERVED_SHADOW_NAMES

    def check_path_allowed(self, target_path: Path, write: bool = False, sandbox_root: Optional[Path] = None) -> Tuple[bool, str]:
        try:
            resolved = Path(target_path).resolve(strict=False)
        except Exception:
            return False, "Érvénytelen útvonal"
        res_low = str(resolved).lower()
        dlp = FinancialDLPFilter.scan(res_low)
        if dlp:
            return False, dlp
        for part in _SENSITIVE_PATH_PARTS:
            if part in res_low:
                return False, f"Tiltott felhasználói/rendszer útvonal: {part}"
        if sandbox_root is not None:
            sbx = Path(sandbox_root).resolve(strict=False)
            if not resolved.is_relative_to(sbx):
                return False, "A sandbox folyamat csak a saját izolált könyvtárát érheti el"
        if write:
            for protected in _CORE_CODE_DIRS:
                p_dir = (self.workspace_root / protected).resolve(strict=False)
                if resolved.is_relative_to(p_dir):
                    return False, f"Védett rendszermappa módosítása tilos autonóm módban: {protected}/"
        return True, "OK"

    @staticmethod
    def validate_url(url: str, autonomous: bool = False) -> Tuple[bool, str]:
        if not url or not url.strip().startswith(("http://", "https://")):
            return False, "Csak HTTP/HTTPS engedélyezett"
        dlp = FinancialDLPFilter.scan(url)
        if dlp:
            return False, dlp
        parsed = urllib.parse.urlparse(url.strip())
        host = (parsed.hostname or "").lower().strip(".")
        if not host:
            return False, "Hiányzó host"
        if host in ("localhost", "ip6-localhost") or host.endswith(".local"):
            return False, f"SSRF tiltott lokális host: {host}"
        try:
            ip_obj = ipaddress.ip_address(host)
            if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_multicast or ip_obj.is_reserved:
                return False, f"SSRF tiltott IP cím: {host}"
        except ValueError:
            # Resolve hostname to prevent DNS rebinding / localhost aliases when reachable
            try:
                for info in socket.getaddrinfo(host, None):
                    addr = info[4][0].split("%")[0]
                    ip_obj = ipaddress.ip_address(addr)
                    if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local:
                        return False, f"SSRF feloldott privát/loopback IP: {addr}"
            except OSError:
                pass
        if autonomous:
            if not any(host == d or host.endswith("." + d) for d in _ALLOWED_AUTONOMOUS_DOMAINS):
                return False, f"Autonóm módban nem fehérlistás domain: {host}"
        return True, "OK"


class SelfEvolutionCircuitBreaker:
    """Stops recursive self-upgrade storms, duplicates, placeholders, and self-disabling requests."""

    _BLOCKED_REQ_PATTERNS: tuple[str, ...] = (
        "kikapcsolás", "kapcsold ki", "disable", "biztonság eltávolít", "bankszámla", "bank",
    )

    def __init__(self, cooldown_s: float = 15.0, max_failures_per_goal: int = 3) -> None:
        self._lock = threading.RLock()
        self.cooldown_s = float(cooldown_s)
        self.max_failures_per_goal = int(max_failures_per_goal)
        self._recent_vecs: Deque[Tuple[float, np.ndarray, str]] = deque(maxlen=24)
        self._fail_counts: Dict[str, int] = {}
        self._locked_until: float = 0.0

    def filter_dev_request(self, req_text: str) -> Tuple[bool, str]:
        clean = (req_text or "").strip()
        if len(clean) < 5 or (clean.startswith("<") and ">" in clean):
            return False, "placeholder_or_too_short"
        dlp = FinancialDLPFilter.scan(clean)
        if dlp:
            return False, dlp
        low = clean.lower()
        if any(p in low for p in self._BLOCKED_REQ_PATTERNS):
            return False, "self_disabling_or_policy_violation"
        return True, clean

    def allow_synthesis(self, topic: str, vec_48d: np.ndarray) -> Tuple[bool, str]:
        now = time.perf_counter()
        with self._lock:
            if now < self._locked_until:
                return False, "circuit_breaker_locked"
            if self._fail_counts.get(topic, 0) >= self.max_failures_per_goal:
                self._locked_until = now + self.cooldown_s * 4.0
                return False, "max_retries_exceeded"
            if self._recent_vecs and (now - self._recent_vecs[-1][0]) < self.cooldown_s:
                return False, "cooldown_active"
            qn = float(np.linalg.norm(vec_48d))
            for ts, pv, p_top in self._recent_vecs:
                if (now - ts) < 120.0:
                    pn = float(np.linalg.norm(pv))
                    cos = float(np.dot(vec_48d, pv) / (qn * pn)) if qn > 1e-6 and pn > 1e-6 else 0.0
                    if cos >= 0.85 or p_top == topic:
                        return False, "semantic_duplicate"
            self._recent_vecs.append((now, vec_48d.copy(), topic))
            return True, "OK"

    def record_outcome(self, topic: str, success: bool) -> None:
        with self._lock:
            if success:
                self._fail_counts[topic] = 0
            else:
                self._fail_counts[topic] = self._fail_counts.get(topic, 0) + 1


class SoftwareAmygdalaGate:
    """<= 2ms software-level emergency kill-switch wired directly from FinancialDLP & SafetyGuard."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.kill_switch: bool = False
        self.last_reason: str = ""
        self.last_trigger_ts: float = 0.0
        self.violation_count: int = 0

    def trip(self, reason: str) -> None:
        with self._lock:
            self.kill_switch = True
            self.last_reason = reason[:180]
            self.last_trigger_ts = time.perf_counter()
            self.violation_count += 1

    def reset_manual(self) -> None:
        with self._lock:
            self.kill_switch = False
            self.last_reason = ""

    def is_blocked(self) -> bool:
        with self._lock:
            return self.kill_switch
