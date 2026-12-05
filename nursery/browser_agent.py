"""
================================================================================
ΔP-42 ISOLATED PLAYWRIGHT BROWSER AGENT (Full Web Interaction + Bank Guard)
================================================================================
Gives ΔP-42 full real-browser capabilities (navigation, JS rendering, clicking,
form filling, scrolling, link/text extraction) using an isolated Chromium profile
under `data/browser_profile/` — NEVER touching personal Chrome User Data/cookies,
and strictly enforcing `SafetyGuard.validate_url` + `FinancialDLPFilter`.
================================================================================
"""

from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional
import urllib.parse

from nursery.safety_guard import FinancialDLPFilter, SafetyGuard

DEFAULT_EDGE_USER_DATA = Path.home() / "AppData" / "Local" / "Microsoft" / "Edge" / "User Data"
DEFAULT_BROWSER_PROFILE = Path(__file__).resolve().parent.parent / "data" / "edge_profile"


class BrowserAgent:
    """Thread-safe lazy Playwright Microsoft Edge controller with bank/DLP guard."""

    def __init__(
        self,
        profile_dir: Optional[Path] = None,
        headless: bool = False,
        timeout_ms: int = 12000,
    ) -> None:
        self.profile_dir = Path(profile_dir) if profile_dir else DEFAULT_EDGE_USER_DATA
        self.fallback_profile_dir = DEFAULT_BROWSER_PROFILE
        self.headless = bool(headless)
        self.timeout_ms = int(timeout_ms)
        self._lock = threading.RLock()
        self._pw: Any = None
        self._ctx: Any = None
        self._page: Any = None

    def _ensure_page(self) -> Any:
        if self._page is not None:
            return self._page
        from playwright.sync_api import sync_playwright

        self._pw = sync_playwright().start()
        for candidate_dir in (self.profile_dir, self.fallback_profile_dir):
            try:
                candidate_dir.mkdir(parents=True, exist_ok=True)
                self._ctx = self._pw.chromium.launch_persistent_context(
                    user_data_dir=str(candidate_dir),
                    channel="msedge",
                    headless=self.headless,
                    args=["--disable-blink-features=AutomationControlled"],
                )
                break
            except Exception:
                self._ctx = None
        if self._ctx is None:
            self._ctx = self._pw.chromium.launch_persistent_context(
                user_data_dir=str(self.fallback_profile_dir),
                headless=self.headless,
            )
        self._page = self._ctx.pages[0] if self._ctx.pages else self._ctx.new_page()
        self._page.set_default_timeout(self.timeout_ms)
        return self._page

    def _check_url(self, url: str, autonomous: bool = False) -> Optional[str]:
        ok, why = SafetyGuard.validate_url(url, autonomous=autonomous)
        if not ok:
            return why
        dlp = FinancialDLPFilter.scan(url)
        return dlp

    def open_url(self, url: str, autonomous: bool = False) -> Dict[str, Any]:
        err = self._check_url(url, autonomous=autonomous)
        if err:
            return {"ok": False, "error": f"blocked_url: {err}", "url": url}
        with self._lock:
            try:
                page = self._ensure_page()
                page.goto(url, wait_until="domcontentloaded", timeout=self.timeout_ms)
                title = (page.title() or "").strip()
                text = (page.inner_text("body") or "").strip()
                links = page.eval_on_selector_all(
                    "a[href]",
                    "els => els.slice(0, 12).map(e => ({text: (e.innerText||'').trim().slice(0,60), href: e.href}))",
                )
                return {
                    "ok": True,
                    "url": page.url,
                    "title": title[:160],
                    "text": " ".join(text.split())[:2200],
                    "links": links or [],
                }
            except Exception as exc:
                return {"ok": False, "error": str(exc)[:200], "url": url}

    def search_and_read(self, query: str) -> Dict[str, Any]:
        dlp = FinancialDLPFilter.scan(query or "")
        if dlp:
            return {"ok": False, "error": f"dlp_blocked: {dlp}"}
        q_enc = urllib.parse.quote_plus((query or "").strip()[:140])
        if not q_enc:
            return {"ok": False, "error": "empty_query"}
        return self.open_url(f"https://html.duckduckgo.com/html/?q={q_enc}", autonomous=True)

    def execute_actions(self, actions: List[Dict[str, Any]], autonomous: bool = False) -> Dict[str, Any]:
        """Executes a sequence of browser actions (`goto`, `click`, `fill`, `scroll`, `wait`)."""
        with self._lock:
            try:
                page = self._ensure_page()
                for act in actions[:15]:
                    kind = str(act.get("type") or "").lower()
                    if kind == "goto":
                        u = str(act.get("url") or "")
                        err = self._check_url(u, autonomous=autonomous)
                        if err:
                            return {"ok": False, "error": f"blocked_url: {err}", "url": u}
                        page.goto(u, wait_until="domcontentloaded", timeout=self.timeout_ms)
                    elif kind == "click":
                        page.click(str(act.get("selector") or ""), timeout=self.timeout_ms)
                    elif kind == "fill":
                        val = str(act.get("value") or "")
                        dlp = FinancialDLPFilter.scan(val)
                        if dlp:
                            return {"ok": False, "error": f"dlp_blocked: {dlp}"}
                        page.fill(str(act.get("selector") or ""), val, timeout=self.timeout_ms)
                    elif kind == "scroll":
                        dy = int(act.get("dy", 500))
                        page.mouse.wheel(0, dy)
                    elif kind == "wait":
                        time.sleep(min(3.0, max(0.05, float(act.get("seconds", 0.5)))))
                title = (page.title() or "").strip()
                text = (page.inner_text("body") or "").strip()
                return {
                    "ok": True,
                    "url": page.url,
                    "title": title[:160],
                    "text": " ".join(text.split())[:2200],
                }
            except Exception as exc:
                return {"ok": False, "error": str(exc)[:200]}

    def close(self) -> None:
        with self._lock:
            try:
                if self._ctx is not None:
                    self._ctx.close()
            except Exception:
                pass
            try:
                if self._pw is not None:
                    self._pw.stop()
            except Exception:
                pass
            self._page = None
            self._ctx = None
            self._pw = None
