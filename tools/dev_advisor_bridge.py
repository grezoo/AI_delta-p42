"""
================================================================================
ΔP-42 DEV-ONLY EXTERNAL ADVISOR BRIDGE (Gemini / Groq / Grok / Antigravity)
================================================================================
Strictly implements User Alignment:
- External APIs (Gemini, Groq, Grok/xAI) and IDE bridge are permitted ONLY for
  development, learning, debugging, and skill review (`AdvisorPurpose`).
- `enable_external_apis` defaults to `False`: ΔP-42 runtime NEVER depends on
  external cloud models (`SovereignBrain` operates 100% autonomously offline).
- Protects user credentials & banking secrets via `FinancialDLPFilter.sanitize_for_external`,
  respects sliding-window billing caps (15 calls/hour), and logs requests cleanly
  to `.ai_bridge/p42_dev_requests.jsonl` via `ProgrammerBridgeAdvisor`.
================================================================================
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Deque, Dict, List, Optional
import urllib.error
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_PATH = PROJECT_ROOT / "data" / "memory" / "dev_advisor_cache.json"
DEFAULT_BRIDGE_LOG = PROJECT_ROOT / ".ai_bridge" / "p42_dev_requests.jsonl"


class AdvisorPurpose(str, Enum):
    DEV_HELP = "dev_help"
    LEARNING = "learning"
    SELF_UPGRADE = "self_upgrade"
    SKILL_REVIEW = "skill_review"


@dataclass
class AdvisorRequest:
    purpose: AdvisorPurpose
    topic: str
    question: str
    error_context: str = ""
    preferred_advisor: str = "auto"


@dataclass
class AdvisorResponse:
    ok: bool
    provider: str
    purpose: str
    summary: str
    code_suggestion: str = ""
    cached: bool = False
    error: str = ""


class KeyResolver:
    """Reads API keys strictly from process env or local/sibling .env for allowed AI keys only."""

    _ALLOWED_AI_KEYS: frozenset[str] = frozenset({
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GROQ_API_KEY",
        "XAI_API_KEY",
        "GROK_API_KEY",
    })

    @staticmethod
    def _scan_env_file(env_file: Path, names: tuple[str, ...]) -> Optional[str]:
        if not env_file.exists():
            return None
        try:
            for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                k_clean = k.strip()
                if k_clean in names and k_clean in KeyResolver._ALLOWED_AI_KEYS and v.strip():
                    return v.strip().strip("\"'")
        except Exception:
            pass
        return None

    @staticmethod
    def resolve(names: tuple[str, ...]) -> Optional[str]:
        for k in names:
            if k in KeyResolver._ALLOWED_AI_KEYS:
                val = os.environ.get(k, "").strip()
                if val:
                    return val

        candidates: List[Path] = [PROJECT_ROOT / ".env", PROJECT_ROOT.parent / ".env"]
        try:
            for sib in sorted(PROJECT_ROOT.parent.iterdir()):
                if sib.is_dir() and not sib.name.startswith("."):
                    candidates.append(sib / ".env")
        except Exception:
            pass

        for env_file in candidates:
            found = KeyResolver._scan_env_file(env_file, names)
            if found:
                return found
        return None


def _post_json(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout_s: float = 12.0) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    merged_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "DeltaP42-DevAdvisor/2.0",
        **headers,
    }
    req = urllib.request.Request(url, data=body, headers=merged_headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read(262_144).decode("utf-8"))


class GeminiAdvisor:
    name = "gemini"

    def __init__(self, model: str = "gemini-3.5-flash") -> None:
        self.model = model

    def is_available(self) -> bool:
        return bool(KeyResolver.resolve(("GEMINI_API_KEY", "GOOGLE_API_KEY")))

    def ask(self, prompt: str, timeout_s: float = 18.0) -> AdvisorResponse:
        key = KeyResolver.resolve(("GEMINI_API_KEY", "GOOGLE_API_KEY"))
        if not key:
            return AdvisorResponse(ok=False, provider=self.name, purpose="learning", summary="", error="no_api_key")
        last_err = ""
        for mdl in (self.model, "gemini-3.5-flash-lite", "gemini-flash-latest"):
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent"
            gen_cfg: Dict[str, Any] = {"maxOutputTokens": 2048, "temperature": 0.2}
            if "3.5" in mdl or "2.5" in mdl:
                gen_cfg["thinkingConfig"] = {"thinkingBudget": 512}
            try:
                data = _post_json(
                    url,
                    {
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": gen_cfg,
                    },
                    headers={"x-goog-api-key": key},
                    timeout_s=timeout_s,
                )
                cands = data.get("candidates", [])
                txt = cands[0]["content"]["parts"][0]["text"] if cands else ""
                if txt:
                    return AdvisorResponse(ok=True, provider=self.name, purpose="learning", summary=txt[:3600])
            except Exception as exc:
                last_err = str(exc)[:140]
        return AdvisorResponse(ok=False, provider=self.name, purpose="learning", summary="", error=last_err or "empty_response")


class GroqAdvisor:
    name = "groq"

    def __init__(self, model: str = "openai/gpt-oss-120b") -> None:
        self.model = model

    def is_available(self) -> bool:
        return bool(KeyResolver.resolve(("GROQ_API_KEY",)))

    def ask(self, prompt: str, timeout_s: float = 12.0) -> AdvisorResponse:
        key = KeyResolver.resolve(("GROQ_API_KEY",))
        if not key:
            return AdvisorResponse(ok=False, provider=self.name, purpose="learning", summary="", error="no_api_key")
        last_err = ""
        for mdl in (self.model, "qwen/qwen3.8-27b", "openai/gpt-oss-20b"):
            try:
                data = _post_json(
                    "https://api.groq.com/openai/v1/chat/completions",
                    {
                        "model": mdl,
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 2500,
                        "temperature": 0.2,
                    },
                    headers={"Authorization": f"Bearer {key}"},
                    timeout_s=timeout_s,
                )
                msg = data["choices"][0]["message"]
                txt = (msg.get("content") or "").strip()
                if txt and not txt.startswith(("We need to solve", "Let's solve")):
                    return AdvisorResponse(ok=True, provider=self.name, purpose="learning", summary=txt[:3600])
            except Exception as exc:
                last_err = str(exc)[:140]
        return AdvisorResponse(ok=False, provider=self.name, purpose="learning", summary="", error=last_err or "empty_response")


class GrokAdvisor:
    name = "grok"

    def __init__(self, model: str = "grok-2-latest") -> None:
        self.model = model

    def is_available(self) -> bool:
        return bool(KeyResolver.resolve(("XAI_API_KEY", "GROK_API_KEY")))

    def ask(self, prompt: str, timeout_s: float = 8.0) -> AdvisorResponse:
        key = KeyResolver.resolve(("XAI_API_KEY", "GROK_API_KEY"))
        if not key:
            return AdvisorResponse(ok=False, provider=self.name, purpose="learning", summary="", error="no_api_key")
        try:
            data = _post_json(
                "https://api.x.ai/v1/chat/completions",
                {
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 600,
                    "temperature": 0.2,
                },
                headers={"Authorization": f"Bearer {key}"},
                timeout_s=timeout_s,
            )
            txt = data["choices"][0]["message"]["content"]
            return AdvisorResponse(ok=bool(txt), provider=self.name, purpose="learning", summary=txt[:1600])
        except Exception as exc:
            return AdvisorResponse(ok=False, provider=self.name, purpose="learning", summary="", error=str(exc)[:140])


class ProgrammerBridgeAdvisor:
    """Offline development & learning queue connecting ΔP-42 directly to Antigravity."""

    name = "antigravity_bridge"

    def __init__(self, bridge_log: Path = DEFAULT_BRIDGE_LOG) -> None:
        self.bridge_log = Path(bridge_log)

    def is_available(self) -> bool:
        return True

    def ask(self, req: AdvisorRequest) -> AdvisorResponse:
        try:
            from nursery.safety_guard import FinancialDLPFilter

            self.bridge_log.parent.mkdir(parents=True, exist_ok=True)
            entry = {
                "ts": time.time(),
                "purpose": req.purpose.value,
                "request": FinancialDLPFilter.sanitize_for_external(req.topic),
                "question": FinancialDLPFilter.sanitize_for_external(req.question[:240]),
                "goal": "LEARNING" if req.purpose == AdvisorPurpose.LEARNING else "DEV_UPGRADE",
            }
            with open(self.bridge_log, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            return AdvisorResponse(
                ok=True,
                provider=self.name,
                purpose=req.purpose.value,
                summary=f"Fejlesztési/tanulási kérés továbbítva a programozó felé: {entry['request']}",
            )
        except Exception as exc:
            return AdvisorResponse(ok=False, provider=self.name, purpose=req.purpose.value, summary="", error=str(exc))


class DevAdvisorBridge:
    """Routes dev/learning-only advisor queries with strict DLP, rate caps, and offline fallback."""

    def __init__(
        self,
        enable_external_apis: bool = False,
        max_calls_per_hour: int = 15,
        cache_path: Path = DEFAULT_CACHE_PATH,
        bridge_log: Path = DEFAULT_BRIDGE_LOG,
    ) -> None:
        self.enable_external_apis = bool(enable_external_apis)
        self.max_calls_per_hour = int(max(1, max_calls_per_hour))
        self.cache_path = Path(cache_path)
        self._lock = threading.RLock()
        self._call_times: Deque[float] = deque(maxlen=64)
        self._cache: Dict[str, Dict[str, Any]] = {}
        self.gemini = GeminiAdvisor()
        self.groq = GroqAdvisor()
        self.grok = GrokAdvisor()
        self.programmer = ProgrammerBridgeAdvisor(bridge_log=bridge_log)
        self._load_cache()

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
            self._cache = {
                k: v for k, v in raw.items()
                if isinstance(v, dict)
                and len(str(v.get("summary", ""))) >= 60
                and not str(v.get("summary", "")).startswith(("We need to solve", "Let's solve"))
            }
        except Exception:
            self._cache = {}

    def _save_cache(self) -> None:
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tid = threading.get_ident()
            tmp = self.cache_path.with_name(f".{self.cache_path.name}.{tid}.tmp")
            tmp.write_text(json.dumps(self._cache, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.cache_path)
        except Exception:
            pass

    def _within_rate_limit(self) -> bool:
        now = time.time()
        with self._lock:
            while self._call_times and (now - self._call_times[0]) > 3600.0:
                self._call_times.popleft()
            if len(self._call_times) >= self.max_calls_per_hour:
                return False
            self._call_times.append(now)
            return True

    def ask(self, req: AdvisorRequest) -> AdvisorResponse:
        if not isinstance(req.purpose, AdvisorPurpose):
            return AdvisorResponse(
                ok=False,
                provider="blocked",
                purpose=str(req.purpose),
                summary="",
                error="External advisors strictly restricted to DEV_HELP / LEARNING / SELF_UPGRADE / SKILL_REVIEW",
            )

        from nursery.safety_guard import FinancialDLPFilter

        safe_topic = FinancialDLPFilter.sanitize_for_external(req.topic)
        safe_q = FinancialDLPFilter.sanitize_for_external(req.question)
        safe_err = FinancialDLPFilter.sanitize_for_external(req.error_context)
        if "[BIZTONSÁGI SZŰRÉS:" in safe_topic or "[BIZTONSÁGI SZŰRÉS:" in safe_q:
            return AdvisorResponse(
                ok=False,
                provider="dlp_blocked",
                purpose=req.purpose.value,
                summary="",
                error="FinancialDLP blocked sensitive external query",
            )

        q_digest = hashlib.sha256(f"{safe_topic}\n{safe_q}\n{safe_err}".encode("utf-8")).hexdigest()[:16]
        cache_key = f"{req.purpose.value}|{safe_topic[:48]}|{q_digest}"
        with self._lock:
            if cache_key in self._cache:
                c = self._cache[cache_key]
                return AdvisorResponse(
                    ok=True,
                    provider=c.get("provider", "cache"),
                    purpose=req.purpose.value,
                    summary=c.get("summary", ""),
                    code_suggestion=c.get("code_suggestion", ""),
                    cached=True,
                )

        if self.enable_external_apis and self._within_rate_limit():
            prompt = (
                f"Role: Advisory mentor for ΔP-42 AGI development ({req.purpose.value}).\n"
                "Style rule: Respond strictly as direct scientific/engineering synthesis in Hungarian. "
                "NEVER output customer-service boilerplate, polite offers to chat, or AI self-disclaimers "
                "(forbidden phrases: 'Ha érdekli', 'szívesen beszélgetünk', 'szívesen segítek', 'általános témákról').\n"
                f"Topic: {safe_topic}\nQuestion: {safe_q}\n"
            )
            if safe_err:
                prompt += f"Error/Trace: {safe_err}\n"

            order = self._select_providers(req)
            for prov in order:
                if prov.is_available():
                    resp = prov.ask(prompt)
                    if resp.ok:
                        resp.purpose = req.purpose.value
                        if req.purpose != AdvisorPurpose.SKILL_REVIEW:
                            resp.summary = self._strip_chatbot_boilerplate(resp.summary)
                        with self._lock:
                            self._cache[cache_key] = asdict(resp)
                            self._save_cache()
                        return resp

        # Sovereign offline fallback: queue cleanly to Antigravity bridge
        return self.programmer.ask(
            AdvisorRequest(
                purpose=req.purpose,
                topic=safe_topic,
                question=safe_q,
                error_context=safe_err,
            )
        )

    @staticmethod
    def _strip_chatbot_boilerplate(text: str) -> str:
        """Removes canned assistant sign-offs ('Ha érdekli...', 'szívesen beszélgetünk...') cleanly."""
        if not text:
            return ""
        cleaned = re.sub(
            r"(?i)(?:\s*(?:Ha\s+érdekli|Szívesen\s+segítek|Szívesen\s+beszélget(?:ünk|hetünk)|Bármiben\s+segíthetek)[^.!?\n]*[.!?]?)+",
            "",
            text,
        ).strip()
        return cleaned or text.strip()

    def _select_providers(self, req: AdvisorRequest) -> List[Any]:
        pref = (req.preferred_advisor or "auto").lower()
        if pref == "gemini":
            return [self.gemini, self.groq, self.grok]
        if pref == "groq":
            return [self.groq, self.gemini, self.grok]
        if pref == "grok":
            return [self.grok, self.gemini, self.groq]
        if req.purpose in (AdvisorPurpose.SKILL_REVIEW, AdvisorPurpose.SELF_UPGRADE, AdvisorPurpose.LEARNING):
            return [self.gemini, self.grok, self.groq]
        return [self.groq, self.gemini, self.grok]

    def ask_for_learning(
        self,
        topic: str,
        error_context: str = "",
        purpose: str = "learning",
    ) -> AdvisorResponse:
        purp = AdvisorPurpose(purpose) if purpose in {p.value for p in AdvisorPurpose} else AdvisorPurpose.LEARNING
        return self.ask(
            AdvisorRequest(
                purpose=purp,
                topic=topic,
                question=f"Adj tömör mérnöki/tudományos útmutatást a témában: {topic}",
                error_context=error_context,
            )
        )
