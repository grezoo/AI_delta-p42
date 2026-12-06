"""
================================================================================
ΔP-42 SELF-EVOLVING BEHAVIORAL POLICY STORE (Zero-SQL JSON)
================================================================================
Starts empty (no hardcoded behavioral rules). ΔP-42 authors, tests, scores,
retires, and rewrites her own operational rules whenever she detects repeated
errors, high dissonance, low grounding, or successful skill/learning outcomes.
================================================================================
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional

from nursery.safety_guard import FinancialDLPFilter

DEFAULT_POLICY_FILE = Path(__file__).resolve().parent.parent / "data" / "memory" / "self_policies.json"


@dataclass
class PolicyEntry:
    policy_id: str
    rule: str
    trigger_cue: str = ""
    source: str = "self_reflection"
    confidence: float = 0.55
    hits: int = 0
    failures: int = 0
    active: bool = True
    version: int = 1
    updated_ts: float = field(default_factory=time.time)


class SelfPolicyEngine:
    """Autonomous self-modifying policy table: ΔP-42 tracks & rewrites her own rules."""

    def __init__(self, policy_path: Optional[Path] = DEFAULT_POLICY_FILE, max_active: int = 8) -> None:
        self.policy_path = Path(policy_path) if policy_path is not None else None
        self.max_active = int(max(2, max_active))
        self._lock = threading.RLock()
        self.policies: Dict[str, PolicyEntry] = {}
        self.last_rewrite_reason: str = "none"
        self.rewrite_count: int = 0
        self._load()

    def _load(self) -> None:
        if self.policy_path is None or not self.policy_path.exists():
            return
        try:
            raw = json.loads(self.policy_path.read_text(encoding="utf-8"))
            self.last_rewrite_reason = str(raw.get("last_rewrite_reason", "none"))
            self.rewrite_count = int(raw.get("rewrite_count", 0))
            for pid, p in (raw.get("policies") or {}).items():
                if isinstance(p, dict) and p.get("rule"):
                    self.policies[str(pid)] = PolicyEntry(**p)
        except Exception:
            pass

    def save(self) -> None:
        if self.policy_path is None:
            return
        try:
            self.policy_path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                payload = {
                    "last_rewrite_reason": self.last_rewrite_reason,
                    "rewrite_count": self.rewrite_count,
                    "policies": {k: asdict(v) for k, v in self.policies.items()},
                }
            tid = threading.get_ident()
            tmp = self.policy_path.with_name(f".{self.policy_path.name}.{tid}.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.policy_path)
        except Exception:
            pass

    @staticmethod
    def _make_id(trigger_cue: str, rule: str) -> str:
        base = (trigger_cue or rule).strip().lower()[:64]
        return "pol_" + hashlib.sha256(base.encode("utf-8")).hexdigest()[:10]

    def propose_or_update(
        self,
        rule: str,
        source: str = "self_reflection",
        trigger_cue: str = "",
        reason: str = "",
    ) -> Optional[PolicyEntry]:
        clean = " ".join((rule or "").strip().split())[:200]
        if len(clean) < 10 or FinancialDLPFilter.scan(clean):
            return None
        cue = " ".join((trigger_cue or "").strip().split())[:64]
        pid = self._make_id(cue, clean)
        now = time.time()
        with self._lock:
            existing = self.policies.get(pid)
            if existing is not None:
                changed = existing.rule != clean
                existing.rule = clean
                existing.source = source[:48]
                existing.active = True
                existing.failures = 0
                existing.confidence = round(min(0.95, existing.confidence + 0.08), 3)
                if changed:
                    existing.version += 1
                    self.rewrite_count += 1
                    self.last_rewrite_reason = (reason or f"módosítva ({source})")[:120]
                existing.updated_ts = now
                entry = existing
            else:
                entry = PolicyEntry(
                    policy_id=pid,
                    rule=clean,
                    trigger_cue=cue,
                    source=source[:48],
                    confidence=0.58,
                    updated_ts=now,
                )
                self.policies[pid] = entry
                self.rewrite_count += 1
                self.last_rewrite_reason = (reason or f"új szabály ({source})")[:120]

            # Keep active pool bounded to highest-confidence non-retired policies
            active_list = [p for p in self.policies.values() if p.active]
            if len(active_list) > self.max_active:
                active_list.sort(key=lambda p: (p.confidence, p.updated_ts), reverse=True)
                for p in active_list[self.max_active :]:
                    p.active = False
        self.save()
        return entry

    def record_outcome(self, positive: bool, error_reason: str = "") -> List[PolicyEntry]:
        """Scores active policies after an episode; auto-retires persistently failing rules."""
        retired: List[PolicyEntry] = []
        now = time.time()
        with self._lock:
            changed = False
            for p in self.policies.values():
                if not p.active:
                    continue
                p.hits += 1
                p.updated_ts = now
                changed = True
                if positive:
                    p.failures = max(0, p.failures - 1)
                else:
                    p.failures += 1
                # Contextual Bayesian Beta-Bernoulli posterior: alpha/(alpha+beta)
                succ = max(0, p.hits - p.failures)
                alpha = 2.0 + float(succ)
                beta = 1.5 + float(p.failures)
                p.confidence = round(max(0.05, min(0.98, alpha / (alpha + beta))), 3)
                if not positive and p.failures >= 3 and p.confidence < 0.35:
                    p.active = False
                    self.rewrite_count += 1
                    self.last_rewrite_reason = f"sikertelen szabály lekapcsolva ({error_reason[:60] or p.policy_id})"
                    retired.append(p)
        if changed:
            self.save()
        return retired

    def format_active(self, limit: int = 3) -> str:
        with self._lock:
            act = sorted(
                (p for p in self.policies.values() if p.active),
                key=lambda p: (p.confidence, p.updated_ts),
                reverse=True,
            )[: max(1, limit)]
            if not act:
                return ""
            return " | ".join(f"{p.rule} (v{p.version}, c={p.confidence:.2f})" for p in act)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            act = [p for p in self.policies.values() if p.active]
            act.sort(key=lambda p: (p.confidence, p.updated_ts), reverse=True)
            return {
                "active_count": len(act),
                "total_count": len(self.policies),
                "rewrite_count": self.rewrite_count,
                "last_rewrite_reason": self.last_rewrite_reason,
                "rules": [f"[v{p.version}|{p.confidence:.2f}] {p.rule}" for p in act[:5]],
            }
