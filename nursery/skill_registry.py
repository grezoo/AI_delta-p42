"""
================================================================================
ΔP-42 DYNAMIC SKILL REGISTRY (Zero-SQL SHA-256 Verified Library, Phase 4.3)
================================================================================
Manages reusable self-written Python skills in `data/skills/`:
- Zero SQL: registry persisted atomically in `data/skills/registry.json`
- Integrity lock: SHA-256 hash verified before every isolated execution;
  any tampering immediately disables the skill.
- Automatic quarantine & circuit breaking after `fail_streak >= 3`.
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
from typing import Any, Dict, List, Optional, Tuple

from nursery.safety_guard import SafetyGuard
from nursery.skill_sandbox import SandboxReport, SkillSandbox

DEFAULT_SKILLS_ROOT = Path(__file__).resolve().parent.parent / "data" / "skills"


@dataclass
class SkillRecord:
    skill_id: str
    name: str
    description: str
    triggers: List[str] = field(default_factory=list)
    version: int = 1
    sha256: str = ""
    created_ts: float = field(default_factory=time.time)
    last_used_ts: float = 0.0
    usage_count: int = 0
    success_count: int = 0
    fail_streak: int = 0
    enabled: bool = True
    origin: str = "autonomous_local"
    path: str = ""


class SkillRegistry:
    """Zero-SQL persistent skill library with SHA-256 verification and isolated execution."""

    def __init__(
        self,
        skills_root: Path = DEFAULT_SKILLS_ROOT,
        sandbox: Optional[SkillSandbox] = None,
        safety_guard: Optional[SafetyGuard] = None,
    ) -> None:
        self.root = Path(skills_root)
        self.active_dir = self.root / "active"
        self.quarantine_dir = self.root / "quarantine"
        self.registry_path = self.root / "registry.json"
        self.guard = safety_guard or SafetyGuard()
        self.sandbox = sandbox or SkillSandbox(safety_guard=self.guard)
        self._lock = threading.RLock()
        self.skills: Dict[str, SkillRecord] = {}
        self._load()

    def _load(self) -> None:
        if not self.registry_path.exists():
            return
        try:
            raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
            with self._lock:
                for sid, item in raw.get("skills", {}).items():
                    self.skills[sid] = SkillRecord(**item)
        except Exception:
            pass

    def _save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tid = threading.get_ident()
        with self._lock:
            payload = {"skills": {sid: asdict(rec) for sid, rec in self.skills.items()}}
        tmp = self.registry_path.with_name(f".{self.registry_path.name}.{tid}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.registry_path)

    @staticmethod
    def _sha256_bytes(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def register_skill(
        self,
        skill_id: str,
        code: str,
        report: SandboxReport,
        name: str = "",
        description: str = "",
        triggers: Optional[List[str]] = None,
        origin: str = "autonomous_local",
    ) -> Tuple[bool, str]:
        if not self.guard.validate_skill_name(skill_id):
            return False, f"Érvénytelen vagy védett skill név: {skill_id}"
        if not report.passed:
            return False, f"Csak sikeres sandbox teszttel regisztrálható: {report.error_signature}"
        violations = self.guard.inspect_code(code)
        if violations:
            return False, violations[0]

        clean_id = skill_id.strip().lower()
        self.active_dir.mkdir(parents=True, exist_ok=True)
        skill_file = self.active_dir / f"{clean_id}.py"
        code_bytes = code.encode("utf-8")
        digest = self._sha256_bytes(code_bytes)

        meta = report.meta or {}
        rec_name = (name or meta.get("name") or clean_id)[:64]
        rec_desc = (description or meta.get("description") or "Önállóan szintetizált Python készség")[:240]
        raw_triggers = triggers or meta.get("triggers")
        if not raw_triggers:
            toks = [w for w in f"{rec_name} {rec_desc}".lower().replace("_", " ").split() if len(w) >= 4]
            raw_triggers = list(dict.fromkeys([clean_id.replace("_", " ")] + toks))
        clean_trigs = [str(t).strip().lower()[:40] for t in raw_triggers if str(t).strip()][:10]

        with self._lock:
            prev = self.skills.get(clean_id)
            ver = (prev.version + 1) if prev else 1
            tid = threading.get_ident()
            tmp_py = skill_file.with_name(f".{skill_file.name}.{tid}.tmp")
            tmp_py.write_bytes(code_bytes)
            os.replace(tmp_py, skill_file)

            self.skills[clean_id] = SkillRecord(
                skill_id=clean_id,
                name=rec_name,
                description=rec_desc,
                triggers=clean_trigs,
                version=ver,
                sha256=digest,
                created_ts=prev.created_ts if prev else time.time(),
                last_used_ts=prev.last_used_ts if prev else 0.0,
                usage_count=prev.usage_count if prev else 0,
                success_count=prev.success_count if prev else 0,
                fail_streak=0,
                enabled=True,
                origin=origin,
                path=str(skill_file.resolve()),
            )
            self._save()
        return True, f"Regisztrálva: {clean_id} v{ver}"

    def quarantine_skill(self, skill_id: str, code: str, reason: str) -> Path:
        self.quarantine_dir.mkdir(parents=True, exist_ok=True)
        clean_id = "".join(c if (c.isalnum() or c == "_") else "_" for c in (skill_id or "failed_skill").lower())[:48]
        q_path = self.quarantine_dir / f"{clean_id}_{int(time.time())}.py"
        q_path.write_text(f"# QUARANTINE REASON: {reason[:160]}\n" + code, encoding="utf-8")
        return q_path

    def match_skills(self, query_text: str, top_k: int = 3) -> List[SkillRecord]:
        q_low = (query_text or "").lower()
        stop = {"egy", "azt", "ezt", "hogy", "agi", "kód", "modul", "eszköz", "python", "elemző"}
        q_tokens = {w for w in q_low.replace("_", " ").split() if len(w) >= 4 and w not in stop}
        scored: List[Tuple[SkillRecord, int]] = []
        with self._lock:
            for rec in self.skills.values():
                if not rec.enabled:
                    continue
                score = 0
                if rec.skill_id in q_low:
                    score += 5
                for trig in rec.triggers:
                    if trig in q_low:
                        score += 4
                hay = f"{rec.name} {rec.description}".lower()
                score += sum(1 for tok in q_tokens if tok in hay)
                if score >= 3:
                    scored.append((rec, score))
        scored.sort(key=lambda x: (x[1], x[0].success_count), reverse=True)
        return [item[0] for item in scored[: max(1, top_k)]]

    def invoke(self, skill_id: str, context: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            rec = self.skills.get(skill_id)
            if rec is None:
                return {"ok": False, "error": "skill_not_found"}
            if not rec.enabled:
                return {"ok": False, "error": "skill_disabled"}
            path = Path(rec.path)

        if not path.exists():
            with self._lock:
                rec.enabled = False
                self._save()
            return {"ok": False, "error": "skill_file_missing"}

        cur_sha = self._sha256_bytes(path.read_bytes())
        if cur_sha != rec.sha256:
            with self._lock:
                rec.enabled = False
                self._save()
            return {"ok": False, "error": "tamper_detected_sha256_mismatch"}

        result = self.sandbox.execute_isolated(path, context)
        with self._lock:
            rec.usage_count += 1
            rec.last_used_ts = time.time()
            if result.get("ok"):
                rec.success_count += 1
                rec.fail_streak = 0
            else:
                rec.fail_streak += 1
                if rec.fail_streak >= 3:
                    rec.enabled = False
            self._save()
        return result

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            active = [r for r in self.skills.values() if r.enabled]
            return {
                "total_skills": len(self.skills),
                "active_skills": len(active),
                "active_names": [r.skill_id for r in active[:12]],
            }
