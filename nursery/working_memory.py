"""
================================================================================
ΔP-42 WORKING MEMORY STACK, SALIENCE ARBITER & GPU ARBITER (Phase 1)
================================================================================
Models human Executive / Salience Network / Default Task-Positive switching:
- SuspendedTaskFrame + WorkingMemoryStack (Cowan ~4-slot capacity, Zeigarnik resumption)
- Salience-gated attention interrupt (strong novel stimulus captures foreground;
  when settled, brain automatically returns to interrupted background AGI work)
- Non-starving GPUArbiter (synchronizes ONLY forward passes between LLM & VLM)
- Crash-safe atomic persistence helpers (.tmp + os.replace)
================================================================================
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
import os
from pathlib import Path
import threading
import time
from typing import Any, Deque, Dict, Iterator, List, Optional


@dataclass
class TaskFrame:
    goal_type: str
    topic: str
    subgoal: str
    reason: str = "background_agi"
    salience: float = 0.55
    created_at: float = field(default_factory=time.perf_counter)
    last_active_at: float = field(default_factory=time.perf_counter)
    pending_query: str = ""
    original_input: str = ""
    is_background_mission: bool = False


class WorkingMemoryStack:
    """Thread-safe 4-slot human-like working memory & task resumption stack."""

    def __init__(self, default_topic: str = "AGI és Szuperintelligencia", resume_idle_s: float = 10.0) -> None:
        self._lock = threading.RLock()
        self.resume_idle_s = float(resume_idle_s)
        self.foreground: TaskFrame = TaskFrame(
            goal_type="RESEARCH",
            topic=default_topic,
            subgoal="hosszú távú ok-okozati önfejlődés",
            reason="agi_mission",
            salience=0.55,
            is_background_mission=True,
        )
        self.suspended: Deque[TaskFrame] = deque(maxlen=4)

    def interrupt_with(self, new_task: TaskFrame, shield_threshold: float = 0.45) -> bool:
        """Preempt foreground only when incoming salience exceeds task-shielding threshold."""
        with self._lock:
            now = time.perf_counter()
            if new_task.salience < shield_threshold and not self.foreground.is_background_mission:
                return False
            # Push distinct interrupted foreground work onto suspended stack
            cur = self.foreground
            if cur.topic and (cur.topic != new_task.topic or cur.is_background_mission):
                # Avoid stacking duplicates of same topic
                filtered = [t for t in self.suspended if t.topic != cur.topic]
                filtered.append(cur)
                self.suspended.clear()
                for item in filtered[-4:]:
                    self.suspended.append(item)
            new_task.last_active_at = now
            self.foreground = new_task
            return True

    def touch_foreground(self, topic: Optional[str] = None, subgoal: Optional[str] = None) -> None:
        with self._lock:
            self.foreground.last_active_at = time.perf_counter()
            if topic:
                self.foreground.topic = topic
            if subgoal:
                self.foreground.subgoal = subgoal

    def maybe_resume_background(self, now: Optional[float] = None) -> Optional[TaskFrame]:
        """Zeigarnik resumption: return to suspended background AGI work once distraction settles."""
        t_now = time.perf_counter() if now is None else float(now)
        with self._lock:
            if not self.suspended:
                return None
            if (t_now - self.foreground.last_active_at) < self.resume_idle_s:
                return None
            if self.foreground.is_background_mission:
                return None
            resumed = self.suspended.pop()
            resumed.last_active_at = t_now
            self.foreground = resumed
            return resumed

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "foreground_topic": self.foreground.topic,
                "foreground_goal": self.foreground.goal_type,
                "foreground_subgoal": self.foreground.subgoal,
                "suspended_count": len(self.suspended),
                "suspended_topics": [t.topic for t in self.suspended],
            }


class GPUArbiter:
    """Priority-aware non-starving lock for GPU forward passes only (LLM vs VLM)."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._holder: Optional[str] = None
        self._high_waiters: int = 0
        self._turns_since_vlm: int = 0

    @contextmanager
    def slot(self, owner: str, high_priority: bool = False) -> Iterator[None]:
        is_vlm = owner == "VLM"
        with self._cond:
            if high_priority:
                self._high_waiters += 1
            try:
                while self._holder is not None or (
                    not high_priority and self._high_waiters > 0
                ) or (
                    not high_priority and not is_vlm and self._turns_since_vlm >= 2
                ):
                    self._cond.wait(timeout=0.5)
                    if not high_priority and not is_vlm and self._turns_since_vlm >= 2:
                        # Yield brief turn so VLM cannot starve
                        break
                while self._holder is not None:
                    self._cond.wait(timeout=0.5)
                self._holder = owner
            finally:
                if high_priority:
                    self._high_waiters = max(0, self._high_waiters - 1)
        try:
            yield
        finally:
            with self._cond:
                if is_vlm:
                    self._turns_since_vlm = 0
                else:
                    self._turns_since_vlm += 1
                self._holder = None
                self._cond.notify_all()


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{threading.get_ident()}.tmp")
    with open(tmp, "w", encoding=encoding) as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def atomic_torch_save(payload: Any, path: Path) -> None:
    import torch

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{threading.get_ident()}.tmp")
    torch.save(payload, str(tmp))
    os.replace(tmp, p)
