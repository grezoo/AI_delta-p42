"""Hard 2.0s NREM Consolidation Watchdog (Abort & Rollback on storage stall)."""

from __future__ import annotations

import concurrent.futures
import threading
import time
from typing import Any, Callable, Dict


class NREMWatchdog:
    """Enforces hard timeout (default 2.0 s) on NREM persistence without leaking thread pools."""

    def __init__(self, timeout_s: float = 2.0) -> None:
        self.timeout_s = float(timeout_s)
        self._lock = threading.Lock()
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="ΔP42-NREMWatchdog"
        )

    def run_guarded(
        self,
        fn: Callable[[], Any],
        rollback_fn: Callable[[], None] | None = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        with self._lock:
            pool = self._pool
            fut = pool.submit(fn)
        try:
            res = fut.result(timeout=self.timeout_s)
            elapsed = time.perf_counter() - t0
            return {"status": "COMMITTED", "elapsed_s": round(elapsed, 4), "result": res}
        except concurrent.futures.TimeoutError:
            elapsed = time.perf_counter() - t0
            fut.cancel()
            with self._lock:
                if self._pool is pool:
                    pool.shutdown(wait=False)
                    self._pool = concurrent.futures.ThreadPoolExecutor(
                        max_workers=1, thread_name_prefix="ΔP42-NREMWatchdog"
                    )
            if rollback_fn is not None:
                rollback_fn()
            return {"status": "ABORTED_ROLLBACK", "elapsed_s": round(elapsed, 4), "result": None}

    def close(self) -> None:
        with self._lock:
            self._pool.shutdown(wait=False)
