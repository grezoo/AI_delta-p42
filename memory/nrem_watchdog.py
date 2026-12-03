"""Hard 2.0s NREM Consolidation Watchdog (Abort & Rollback on storage stall)."""

from __future__ import annotations

import concurrent.futures
import time
from typing import Any, Callable, Dict


class NREMWatchdog:
    """Enforces hard timeout (default 2.0 s) on NREM persistence operations."""

    def __init__(self, timeout_s: float = 2.0) -> None:
        self.timeout_s = float(timeout_s)

    def run_guarded(
        self,
        fn: Callable[[], Any],
        rollback_fn: Callable[[], None] | None = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        fut = pool.submit(fn)
        try:
            res = fut.result(timeout=self.timeout_s)
            elapsed = time.perf_counter() - t0
            pool.shutdown(wait=False)
            return {"status": "COMMITTED", "elapsed_s": round(elapsed, 4), "result": res}
        except concurrent.futures.TimeoutError:
            elapsed = time.perf_counter() - t0
            fut.cancel()
            pool.shutdown(wait=False)
            if rollback_fn is not None:
                rollback_fn()
            return {"status": "ABORTED_ROLLBACK", "elapsed_s": round(elapsed, 4), "result": None}
