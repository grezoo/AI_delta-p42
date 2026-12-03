"""REM Sleep Sandbox: runs variance-reduction replay under 100% motor lock."""

from __future__ import annotations

from typing import Any, Dict

from core.dynamic_neural_core import DynamicNeuralCore


class REMSandbox:
    def run_dream_cycle(self, core: DynamicNeuralCore, epochs: int = 12) -> Dict[str, Any]:
        res = core.consolidate_rem(epochs=epochs)
        res["motor_locked"] = True
        res["a_motor"] = 0.0
        return res
