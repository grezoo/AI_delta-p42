"""
================================================================================
ΔP-42 V2 DYNAMIC NEURAL CORE (CTRNN + CEREBELLAR SUPER-PID + STDP + REM)
================================================================================
Strict implementation of DELTA_P42_MUKODESI_ELVEK_V2.md & DELTA_P42_MESTER_TEZIS_V2.md:
- 43,152 physical synapses (W_in, W_rec, b_rec, W_out, b_out, W_fwd)
- 50 Hz continuous-time leaky integration (dt=0.02s, tau=0.05s, alpha=0.40)
- Synchronous motor torque coupling: tau_motor = 0.80 * sin(deg2rad(theta - 15.0))
- Cerebellar Super-PID + Smith Predictor (grip forces F_1..5 in [0.1, 8.0] N)
- Daytime Hebbian / STDP eligibility traces (lambda=0.92)
- Nighttime REM Adam consolidation saving data/synapses/dp42_dynamic_core.pt
================================================================================
"""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

DEFAULT_WEIGHTS_FILE = Path(__file__).resolve().parent.parent / "data" / "synapses" / "dp42_dynamic_core.pt"


class DynamicNeuralCore(nn.Module):
    """V2 Continuous-Time Recurrent Neural Network (43,152 synapses) with Super-PID."""

    def __init__(
        self,
        dim_x: int = 64,
        dim_h: int = 128,
        dim_out: int = 16,
        dt: float = 0.02,
        tau: float = 0.05,
        weights_path: Optional[Path] = DEFAULT_WEIGHTS_FILE,
        device: Optional[str] = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.dim_x = int(dim_x)
        self.dim_h = int(dim_h)
        self.dim_out = int(dim_out)
        self.dt = float(dt)
        self.tau = float(tau)
        self.alpha = self.dt / self.tau  # 0.40 at 50 Hz
        self.weights_path = Path(weights_path) if weights_path else None

        if device is None:
            self.device_name = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device_name = device
        self.dev = torch.device(self.device_name)

        g = torch.Generator(device="cpu").manual_seed(seed)
        self.W_in = nn.Parameter(torch.randn(self.dim_h, self.dim_x, generator=g) * 0.12)
        self.W_rec = nn.Parameter(torch.randn(self.dim_h, self.dim_h, generator=g) * 0.08)
        self.b_rec = nn.Parameter(torch.zeros(self.dim_h))
        self.W_out = nn.Parameter(torch.randn(self.dim_out, self.dim_h, generator=g) * 0.10)
        self.b_out = nn.Parameter(torch.zeros(self.dim_out))
        self.W_fwd = nn.Parameter(torch.randn(self.dim_h, self.dim_h, generator=g) * 0.08)

        self.to(self.dev)

        # Dynamic states & eligibility traces
        self.h = torch.zeros(self.dim_h, dtype=torch.float32, device=self.dev)
        self.E_in = torch.zeros((self.dim_h, self.dim_x), dtype=torch.float32, device=self.dev)
        self.E_rec = torch.zeros((self.dim_h, self.dim_h), dtype=torch.float32, device=self.dev)

        # Cerebellar Super-PID & Smith Predictor aging watchdog
        self.pid_integral: float = 0.0
        self.pid_prev_error: float = 0.0
        self.smith_err_integral: float = 0.0
        self.smith_reidentify_count: int = 0

        # Predictive sensory state (x_ext_64d vs c_pred_64d)
        self.x_ext_64d = np.zeros(self.dim_x, dtype=np.float32)
        self.c_pred_64d = np.zeros(self.dim_x, dtype=np.float32)
        self._has_first_tick = False
        self.last_pred_error: float = 0.0

        # Replay buffer (x_t, h_prev, h_next, importance) for reward-weighted REM consolidation
        self.replay_buffer: Deque[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]] = deque(maxlen=512)

        if self.weights_path is not None and self.weights_path.exists():
            self.load_weights(self.weights_path)

    def count_synapses(self) -> int:
        """Exact physical synapse count (must equal 43,152 for 64/128/16)."""
        return int(sum(p.numel() for p in self.parameters()))

    def build_sensory_vector(
        self,
        maslow_v: np.ndarray,
        theta_deg: float,
        tactile_pressures: Optional[List[float]] = None,
        slip_velocity: float = 0.0,
        thermal_c: float = 25.0,
        audio_rms: float = 0.0,
        semantic_concept: Optional[np.ndarray] = None,
        reward_valence: float = 0.0,
    ) -> np.ndarray:
        x = np.zeros(self.dim_x, dtype=np.float32)
        v = np.asarray(maslow_v, dtype=np.float32).flatten()[:5]
        x[: len(v)] = v
        x[5] = float(theta_deg) / 180.0
        x[6] = math.sin(math.radians(float(theta_deg) - 15.0))
        if tactile_pressures:
            tp = np.asarray(tactile_pressures, dtype=np.float32).flatten()[:5]
            x[7 : 7 + len(tp)] = tp / 10.0
        x[12] = float(slip_velocity)
        x[13] = float(thermal_c) / 100.0
        x[14] = float(audio_rms) / 3000.0
        x[15] = float(max(-1.0, min(1.0, reward_valence)))
        if semantic_concept is not None:
            sc = np.asarray(semantic_concept, dtype=np.float32).flatten()[:48]
            x[16 : 16 + len(sc)] = sc
        return x

    def step(
        self,
        maslow_v: np.ndarray,
        theta_deg: float,
        tactile_pressures: Optional[List[float]] = None,
        slip_velocity: float = 0.0,
        thermal_c: float = 25.0,
        audio_rms: float = 0.0,
        semantic_concept: Optional[np.ndarray] = None,
        reward_valence: float = 0.0,
        explore_eps: float = 0.0,
    ) -> Dict[str, Any]:
        x_np = self.build_sensory_vector(
            maslow_v=maslow_v,
            theta_deg=theta_deg,
            tactile_pressures=tactile_pressures,
            slip_velocity=slip_velocity,
            thermal_c=thermal_c,
            audio_rms=audio_rms,
            semantic_concept=semantic_concept,
            reward_valence=reward_valence,
        )
        self.x_ext_64d = x_np
        if not self._has_first_tick:
            self.c_pred_64d = x_np.copy()
            self._has_first_tick = True

        pred_err = float(np.sqrt(np.mean((self.x_ext_64d - self.c_pred_64d) ** 2)))
        self.last_pred_error = pred_err
        # Exponential predictive adaptation of c_pred_64d
        self.c_pred_64d = 0.85 * self.c_pred_64d + 0.15 * self.x_ext_64d

        with torch.no_grad():
            x_t = torch.from_numpy(x_np).to(self.dev)
            h_prev = self.h.clone()
            tau_motor = 0.80 * math.sin(math.radians(float(theta_deg) - 15.0))
            z_pre = (self.W_in @ x_t) + (self.W_rec @ h_prev) + self.b_rec + tau_motor
            h_next = (1.0 - self.alpha) * h_prev + self.alpha * torch.tanh(z_pre)
            self.h = h_next

            out = (self.W_out @ h_next) + self.b_out
            y_lead = float((self.W_fwd @ h_next)[0].item())

            # Cerebellar Super-PID + Smith Predictor aging watchdog
            out0_sig = float(torch.sigmoid(out[0]).item())
            out1 = float(out[1].item())
            e_k = out0_sig - out1
            smith_mismatch = abs(y_lead - out1)
            self.smith_err_integral = 0.98 * self.smith_err_integral + smith_mismatch
            if self.smith_err_integral > 3.5:
                # Re-identify forward predictor W_fwd slightly toward current transition
                self.W_fwd.data.add_(0.002 * torch.outer(h_next - h_prev, h_next)).clamp_(-1.5, 1.5)
                self.smith_err_integral *= 0.5
                self.smith_reidentify_count += 1
            e_pred = e_k + 0.5 * (y_lead - out1)

            u_p = 1.20 * e_pred
            self.pid_integral = max(-4.0, min(4.0, self.pid_integral + e_k * self.dt))
            u_i = 0.35 * self.pid_integral
            u_d = 0.12 * ((e_k - self.pid_prev_error) / self.dt)
            self.pid_prev_error = e_k
            u_super_pid = u_p + u_i + u_d

            grip_forces: List[float] = []
            for i in range(5):
                raw_f = 4.0 * float(torch.sigmoid(out[2 + i]).item()) + u_super_pid
                grip_forces.append(float(max(0.1, min(8.0, raw_f))))

            # Action selection from out[7..10]
            logits = out[7:11]
            probs = torch.softmax(logits, dim=0)
            if explore_eps > 0.0 and np.random.random() < explore_eps:
                sel_act = int(np.random.randint(0, 4))
            else:
                sel_act = int(torch.argmax(probs).item())

            # Daytime Hebbian / STDP eligibility traces
            self.E_in.mul_(0.92).add_(torch.outer(h_next, x_t))
            self.E_rec.mul_(0.92).add_(torch.outer(h_next, h_prev))
            if abs(reward_valence) > 0.05:
                r = float(max(-1.0, min(1.0, reward_valence)))
                self.W_in.data.add_(0.0008 * r * self.E_in).clamp_(-1.5, 1.5)
                self.W_rec.data.add_(0.0004 * r * self.E_rec).clamp_(-1.5, 1.5)

            importance = float(max(0.2, min(4.0, 1.0 + 2.0 * abs(float(reward_valence)) * (0.5 + min(1.5, pred_err * 3.0)))))
            self.replay_buffer.append((x_t.detach().cpu(), h_prev.detach().cpu(), h_next.detach().cpu(), importance))

            pred_val = float(torch.tanh(out[11]).item())
            td_error = float(reward_valence - pred_val)

        return {
            "x_ext_64d": self.x_ext_64d.copy(),
            "c_pred_64d": self.c_pred_64d.copy(),
            "sensory_pred_error": pred_err,
            "td_error": td_error,
            "predicted_valence": pred_val,
            "selected_action": sel_act,
            "action_probs": [round(float(p), 4) for p in probs.tolist()],
            "grip_forces_n": grip_forces,
            "u_super_pid": float(u_super_pid),
        }

    def consolidate_rem(self, epochs: int = 12, lr: float = 0.0018) -> Dict[str, Any]:
        """REM sleep variance-reduction consolidation over replay_buffer (Adam)."""
        if len(self.replay_buffer) < 4:
            return {"status": "skipped", "samples": len(self.replay_buffer)}

        xs = torch.stack([b[0] for b in self.replay_buffer]).to(self.dev)
        hs = torch.stack([b[1] for b in self.replay_buffer]).to(self.dev)
        targets = torch.stack([b[2] for b in self.replay_buffer]).to(self.dev)
        imps = torch.tensor([b[3] for b in self.replay_buffer], dtype=torch.float32, device=self.dev).unsqueeze(1)

        opt = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=1e-5)
        init_loss = 0.0
        final_loss = 0.0

        for ep in range(max(1, epochs)):
            opt.zero_grad()
            # Closed-loop forward prediction via W_fwd(W_in*x + W_rec*h)
            z = (xs @ self.W_in.T) + (hs @ self.W_rec.T) + self.b_rec
            h_hat = (1.0 - self.alpha) * hs + self.alpha * torch.tanh(z)
            h_pred = h_hat + 0.1 * torch.tanh(h_hat @ self.W_fwd.T)
            loss = torch.mean(imps * ((h_pred - targets) ** 2))
            loss_val = float(loss.item())
            if ep == 0:
                init_loss = loss_val
            loss.backward()
            opt.step()
            final_loss = loss_val

        reduction_pct = ((init_loss - final_loss) / max(1e-9, init_loss)) * 100.0
        if self.weights_path is not None:
            self.save_weights(self.weights_path)

        return {
            "status": "consolidated",
            "samples": len(self.replay_buffer),
            "init_loss": round(init_loss, 6),
            "final_loss": round(final_loss, 6),
            "variance_reduction_pct": round(reduction_pct, 2),
        }

    def save_weights(self, path: Optional[Path] = None) -> None:
        target = Path(path) if path else self.weights_path
        if target is None:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), str(target))

    def load_weights(self, path: Optional[Path] = None) -> None:
        target = Path(path) if path else self.weights_path
        if target is None or not target.exists():
            return
        state = torch.load(str(target), map_location=self.dev, weights_only=True)
        self.load_state_dict(state)
