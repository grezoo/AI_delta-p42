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
import os
from pathlib import Path
import threading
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

        self._rng = np.random.default_rng(seed)
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.W_in = nn.Parameter(torch.randn(self.dim_h, self.dim_x, generator=g) * 0.12)
        self.W_rec = nn.Parameter(torch.abs(torch.randn(self.dim_h, self.dim_h, generator=g)) * 0.08)
        self.b_rec = nn.Parameter(torch.zeros(self.dim_h))
        self.W_out = nn.Parameter(torch.randn(self.dim_out, self.dim_h, generator=g) * 0.10)
        self.b_out = nn.Parameter(torch.zeros(self.dim_out))
        self.W_fwd = nn.Parameter(torch.abs(torch.randn(self.dim_h, self.dim_h, generator=g)) * 0.08)

        self.to(self.dev)
        self._lock = threading.RLock()

        # Dale's Law with exact cortical E/I balance (80% Excitatory +1.0 / 20% Inhibitory -n_exc/n_inh)
        n_exc = int(0.8 * self.dim_h)
        n_inh = max(1, self.dim_h - n_exc)
        dale = torch.ones(self.dim_h, dtype=torch.float32, device=self.dev)
        dale[n_exc:] = -float(n_exc) / float(n_inh)
        self.register_buffer("dale_sign", dale, persistent=False)
        motor_mask = torch.zeros(self.dim_h, dtype=torch.float32, device=self.dev)
        motor_mask[:32] = 1.0
        self.register_buffer("motor_subpop_mask", motor_mask, persistent=False)

        # Dynamic states & asymmetric STDP eligibility traces
        self.h = torch.zeros(self.dim_h, dtype=torch.float32, device=self.dev)
        self._last_h = torch.zeros(self.dim_h, dtype=torch.float32, device=self.dev)
        self._last_sel_act: int = 0
        self._has_acted: bool = False
        self.E_in = torch.zeros((self.dim_h, self.dim_x), dtype=torch.float32, device=self.dev)
        self.E_rec = torch.zeros((self.dim_h, self.dim_h), dtype=torch.float32, device=self.dev)
        self._prev_pred_val: float = 0.0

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

        # Replay buffer (x_t, h_prev, h_next, importance) for reward-weighted REM consolidation (~40s capacity)
        self.replay_buffer: Deque[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]] = deque(maxlen=2048)

        if self.weights_path is not None and self.weights_path.exists():
            try:
                self.load_weights(self.weights_path)
            except Exception:
                pass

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
        g_channels_64d: Optional[np.ndarray] = None,
        ach_enc: float = 0.85,
        na_gain: float = 1.0,
        gamma_5ht: float = 0.95,
        executed_action: Optional[int] = None,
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
        with self._lock:
            self.x_ext_64d = x_np
            if not self._has_first_tick:
                self.c_pred_64d = x_np.copy()
                self._has_first_tick = True

            # Compute prediction mismatch BEFORE adapting top-down predictor
            pred_err = float(np.sqrt(np.mean((self.x_ext_64d - self.c_pred_64d) ** 2)))
            self.last_pred_error = pred_err

            with torch.no_grad():
                x_raw = torch.from_numpy(x_np).to(self.dev)
                if g_channels_64d is not None:
                    g_t = torch.from_numpy(np.asarray(g_channels_64d, dtype=np.float32).flatten()[: self.dim_x]).to(self.dev)
                    x_t = x_raw * g_t
                else:
                    x_t = x_raw

                h_prev = self.h.clone()
                tau_motor = 0.80 * math.sin(math.radians(float(theta_deg) - 15.0))
                w_rec_eff = torch.abs(self.W_rec) * self.dale_sign.unsqueeze(0) * 0.38
                w_fwd_eff = torch.abs(self.W_fwd) * self.dale_sign.unsqueeze(0) * 0.38

                # Basal Forebrain ACh balances feedforward encoding vs recurrent attractor dynamics
                g_ach = float(max(0.15, min(1.0, ach_enc)))
                g_rec = 1.25 - 0.35 * g_ach
                z_pre = (g_ach * (self.W_in @ x_t)) + (g_rec * (w_rec_eff @ h_prev)) + self.b_rec + (tau_motor * self.motor_subpop_mask)
                h_next = (1.0 - self.alpha) * h_prev + self.alpha * torch.tanh(z_pre)
                self.h = h_next

                # Forward state prediction + cortical predictive coding feedback
                h_fwd = w_fwd_eff @ h_prev
                out = (self.W_out @ h_next) + self.b_out

                # Single batched D2H copy (eliminates 14 CUDA syncs per tick)
                logits = out[7:11]
                probs = torch.softmax(logits * float(max(0.5, min(2.5, na_gain))), dim=0)
                vec_cpu = torch.cat([
                    torch.sigmoid(out[0:1]),
                    out[1:2],
                    (w_fwd_eff @ h_next)[0:1],
                    torch.sigmoid(out[2:7]),
                    probs,
                    torch.tanh(out[11:12]),
                ]).detach().cpu().tolist()

                out0_sig = float(vec_cpu[0])
                out1 = float(vec_cpu[1])
                y_lead = float(vec_cpu[2])
                raw_grips = vec_cpu[3:8]
                probs_list = vec_cpu[8:12]
                pred_val_now = float(vec_cpu[12])

                # Real sensory-feedback Cerebellar Super-PID + Climbing-Fiber error
                tp_arr = tactile_pressures if tactile_pressures and len(tactile_pressures) >= 5 else None
                mean_tp = (sum(tp_arr[:5]) / 50.0) if tp_arr is not None else out1
                e_k = (out0_sig - mean_tp) + 0.35 * float(slip_velocity)
                cf_mismatch = float(torch.mean(torch.abs(h_next - h_fwd)).item())
                self.smith_err_integral = 0.98 * self.smith_err_integral + abs(y_lead - out1) + 0.25 * cf_mismatch
                if self.smith_err_integral > 3.5:
                    # Marr-Albus-Ito climbing-fiber error update (h_next - h_fwd)
                    cf_err = h_next - h_fwd
                    self.W_fwd.data.add_(0.002 * torch.outer(cf_err, h_prev)).clamp_(0.0, 1.5)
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
                    slip_comp = 0.45 * float(slip_velocity) if tp_arr is not None else 0.0
                    raw_f = 4.0 * float(raw_grips[i]) + u_super_pid + slip_comp
                    grip_forces.append(float(max(0.1, min(8.0, raw_f))))

                if explore_eps > 0.0 and self._rng.random() < explore_eps:
                    sel_act = int(self._rng.integers(0, 4))
                else:
                    sel_act = int(np.argmax(probs_list))

                # True VTA/SNc TD error: delta = r + gamma_5HT * V(s_t) - V(s_{t-1})
                td_error = float(reward_valence + float(gamma_5ht) * pred_val_now - self._prev_pred_val)
                self._prev_pred_val = pred_val_now

                # Asymmetric STDP eligibility traces + Oja/LTD homeostasis modulated by TD RPE
                self.E_in.mul_(0.92).add_(torch.outer(h_next, x_t))
                stdp_delta = torch.outer(h_next, h_prev) - 0.35 * torch.outer(h_prev, h_next)
                self.E_rec.mul_(0.92).add_(stdp_delta)
                mod_sig = td_error if abs(td_error) > 0.04 else (float(reward_valence) if abs(reward_valence) > 0.05 else 0.0)
                if abs(mod_sig) > 0.04:
                    r = float(max(-1.0, min(1.0, mod_sig)))
                    self.W_in.data.add_(0.0008 * r * self.E_in).clamp_(-1.5, 1.5)
                    self.W_rec.data.add_(0.0004 * r * (self.E_rec - 0.02 * self.W_rec.data)).clamp_(0.0, 1.5)
                    # Striato-cortical 3-factor actor-critic credit assignment to the action that earned reward_valence
                    credit_act = (
                        int(executed_action) % 4
                        if executed_action is not None
                        else (self._last_sel_act if self._has_acted else sel_act)
                    )
                    credit_h = self._last_h if self._has_acted else h_next
                    self.W_out.data[7 + credit_act].add_(0.014 * r * credit_h).clamp_(-1.5, 1.5)
                    self.b_out.data[7 + credit_act].add_(0.05 * r).clamp_(-2.0, 2.0)
                    self.W_out.data[11].add_(0.008 * r * credit_h).clamp_(-1.5, 1.5)

                self._last_sel_act = sel_act
                self._last_h = h_next.detach()
                self._has_acted = True

                importance = float(max(0.2, min(4.0, 1.0 + 2.0 * abs(td_error) * (0.5 + min(1.5, pred_err * 3.0)))))
                self.replay_buffer.append((x_t.detach().cpu(), h_prev.detach().cpu(), h_next.detach().cpu(), importance))

            # Learned top-down sensory expectation via hidden state + smooth EMA anchor
            h_cpu = h_next.detach().cpu().numpy()
            top_down = np.tanh(h_cpu[: self.dim_x]) * 0.15 + 0.85 * self.x_ext_64d
            self.c_pred_64d = 0.80 * self.c_pred_64d + 0.20 * top_down

        return {
            "x_ext_64d": self.x_ext_64d.copy(),
            "c_pred_64d": self.c_pred_64d.copy(),
            "sensory_pred_error": pred_err,
            "td_error": td_error,
            "predicted_valence": pred_val_now,
            "selected_action": sel_act,
            "action_probs": [round(float(p), 4) for p in probs_list],
            "grip_forces_n": grip_forces,
            "u_super_pid": float(u_super_pid),
        }

    def consolidate_rem(self, epochs: int = 12, lr: float = 0.0018) -> Dict[str, Any]:
        """REM sleep variance-reduction consolidation over replay_buffer (matches daytime ODE)."""
        with self._lock:
            samples = list(self.replay_buffer)
        if len(samples) < 4:
            return {"status": "skipped", "samples": len(samples)}

        xs = torch.stack([b[0] for b in samples]).to(self.dev)
        hs = torch.stack([b[1] for b in samples]).to(self.dev)
        targets = torch.stack([b[2] for b in samples]).to(self.dev)
        imps = torch.tensor([b[3] for b in samples], dtype=torch.float32, device=self.dev).unsqueeze(1)

        with self._lock:
            opt = torch.optim.Adam([self.W_in, self.W_rec, self.b_rec, self.W_fwd], lr=lr, weight_decay=1e-5)
            init_loss = 0.0
            final_loss = 0.0

            for ep in range(max(1, epochs)):
                opt.zero_grad()
                w_rec_eff = torch.abs(self.W_rec) * self.dale_sign.unsqueeze(0) * 0.38
                w_fwd_eff = torch.abs(self.W_fwd) * self.dale_sign.unsqueeze(0) * 0.38
                # Unified daytime-aligned transition + counterfactual W_fwd prediction
                z = (xs @ self.W_in.T) + (hs @ w_rec_eff.T) + self.b_rec
                h_hat = (1.0 - self.alpha) * hs + self.alpha * torch.tanh(z)
                h_fwd_hat = hs @ w_fwd_eff.T
                loss = torch.mean(imps * ((h_hat - targets) ** 2 + 0.15 * (h_fwd_hat - targets) ** 2))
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
            "samples": len(samples),
            "init_loss": round(init_loss, 6),
            "final_loss": round(final_loss, 6),
            "variance_reduction_pct": round(reduction_pct, 2),
        }

    def synaptic_homeostasis_downscale(self, factor: float = 0.992) -> None:
        """Tononi & Cirelli (2014) NREM Synaptic Homeostasis Hypothesis (SHY)."""
        f = float(max(0.95, min(1.0, factor)))
        with self._lock, torch.no_grad():
            self.W_in.data.mul_(f)
            self.W_rec.data.mul_(f)
            self.W_out.data.mul_(f)

    def save_weights(self, path: Optional[Path] = None) -> None:
        target = Path(path) if path else self.weights_path
        if target is None:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{threading.get_ident()}.tmp")
        with self._lock:
            torch.save(self.state_dict(), str(tmp))
        os.replace(tmp, target)

    def load_weights(self, path: Optional[Path] = None) -> None:
        target = Path(path) if path else self.weights_path
        if target is None or not target.exists():
            return
        try:
            state = torch.load(str(target), map_location=self.dev, weights_only=True)
            self.load_state_dict(state, strict=False)
        except Exception:
            pass

    def check_canon_integrity(self) -> Tuple[bool, str]:
        """Verifies exact 43,152 physical synapses and NaN/Inf-free numeric state."""
        syn = self.count_synapses()
        if syn != 43152:
            return False, f"Szinapszis-szám eltérés: {syn} != 43152"
        for name, param in self.named_parameters():
            if not bool(torch.isfinite(param).all().item()):
                return False, f"Nem-véges (NaN/Inf) súly tenzor: {name}"
        if not bool(torch.isfinite(self.h).all().item()):
            return False, "Nem-véges (NaN/Inf) állapotvektor: h"
        return True, "OK"
