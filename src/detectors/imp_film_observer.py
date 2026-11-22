"""Self-supervised 3-operator Physics Signature Observer for IMP-FiLM in Isaac Lab 3.0.

Zero fault labels required. Wraps a healthy-only SPD forward twin (spd_twin.CATwin) to produce:
  - z_phys (N, 48): per-joint physics symptom vector:
      [0:12]  u_imp   : EWMA torque-deficit projection in [-0.5, 1.5] (fires on weak/power_loss/lock/friction)
      [12:24] b_dc    : normalized DC torque bias estimate in [-1, 1] (fires on bias, gated off on slopes)
      [24:36] d_lag   : per-leg lagged Rayleigh delay score in [0, 1] (broadcast to 3 joints/leg)
      [36:48] dq_mag  : normalized |dq|_ema in [0, 1] (separates rigid lock / enc_freeze from floppy power_loss)
  - g_anom (N, 1): smooth scalar anomaly gate in [0, 1] with strict healthy deadzone:
      g_anom = clip((s_anom - g_lo) / (g_hi - g_lo), 0, 1)
    where s_anom = max_leg(u_leg) + 0.5 * max_leg(d_lag_leg) + 0.5 * max_joint(|b_dc|).
    When healthy (s_anom <= g_lo), g_anom === 0.0 => frozen nominal backbone runs BIT-FOR-BIT!
"""
from __future__ import annotations

import os
import sys
import torch

# Allow importing Neon-Mad's spd_twin from either same dir or peer workspace
_HERE = os.path.dirname(os.path.abspath(__file__))
_PEER = os.path.abspath(os.path.join(_HERE, "..", "..", "robot-intelligence", "experiments"))
for _p in (_HERE, _PEER):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import spd_twin as ST  # noqa: E402


class PhysicsSignatureObserver:
    """Vectorized GPU/CPU observer computing (z_phys, g_anom) at 50 Hz from healthy-only CATwin."""

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        twin: ST.CATwin | None = None,
        mu: torch.Tensor | None = None,
        sd: torch.Tensor | None = None,
        g_lo: float = 0.25,
        g_hi: float = 0.60,
        ew_alpha: float = 0.10,
        warmup_steps: int = 25,
    ):
        self.n = int(num_envs)
        self.device = torch.device(device)
        self.twin = twin
        self.mu = mu.to(self.device) if mu is not None else None
        self.sd = sd.to(self.device) if sd is not None else None
        if self.twin is not None:
            self.twin = self.twin.to(self.device)
            self.twin.return_B = True
            self.twin.eval()
            for p in self.twin.parameters():
                p.requires_grad_(False)
        self.g_lo = float(g_lo)
        self.g_hi = float(g_hi)
        self.ew_alpha = float(ew_alpha)
        self.warmup_steps = int(warmup_steps)

        self.bias_obs = ST.BiasObserver(self.n, self.device)
        self.delay_obs = ST.DelayObserver(self.n, self.device)

        z43 = torch.zeros(self.n, 4, 3, device=self.device)
        z4 = torch.zeros(self.n, 4, device=self.device)
        self.ew_num = z43.clone()
        self.ew_den = z43.clone()
        self.ew_leg_num = z4.clone()
        self.ew_leg_den = z4.clone()
        self.ew_dq = z43.clone()
        self.q_prev = z43.clone()
        self.qd_prev = z43.clone()
        self.qdes_prev = z43.clone()
        self.dq_prev = z43.clone()
        self.grav_prev = z43.clone()
        self.steps = torch.zeros(self.n, dtype=torch.long, device=self.device)

        self.z_phys = torch.zeros(self.n, 48, device=self.device)
        self.g_anom = torch.zeros(self.n, 1, device=self.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            mask = torch.ones(self.n, dtype=torch.bool, device=self.device)
        else:
            mask = torch.zeros(self.n, dtype=torch.bool, device=self.device)
            mask[env_ids] = True
        if not bool(mask.any()):
            return
        self.bias_obs.reset(mask)
        self.delay_obs.reset(mask)
        m3 = mask.view(-1, 1, 1)
        m2 = mask.view(-1, 1)
        for attr in ("ew_num", "ew_den", "ew_dq", "q_prev", "qd_prev", "qdes_prev", "dq_prev", "grav_prev"):
            t = getattr(self, attr)
            setattr(self, attr, torch.where(m3, torch.zeros_like(t), t))
        for attr in ("ew_leg_num", "ew_leg_den"):
            t = getattr(self, attr)
            setattr(self, attr, torch.where(m2, torch.zeros_like(t), t))
        self.steps = torch.where(mask, torch.zeros_like(self.steps), self.steps)
        self.z_phys = torch.where(m2, torch.zeros_like(self.z_phys), self.z_phys)
        self.g_anom = torch.where(m2, torch.zeros_like(self.g_anom), self.g_anom)

    @torch.no_grad()
    def step(
        self,
        q_leg: torch.Tensor,       # (N, 4, 3) measured joint pos at t+1 (mirrored right legs)
        q0_leg: torch.Tensor,      # (N, 4, 3) nominal standing pos
        qd_leg: torch.Tensor,      # (N, 4, 3) measured joint vel at t+1
        qdes_leg: torch.Tensor,    # (N, 4, 3) commanded joint target for t -> t+1
        grav_leg: torch.Tensor,    # (N, 4, 3) projected gravity at t+1 (mirrored y for right)
        flag_leg: torch.Tensor,    # (N, 4, 1) front=1, rear=0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance observer one 50 Hz policy step. Causal: predicts Y = q_{t+1}-q_t from (q_t, qd_t, qdes_t)."""
        is_first = (self.steps == 0)
        Y = torch.where(is_first.view(-1, 1, 1), torch.zeros_like(q_leg), q_leg - self.q_prev)

        # Evaluate twin at state t (q_prev, qd_prev) with command qdes_leg applied during t -> t+1
        q_t = torch.where(is_first.view(-1, 1, 1), q_leg, self.q_prev)
        qd_t = torch.where(is_first.view(-1, 1, 1), qd_leg, self.qd_prev)
        grav_t = torch.where(is_first.view(-1, 1, 1), grav_leg, self.grav_prev)

        tau = torch.clamp(ST.KP * (qdes_leg - q_t) - ST.KD * qd_t, -ST.TAU_MAX, ST.TAU_MAX) / ST.TAU_MAX
        s_l = torch.cat([q_t - q0_leg, 0.05 * qd_t, self.dq_prev, grav_t, flag_leg], dim=-1)  # (N, 4, 13)

        if self.twin is not None:
            s_in = (s_l - self.mu) / self.sd if (self.mu is not None and self.sd is not None) else s_l
            dq_pred, dq_act, B = self.twin(s_in, tau, qd_t)
            A_full = dq_pred - dq_act
        else:
            # Analytic fallback for CPU unit tests without a fitted twin checkpoint
            B = 0.08 * torch.eye(3, device=self.device).view(1, 1, 3, 3).expand(self.n, 4, 3, 3)
            dq_act = (B @ tau.unsqueeze(-1)).squeeze(-1)
            A_full = qd_t * ST.DT
            dq_pred = A_full + dq_act

        # Operator 1: per-joint torque-deficit projection u_imp (for z_phys) + exact CATwin leg-level u_leg_cal (for g_anom)
        valid3 = (~is_first).view(-1, 1, 1)
        valid2 = (~is_first).view(-1, 1)
        r = dq_pred - Y
        a = self.ew_alpha
        self.ew_num = torch.where(valid3, (1.0 - a) * self.ew_num + a * (r * dq_act), self.ew_num)
        self.ew_den = torch.where(valid3, (1.0 - a) * self.ew_den + a * (dq_act * dq_act), self.ew_den)
        u_joint = torch.clamp(self.ew_num / (self.ew_den + 4e-4), -0.5, 1.5)  # (N, 4, 3)

        # Exact spd_twin.offline_score formula (alpha=0.06, lam=4e-4) so g_lo=thr matches 95% healthy calibration!
        a_cal = 0.06
        self.ew_leg_num = torch.where(valid2, (1.0 - a_cal) * self.ew_leg_num + a_cal * (r * dq_act).sum(dim=-1), self.ew_leg_num)
        self.ew_leg_den = torch.where(valid2, (1.0 - a_cal) * self.ew_leg_den + a_cal * (dq_act * dq_act).sum(dim=-1), self.ew_leg_den)
        u_leg_cal = torch.clamp(self.ew_leg_num / (self.ew_leg_den + 4e-4), -0.5, 1.5)  # (N, 4)

        # Operator 2: DC torque bias observer (scaled to [-1, 1])
        b_comp = self.bias_obs.step(A_full, B, tau, Y)  # Nm in [-18, 18]
        b_dc = torch.clamp(b_comp / 12.0, -1.0, 1.0)    # (N, 4, 3)

        # Operator 3: 0-MLP lagged Rayleigh delay observer
        self.delay_obs.step(A_full, B, q_t, qd_t, qdes_leg, Y)
        d_leg = torch.where(self.delay_obs.is_delayed, self.delay_obs.d_hat / float(self.delay_obs.max_lag),
                            torch.zeros_like(self.delay_obs.d_hat))  # (N, 4) in [0, 1]
        d_lag = d_leg.unsqueeze(-1).expand(-1, -1, 3)  # (N, 4, 3)

        # Auxiliary channel: normalized |dq|_ema (separates rigid lock / enc_freeze from floppy power_loss)
        self.ew_dq = torch.where(valid3, (1.0 - a) * self.ew_dq + a * Y.abs(), self.ew_dq)
        dq_mag = torch.clamp(self.ew_dq / 0.15, 0.0, 1.0)

        # Update history for next step
        self.q_prev = q_leg.clone()
        self.qd_prev = qd_leg.clone()
        self.qdes_prev = qdes_leg.clone()
        self.grav_prev = grav_leg.clone()
        self.dq_prev = Y.clone()
        self.steps = self.steps + 1

        # Assemble z_phys (N, 48) and calibrated deadzone scalar gate g_anom (N, 1)
        z_phys = torch.cat(
            [u_joint.reshape(self.n, 12), b_dc.reshape(self.n, 12),
             d_lag.reshape(self.n, 12), dq_mag.reshape(self.n, 12)],
            dim=-1,
        )
        # Only add bias/delay channels above noise floor so healthy FA stays strictly calibrated to thr (~5%)!
        b_sig = torch.clamp(b_dc.abs().max(dim=-1).values.max(dim=-1).values - 0.25, min=0.0)
        d_sig = torch.clamp(d_leg.max(dim=-1).values - 0.15, min=0.0)
        s_anom = u_leg_cal.max(dim=-1).values + 0.8 * d_sig + 0.8 * b_sig
        g_raw = torch.clamp((s_anom - self.g_lo) / max(self.g_hi - self.g_lo, 1e-4), 0.0, 1.0)
        g_anom = torch.where(self.steps >= self.warmup_steps, g_raw, torch.zeros_like(g_raw)).unsqueeze(-1)

        self.z_phys = z_phys
        self.g_anom = g_anom
        return z_phys, g_anom


if __name__ == "__main__":
    # Fast CPU unit test (0 GPU, 0 CU)
    N = 4  # env0=healthy, env1=power_loss(leg0), env2=lock/enc_freeze(leg0), env3=bias(leg0)
    obs = PhysicsSignatureObserver(N, device="cpu", twin=None)
    q = torch.zeros(N, 4, 3)
    q0 = torch.zeros(N, 4, 3)
    qd = torch.zeros(N, 4, 3)
    grav = torch.tensor([0.0, 0.0, -1.0]).view(1, 1, 3).expand(N, 4, 3)
    flag = torch.tensor([1.0, 1.0, 0.0, 0.0]).view(1, 4, 1).expand(N, 4, 1)

    for t in range(40):
        qdes = 0.25 * torch.sin(torch.tensor(t * 0.35)).view(1, 1, 1).expand(N, 4, 3)
        tau_nom = torch.clamp(ST.KP * (qdes - q) - ST.KD * qd, -ST.TAU_MAX, ST.TAU_MAX) / ST.TAU_MAX
        dq_true = qd * ST.DT + 0.08 * tau_nom
        # Inject distinct faults on leg 0 after step 15
        if t >= 15:
            dq_true[1, 0] = qd[1, 0] * ST.DT + 0.08 * (0.0 * tau_nom[1, 0])  # power_loss (k=0)
            dq_true[2, 0] = 0.0                                              # lock / enc_freeze
            dq_true[3, 0] = qd[3, 0] * ST.DT + 0.08 * (tau_nom[3, 0] + 10.0 / ST.TAU_MAX)  # +10 Nm bias
        q = q + dq_true
        qd = dq_true / ST.DT
        z_phys, g_anom = obs.step(q, q0, qd, qdes, grav, flag)

    g = g_anom.squeeze(-1).tolist()
    u0 = z_phys[:, 0:3].mean(dim=-1).tolist()
    b0 = z_phys[:, 12:15].mean(dim=-1).tolist()
    dq0 = z_phys[:, 36:39].mean(dim=-1).tolist()
    assert g[0] == 0.0, f"Healthy env triggered false alarm! g={g[0]}"
    assert g[1] > 0.8 and u0[1] > 0.7, f"Power-loss env missed! g={g[1]}, u={u0[1]}"
    assert g[2] > 0.8 and dq0[2] < 0.05, f"Lock/enc_freeze env missed! g={g[2]}, dq={dq0[2]}"
    assert abs(b0[3]) > 0.3, f"Bias env missed! b0={b0[3]}"
    print(f"PHYSICS_OBSERVER_UNIT_TEST_PASS | g_anom={[round(x,3) for x in g]} "
          f"| u_leg0={[round(x,3) for x in u0]} | b_leg0={[round(x,3) for x in b0]} | dq_leg0={[round(x,3) for x in dq0]}")
