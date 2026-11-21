"""Control-affine per-leg SPD healthy twin (neon M12v2, reproduced in E14) as a deployable fault detector.

Per leg l (right legs mirrored: hip angle/velocity/target sign flipped, gravity y flipped; front/rear flag):
  s_l = [q_l - q0_l, 0.05 qd_l, dq_prev_l, grav_l, flag]  (13)
  tau_l = clip(KP (qdes_next_l - q_l) - KD qd_l, +-TAU_MAX) / TAU_MAX
  dq_pred = qd_l dt + A(s_l) + B(s_l) tau_l,   B = L L^T (SPD),   dq_act = B tau_l
  r = dq_pred - dq_meas;  u_l = EWMA(<r, dq_act>) / (EWMA(|dq_act|^2) + lam)     (torque-deficit MAP estimate)
Alarm: max_l u_l > thr (95% healthy-episode max) after the warm-up; latch argmax_l u_l (single-net, neon_008).
Fit: fit_from_detect_files(...) on healthy e08_detect logs of the deployed policy (deployment command distribution).
"""
import math

import torch

KP, KD, TAU_MAX, DT = 25.0, 0.5, 24.0, 0.02
RIGHT, FRONT = (1, 3), (0, 1)


class CATwin(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(13, 64), torch.nn.ELU(), torch.nn.Linear(64, 32),
                                       torch.nn.ELU(), torch.nn.Linear(32, 9))

    def forward(self, s, tau, qd):
        out = self.net(s)
        A = out[..., :3] + qd * DT
        raw = out[..., 3:]
        d = torch.nn.functional.softplus(raw[..., 0:3]) * 0.5
        z = torch.zeros_like(d[..., 0])
        L = torch.stack([torch.stack([d[..., 0], z, z], -1),
                         torch.stack([raw[..., 3] * 0.25, d[..., 1], z], -1),
                         torch.stack([raw[..., 4] * 0.25, raw[..., 5] * 0.25, d[..., 2]], -1)], -2)
        B = L @ L.transpose(-1, -2)
        dq_act = (B @ tau.unsqueeze(-1)).squeeze(-1)
        if getattr(self, "return_B", False):
            return A + dq_act, dq_act, B
        return A + dq_act, dq_act


class BiasObserver:
    """M19v3 AFFINE-SPD torque-space bias observer (neon_009), per leg in the twin's mirrored joint space.
    All tensors (N, 4, 3); call step() once per policy step with the twin's A_full (= pred - B tau), B, tau (normalised
    commanded torque), Y (measured dq). Returns the compensation b_comp [Nm] to subtract from the PD target as
    q_des_eff = q_des - b_comp / KP."""

    def __init__(self, n, device, beta=0.10, lam_u=5.0):
        z = torch.zeros(n, 4, 3, device=device)
        self.beta, self.lam_u = beta, lam_u
        self.mx, self.my, self.mxy, self.mxx = z.clone(), z.clone(), z.clone(), z.clone()
        self.dq_ew, self.bi_ew, self.bi_abs, self.b_int = z.clone(), z.clone(), z.clone(), z.clone()
        self.I = 2e-4 * torch.eye(3, device=device)

    def reset(self, mask):                       # mask (N,) bool
        m = mask.view(-1, 1, 1)
        for k in ("mx", "my", "mxy", "mxx", "dq_ew", "bi_ew", "bi_abs", "b_int"):
            setattr(self, k, torch.where(m, torch.zeros_like(getattr(self, k)), getattr(self, k)))

    def _solve(self, B, v):
        Bt = B.transpose(-1, -2)
        return torch.linalg.solve(Bt @ B + self.I, (Bt @ v.unsqueeze(-1))).squeeze(-1)

    def step(self, A_full, B, tau, Y):
        b = self.beta
        x = TAU_MAX * tau
        r = A_full + (B @ tau.unsqueeze(-1)).squeeze(-1) - Y
        y = torch.clamp(-TAU_MAX * self._solve(B, r), -24.0, 24.0)
        self.mx = (1 - b) * self.mx + b * x
        self.my = (1 - b) * self.my + b * y
        self.mxy = (1 - b) * self.mxy + b * x * y
        self.mxx = (1 - b) * self.mxx + b * x * x
        u_hat = torch.clamp(-(self.mxy - self.mx * self.my) / (torch.clamp(self.mxx - self.mx ** 2, min=0.0) + self.lam_u),
                            0.0, 1.2)
        tau_model = (x + self.b_int) / TAU_MAX
        r_cl = A_full + (B @ tau_model.unsqueeze(-1)).squeeze(-1) - Y
        err_cl = torch.clamp(-TAU_MAX * self._solve(B, r_cl), -12.0, 12.0)
        self.dq_ew = 0.9 * self.dq_ew + 0.1 * Y.abs()
        lock_v = torch.clamp((self.dq_ew - 0.008) / 0.015, 0.0, 1.0)
        def_v = torch.clamp(1 - (u_hat - 0.45) / 0.35, 0.0, 1.0)
        b_inst = torch.clamp(y + u_hat * x, -20.0, 20.0)
        self.bi_ew = (1 - b) * self.bi_ew + b * b_inst
        self.bi_abs = (1 - b) * self.bi_abs + b * b_inst.abs()
        coh = self.bi_ew.abs() / (self.bi_abs + 1.0)
        gate = coh ** 2 * lock_v * def_v
        self.b_int = torch.clamp((1 - 0.002 - 0.08 * (1 - gate)) * self.b_int + 0.25 * gate * err_cl, -18.0, 18.0)
        return torch.sign(self.b_int) * torch.clamp(self.b_int.abs() - 0.6, min=0.0)


class DelayObserver:
    """OP-RL Katman 1 (M17v2): 1-pass 0-MLP lagged Rayleigh delay estimator using the same SPD twin's (A_full, B).
    All tensors (N, 4, 3) in mirrored leg space. Detects pure transport delay d in {2..max_lag} steps (40-100 ms)
    while rejecting weak/lock/viscous-friction via lagged Rayleigh gain k_hat^(d) > 0.72."""

    def __init__(self, n, device, max_lag=5, alpha=0.10, lam=4e-4, res_ratio=0.25, k_min=0.80, k_max=1.20, res_min=2e-4):
        L = max_lag + 1
        self.max_lag, self.alpha, self.lam = max_lag, alpha, lam
        self.res_ratio, self.k_min, self.k_max, self.res_min = res_ratio, k_min, k_max, res_min
        self.qdes_hist = torch.zeros(n, L, 4, 3, device=device)
        self.ew_res2 = torch.zeros(n, L, 4, device=device)
        self.ew_rd = torch.zeros(n, L, 4, device=device)
        self.ew_dd = torch.zeros(n, L, 4, device=device)
        self.steps = torch.zeros(n, dtype=torch.long, device=device)
        self.is_delayed = torch.zeros(n, 4, dtype=torch.bool, device=device)
        self.d_hat = torch.zeros(n, 4, device=device)

    def reset(self, mask):                       # mask (N,) bool
        if not bool(mask.any()):
            return
        m4 = mask.view(-1, 1, 1, 1)
        m3 = mask.view(-1, 1, 1)
        m2 = mask.view(-1, 1)
        self.qdes_hist = torch.where(m4, torch.zeros_like(self.qdes_hist), self.qdes_hist)
        self.ew_res2 = torch.where(m3, torch.zeros_like(self.ew_res2), self.ew_res2)
        self.ew_rd = torch.where(m3, torch.zeros_like(self.ew_rd), self.ew_rd)
        self.ew_dd = torch.where(m3, torch.zeros_like(self.ew_dd), self.ew_dd)
        self.steps = torch.where(mask, torch.zeros_like(self.steps), self.steps)
        self.is_delayed = torch.where(m2, torch.zeros_like(self.is_delayed), self.is_delayed)
        self.d_hat = torch.where(m2, torch.zeros_like(self.d_hat), self.d_hat)

    def step(self, A_full, B, ql, qdl, qdes_l, Y):
        # Push current qdes_l into ring buffer; on first step after reset fill whole history with qdes_l
        first = (self.steps == 0).view(-1, 1, 1, 1)
        shifted = torch.cat([qdes_l.unsqueeze(1), self.qdes_hist[:, :-1]], dim=1)
        self.qdes_hist = torch.where(first, qdes_l.unsqueeze(1).expand_as(self.qdes_hist), shifted)
        self.steps = self.steps + 1

        tau_d = torch.clamp(KP * (self.qdes_hist - ql.unsqueeze(1)) - KD * qdl.unsqueeze(1),
                            -TAU_MAX, TAU_MAX) / TAU_MAX                                # (N, L, 4, 3)
        dq_act_d = (B.unsqueeze(1) @ tau_d.unsqueeze(-1)).squeeze(-1)                   # (N, L, 4, 3)
        r_d = (A_full.unsqueeze(1) + dq_act_d) - Y.unsqueeze(1)                         # (N, L, 4, 3)
        res2 = (r_d ** 2).sum(-1)                                                       # (N, L, 4)
        rd = (r_d * dq_act_d).sum(-1)
        dd = (dq_act_d ** 2).sum(-1)

        a = self.alpha
        self.ew_res2 = (1 - a) * self.ew_res2 + a * res2
        self.ew_rd = (1 - a) * self.ew_rd + a * rd
        self.ew_dd = (1 - a) * self.ew_dd + a * dd

        k_hat = 1.0 - self.ew_rd / (self.ew_dd + self.lam)                              # (N, L, 4)
        best_res, best_idx = self.ew_res2[:, 2:, :].min(dim=1)                          # lags 2..max_lag
        best_lag = (best_idx + 2).float()
        best_k = k_hat[:, 2:, :].gather(1, best_idx.unsqueeze(1)).squeeze(1)
        res0 = self.ew_res2[:, 0, :]
        ready = (self.steps > self.max_lag + 3).unsqueeze(1)
        is_del = ready & (res0 > self.res_min) & (best_res < self.res_ratio * res0) & (best_k > self.k_min) & (best_k < self.k_max)
        self.is_delayed = is_del
        self.d_hat = torch.where(is_del, best_lag, torch.zeros_like(best_lag))
        return self.is_delayed, self.d_hat


def _mirror(leg_joints, device):
    sg = torch.ones(4, 3, device=device)
    sg[list(RIGHT), 0] = -1.0
    gs = torch.ones(4, 3, device=device)
    gs[list(RIGHT), 1] = -1.0
    flag = torch.tensor([1.0 if l in FRONT else -1.0 for l in range(4)], device=device)
    return sg, gs, flag


def leg_features(q, qd, qdes_next, dq_prev, grav, leg_joints):
    """q, qd, qdes_next, dq_prev: (..., 12) (q, qdes relative to q0); grav (..., 3).
    Returns S (..., 4, 13), tau (..., 4, 3), qd_l (..., 4, 3), sign (4, 3) for mirroring targets."""
    sg, gs, flag = _mirror(leg_joints, q.device)
    lj = leg_joints
    ql, qdl, qnl, dpl = q[..., lj] * sg, qd[..., lj] * sg, qdes_next[..., lj] * sg, dq_prev[..., lj] * sg
    gl = grav.unsqueeze(-2) * gs                                            # (..., 4, 3)
    fl = flag.expand(*q.shape[:-1], 4).unsqueeze(-1)
    S = torch.cat([ql, 0.05 * qdl, dpl, gl, fl], -1)
    tau = torch.clamp(KP * (qnl - ql) - KD * qdl, -TAU_MAX, TAU_MAX) / TAU_MAX
    return S, tau, qdl, sg


def offline_inputs(d):
    """From an e08_detect log (x: q-q0, qd, qdes-q0, grav, sin, cos): S, tau, qd_l, Y (N, T-1, 4, .)."""
    x = d["x"].float()
    q, qd, qdes, g = x[..., 0:12], x[..., 12:24], x[..., 24:36], x[..., 36:39]
    dqp = torch.cat([torch.zeros_like(q[:, :1]), q[:, 1:] - q[:, :-1]], 1)
    S, tau, qdl, sg = leg_features(q[:, :-1], qd[:, :-1], qdes[:, 1:], dqp[:, :-1], g[:, :-1], d["leg_joints"])
    Y = (q[:, 1:] - q[:, :-1])[..., d["leg_joints"]] * sg
    return S, tau, qdl, Y


def ewma_t(x, a):
    s, out = torch.zeros_like(x[:, 0]), []
    for t in range(x.shape[1]):
        s = (1 - a) * s + a * x[:, t]
        out.append(s)
    return torch.stack(out, 1)


def fit_from_detect_files(files, epochs=18, alpha=0.06, lam=4e-4, warm=25, seed=0):
    """files: list of loaded e08_detect dicts (healthy). Envs [0, N/2) of every file train, [N/2, N) calibrate."""
    tr, cal = [], []
    for d in files:
        S, tau, qdl, Y = offline_inputs(d)
        ok = d["alive"][:, 1:]
        h = S.shape[0] // 2
        tr.append((S[:h][ok[:h]].reshape(-1, 13), tau[:h][ok[:h]].reshape(-1, 3), qdl[:h][ok[:h]].reshape(-1, 3),
                   Y[:h][ok[:h]].reshape(-1, 3)))
        cal.append(d)
    St, Tt, Qt, Yt = (torch.cat([t[i] for t in tr]) for i in range(4))
    mu, sd, ysd = St.mean(0), St.std(0) + 1e-6, Yt.std(0) + 1e-6
    torch.manual_seed(seed)
    net = CATwin()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(epochs):
        perm = torch.randperm(St.shape[0])
        for i in range(0, St.shape[0], 8192):
            b = perm[i:i + 8192]
            pred, _ = net((St[b] - mu) / sd, Tt[b], Qt[b])
            loss = (((pred - Yt[b]) / ysd) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    mx = []
    for d in cal:
        u = offline_score(net, mu, sd, d, alpha, lam)
        N = u.shape[0]
        ok = d["alive"][N // 2:].clone()
        ok[:, :warm] = False
        m = torch.where(ok.unsqueeze(-1), u[N // 2:], torch.full_like(u[N // 2:], -1e9)).amax(-1).amax(-1)
        mx.append(m)
    thr = torch.quantile(torch.cat(mx), 0.95).item()
    return {"kind": "spd", "state_dict": net.state_dict(), "mu": mu, "sd": sd, "thr": thr, "alpha": alpha, "lam": lam,
            "warm": warm}


def offline_score(net, mu, sd, d, alpha=0.06, lam=4e-4):
    S, tau, qdl, Y = offline_inputs(d)
    with torch.no_grad():
        pred, da = net((S - mu) / sd, tau, qdl)
    r = pred - Y
    er = ewma_t((r * da).sum(-1), alpha)
    ed = ewma_t((da ** 2).sum(-1), alpha)
    u = torch.clamp(er / (ed + lam), -0.5, 1.5)
    return torch.cat([torch.zeros_like(u[:, :1]), u], 1)                    # aligned to log step index (N, T, 4)
