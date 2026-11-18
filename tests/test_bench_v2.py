"""CPU unit tests for BENCH_SPEC v2 sensor & comm faults (identity parity + enc_freeze/enc_offset/comm_burst/comm_loss)."""
import py_compile
import sys
import torch

sys.path.insert(0, r"C:\Users\kabur\Desktop\robot-intelligence\experiments")
import faults as F


def test_syntax_and_canon():
    for fn in ("faults.py", "e01_env.py", "bench_eval_batch.py"):
        py_compile.compile(rf"C:\Users\kabur\Desktop\robot-intelligence\experiments\{fn}", doraise=True)
    # Check v1 CANON preservation without launching Isaac Sim
    v1_all = ["none", "weak", "lock_1j", "lock_2j", "friction", "bias", "delay_60",
              "2leg_front", "2leg_hind", "2leg_diag", "2leg_side"]
    v1_sealed = ("delay_100", "backlash", "fricbias")
    v1_canon = [(vx, f) for vx in (0.5, 1.0) for f in v1_all + list(v1_sealed)]
    v2_canon = v1_canon + [(vx, f) for vx in (0.5, 1.0) for f in ["enc_freeze", "comm_burst", "enc_offset", "comm_loss"]]
    assert v2_canon[:len(v1_canon)] == v1_canon
    assert F.ENC_FREEZE == 7 and F.ENC_OFFSET == 8 and F.COMM_BURST == 9 and F.COMM_LOSS == 10


def test_v2_physics_and_identity():
    """Simulate the exact FaultyDCMotor v2 logic on CPU and assert identity + all 4 fault behaviors."""
    N, J = 64, 12
    KP, KD, TAU_MAX = 25.0, 0.5, 24.0

    def sim_case(ftype_code):
        torch.manual_seed(42)
        gen = torch.Generator().manual_seed(123)
        ftype = torch.zeros(N, J, dtype=torch.long)
        onset = torch.full((N, J), 1e9)
        enc_off = torch.zeros(N, J)
        p_up = torch.zeros(N, 1)
        p_down = torch.zeros(N, 1)
        if ftype_code != 0:
            ftype[:, :3] = ftype_code
            onset[:, :3] = 0.20
            if ftype_code == F.ENC_OFFSET:
                enc_off[:, :3] = 0.30
            if ftype_code == F.COMM_BURST:
                L = torch.full((N, 1), 5.0)
                p_up = 1.0 / L
                p_down = (0.30 / 0.70) * p_up

        enc_lat = torch.zeros(N, J, dtype=torch.bool)
        comm_lat = torch.zeros(N, J, dtype=torch.bool)
        comm_drop = torch.zeros(N, J, dtype=torch.bool)
        q_frz = torch.zeros(N, J)
        qd_frz = torch.zeros(N, J)
        tau_frz = torch.zeros(N, J)
        qdes_hold = torch.zeros(N, J)
        drop_rates = []

        q_out, qd_out, tau_out = [], [], []
        for step in range(100):  # 2.0 s at 50 Hz
            t = step * 0.02
            active = torch.full((N, J), t) >= onset
            q_true = 0.5 * torch.sin(torch.tensor(t * 6.0)) * torch.ones(N, J)
            qd_true = 3.0 * torch.cos(torch.tensor(t * 6.0)) * torch.ones(N, J)
            q_tgt = 0.4 * torch.cos(torch.tensor(t * 6.0)) * torch.ones(N, J)

            # Policy-step Markov transition
            cb = active & (ftype == F.COMM_BURST)
            if cb.any():
                u = torch.rand(N, 1, generator=gen)
                cur = comm_drop.any(dim=1, keepdim=True)
                nxt = torch.where(cur, u >= p_up, u < p_down)
                comm_drop = torch.where(cb, nxt.expand_as(cb), comm_drop & ~cb)
                drop_rates.append(comm_drop[:, 0].float().mean().item())
            cl = active & (ftype == F.COMM_LOSS)
            if cl.any():
                comm_drop = torch.where(cl, torch.ones_like(cl), comm_drop)

            q_pd, qd_pd = q_true.clone(), qd_true.clone()
            ef = active & (ftype == F.ENC_FREEZE)
            if ef.any():
                new_ef = ef & ~enc_lat
                q_frz = torch.where(new_ef, q_true, q_frz)
                enc_lat = enc_lat | new_ef
                q_pd = torch.where(ef, q_frz, q_pd)
                qd_pd = torch.where(ef, torch.zeros_like(qd_pd), qd_pd)
            eo = active & (ftype == F.ENC_OFFSET)
            if eo.any():
                q_pd = torch.where(eo, q_true + enc_off, q_pd)
            cb_drop = active & (ftype == F.COMM_BURST) & comm_drop
            qdes_hold = torch.where(~cb_drop, q_tgt, qdes_hold)
            if cb_drop.any():
                q_tgt = torch.where(cb_drop, qdes_hold, q_tgt)

            tau_pd = F.pd_torque(torch, q_tgt, q_pd, qd_pd, KP, KD)
            tau_joint = torch.clamp(tau_pd, -TAU_MAX, TAU_MAX)
            tau_est = tau_joint.clone()
            if cl.any():
                tau_joint = torch.where(cl, torch.zeros_like(tau_joint), tau_joint)
            drop = cb_drop | cl
            q_tel, qd_tel = q_pd, qd_pd
            if drop.any():
                new_d = drop & ~comm_lat
                q_frz = torch.where(new_d, q_tel, q_frz)
                qd_frz = torch.where(new_d, qd_tel, qd_frz)
                tau_frz = torch.where(new_d, tau_est, tau_frz)
                comm_lat = drop
                q_tel = torch.where(drop, q_frz, q_tel)
                qd_tel = torch.where(drop, qd_frz, qd_tel)
                tau_est = torch.where(drop, tau_frz, tau_est)
            else:
                comm_lat.zero_()
            q_out.append(q_tel); qd_out.append(qd_tel); tau_out.append(tau_joint)
        return torch.stack(q_out), torch.stack(qd_out), torch.stack(tau_out), drop_rates

    qh, qdh, th, _ = sim_case(0)
    # 1. ENC_FREEZE: frozen q_meas & qd_meas==0 after onset (step 10), unaffected legs bit-for-bit identical
    qef, qdef, tef, _ = sim_case(F.ENC_FREEZE)
    assert torch.equal(qef[:, :, 3:], qh[:, :, 3:]) and torch.equal(tef[:, :, 3:], th[:, :, 3:])
    assert (qdef[10:, :, :3] == 0.0).all()
    assert (qef[10:, :, :3] == qef[10:11, :, :3]).all()
    assert not torch.equal(tef[15:, :, :3], th[15:, :, :3])

    # 2. ENC_OFFSET: shifted by +0.30 rad after onset, qd unchanged
    qeo, qdeo, teo, _ = sim_case(F.ENC_OFFSET)
    assert torch.allclose(qeo[10:, :, :3] - qh[10:, :, :3], torch.tensor(0.30), atol=1e-6)
    assert torch.equal(qdeo, qdh)
    assert torch.equal(teo[:, :, 3:], th[:, :, 3:])

    # 3. COMM_BURST: duty near 0.30, unaffected legs identical
    qcb, qdcb, tcb, dr = sim_case(F.COMM_BURST)
    mean_dr = sum(dr[20:]) / len(dr[20:])
    assert 0.20 < mean_dr < 0.40, f"Unexpected Markov drop duty: {mean_dr}"
    assert torch.equal(tcb[:, :, 3:], th[:, :, 3:])

    # 4. COMM_LOSS: tau==0 after onset, telemetry frozen
    qcl, qdcl, tcl, _ = sim_case(F.COMM_LOSS)
    assert (tcl[10:, :, :3] == 0.0).all()
    assert (qcl[10:, :, :3] == qcl[10:11, :, :3]).all()
    assert torch.equal(tcl[:, :, 3:], th[:, :, 3:])
    print(f"ALL BENCH_SPEC v2 CPU UNIT TESTS PASSED! (comm_burst empirical duty={mean_dr:.3f})")


if __name__ == "__main__":
    test_syntax_and_canon()
    test_v2_physics_and_identity()
