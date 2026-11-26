"""FaultBench-Go2 evaluation, BATCHED: many (vx, fault) cells in ONE simulation launch and ONE rollout. Each cell gets
its own block of n envs (default 1024); per-env command and fault scenario. Same metrics and output format as
bench_eval.py (results/<study>/bench/<run>_vx<vx>_<fault>.pt, plus "evaluator": "batch").

  .venv/Scripts/python.exe experiments/bench_eval_batch.py --run <run_dir> --study e13 --set all

Scenario determinism: the fault generator is re-seeded per cell (EVAL_SEED + cell index in the canonical cell list), so
a cell's scenarios do not depend on which other cells share the batch. NOTE: scenarios differ from the single-cell
bench_eval.py files; never pair a batch file with a single-cell file (readers assert identical onsets).
Sealed TEST types need --unseal.
"""
import argparse
import math
import os
import re
import sys

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import torch  # noqa: E402
import gymnasium as gym  # noqa: E402
from isaaclab.app import launch_simulation  # noqa: E402

EVAL_SEED = 2000
SEALED_V1 = ("delay_100", "backlash", "fricbias")
SEALED_V2 = ("enc_offset", "comm_loss")
SEALED = SEALED_V1 + SEALED_V2
FAULTS_ALL = ["none", "weak", "lock_1j", "lock_2j", "friction", "bias", "delay_60",
              "2leg_front", "2leg_hind", "2leg_diag", "2leg_side"]
FAULTS_DEV = ["none", "weak", "lock_1j", "lock_2j", "friction", "bias", "delay_60"]
FAULTS_V2_DEV = ["enc_freeze", "comm_burst"]
# Append v2 cells AFTER v1 CANON so every v1 cell keeps its exact CANON index and scenario seed!
CANON = ([(vx, f) for vx in (0.5, 1.0) for f in FAULTS_ALL + list(SEALED_V1)]
         + [(vx, f) for vx in (0.5, 1.0) for f in FAULTS_V2_DEV + list(SEALED_V2)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--study", default="bench")
    p.add_argument("--set", default="all", choices=["all", "dev", "test"])
    p.add_argument("--cells", default="", help="explicit 'vx:fault,vx:fault' (overrides --set)")
    p.add_argument("--n", type=int, default=1024)
    p.add_argument("--max_envs", type=int, default=12288, help="envs per rollout (cells are chunked)")
    p.add_argument("--unseal", action="store_true")
    p.add_argument("--tag", default="")
    p.add_argument("--terrain", default="flat", choices=["flat", "slope", "rough"],
                   help="E17b: non-flat terrain with the same observations (no height scan): pyramid slopes "
                        "(0.10-0.25 rad) or random rough ground (2-6 cm); output tag gets _<terrain>")
    a = p.parse_args()
    if a.terrain != "flat" and not a.tag:
        a.tag = f"_{a.terrain}"

    import e01_env as E
    from e01_train import resolve_cfgs, latest_ckpt, apply_run_cfg, apply_run_agent_cfg, task_id, make_wrapper_cls
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg, \
        check_rsl_rl_version

    if a.cells:
        cells = [(float(c.split(":")[0]), c.split(":")[1]) for c in a.cells.split(",")]
    else:
        fl = {"all": FAULTS_ALL, "dev": FAULTS_DEV, "test": list(SEALED)}[a.set]
        cells = [(vx, f) for vx in (0.5, 1.0) for f in fl]
    for vx, f in cells:
        assert (vx, f) in CANON, (vx, f)
        assert f not in SEALED or a.unseal, "sealed TEST type: --unseal only for the single final opening"
    run_dir = a.run if os.path.isabs(a.run) else os.path.join(ROOT, a.run)
    out_dir = os.path.join(ROOT, "results", a.study, "bench")
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.basename(os.path.normpath(run_dir))
    cells = [c for c in cells if not os.path.exists(os.path.join(out_dir, f"{base}{a.tag}_vx{c[0]:g}_{c[1]}.pt"))]
    if not cells:
        print("[bench_batch] all cells exist")
        return
    per = max(1, a.max_envs // a.n)
    chunks = [cells[i:i + per] for i in range(0, len(cells), per)]
    n_env = a.n * len(chunks[0])

    arm = "healthnet" if base.startswith("healthnet_") else "blind"
    env_cfg, agent_cfg = resolve_cfgs(arm, "flat")
    if arm == "healthnet":
        agent_cfg.obs_groups = {"actor": ["policy_h"], "critic": ["policy_h"]}
    env_cfg.scene.num_envs = n_env
    env_cfg.fault_mode = "none"
    env_cfg.seed = EVAL_SEED
    env_cfg.curriculum.terrain_levels = None
    apply_run_cfg(env_cfg, run_dir)
    c = env_cfg.commands.base_velocity
    c.heading_command, c.rel_standing_envs, c.rel_heading_envs = True, 0.0, 1.0
    c.ranges.lin_vel_x, c.ranges.lin_vel_y, c.ranges.ang_vel_z = (0.5, 0.5), (0.0, 0.0), (-1.0, 1.0)
    env_cfg.events.push_robot = None
    E.set_terrain(env_cfg, a.terrain, EVAL_SEED)          # same definition as E17b (moved to e01_env)
    apply_run_agent_cfg(agent_cfg, run_dir)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    ck = latest_ckpt(run_dir)
    it = int(re.findall(r"model_(\d+)\.pt", ck)[0])

    with launch_simulation(env_cfg, {}):
        env = gym.make(task_id(arm, "flat"), cfg=env_cfg)
        if arm == "healthnet":
            env = make_wrapper_cls()(env, clip_actions=agent_cfg.clip_actions)
            env.hnet.load_state_dict(torch.load(os.path.join(run_dir, f"healthnet_{it}.pt"),
                                                map_location=env.unwrapped.device))
            env.hnet.eval()
            env.train_hnet = False
        else:
            env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg, log_dir=None)
        runner.load(ck, map_location=env.unwrapped.device)
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        u = env.unwrapped
        act = E._act(u)
        robot = u.scene["robot"]
        cmd_term = u.command_manager.get_term("base_velocity")
        dev, dt = u.device, u.step_dt
        mass = float(robot.data.body_mass.torch[0].sum())
        T = int(round(u.max_episode_length))
        det = bool(getattr(u.cfg, "fault_detector", False))
        hou = bool(getattr(u.cfg, "hou_disc_path", ""))
        for chunk in chunks:
            n = u.num_envs
            G = len(chunk)
            with torch.inference_mode():
                obs, _ = env.reset()
            vxs = torch.zeros(n, device=dev)
            for g, (vx, f) in enumerate(chunk):
                ids = torch.arange(g * a.n, (g + 1) * a.n, device=dev)
                u._fault_gen.manual_seed(EVAL_SEED + 7919 * CANON.index((vx, f)))
                u.cfg.fault_mode = "none" if f == "none" else f"bench:{f}"
                u._sample_faults(ids)
                vxs[ids] = vx
            if G * a.n < n:                                        # unused tail envs (last chunk): healthy, vx 0.5
                vxs[G * a.n:] = 0.5
            u.cfg.fault_mode = "none"
            cmd_term.vel_command_b[:, 0] = vxs
            cmd_term.vel_command_b[:, 1] = 0.0
            cmd_term.heading_target[:] = robot.data.heading_w.torch.clone()
            cmd_term.is_heading_env[:] = True
            cmd_term.is_standing_env[:] = False
            with torch.inference_mode():
                obs = env.get_observations()                      # commands changed after reset
            fp = act.fp
            sc = {k: getattr(fp, k).clone() for k in ("ftype", "k", "c_coulomb", "b_visc", "w_backlash", "onset")}
            sc["bias"], sc["delay"] = act.f_bias.clone(), act.f_delay.clone()
            faulty = sc["ftype"] > 0
            onset = torch.where(faulty, sc["onset"], torch.full_like(sc["onset"], 1e9)).min(dim=1).values
            healthy_cell = torch.zeros(n, dtype=torch.bool, device=dev)
            for g, (vx, f) in enumerate(chunk):
                if f == "none":
                    healthy_cell[g * a.n:(g + 1) * a.n] = True
            onset = torch.where(healthy_cell | ~faulty.any(1), torch.full_like(onset, 1.0), onset)
            leg_true = faulty[:, u._leg_joints].any(-1)
            h0 = robot.data.heading_w.torch.clone()
            f0 = torch.stack([torch.cos(h0), torch.sin(h0)], 1)
            alive = torch.ones(n, dtype=torch.bool, device=dev)
            fell_t = torch.full((n,), float("nan"), device=dev)
            err_sum, cnt, pow_sum = (torch.zeros(n, device=dev) for _ in range(3))
            p_on = torch.full((n, 2), float("nan"), device=dev)
            p_last = robot.data.root_pos_w.torch[:, :2].clone()
            yaw_on = torch.full((n,), float("nan"), device=dev)
            yaw_last = torch.zeros(n, device=dev)
            W, HOLD = int(round(0.5 / dt)), int(round(1.0 / dt))
            vbuf = torch.zeros(W, n, device=dev)
            run_ok = torch.zeros(n, device=dev)
            rec_t = torch.full((n,), float("nan"), device=dev)
            lat_keep = torch.zeros(n, 4, dtype=torch.bool, device=dev)
            lat_t = torch.full((n,), float("nan"), device=dev)
            nt_hou = int(getattr(u.cfg, "hou_n_tasks", 3))
            conf = torch.zeros(n, 2, nt_hou, nt_hou, device=dev) if hou else None
            bkeep = torch.zeros(n, 12, device=dev)                       # E17 bias-observer estimate (joint space)
            vcmd = torch.stack([vxs, torch.zeros_like(vxs)], 1)
            for i in range(T):
                with torch.inference_mode():
                    obs, _, dones, _ = env.step(policy(obs))
                t = (i + 1) * dt
                ended = dones.bool() & alive
                live = alive & ~ended
                post = live & (t >= onset)
                vb = robot.data.root_lin_vel_b.torch[:, :2]
                err_sum += torch.where(post, (vb - vcmd).norm(dim=1), 0.0)
                cnt += post.float()
                pw = robot.data.root_pos_w.torch[:, :2].clone()
                first = post & torch.isnan(p_on[:, 0])
                p_on = torch.where(first.unsqueeze(1), pw, p_on)
                p_last = torch.where(live.unsqueeze(1), pw, p_last)
                dyaw = torch.remainder(robot.data.heading_w.torch - h0 + math.pi, 2 * math.pi) - math.pi
                yaw_on = torch.where(first, dyaw, yaw_on)
                yaw_last = torch.where(live, dyaw, yaw_last)
                pow_sum += torch.where(post, (act.applied_effort * robot.data.joint_vel.torch).abs().sum(1), 0.0)
                vw = (robot.data.root_lin_vel_w.torch[:, :2] * f0).sum(1)
                vbuf = torch.roll(vbuf, 1, 0)
                vbuf[0] = vw
                ok = post & (vbuf.mean(0) >= 0.8 * vxs) & (t >= onset + 0.5)
                run_ok = torch.where(ok, run_ok + 1, torch.zeros_like(run_ok))
                got = (run_ok >= HOLD) & torch.isnan(rec_t)
                rec_t = torch.where(got, t - (HOLD - 1) * dt - onset, rec_t)
                if hou and getattr(u, "_hou_pred", None) is not None:
                    ts = E.hou_true_status(u)
                    ph = (t >= onset).long()
                    conf[torch.arange(n, device=dev)[live], ph[live], ts[live], u._hou_pred[live]] += 1
                bc = getattr(u, "_bias_comp", None)
                if bc is not None:
                    bj = torch.zeros(n, 12, device=dev)
                    bj[:, u._leg_joints] = bc
                    bkeep = torch.where(live.unsqueeze(1), bj, bkeep)
                if det:
                    lt = u._det_latch
                    lat_t = torch.where(live & lt.any(1) & ~lat_keep.any(1), torch.full_like(lat_t, t), lat_t)
                    lat_keep = torch.where(live.unsqueeze(1), lt, lat_keep)
                fell = ended & ~u.reset_time_outs.bool()
                fell_t = torch.where(fell, torch.full_like(fell_t, t), fell_t)
                alive = alive & ~ended
                if not alive.any():
                    break
            ep_s = T * dt
            for g, (vx, f) in enumerate(chunk):
                s = slice(g * a.n, (g + 1) * a.n)
                rem = (ep_s - onset[s]).clamp_min(1e-3)
                res = {"run": run_dir, "ckpt": ck, "iter": it, "vx": vx, "fault": f, "n": a.n, "eval_seed": EVAL_SEED,
                       "spec": "BENCH_SPEC v1", "engine": "isaaclab_newton", "kp_kd": (25.0, 0.5), "evaluator": "batch",
                       "onset": onset[s].cpu(), "fell_t": fell_t[s].cpu(),
                       "track_err": (err_sum[s] / cnt[s].clamp_min(1)).cpu(),
                       "progress_world": (((p_last[s] - p_on[s]) * f0[s]).sum(1) / (vx * rem)).cpu(),
                       "recovery_s": rec_t[s].cpu(),
                       "cot": (pow_sum[s] / cnt[s].clamp_min(1) / (mass * 9.81 * vx)).cpu(),
                       "yaw_at_onset": yaw_on[s].cpu(), "yaw_at_end": yaw_last[s].cpu(), "mass": mass,
                       "leg_true": leg_true[s].cpu(), "scenario": {k: v[s].cpu() for k, v in sc.items()}}
                if hou:
                    res["hou_confusion"] = conf[s].sum(0).cpu()
                if getattr(u, "_bias_comp", None) is not None:
                    res["bias_comp_end"] = bkeep[s].cpu()
                if det:
                    res["det_latch"] = lat_keep[s].cpu()
                    res["det_t"] = lat_t[s].cpu()
                tag = f"{base}{a.tag}_vx{vx:g}_{f}"
                torch.save(res, os.path.join(out_dir, tag + ".pt"))
                keep = ~(torch.isfinite(res["fell_t"]) & (res["fell_t"] < res["onset"]))
                pwc = res["progress_world"].clamp(max=1)[keep]
                print(f"[bench_batch] {tag}: surv={(~torch.isfinite(res['fell_t']))[keep].float().mean():.3f} "
                      f"progress_world={pwc.mean():.3f} success={(pwc >= 0.8).float().mean():.3f}", flush=True)
        env.close()


if __name__ == "__main__":
    main()
