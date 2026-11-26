"""E04 gait-quality metrics: one policy, healthy robot, flat plane, 5 command groups in one batch.

  .venv/Scripts/python.exe experiments/e04_gait.py --run results/e04/runs/blind_s0_C1 --label C1
  .venv/Scripts/python.exe experiments/e04_gait.py --stock --run <stock run dir> --label stock

Groups (n_per envs each): fwd05 (vx 0.5), fwd10 (vx 1.0), lat05 (vy 0.5), yaw10 (wz 1.0), stand (0).
Window t in [2, 6] s. Metrics per group (means over envs; per-leg quantities averaged over legs):
  clear_mean / clear_minleg : swing peak (95th pct of swing height) - mean stance height [m]
  freq   : touchdowns / s / leg [Hz]      duty : contact fraction      asym_duty : max-min duty over legs
  diag_sync : frac. of time FL==RR and FR==RL (contact)    trot : diag_sync and FL!=FR
  slip   : mean foot speed while in contact [m/s]
  base_h : mean base height [m]    bounce : mean per-env std of base height [m]    vz_rms [m/s]
  rp_rms : RMS roll/pitch [rad]    leg_coll : frac. of time any thigh/calf touches something
  v_err  : |mean planar velocity - cmd| [m/s]   wz_err : |mean yaw rate - cmd| [rad/s]
  power  : mean sum |tau * qd| [W]
  stand: foot_speed (mean over feet, all time) and touchdown rate (should be ~0)
Output: results/e04/gait/<label>.json
"""
import argparse
import json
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

GROUPS = [("fwd05", (0.5, 0.0, 0.0)), ("fwd10", (1.0, 0.0, 0.0)), ("lat05", (0.0, 0.5, 0.0)),
          ("yaw10", (0.0, 0.0, 1.0)), ("stand", (0.0, 0.0, 0.0))]


def T(x):
    return x.torch if hasattr(x, "torch") else x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--arm", default="blind", choices=["blind", "healthnet", "resid"])
    p.add_argument("--stock", action="store_true")
    p.add_argument("--task", default="flat", choices=["flat", "rough"])
    p.add_argument("--label", required=True)
    p.add_argument("--n_per", type=int, default=64)
    p.add_argument("--ckpt", default=None)
    a = p.parse_args()

    from e01_train import resolve_cfgs, latest_ckpt, make_wrapper_cls, task_id, apply_run_cfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg, \
        check_rsl_rl_version

    run_dir = a.run if os.path.isabs(a.run) else os.path.join(ROOT, a.run)
    env_cfg, agent_cfg = resolve_cfgs(a.arm, a.task, a.stock)
    G = len(GROUPS)
    n = a.n_per * G
    env_cfg.scene.num_envs = n
    env_cfg.seed = 3000
    clock = False
    if not a.stock:
        env_cfg.fault_mode = "none"
        clock = apply_run_cfg(env_cfg, run_dir)
    if a.task == "rough":
        env_cfg.scene.terrain.terrain_type = "plane"
        env_cfg.scene.terrain.terrain_generator = None
        env_cfg.curriculum.terrain_levels = None
    c = env_cfg.commands.base_velocity
    c.heading_command = False
    c.rel_standing_envs = 0.0
    c.resampling_time_range = (1e6, 1e6)
    env_cfg.events.push_robot = None
    if a.arm == "healthnet":
        agent_cfg.obs_groups = {"actor": ["policy_h"], "critic": ["policy_h"]}
    from e01_train import apply_run_agent_cfg
    apply_run_agent_cfg(agent_cfg, run_dir)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    ck = a.ckpt or latest_ckpt(run_dir)
    it = int(re.findall(r"model_(\d+)\.pt", ck)[0])

    with launch_simulation(env_cfg, {}):
        env = gym.make(task_id(a.arm, a.task, a.stock), cfg=env_cfg)
        if a.arm == "healthnet":
            env = make_wrapper_cls()(env, clip_actions=agent_cfg.clip_actions)
            env.hnet.load_state_dict(torch.load(os.path.join(run_dir, f"healthnet_{it}.pt"),
                                                map_location=env.unwrapped.device))
            env.train_hnet = False
        else:
            env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg, log_dir=None)
        runner.load(ck, map_location=env.unwrapped.device)
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        u = env.unwrapped
        dev = u.device
        robot = u.scene["robot"]
        sensor = u.scene["contact_forces"]
        s_ids, s_names = sensor.find_bodies(".*_foot")
        r_ids, r_names = robot.find_bodies(".*_foot")
        assert s_names == r_names, (s_names, r_names)
        leg_ids, _ = sensor.find_bodies([".*_thigh", ".*_calf"])
        legs = [s.replace("_foot", "") for s in s_names]
        iFL, iFR, iRL, iRR = (legs.index(x) for x in ("FL", "FR", "RL", "RR"))
        cmd_term = u.command_manager.get_term("base_velocity")
        cmds = torch.tensor([g[1] for g in GROUPS], device=dev).repeat_interleave(a.n_per, dim=0)  # (n, 3)
        grp = torch.arange(G, device=dev).repeat_interleave(a.n_per)

        def set_cmd():
            cmd_term.vel_command_b[:] = cmds
            if hasattr(cmd_term, "is_standing_env"):
                cmd_term.is_standing_env[:] = grp == G - 1

        obs, _ = env.reset()
        set_cmd()
        obs = env.get_observations()
        dt = u.step_dt
        n_steps, t0 = int(6.0 / dt), int(2.0 / dt)
        C, Z, VXY, VF, VB, WZ, BH, VZ, RP, LC, PW = ([] for _ in range(11))
        alive = torch.ones(n, dtype=torch.bool, device=dev)
        for i in range(n_steps):
            set_cmd()
            with torch.inference_mode():
                obs, _, dones, _ = env.step(policy(obs))
            set_cmd()
            alive &= ~dones.bool() | (i < 1)
            if i < t0:
                continue
            f = T(sensor.data.net_forces_w)
            C.append(f[:, s_ids, 2] > 1.0)
            LC.append((f[:, leg_ids, :].norm(dim=-1) > 1.0).any(dim=1))
            Z.append(T(robot.data.body_pos_w)[:, r_ids, 2].clone())
            vw = T(robot.data.body_lin_vel_w)[:, r_ids, :]
            VXY.append(vw[..., :2].norm(dim=-1))
            VF.append(vw.norm(dim=-1))
            VB.append(T(robot.data.root_lin_vel_b)[:, :2].clone())
            WZ.append(T(robot.data.root_ang_vel_b)[:, 2].clone())
            BH.append(T(robot.data.root_pos_w)[:, 2].clone())
            VZ.append(T(robot.data.root_lin_vel_w)[:, 2].clone())
            g = T(robot.data.projected_gravity_b)
            roll = torch.atan2(g[:, 1], -g[:, 2])
            pitch = torch.atan2(-g[:, 0], torch.sqrt(g[:, 1] ** 2 + g[:, 2] ** 2))
            RP.append(torch.stack([roll, pitch], 1))
            tau = T(robot.data.applied_torque)
            PW.append((tau * T(robot.data.joint_vel)).abs().sum(1))
        env.close()

    C = torch.stack(C).float()
    Z, VXY, VF = torch.stack(Z), torch.stack(VXY), torch.stack(VF)
    VB, WZ, BH, VZ = torch.stack(VB), torch.stack(WZ), torch.stack(BH), torch.stack(VZ)
    RP, LC, PW = torch.stack(RP), torch.stack(LC).float(), torch.stack(PW)
    Tn = C.shape[0]
    dur = Tn * dt
    duty = C.mean(0)
    freq = ((C[1:] - C[:-1]) > 0.5).float().sum(0) / dur
    stance_h = (Z * C).sum(0) / C.sum(0).clamp_min(1)
    zs = torch.where(C < 0.5, Z, torch.full_like(Z, float("nan")))
    peak = torch.nanquantile(zs.permute(1, 2, 0).reshape(-1, Tn), 0.95, dim=1).reshape(n, 4)
    clear = (peak - stance_h).nan_to_num(0.0)
    slip = (VXY * C).sum(0) / C.sum(0).clamp_min(1)
    diag = ((C[..., iFL] == C[..., iRR]) & (C[..., iFR] == C[..., iRL])).float()
    trot = (diag.bool() & (C[..., iFL] != C[..., iFR])).float()
    vmean = VB.mean(0)
    res = {"label": a.label, "ckpt": ck, "iter": it, "clock": clock, "n_per": a.n_per, "legs": legs, "groups": {}}
    for gi, (gname, cv) in enumerate(GROUPS):
        m = (grp == gi) & alive
        mm = lambda x: float(x[m].mean()) if m.any() else float("nan")  # noqa: E731
        r = {"cmd": cv, "n_alive": int(m.sum()), "fell": int(((grp == gi) & ~alive).sum()),
             "clear_mean": mm(clear.mean(1)), "clear_minleg": mm(clear.min(1).values),
             "clear_per_leg": [float(clear[m, j].mean()) for j in range(4)],
             "freq": mm(freq.mean(1)), "duty": mm(duty.mean(1)),
             "asym_duty": mm(duty.max(1).values - duty.min(1).values),
             "diag_sync": mm(diag.mean(0)), "trot": mm(trot.mean(0)), "slip": mm(slip.mean(1)),
             "base_h": mm(BH.mean(0)), "bounce": mm(BH.std(0)), "vz_rms": mm(VZ.pow(2).mean(0).sqrt()),
             "rp_rms": mm(RP.pow(2).mean(0).sqrt().mean(1)), "leg_coll": mm(LC.mean(0)),
             "v_err": mm((vmean - torch.tensor(cv[:2], device=vmean.device)).norm(dim=1)),
             "wz_err": mm((WZ.mean(0) - cv[2]).abs()), "power": mm(PW.mean(0))}
        if gname == "stand":
            r["foot_speed"] = mm(VF.mean(0).mean(1))
            r["touchdown_rate"] = mm(freq.mean(1))
        res["groups"][gname] = r
    out = os.path.join(ROOT, "results", "e04", "gait")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, a.label + ".json"), "w") as f:
        json.dump(res, f, indent=1)
    keys = ["clear_mean", "clear_minleg", "freq", "duty", "asym_duty", "diag_sync", "trot", "slip", "base_h",
            "bounce", "rp_rms", "leg_coll", "v_err", "wz_err", "power", "fell"]
    print(f"[gait] {a.label} iter={it} clock={clock}")
    print("group  " + " ".join(f"{k[:9]:>9}" for k in keys))
    for gname, r in res["groups"].items():
        print(f"{gname:6s} " + " ".join(f"{r[k]:9.3f}" for k in keys) +
              (f"  foot_speed={r['foot_speed']:.3f} td_rate={r['touchdown_rate']:.2f}" if gname == "stand" else ""))


if __name__ == "__main__":
    main()
