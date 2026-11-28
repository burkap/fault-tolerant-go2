"""E26a: Omnidirectional Fault Eval (straight/lateral/turn/backward) + Zero-Retraining Limp-Home Speed Derating.
Tier-A Seed 0, rough terrain, N=512/cell, 10s episodes, 6 faults (none, weak, lock_2j, delay_60, enc_freeze, 2leg_diag).
"""
import argparse
import json
import os
import sys

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import gymnasium as gym  # noqa: E402
from isaaclab.app import launch_simulation  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg, \
    check_rsl_rl_version  # noqa: E402

import e01_env as E  # noqa: E402
import re  # noqa: E402
from e01_train import resolve_cfgs, latest_ckpt, apply_run_cfg, apply_run_agent_cfg, task_id, make_wrapper_cls  # noqa: E402

FAULTS = ["none", "weak", "lock_2j", "delay_60", "enc_freeze", "2leg_diag"]
MODES = {
    "straight": (1.0, 0.0, 0.0, True),
    "lateral":  (0.0, 0.5, 0.0, True),
    "turn":     (0.5, 0.0, 0.8, False),
    "backward": (-0.5, 0.0, 0.0, True),
}
EVAL_SEED = 424242


def eval_run(run_dir: str, tag: str, modes: list[str], alphas: list[float], n_per_cell: int, terrain: str, out_json: str,
             variant: str = "blind", film_ckpt: str = ""):
    env_cfg, agent_cfg = resolve_cfgs(variant, "flat", False)
    env_cfg.scene.num_envs = n_per_cell * len(FAULTS)
    env_cfg.fault_mode = "none"
    apply_run_cfg(env_cfg, run_dir)
    apply_run_agent_cfg(agent_cfg, run_dir)
    env_cfg.curriculum.terrain_levels = None
    E.set_terrain(env_cfg, terrain, EVAL_SEED)
    env_cfg.seed = EVAL_SEED
    env_cfg.commands.base_velocity.resampling_time_range = (1e6, 1e6)
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.events.push_robot = None
    env_cfg.episode_length_s = 10.0
    if variant == "healthnet":
        agent_cfg.obs_groups = {"actor": ["policy_h"], "critic": ["policy_h"]}
    if film_ckpt:
        gem_exp = os.path.abspath(os.path.join(ROOT, "..", "robot-intelligence-gemini", "experiments"))
        if gem_exp not in sys.path:
            sys.path.insert(0, gem_exp)
        import imp_film_model  # noqa: F401
        from e07_m2_film_isaac import M2FilmVecEnvWrapper
        agent_cfg.actor.class_name = "imp_film_model:IMPFiLMModel"
        agent_cfg.actor.use_var_imp = True
        agent_cfg.obs_groups = {"actor": ["policy", "z_phys", "g_anom"], "critic": ["policy"]}
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    ckpt = latest_ckpt(run_dir)
    it = int(re.findall(r"model_(\d+)\.pt", ckpt)[0])

    results = {}
    with launch_simulation(env_cfg, {}):
        env = gym.make(task_id(variant, "flat"), cfg=env_cfg)
        if film_ckpt:
            twin_ckpt = torch.load(os.path.join(run_dir, "twin.pt"), map_location=env.unwrapped.device, weights_only=False)
            env = M2FilmVecEnvWrapper(env, ckpt, twin_ckpt, use_var_imp=True, pure_varimp=True,
                                      clip_actions=agent_cfg.clip_actions)
        elif variant == "healthnet":
            env = make_wrapper_cls()(env, clip_actions=agent_cfg.clip_actions)
            env.hnet.load_state_dict(torch.load(os.path.join(run_dir, f"healthnet_{it}.pt"),
                                                map_location=env.unwrapped.device))
            env.hnet.eval()
            env.train_hnet = False
        else:
            env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg, log_dir=None)
        runner.load(film_ckpt if film_ckpt else ckpt)
        pol = runner.get_inference_policy(device=env.unwrapped.device)

        u = env.unwrapped
        act = E._act(u)
        robot = u.scene["robot"]
        cmd_term = u.command_manager.get_term("base_velocity")
        dev, dt = u.device, u.step_dt
        T = int(round(u.max_episode_length))
        n = u.num_envs

        for mode_name in modes:
            vx, vy, wz, use_heading = MODES[mode_name]
            for alpha in alphas:
                key = f"{tag}|{mode_name}|a{alpha:.2f}"
                with torch.inference_mode():
                    obs, _ = env.reset()
                for g, f in enumerate(FAULTS):
                    ids = torch.arange(g * n_per_cell, (g + 1) * n_per_cell, device=dev)
                    u._fault_gen.manual_seed(EVAL_SEED + 7919 * g)
                    u.cfg.fault_mode = "none" if f == "none" else f"bench:{f}"
                    u._sample_faults(ids)
                u.cfg.fault_mode = "none"

                h0 = robot.data.heading_w.torch.clone()
                cmd_term.vel_command_b[:, 0] = vx
                cmd_term.vel_command_b[:, 1] = vy
                cmd_term.vel_command_b[:, 2] = wz
                cmd_term.heading_target[:] = h0
                cmd_term.is_heading_env[:] = use_heading
                cmd_term.is_standing_env[:] = False
                with torch.inference_mode():
                    obs = env.get_observations()

                fp = act.fp
                faulty = fp.ftype > 0
                onset = torch.where(faulty, fp.onset, torch.full_like(fp.onset, 1e9)).min(dim=1).values
                onset[:n_per_cell] = 1.0  # healthy cell starts measuring at t=1.0s
                onset = torch.where(onset > 1e8, torch.full_like(onset, 1.0), onset)

                alive = torch.ones(n, dtype=torch.bool, device=dev)
                prog_sum = torch.zeros(n, device=dev)
                post_steps = torch.zeros(n, device=dev)
                lin_mag = float(np.hypot(vx, vy))
                dir_x, dir_y = (vx / lin_mag, vy / lin_mag) if lin_mag > 1e-6 else (0.0, 0.0)

                for i in range(T):
                    t_now = (i + 1) * dt
                    # Detector-triggered Limp-Home speed derating (only when alpha < 1.0)
                    if alpha < 0.999:
                        det_any = torch.zeros(n, dtype=torch.bool, device=dev)
                        if getattr(u, "_det_latch", None) is not None:
                            det_any |= u._det_latch.any(dim=1)
                        if hasattr(act, "enc_guard_mask"):
                            det_any |= act.enc_guard_mask.any(dim=1)
                        scale = torch.where(det_any, torch.full((n,), alpha, device=dev), torch.ones(n, device=dev))
                        cmd_term.vel_command_b[:, 0] = vx * scale
                        cmd_term.vel_command_b[:, 1] = vy * scale
                        cmd_term.vel_command_b[:, 2] = wz * scale
                    with torch.inference_mode():
                        actions = pol(obs)
                        obs, _, dones, _ = env.step(actions)
                    post = t_now >= onset
                    post_steps += post.float()
                    # Only count actual falls (terminated), NOT episode time_out!
                    fell = dones.bool() & ~u.termination_manager.time_outs
                    alive &= ~fell
                    active = alive & post
                    vb = torch.nan_to_num(robot.data.root_lin_vel_b.torch[:, :2], nan=0.0)
                    wb = torch.nan_to_num(robot.data.root_ang_vel_b.torch[:, 2], nan=0.0)
                    if use_heading:
                        # Linear progress along commanded direction (vx, vy)
                        v_along = vb[:, 0] * dir_x + vb[:, 1] * dir_y
                        step_p = torch.clamp(v_along / lin_mag, -0.5, 1.5)
                    else:
                        # Turning mode: 50% forward speed + 50% yaw rate tracking
                        p_lin = torch.clamp(vb[:, 0] / vx, -0.5, 1.5)
                        p_yaw = torch.clamp(wb / wz, -0.5, 1.5)
                        step_p = 0.5 * (p_lin + p_yaw)
                    prog_sum += torch.where(active, torch.nan_to_num(step_p, nan=0.0), torch.zeros_like(step_p))

                prog = prog_sum / torch.clamp(post_steps, min=1.0)
                cell_res = {}
                for g, f in enumerate(FAULTS):
                    s0, s1 = g * n_per_cell, (g + 1) * n_per_cell
                    p_g = prog[s0:s1]
                    a_g = alive[s0:s1]
                    lh_g = a_g & (p_g >= 0.45)
                    cell_res[f] = {
                        "prog": float(p_g.mean()),
                        "surv": float(a_g.float().mean()),
                        "limp45": float(lh_g.float().mean()),
                    }
                results[key] = cell_res
                f_only = [f for f in FAULTS if f != "none"]
                mp = float(np.mean([cell_res[f]["prog"] for f in f_only]))
                ms = float(np.mean([cell_res[f]["surv"] for f in f_only]))
                ml = float(np.mean([cell_res[f]["limp45"] for f in f_only]))
                print(f"[{key:28s}] H_prog={cell_res['none']['prog']:.3f} H_surv={cell_res['none']['surv']:.3f} | "
                      f"FAULT_MEAN prog={mp:.3f} surv={ms:.3f} limp45={ml:.3f} | "
                      f"enc_f=({cell_res['enc_freeze']['prog']:.2f}/{cell_res['enc_freeze']['surv']:.2f}) "
                      f"2leg=({cell_res['2leg_diag']['prog']:.2f}/{cell_res['2leg_diag']['surv']:.2f})", flush=True)
        env.close()

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    if os.path.exists(out_json):
        with open(out_json) as fh:
            old = json.load(fh)
        old.update(results)
        results = old
    with open(out_json, "w") as fh:
        json.dump(results, fh, indent=2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", required=True, choices=["ours_omni", "hn_omni", "hou7_omni", "ours_derate", "asym_omni", "film_omni"])
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--terrain", default="rough")
    a = p.parse_args()
    out_json = os.path.join(ROOT, "results", "e26a", f"results_{a.terrain}.json")
    film_pt = os.path.abspath(os.path.join(ROOT, "..", "robot-intelligence-gemini", "results", "e07", "m2_pure_varimp_s0", "model_final.pt"))
    runs = {
        "ours_omni":   (os.path.join(ROOT, "results", "e24a", "runs", "blind_s0_M2_2leg_eg2s0"), "Ours_EG2",
                        ["straight", "lateral", "turn", "backward"], [1.0], "blind", ""),
        "hn_omni":     (os.path.join(ROOT, "results", "e24b", "runs", "healthnet_s0_HN_FullCovs0"), "HN_FullCov",
                        ["straight", "lateral", "turn", "backward"], [1.0], "healthnet", ""),
        "hou7_omni":   (os.path.join(ROOT, "results", "e22c", "runs", "blind_s0_Hou7_FullCovs0"), "Hou7_FullCov",
                        ["straight", "lateral", "turn", "backward"], [1.0], "blind", ""),
        "ours_derate": (os.path.join(ROOT, "results", "e24a", "runs", "blind_s0_M2_2leg_eg2s0"), "Ours_EG2_derate",
                        ["straight"], [1.0, 0.75, 0.60, 0.50], "blind", ""),
        "asym_omni":   (os.path.join(ROOT, "results", "e26b", "runs", "blind_s0_M2_2leg_asym_eg2s0"), "Ours_Asym_EG2",
                        ["straight", "lateral", "turn", "backward"], [1.0], "blind", ""),
        "film_omni":   (os.path.join(ROOT, "results", "e24a", "runs", "blind_s0_M2_2leg_eg2s0"), "Ours_FiLM_EG2",
                        ["straight", "lateral", "turn", "backward"], [1.0], "blind", film_pt),
    }
    rdir, tag, modes, alphas, variant, fckpt = runs[a.part]
    eval_run(rdir, tag, modes, alphas, a.n, a.terrain, out_json, variant=variant, film_ckpt=fckpt)


if __name__ == "__main__":
    main()
