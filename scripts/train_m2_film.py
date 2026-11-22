"""E07: M2-FiLM Hybrid (Frozen Ours_EG2 + Exact 0.3%-FA Gate + Continuous z_phys FiLM Residual + Variable Kp/Kd).

Fixes BOTH root causes of E06 on Isaac Lab 3.0:
  1. Base policy = FROZEN Ours_EG2 (M2_2leg_spd1 + FAST-ENC-SHIELD enc_guard=2), so the 3-beat gait-clock
     reallocation (M2) is preserved 100% — zero fighting a frozen 2-beat trot!
  2. Anomaly gate = Ours_EG2's EXACT calibrated fault latch:
       g_anom = E.leg_fault_active(u).any(dim=1).float().unsqueeze(1)
     (FA = 0.3% flat / 6.3% slope / 11.9% rough; ZERO 36-56% false-alarm tax!).
  3. Zero-initialized FiLM(z_phys) adapter (res_scale=0.6, init_std=0.15) conditioned on 48-d continuous
     multi-leg physics symptoms z_phys = [u_joint(12), b_dc(12), d_lag(12), |dq|_ema(12)] — exposing the
     2nd broken leg on 2-LEG (which spd1 cannot latch!) + rigid/floppy/bias/delay signatures!
  4. Uses e01_env.py's built-in act.kp_scale / act.kd_scale (always tensor, never None!).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
PEER_EXP = os.path.abspath(os.path.join(ROOT, "..", "robot-intelligence", "experiments"))
for _p in (HERE, PEER_EXP):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from tensordict import TensorDict  # noqa: E402

import faults as F  # noqa: E402
import e01_env as E  # noqa: E402
import spd_twin as ST  # noqa: E402
from imp_film_model import IMPFiLMModel  # noqa: E402
from imp_film_observer import PhysicsSignatureObserver  # noqa: E402
from isaaclab.app import launch_simulation  # noqa: E402
from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)

sys.modules.setdefault("imp_film_model", sys.modules[IMPFiLMModel.__module__])

EVAL_SEED = 2000
FAULTS_V1 = ["none", "weak", "lock_1j", "lock_2j", "friction", "bias", "delay_60",
             "2leg_front", "2leg_hind", "2leg_diag", "2leg_side"]
FAULTS_V2_DEV = ["enc_freeze", "comm_burst"]
CANON = ([(vx, f) for vx in (0.5, 1.0) for f in FAULTS_V1 + ["delay_100", "backlash", "fricbias"]]
         + [(vx, f) for vx in (0.5, 1.0) for f in FAULTS_V2_DEV + ["enc_offset", "comm_loss"]])


def _t(x) -> torch.Tensor:
    return x.torch if hasattr(x, "torch") else x


def resolve_m2_cfgs(num_envs: int, terrain: str, seed: int, fault_mode: str, healthy_frac: float, twin_path: str):
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import resolve_task_config
    saved, sys.argv = sys.argv, sys.argv[:1]
    try:
        env_cfg, agent_cfg = resolve_task_config("E01-Go2-Fault-blind", "rsl_rl_cfg_entry_point")
    finally:
        sys.argv = saved
    env_cfg.scene.num_envs = num_envs
    env_cfg.fault_mode = fault_mode
    env_cfg.healthy_frac = healthy_frac
    env_cfg.episode_length_s = 10.0
    env_cfg.seed = seed
    env_cfg.rewards.termination_penalty.weight = -200.0
    env_cfg.rewards.alive = E.RewTerm(func=E.mdp.is_alive, weight=2.0)
    # Exact Ours_EG2 clock + detector + FAST-ENC-SHIELD (enc_guard=2) config!
    E.add_clock_gait(
        env_cfg, w_force=-4.0, w_vel=-4.0, w_height=-30.0, swing_height=0.08, freq=2.0, duty=0.5,
        fault_obs=True, realloc_v2=True, detector=True, det_max_latch=1, enc_guard=2,
    )
    env_cfg.twin_path = twin_path
    if terrain != "flat":
        env_cfg.curriculum.terrain_levels = None
        E.set_terrain(env_cfg, terrain, 1000 + seed, curriculum=False)
    agent_cfg.seed = seed
    agent_cfg.logger = "tensorboard"
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    return env_cfg, agent_cfg


class M2FilmVecEnvWrapper(RslRlVecEnvWrapper):
    """Frozen Ours_EG2 (M2_2leg_spd1 + FAST-ENC-SHIELD) + Exact leg_fault_active Gate + FiLM(z_phys) Adapter."""

    def __init__(
        self,
        env,
        base_ckpt_path: str,
        twin_ckpt: dict,
        use_var_imp: bool = True,
        pure_varimp: bool = False,
        res_scale: float = 0.6,
        imp_clip: float = 0.50,
        clip_actions: float = 100.0,
    ):
        super().__init__(env, clip_actions=clip_actions)
        self.use_var_imp = bool(use_var_imp)
        self.pure_varimp = bool(pure_varimp)
        self.res_scale = 0.0 if self.pure_varimp else float(res_scale)
        self.imp_clip = float(imp_clip)
        self.num_actions = 24 if self.pure_varimp else (36 if self.use_var_imp else 12)
        u = self.unwrapped
        dev = u.device
        self.leg_joints = u._leg_joints.to(dev)
        self.sg, self.gs, self.flag = ST._mirror(u._leg_joints, dev)
        self.flag_leg = self.flag.view(1, 4, 1).expand(u.num_envs, 4, 1)

        # Load & FREEZE Ours_EG2 (model_900.pt, 300 -> 128 -> 128 -> 128 -> 12)
        from rsl_rl.modules import MLP
        sd = torch.load(base_ckpt_path, map_location=dev, weights_only=False)["actor_state_dict"]
        mlp_sd = {k.replace("mlp.", "", 1): v for k, v in sd.items() if k.startswith("mlp.")}
        obs_dim = mlp_sd["0.weight"].shape[1]
        self.base_mlp = MLP(obs_dim, 12, [128, 128, 128], "elu").to(dev)
        self.base_mlp.load_state_dict(mlp_sd, strict=True)
        self.base_mlp.eval()
        for p in self.base_mlp.parameters():
            p.requires_grad_(False)

        twin = ST.CATwin()
        twin.load_state_dict(twin_ckpt["state_dict"])
        thr = float(twin_ckpt["thr"])
        # PhysicsSignatureObserver provides continuous 48-d z_phys; gating uses Ours_EG2's EXACT leg_fault_active!
        self.obs_phys = PhysicsSignatureObserver(
            u.num_envs, dev, twin=twin, mu=twin_ckpt["mu"], sd=twin_ckpt["sd"],
            g_lo=thr, g_hi=thr * 1.8, ew_alpha=0.10, warmup_steps=25,
        )
        self.last_obs_policy = None
        self.last_g_anom = torch.zeros(u.num_envs, 1, device=dev)
        self.last_kp_mean = torch.full((u.num_envs,), 25.0, device=dev)

    def _current_gate(self) -> torch.Tensor:
        return E.leg_fault_active(self.unwrapped).any(dim=1).float().unsqueeze(1)

    def _attach(self, td: TensorDict) -> TensorDict:
        self.last_obs_policy = td["policy"]
        g = self._current_gate()
        self.last_g_anom = g
        td["z_phys"] = self.obs_phys.z_phys
        td["g_anom"] = g
        return td

    def get_observations(self):
        return self._attach(super().get_observations())

    def reset(self):
        td, extras = super().reset()
        self.obs_phys.reset(None)
        act = E._act(self.unwrapped)
        act.kp_scale.fill_(1.0)
        act.kd_scale.fill_(1.0)
        self.last_kp_mean.fill_(25.0)
        return self._attach(td), extras

    def step(self, actions: torch.Tensor):
        u = self.unwrapped
        act = E._act(u)
        g = self._current_gate()  # Exact Ours_EG2 latch (FA 0.3% flat / 6.3% slope / 11.9% rough!)

        with torch.no_grad():
            base_act = self.base_mlp(self.last_obs_policy)

        if self.pure_varimp:
            pos_act = base_act  # 100% untouched Ours_EG2 position targets!
            dkp = self.imp_clip * torch.tanh(actions[:, 0:12])
            dkd = self.imp_clip * torch.tanh(actions[:, 12:24])
            kp_s = torch.exp(g * dkp)
            kd_s = torch.exp(g * dkd)
            act.kp_scale.copy_(kp_s)
            act.kd_scale.copy_(kd_s)
            self.last_kp_mean = (25.0 * kp_s).mean(dim=-1)
        else:
            delta_pos = self.res_scale * torch.tanh(actions[:, :12])
            pos_act = base_act + g * delta_pos
            if self.use_var_imp and actions.shape[-1] >= 36:
                dkp = self.imp_clip * torch.tanh(actions[:, 12:24])
                dkd = self.imp_clip * torch.tanh(actions[:, 24:36])
                kp_s = torch.exp(g * dkp)
                kd_s = torch.exp(g * dkd)
                act.kp_scale.copy_(kp_s)
                act.kd_scale.copy_(kd_s)
                self.last_kp_mean = (25.0 * kp_s).mean(dim=-1)
            else:
                act.kp_scale.fill_(1.0)
                act.kd_scale.fill_(1.0)
                self.last_kp_mean.fill_(25.0)

        td, rew, dones, extras = super().step(pos_act)

        robot = u.scene["robot"]
        q = _t(robot.data.joint_pos)
        q0 = _t(robot.data.default_joint_pos)
        qd = _t(robot.data.joint_vel)
        if hasattr(u, "_meas_q") and u._meas_q is not None:
            q = _t(u._meas_q)
            qd = _t(u._meas_qd)
        qdes = q0 + 0.25 * pos_act
        grav = _t(robot.data.projected_gravity_b)

        lj = self.leg_joints
        q_leg = (q - q0)[:, lj] * self.sg
        q0_leg = torch.zeros_like(q_leg)
        qd_leg = qd[:, lj] * self.sg
        qdes_leg = (qdes - q0)[:, lj] * self.sg
        grav_leg = grav.unsqueeze(1) * self.gs

        self.obs_phys.step(q_leg, q0_leg, qd_leg, qdes_leg, grav_leg, self.flag_leg)
        done_ids = torch.nonzero(dones.bool(), as_tuple=False).squeeze(-1)
        if done_ids.numel() > 0:
            self.obs_phys.reset(done_ids)
        return self._attach(td), rew, dones, extras


def eval_m2_bench(
    tag: str,
    ckpt_path: str,
    out_json: str,
    twin_path: str,
    is_film: bool,
    base_ckpt_path: str = "",
    use_var_imp: bool = True,
    pure_varimp: bool = False,
    n_per_cell: int = 1024,
    terrains: tuple[str, ...] = ("flat", "slope", "rough"),
):
    twin_ckpt = torch.load(twin_path, map_location="cpu", weights_only=False)
    eval_faults = FAULTS_V1 + FAULTS_V2_DEV
    cells = [(vx, f) for vx in (0.5, 1.0) for f in eval_faults]
    results = {"tag": tag, "n_per_cell": n_per_cell, "terrains": {}}

    for terr in terrains:
        print(f"\n=== EVAL [{tag}] terrain={terr} ({len(cells)} cells x N={n_per_cell}) ===")
        t0 = time.time()
        chunk_size = 4
        terr_rows = {}
        chunks = [cells[i : i + chunk_size] for i in range(0, len(cells), chunk_size)]
        n_env = n_per_cell * chunk_size
        env_cfg, agent_cfg = resolve_m2_cfgs(n_env, terr, EVAL_SEED, "none", 1.0, twin_path)
        env_cfg.curriculum.terrain_levels = None
        E.set_terrain(env_cfg, terr, EVAL_SEED)
        if is_film:
            agent_cfg.actor.class_name = "imp_film_model:IMPFiLMModel"
            agent_cfg.actor.use_var_imp = use_var_imp
            critic_groups = ["policy"] if pure_varimp else ["policy", "z_phys", "g_anom"]
            agent_cfg.obs_groups = {"actor": ["policy", "z_phys", "g_anom"], "critic": critic_groups}

        with launch_simulation(env_cfg, {}):
            raw_env = gym.make("E01-Go2-Fault-blind", cfg=env_cfg)
            vec_env = (
                M2FilmVecEnvWrapper(raw_env, base_ckpt_path, twin_ckpt, use_var_imp=use_var_imp, pure_varimp=pure_varimp, clip_actions=agent_cfg.clip_actions)
                if is_film
                else RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
            )
            runner = create_rsl_rl_runner(vec_env, agent_cfg, log_dir=None)
            runner.load(ckpt_path, map_location=raw_env.unwrapped.device)
            pol = runner.get_inference_policy(device=raw_env.unwrapped.device)

            u = raw_env.unwrapped
            act_m = E._act(u)
            robot = u.scene["robot"]
            cmd_term = u.command_manager.get_term("base_velocity")
            dev, dt = u.device, u.step_dt
            T = int(round(u.max_episode_length))

            for ch in chunks:
                with torch.inference_mode():
                    obs, _ = vec_env.reset()
                vxs = torch.full((n_env,), 0.5, device=dev)
                healthy_cell = torch.zeros(n_env, dtype=torch.bool, device=dev)
                for j, (vx, ft) in enumerate(ch):
                    ids = torch.arange(j * n_per_cell, (j + 1) * n_per_cell, device=dev)
                    u._fault_gen.manual_seed(EVAL_SEED + 7919 * CANON.index((vx, ft)))
                    u.cfg.fault_mode = "none" if ft == "none" else f"bench:{ft}"
                    u._sample_faults(ids)
                    vxs[ids] = vx
                    if ft == "none":
                        healthy_cell[ids] = True
                u.cfg.fault_mode = "none"
                cmd_term.vel_command_b[:, 0] = vxs
                cmd_term.vel_command_b[:, 1] = 0.0
                cmd_term.heading_target[:] = _t(robot.data.heading_w).clone()
                cmd_term.is_heading_env[:] = True
                cmd_term.is_standing_env[:] = False
                with torch.inference_mode():
                    obs = vec_env.get_observations()

                fp = act_m.fp
                faulty = fp.ftype > 0
                onset = torch.where(faulty, fp.onset, torch.full_like(fp.onset, 1e9)).min(dim=1).values
                onset = torch.where(healthy_cell | (~faulty.any(1)), torch.full_like(onset, 1.0), onset)

                h0 = _t(robot.data.heading_w).clone()
                f0 = torch.stack([torch.cos(h0), torch.sin(h0)], 1)
                alive = torch.ones(n_env, dtype=torch.bool, device=dev)
                fell_any = torch.zeros(n_env, dtype=torch.bool, device=dev)
                p_on = torch.full((n_env, 2), float("nan"), device=dev)
                p_last = _t(robot.data.root_pos_w)[:, :2].clone()
                pow_sum = torch.zeros(n_env, device=dev)
                kp_sum = torch.zeros(n_env, device=dev)
                cnt = torch.zeros(n_env, device=dev)
                fa_any = torch.zeros(n_env, dtype=torch.bool, device=dev)

                for i in range(T):
                    with torch.inference_mode():
                        obs, _, dones, _ = vec_env.step(pol(obs))
                    t = (i + 1) * dt
                    ended = dones.bool() & alive
                    fell_any |= (ended & (i < T - 1))
                    live = alive & (~ended)
                    post = live & (t >= onset)
                    pw_xy = _t(robot.data.root_pos_w)[:, :2].clone()
                    first = post & torch.isnan(p_on[:, 0])
                    p_on = torch.where(first.unsqueeze(1), pw_xy, p_on)
                    p_last = torch.where(live.unsqueeze(1), pw_xy, p_last)
                    pow_sum += torch.where(post, (act_m.applied_effort * _t(robot.data.joint_vel)).abs().sum(1), 0.0)
                    if is_film:
                        kp_sum += torch.where(post, vec_env.last_kp_mean, 0.0)
                    else:
                        kp_sum += torch.where(post, 25.0, 0.0)
                    fa_any |= (live & E.leg_fault_active(u).any(dim=1))
                    cnt += post.float()
                    alive = live

                for j, (vx, ft) in enumerate(ch):
                    s0, s1 = j * n_per_cell, (j + 1) * n_per_cell
                    disp = ((p_last[s0:s1] - p_on[s0:s1]) * f0[s0:s1]).sum(1)
                    rem = torch.clamp(10.0 - onset[s0:s1], min=1.0)
                    pw = torch.clamp(disp / (vx * rem), 0.0, 1.0)
                    pw = torch.where(torch.isnan(pw), torch.zeros_like(pw), pw)
                    surv = (~fell_any[s0:s1]).float().mean().item()
                    pw_m = pw.mean().item()
                    pow_m = (pow_sum[s0:s1] / cnt[s0:s1].clamp(min=1.0)).mean().item()
                    kp_m = (kp_sum[s0:s1] / cnt[s0:s1].clamp(min=1.0)).mean().item()
                    fa_m = fa_any[s0:s1].float().mean().item() if ft == "none" else float("nan")
                    terr_rows[f"vx{vx:g}__{ft}"] = {"pw": pw_m, "surv": surv, "power_W": pow_m, "kp_mean": kp_m, "fa": fa_m}
                    print(f"  [{terr:5s} | vx={vx:3.1f} | {ft:10s}] pw={pw_m:.3f} surv={surv*100:5.1f}% W={pow_m:5.1f} kp={kp_m:4.1f} fa={fa_m:.3f}")
            raw_env.close()

        dev1 = float(np.mean([terr_rows[f"vx{vx:g}__{f}"]["pw"] for vx in (0.5, 1.0) for f in ["lock_1j", "lock_2j", "friction", "bias", "delay_60"]]))
        dev2 = float(np.mean([terr_rows[f"vx{vx:g}__{f}"]["pw"] for vx in (0.5, 1.0) for f in FAULTS_V2_DEV]))
        two = float(np.mean([terr_rows[f"vx{vx:g}__{f}"]["pw"] for vx in (0.5, 1.0) for f in ["2leg_front", "2leg_hind", "2leg_diag", "2leg_side"]]))
        print(f">>> [{tag} | {terr}] DEV_v1={dev1:.4f} | DEV_v2={dev2:.4f} | 2LEG={two:.4f} ({time.time()-t0:.1f}s) <<<")
        results["terrains"][terr] = {"cells": terr_rows, "DEV_v1": dev1, "DEV_v2": dev2, "2LEG": two}

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[SAVED] {out_json}")
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["eval_base", "train_film"])
    p.add_argument("--tag", required=True)
    p.add_argument("--out_dir", default="/content/results/e07")
    p.add_argument("--base_ckpt", default="/content/base_m2/model_900.pt")
    p.add_argument("--twin_path", default="/content/base_m2/twin.pt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_envs", type=int, default=2048)
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--use_var_imp", type=int, default=1)
    p.add_argument("--pure_varimp", type=int, default=0)
    a = p.parse_args()

    run_dir = os.path.join(a.out_dir, a.tag)
    os.makedirs(run_dir, exist_ok=True)

    if a.mode == "eval_base":
        eval_m2_bench(a.tag, a.base_ckpt, os.path.join(a.out_dir, f"{a.tag}_bench.json"), a.twin_path, is_film=False)
        return

    pure = bool(a.pure_varimp)
    twin_ckpt = torch.load(a.twin_path, map_location="cpu", weights_only=False)
    fault_mode = "benchtrain:weak+lock_1j+lock_2j+2leg_front+2leg_hind+2leg_diag+2leg_side"
    env_cfg, agent_cfg = resolve_m2_cfgs(a.num_envs, "mix", a.seed, fault_mode, 0.2, a.twin_path)
    agent_cfg.max_iterations = a.iters
    agent_cfg.actor.class_name = "imp_film_model:IMPFiLMModel"
    agent_cfg.actor.use_var_imp = bool(a.use_var_imp)
    agent_cfg.actor.distribution_cfg.init_std = 0.15
    critic_groups = ["policy"] if pure else ["policy", "z_phys", "g_anom"]
    agent_cfg.obs_groups = {"actor": ["policy", "z_phys", "g_anom"], "critic": critic_groups}

    with launch_simulation(env_cfg, {}):
        raw = gym.make("E01-Go2-Fault-blind", cfg=env_cfg)
        vec = M2FilmVecEnvWrapper(raw, a.base_ckpt, twin_ckpt, use_var_imp=bool(a.use_var_imp), pure_varimp=pure, clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(vec, agent_cfg, log_dir=run_dir)
        if pure:
            # Warm-start critic from m2_base_s0/model_900.pt (zero cold-start advantage noise!)
            csd = torch.load(a.base_ckpt, map_location=raw.unwrapped.device, weights_only=False)["critic_state_dict"]
            raw_critic = getattr(runner.alg, "_raw_critic", runner.alg.critic)
            raw_critic.load_state_dict(csd, strict=True)
            print(f"[E07b Pure Var-Imp FiLM] Warm-started Critic + Frozen Ours_EG2 positions (res_scale=0.0, 24-d Kp/Kd ONLY!)")
        else:
            print(f"[E07 M2-FiLM] Frozen Ours_EG2 + 0.3%-FA gate + z_phys FiLM (use_var_imp={bool(a.use_var_imp)}, iters={a.iters})")
        runner.learn(num_learning_iterations=a.iters, init_at_random_ep_len=True)
        final_ckpt = os.path.join(run_dir, "model_final.pt")
        runner.save(final_ckpt)
        raw.close()

    eval_m2_bench(
        a.tag, final_ckpt, os.path.join(a.out_dir, f"{a.tag}_bench.json"), a.twin_path,
        is_film=True, base_ckpt_path=a.base_ckpt, use_var_imp=bool(a.use_var_imp), pure_varimp=pure,
    )


if __name__ == "__main__":
    main()
