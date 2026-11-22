"""E01 training: one arm, one seed. Resumable (continues from the newest model_*.pt in the run dir).

  .venv/Scripts/python.exe experiments/e01_train.py --arm resid --seed 0 --iters 1500 [--num_envs 4096]

Logs: results/e01/runs/<arm>_s<seed>/ (TensorBoard event files, checkpoints, train_meta.json).
"""
import argparse
import glob
import json
import os
import re
import sys
import time

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import gymnasium as gym  # noqa: E402
from tensordict import TensorDict  # noqa: E402
from isaaclab.app import launch_simulation  # noqa: E402


class HealthNet(nn.Module):
    """2610.41348-style estimator: proprioceptive history -> per-joint health in [0,1]."""

    def __init__(self, n_in, n_out=12):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(),
                                 nn.Linear(128, n_out), nn.Sigmoid())

    def forward(self, x):
        return self.net(x)


def make_wrapper_cls():
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    class HealthNetWrapper(RslRlVecEnvWrapper):
        """Adds obs group 'policy_h' = [policy, h_hat]; trains HealthNet by MSE on the privileged 'health' group."""

        def __init__(self, env, clip_actions=None, log_dir=None, lr=1e-3):
            super().__init__(env, clip_actions=clip_actions)
            obs = self.unwrapped.obs_buf
            self.hnet = HealthNet(obs["policy"].shape[1]).to(self.unwrapped.device)
            self.hopt = torch.optim.Adam(self.hnet.parameters(), lr=lr)
            self.n_upd, self.mse_acc, self.mse_n = 0, 0.0, 0
            self.train_hnet = True          # False at evaluation (no online learning on the test faults)
            self.writer = None
            if log_dir is not None:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(os.path.join(log_dir, "healthnet"))

        def _augment(self, td, train):
            x, h = td["policy"], td["health"]
            if train:
                # rsl_rl collects rollouts under inference_mode; leave it for this supervised update
                with torch.inference_mode(False), torch.enable_grad():
                    xc, hc = x.clone(), h.clone()
                    pred = self.hnet(xc)
                    loss = ((pred - hc) ** 2).mean()
                    self.hopt.zero_grad(set_to_none=True)
                    loss.backward()
                    self.hopt.step()
                self.n_upd += 1
                self.mse_acc += loss.item() if self.n_upd % 24 == 0 else 0.0
                self.mse_n += 1 if self.n_upd % 24 == 0 else 0
                if self.writer is not None and self.n_upd % 2400 == 0 and self.mse_n:
                    self.writer.add_scalar("healthnet/mse", self.mse_acc / self.mse_n, self.n_upd)
                    self.mse_acc, self.mse_n = 0.0, 0
            with torch.no_grad():
                hh = self.hnet(x)
            td["policy_h"] = torch.cat([x, hh], dim=1)
            td["h_hat"] = hh
            return td

        def reset(self):
            td, extras = super().reset()
            return self._augment(td, train=False), extras

        def get_observations(self):
            return self._augment(super().get_observations(), train=False)

        def step(self, actions):
            td, rew, dones, extras = super().step(actions)
            return self._augment(td, train=self.train_hnet), rew, dones, extras

    return HealthNetWrapper


def latest_ckpt(run_dir):
    c = glob.glob(os.path.join(run_dir, "model_*.pt"))
    if not c:
        return None
    return max(c, key=lambda p: int(re.findall(r"model_(\d+)\.pt", p)[0]))


def parse_kv(s):
    """'freq=2.5,healthy_only=false' -> {'freq': 2.5, 'healthy_only': False}; 'default' -> {} (PowerShell 5.1
    strips the double quotes of JSON arguments to native programs, so no JSON on the command line)."""
    out = {}
    if s in ("", "default"):
        return out
    for kv in s.split(","):
        k, v = kv.split("=")
        out[k.strip()] = {"true": True, "false": False}.get(v.strip().lower(), None)
        if out[k.strip()] is None:
            out[k.strip()] = float(v)
    return out


def apply_run_cfg(env_cfg, run_dir):
    """Re-apply train-time env changes that alter the observation space (E04 clock) for eval/clip scripts."""
    import e01_env
    found = False
    for fn, add in (("cpg_cfg.json", e01_env.add_cpg), ("clock_cfg.json", e01_env.add_clock_gait)):
        pth = os.path.join(run_dir, fn)
        if os.path.exists(pth):
            with open(pth) as f:
                kw = json.loads(f.read())
            add(env_cfg, **kw)
            if kw.get("detector"):                       # E08: the run's own healthy twin
                env_cfg.twin_path = os.path.join(run_dir, "twin.pt")
            found = True
    if os.path.exists(os.path.join(run_dir, "hou_cfg.json")):     # Hou arm: discriminator at eval if fitted
        hc = json.load(open(os.path.join(run_dir, "hou_cfg.json")))
        d = os.path.join(run_dir, "hou_disc.pt")
        e01_env.add_hou(env_cfg, d if os.path.exists(d) and not os.environ.get("HOU_ORACLE") else "",
                        n_tasks=int(hc.get("n_tasks", 3)))
        found = True
    return found


def apply_run_agent_cfg(agent_cfg, run_dir):
    """Re-apply train-time agent changes (Hou multi-head actor, E16 cluster-expansion actor) for eval scripts."""
    if os.path.exists(os.path.join(run_dir, "ce_cfg.json")):
        agent_cfg.actor.class_name = "ce_model:CEModel"
        agent_cfg.obs_groups = {"actor": ["policy", "fault_flags"], "critic": ["policy", "fault_flags"]}
    if os.path.exists(os.path.join(run_dir, "hou_cfg.json")):
        agent_cfg.actor.class_name = "hou_model:HouModel"
        agent_cfg.obs_groups = {"actor": ["policy", "hou_status"], "critic": ["policy", "hou_status"]}
    return agent_cfg


def task_id(arm, task="flat", stock=False):
    if stock:
        return "Isaac-Velocity-Rough-UnitreeGo2" if task == "rough" else "Isaac-Velocity-Flat-UnitreeGo2"
    return f"E03-Go2-RoughFault-{arm}" if task == "rough" else f"E01-Go2-Fault-{arm}"


def resolve_cfgs(arm, task="flat", stock=False):
    import e01_env  # noqa: F401  (registers tasks)
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import resolve_task_config
    saved, sys.argv = sys.argv, sys.argv[:1]
    try:
        return resolve_task_config(task_id(arm, task, stock), "rsl_rl_cfg_entry_point")
    finally:
        sys.argv = saved


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=["blind", "healthnet", "resid"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iters", type=int, default=1500)
    p.add_argument("--num_envs", type=int, default=4096)
    p.add_argument("--tag", default="")
    p.add_argument("--fault_mode", default="train",
                   help="train | none | train_mix | benchtrain:<t1>+<t2>+... (BENCH_SPEC v1 types)")
    p.add_argument("--healthy_frac", type=float, default=None, help="fraction of healthy training envs")
    p.add_argument("--terrain_curriculum", action="store_true", help="E19: terrain-level curriculum (start at level <= 2)")
    p.add_argument("--alive", type=float, default=0.0, help="E19: alive-bonus reward weight")
    p.add_argument("--asym_beta", type=float, default=0.0, help="E26b: asymmetric fault velocity floor (0=disabled, e.g. 0.5)")
    p.add_argument("--cmd_resample", type=float, default=0.0, help="E26b: mid-episode command resampling period in s (0=disabled)")
    p.add_argument("--terrain", default="flat", choices=["flat", "slope", "rough", "mix"],
                   help="E18: generated terrain with flat-task observations (e01_env.set_terrain), terrain seed 1000+seed")
    p.add_argument("--hou", action="store_true", help="Hou 2402.08996 multi-head arm (hou_model.HouModel)")
    p.add_argument("--hou_tasks", type=int, default=3, help="Number of Hou heads (3 default; 7 for E22c Full-Coverage)")
    p.add_argument("--ce", action="store_true", help="E16 cluster-expansion actor (ce_model.CEModel); needs "
                                                     "--clock ...,fault_group=true")
    p.add_argument("--hou_stage1", type=int, default=0,
                   help="Hou v2: first N iterations every env uses the shared (healthy) head; then the healthy head "
                        "is copied into the lock/weak heads and hard selection by true status starts")
    # diagnostics (parity with the stock task); defaults = the E01 setting
    p.add_argument("--episode_s", type=float, default=10.0)
    p.add_argument("--history", type=int, default=None, help="override policy obs history length")
    p.add_argument("--term_penalty", type=float, default=-200.0)
    p.add_argument("--no_bad_orient", action="store_true")
    p.add_argument("--task", default="flat", choices=["flat", "rough"], help="flat = E01, rough = E03")
    p.add_argument("--stock", action="store_true", help="train the unmodified stock Isaac Lab task (parity ref)")
    p.add_argument("--gait", action="store_true", help="add healthy-phase gait-shaping rewards (e01_env.add_gait_rewards)")
    p.add_argument("--gait_w", default="0.5,0.5,-1.0,-0.1,0.25", help="w_trot,w_clear,w_var,w_slide,w_air")
    p.add_argument("--clock", default=None, help="k=v,k=v kwargs for e01_env.add_clock_gait (E04); 'default'")
    p.add_argument("--cpg", default=None, help="k=v,k=v kwargs for e01_env.add_cpg (E04 CPG arm); 'default'")
    p.add_argument("--noise_std", type=float, default=None, help="PPO initial action noise std (default: cfg)")
    p.add_argument("--study", default=None, help="results/<study>/runs (default e01 flat / e03 rough)")
    a = p.parse_args()

    study = a.study or ("e03" if a.task == "rough" else "e01")
    name = f"STOCK_{a.task}_s{a.seed}{a.tag}" if a.stock else f"{a.arm}_s{a.seed}{a.tag}"
    run_dir = os.path.join(ROOT, "results", study, "runs", name)
    os.makedirs(run_dir, exist_ok=True)
    env_cfg, agent_cfg = resolve_cfgs(a.arm, a.task, a.stock)
    env_cfg.scene.num_envs = a.num_envs
    assert a.fault_mode in ("train", "none", "train_mix") or a.fault_mode.startswith("benchtrain:"), a.fault_mode
    if not a.stock:
        env_cfg.fault_mode = a.fault_mode
        env_cfg.episode_length_s = a.episode_s
        if a.healthy_frac is not None:
            env_cfg.healthy_frac = a.healthy_frac
        if a.terrain != "flat":
            import e01_env
            env_cfg.curriculum.terrain_levels = None
            e01_env.set_terrain(env_cfg, a.terrain, 1000 + a.seed, curriculum=a.terrain_curriculum)
        if a.alive != 0.0:                              # E19: per-step alive bonus (scaled by dt like every term)
            import e01_env
            env_cfg.rewards.alive = e01_env.RewTerm(func=e01_env.mdp.is_alive, weight=a.alive)
        if a.asym_beta > 0.0:                           # E26b: Formulation B asymmetric fault-velocity reward
            import e01_env
            env_cfg.rewards.track_lin_vel_xy_exp.func = e01_env.track_lin_vel_xy_asym_fault
            env_cfg.rewards.track_lin_vel_xy_exp.params["beta"] = float(a.asym_beta)
        if a.cmd_resample > 0.0:                        # E26b: mid-episode omnidirectional command resampling
            env_cfg.commands.base_velocity.resampling_time_range = (float(a.cmd_resample), float(a.cmd_resample))
        if a.hou:
            import e01_env
            e01_env.add_hou(env_cfg, n_tasks=a.hou_tasks) # true status during training
            with open(os.path.join(run_dir, "hou_cfg.json"), "w") as f:
                json.dump({"hou": True, "n_tasks": int(a.hou_tasks)}, f)
        with open(os.path.join(run_dir, "train_cfg.json"), "w") as f:
            json.dump({"arm": a.arm, "fault_mode": a.fault_mode, "healthy_frac": env_cfg.healthy_frac, "hou": a.hou,
                       "hou_stage1": a.hou_stage1, "terrain": a.terrain, "terrain_curriculum": a.terrain_curriculum,
                       "alive": a.alive, "asym_beta": a.asym_beta, "cmd_resample": a.cmd_resample,
                       "term_penalty": a.term_penalty,
                       "clock": a.clock, "iters": a.iters, "num_envs": a.num_envs, "seed": a.seed}, f)
        if a.history is not None:
            env_cfg.observations.policy.history_length = a.history
            env_cfg.observations.policy.flatten_history_dim = a.history > 0
        env_cfg.rewards.termination_penalty.weight = a.term_penalty
        if a.no_bad_orient:
            env_cfg.terminations.bad_orientation = None
            env_cfg.rewards.termination_penalty = None
        if a.gait:
            import e01_env
            w = [float(x) for x in a.gait_w.split(",")]
            e01_env.add_gait_rewards(env_cfg, *w)
        if a.cpg is not None:
            import e01_env
            kw = parse_kv(a.cpg)
            e01_env.add_cpg(env_cfg, **kw)
            with open(os.path.join(run_dir, "cpg_cfg.json"), "w") as f:
                json.dump(kw, f)
        if a.clock is not None:
            import e01_env
            kw = parse_kv(a.clock)
            e01_env.add_clock_gait(env_cfg, **kw)
            if kw.get("detector"):
                env_cfg.twin_path = os.path.join(run_dir, "twin.pt")
                assert os.path.exists(env_cfg.twin_path), "E08 detector run needs <run_dir>/twin.pt"
            with open(os.path.join(run_dir, "clock_cfg.json"), "w") as f:
                json.dump(kw, f)
    env_cfg.seed = a.seed
    agent_cfg.seed = a.seed
    agent_cfg.max_iterations = a.iters
    agent_cfg.logger = "tensorboard"
    if a.noise_std is not None:
        agent_cfg.actor.distribution_cfg.init_std = a.noise_std
    if a.arm == "healthnet":
        agent_cfg.obs_groups = {"actor": ["policy_h"], "critic": ["policy_h"]}
    if a.hou:
        agent_cfg.actor.class_name = "hou_model:HouModel"
        agent_cfg.obs_groups = {"actor": ["policy", "hou_status"], "critic": ["policy", "hou_status"]}
    if a.ce:
        agent_cfg.actor.class_name = "ce_model:CEModel"
        agent_cfg.obs_groups = {"actor": ["policy", "fault_flags"], "critic": ["policy", "fault_flags"]}
        with open(os.path.join(run_dir, "ce_cfg.json"), "w") as f:
            json.dump({"ce": True}, f)

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg, \
        check_rsl_rl_version
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())

    with launch_simulation(env_cfg, {}):
        env = gym.make(task_id(a.arm, a.task, a.stock), cfg=env_cfg)
        if a.arm == "healthnet":
            env = make_wrapper_cls()(env, clip_actions=agent_cfg.clip_actions, log_dir=run_dir)
        else:
            env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg, log_dir=run_dir)
        ck = latest_ckpt(run_dir)
        done_iters = 0
        if ck is not None:
            runner.load(ck, map_location=agent_cfg.device)
            done_iters = int(re.findall(r"model_(\d+)\.pt", ck)[0])
            hn = os.path.join(run_dir, f"healthnet_{done_iters}.pt")
            if a.arm == "healthnet" and os.path.exists(hn):
                env.hnet.load_state_dict(torch.load(hn, map_location=agent_cfg.device))
            print(f"[e01_train] resumed from {ck} (iter {done_iters})", flush=True)
        remaining = a.iters - done_iters
        t0 = time.time()
        first_chunk = True
        # train in chunks of 50 so HealthNet is checkpointed together with the policy
        u_env = env.unwrapped
        if a.hou and a.hou_stage1 > 0:
            u_env.cfg.hou_stage1 = done_iters < a.hou_stage1
        while remaining > 0:
            if a.hou and a.hou_stage1 > 0 and u_env.cfg.hou_stage1 and done_iters >= a.hou_stage1:
                act = getattr(runner.alg, "_raw_actor", runner.alg.actor)
                with torch.no_grad():
                    for k in range(1, len(act.heads)):
                        act.heads[k].load_state_dict(act.heads[0].state_dict())
                u_env.cfg.hou_stage1 = False
                print(f"[e01_train] Hou stage 2 at it {done_iters}: healthy head copied into lock/weak heads",
                      flush=True)
            chunk = min(50, remaining)
            if a.hou and a.hou_stage1 > 0 and u_env.cfg.hou_stage1:
                chunk = min(chunk, a.hou_stage1 - done_iters)
            # randomise episode phases at the start of EVERY session (fresh or resumed): a resume with synchronised
            # episodes gave a fake reward crash and ~20-iteration oscillations (E11 faultDRs0, 2026-11-24)
            runner.learn(num_learning_iterations=chunk, init_at_random_ep_len=first_chunk)
            first_chunk = False
            done_iters += chunk
            remaining -= chunk
            runner.save(os.path.join(run_dir, f"model_{done_iters}.pt"))
            if a.arm == "healthnet":
                torch.save(env.hnet.state_dict(), os.path.join(run_dir, f"healthnet_{done_iters}.pt"))
            with open(os.path.join(run_dir, "train_meta.json"), "w") as f:
                json.dump({"arm": a.arm, "seed": a.seed, "iters_done": done_iters, "iters_target": a.iters,
                           "num_envs": a.num_envs, "wall_s_this_session": time.time() - t0}, f, indent=1)
            print(f"[e01_train] {a.arm} s{a.seed}: {done_iters}/{a.iters} iters, {time.time() - t0:.0f}s", flush=True)
            if not getattr(main, "_tb_indexed", False):   # timestamped TensorBoard link (results/tb)
                main._tb_indexed = True
                try:
                    import tb_index
                    tb_index.main()
                except Exception as e:  # noqa: BLE001  (never let the index break a training run)
                    print(f"[e01_train] tb_index failed: {e}", flush=True)
        env.close()
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
