"""Fit the Hou fault discriminator (hou_model.HouDisc) for a trained Hou run. Writes <run>/hou_disc.pt.

Round 1: roll out the policy with the TRUE status under its own training fault distribution (training commands, seed
4000+seed), log GRU inputs + true labels, train the GRU (class-balanced CE, TBPTT 50, envs 80/20 train/val).
Round 2+ (--rounds, DAgger-style, added 2026-11-24 after the E11 diagnosis showed covariate shift: with the true status
the fault heads change the gait, with the discriminator in the loop the robot keeps the healthy head's gait): roll out
with the CURRENT discriminator driving the heads, label with the true status, retrain on the union of all rounds.

  .venv/Scripts/python.exe experiments/hou_disc.py --run results/e11/runs/blind_s0_hous0 --rounds 2
"""
import argparse
import json
import os
import sys

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
os.environ["HOU_ORACLE"] = "1"                       # round 1 uses the true status (apply_run_cfg)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import torch  # noqa: E402
import gymnasium as gym  # noqa: E402
from isaaclab.app import launch_simulation  # noqa: E402


def collect(env, policy, E, u):
    with torch.inference_mode():                     # buffers became inference tensors in the previous round
        obs, _ = env.reset()
    X, Y, A = [], [], []
    alive = torch.ones(u.num_envs, dtype=torch.bool, device=u.device)
    for _ in range(int(round(u.max_episode_length))):
        X.append(E.hou_disc_input(u).clone())         # input at the step the status obs is computed
        Y.append(E.hou_true_status(u).clone())
        A.append(alive.clone())
        with torch.inference_mode():
            obs, _, dones, _ = env.step(policy(obs))
        alive = alive & ~dones.bool()
    return torch.stack(X, 1), torch.stack(Y, 1), torch.stack(A, 1)


def fit(HouDisc, data, epochs, dev, n_tasks=3):
    X = torch.cat([d[0] for d in data])
    Y = torch.cat([d[1] for d in data])
    A = torch.cat([d[2] for d in data])
    N = X.shape[0]
    tr = torch.zeros(N, dtype=torch.bool, device=dev)
    off = 0
    for d in data:                                   # 80/20 split inside every round
        n = d[0].shape[0]
        tr[off:off + int(0.8 * n)] = True
        off += n
    torch.manual_seed(0)
    disc = HouDisc(n_tasks=n_tasks).to(dev)
    opt = torch.optim.Adam(disc.parameters(), 1e-3)
    w = torch.bincount(Y[tr][A[tr]], minlength=n_tasks).float().clamp_min(1)
    cw = (w.sum() / w / n_tasks).to(dev)
    tri = tr.nonzero().flatten()
    CH = 50
    for ep in range(epochs):
        perm = tri[torch.randperm(len(tri), device=dev)]
        for b0 in range(0, len(perm), 256):
            idx = perm[b0:b0 + 256]
            h = torch.zeros(len(idx), disc.hidden, device=dev)
            for t0 in range(0, X.shape[1], CH):
                h = h.detach()
                lg = []
                for t in range(t0, min(t0 + CH, X.shape[1])):
                    h, l = disc.step(X[idx, t], h)
                    lg.append(l)
                lg = torch.stack(lg, 1)
                y, m = Y[idx, t0:t0 + CH], A[idx, t0:t0 + CH]
                if m.any():
                    loss = torch.nn.functional.cross_entropy(lg[m], y[m], weight=cw)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
    va = ~tr
    with torch.no_grad():
        pred = disc(X[va]).argmax(-1)
    m = A[va]
    acc = (pred[m] == Y[va][m]).float().mean().item()
    per = {c: (pred[m][Y[va][m] == c] == c).float().mean().item() if (Y[va][m] == c).any() else float("nan")
           for c in range(n_tasks)}
    return disc, acc, per


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--n", type=int, default=2048)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--rounds", type=int, default=2)
    a = p.parse_args()
    import e01_env as E
    from e01_train import resolve_cfgs, latest_ckpt, apply_run_cfg, apply_run_agent_cfg, task_id
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg, \
        check_rsl_rl_version
    from hou_model import HouDisc

    run_dir = a.run if os.path.isabs(a.run) else os.path.join(ROOT, a.run)
    tc = json.load(open(os.path.join(run_dir, "train_cfg.json")))
    env_cfg, agent_cfg = resolve_cfgs("blind", "flat")
    env_cfg.scene.num_envs = a.n
    env_cfg.fault_mode = tc["fault_mode"]
    env_cfg.healthy_frac = tc["healthy_frac"]
    env_cfg.seed = 4000 + int(tc["seed"])
    env_cfg.curriculum.terrain_levels = None
    E.set_terrain(env_cfg, tc.get("terrain", "flat"), 4000 + int(tc["seed"]))     # E18: the policy's training terrain
    apply_run_cfg(env_cfg, run_dir)
    env_cfg.events.push_robot = None
    apply_run_agent_cfg(agent_cfg, run_dir)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    out = os.path.join(run_dir, "hou_disc.pt")
    tmp = os.path.join(run_dir, "hou_disc_round.pt")
    log = []
    with launch_simulation(env_cfg, {}):
        env = gym.make(task_id("blind", "flat"), cfg=env_cfg)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg, log_dir=None)
        runner.load(latest_ckpt(run_dir), map_location=env.unwrapped.device)
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        u = env.unwrapped
        n_tasks = int(getattr(u.cfg, "hou_n_tasks", 3))
        data = []
        for rnd in range(a.rounds):
            if rnd > 0:                               # the discriminator from the previous round drives the heads
                u.cfg.hou_disc_path = tmp
                u._hou_disc = None
            data.append(collect(env, policy, E, u))
            disc, acc, per = fit(HouDisc, data, a.epochs, u.device, n_tasks=n_tasks)
            torch.save({"state_dict": disc.state_dict(), "n_tasks": n_tasks}, tmp)
            log.append(dict(round=rnd + 1, val_acc=acc, val_recall=per))
            rec_s = "/".join(f"{per[c]:.3f}" for c in range(n_tasks))
            print(f"[hou_disc] round {rnd + 1}: val acc {acc:.3f}, recall({n_tasks}) {rec_s}", flush=True)
        env.close()
    torch.save({"state_dict": disc.state_dict(), "n_tasks": n_tasks, "val_acc": acc, "val_recall": per, "rounds": log}, out)
    os.remove(tmp)
    rec_s = "/".join(f"{per[c]:.3f}" for c in range(n_tasks))
    print(f"[hou_disc] {run_dir}: final val acc {acc:.3f}, recall({n_tasks}) {rec_s}", flush=True)


if __name__ == "__main__":
    main()
