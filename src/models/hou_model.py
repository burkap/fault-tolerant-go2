"""Hou et al. 2402.08996 (multi-task fault-tolerant controller), reimplemented for rsl_rl / Isaac Lab (BENCH_SPEC v1).

Actor = shared trunk pi_mu(z|s) + one head pi_i(a|z) per status i in {healthy, lock, weak}. The head is selected
HARD by the status one-hot in observation group 'hou_status' (training: the true status from the simulator, as in
the paper where every env group updates only its own head; evaluation: the GRU discriminator's argmax, written into
the same group by the env). Gradients reach only the selected head and the trunk. The status group is not fed to
the trunk.
Deviations (stated in BENCH_SPEC): no reflection initialisation, stock rewards + our gait recipe instead of the
paper's clearance/slip terms and penalty curriculum, Go2 (12 DOF) instead of SOLO8.

  agent_cfg.actor.class_name = "hou_model:HouModel"; obs_groups actor = ["policy", "hou_status"]
"""
from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules import MLP

STATUS = "hou_status"
N_TASKS = 3


class HouModel(MLPModel):
    def __init__(self, obs, obs_groups, obs_set, output_dim, hidden_dims=(256, 256, 128), activation="elu",
                 obs_normalization=False, distribution_cfg=None, trunk_dims=(256, 256), head_dims=(128,)):
        super().__init__(obs, obs_groups, obs_set, output_dim, hidden_dims, activation, obs_normalization,
                         distribution_cfg)
        n_tasks = obs[STATUS].shape[-1]
        self.n_tasks = n_tasks
        out_dim = self.distribution.input_dim if self.distribution is not None else output_dim
        self.trunk = MLP(self.obs_dim, trunk_dims[-1], list(trunk_dims[:-1]), activation)
        self.trunk_act = nn.ELU()
        self.heads = nn.ModuleList([MLP(trunk_dims[-1], out_dim, list(head_dims), activation)
                                    for _ in range(n_tasks)])
        if self.distribution is not None:
            for h in self.heads:
                self.distribution.init_mlp_weights(h)
        del self.mlp                                  # replaced by trunk + heads

    def _get_obs_dim(self, obs, obs_groups, obs_set):
        groups = [g for g in obs_groups[obs_set] if g != STATUS]
        assert STATUS in obs_groups[obs_set], "HouModel needs the 'hou_status' group in its obs set"
        return groups, sum(obs[g].shape[-1] for g in groups)

    def forward(self, obs: TensorDict, masks=None, hidden_state=None, stochastic_output=False):
        latent = self.get_latent(obs, masks, hidden_state)
        z = self.trunk_act(self.trunk(latent))
        k = torch.argmax(obs[STATUS], dim=-1)                               # hard head selection
        outs = torch.stack([h(z) for h in self.heads], dim=1)               # (N, 3, D)
        out = outs.gather(1, k.view(-1, 1, 1).expand(-1, 1, outs.shape[-1])).squeeze(1)
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(out)
                return self.distribution.sample()
            return self.distribution.deterministic_output(out)
        return out

    def as_jit(self):
        raise NotImplementedError("HouModel export not needed")

    def as_onnx(self, verbose):
        raise NotImplementedError("HouModel export not needed")


class HouDisc(nn.Module):
    """Fault discriminator: GRU over the per-step joint state (q - q0, 0.05 qd, last action; 36 dims) -> logits of
    n_tasks classes (default 3: healthy/lock/weak; 7 for Hou-7Head Full-Coverage)."""

    def __init__(self, in_dim=36, hidden=64, n_tasks=N_TASKS):
        super().__init__()
        self.hidden = hidden
        self.n_tasks = n_tasks
        self.cell = nn.GRUCell(in_dim, hidden)
        self.out = nn.Linear(hidden, n_tasks)

    def step(self, x, h):
        h = self.cell(x, h)
        return h, self.out(h)

    def forward(self, xs):                                 # xs (N, T, in) -> logits (N, T, 3)
        h = torch.zeros(xs.shape[0], self.hidden, device=xs.device)
        out = []
        for t in range(xs.shape[1]):
            h, lg = self.step(xs[:, t], h)
            out.append(lg)
        return torch.stack(out, 1)
