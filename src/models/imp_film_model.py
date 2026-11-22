"""IMP-FiLM Residual Adapter for Isaac Lab 3.0 / rsl_rl.

Outputs ONLY the FiLM(z_phys)-conditioned residual delta_raw (12-dim pos or 36-dim pos + dkp + dkd).
The frozen nominal backbone `nom_mlp` runs inside `IMPFilmVecEnvWrapper.step(actions)` as:
    pos_act = nom_act + g_anom * res_scale * tanh(actions[:, :12])
    kp_scale = exp(g_anom * imp_clip * tanh(actions[:, 12:24]))
    kd_scale = exp(g_anom * imp_clip * tanh(actions[:, 24:36]))
Guarantee: Because BOTH the mean residual AND PPO stochastic exploration noise are gated by
`g_anom` inside the wrapper, when `g_anom == 0.0` (healthy), `pos_act === nom_act` and
`(kp_scale, kd_scale) === (1.0, 1.0)` BIT-FOR-BIT during BOTH training and evaluation!
"""
from __future__ import annotations

import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.models.mlp_model import MLPModel

Z_PHYS_KEY = "z_phys"
G_ANOM_KEY = "g_anom"


class IMPFiLMModel(MLPModel):
    """Zero-initialized FiLM(z_phys) residual & variable-impedance adapter."""

    def __init__(
        self,
        obs,
        obs_groups,
        obs_set,
        output_dim,
        hidden_dims=(128, 128, 128),
        activation="elu",
        obs_normalization=False,
        distribution_cfg=None,
        res_dims=(128, 128),
        use_var_imp: bool = True,
    ):
        super().__init__(
            obs, obs_groups, obs_set, output_dim, hidden_dims, activation, obs_normalization, distribution_cfg
        )
        self.use_var_imp = bool(use_var_imp)
        self.out_dim = self.distribution.input_dim if self.distribution is not None else output_dim
        self.z_dim = obs[Z_PHYS_KEY].shape[-1]
        del self.mlp  # replaced by FiLM residual adapter

        h1, h2 = int(res_dims[0]), int(res_dims[1])
        self.res_fc1 = nn.Linear(self.obs_dim, h1)
        self.res_fc2 = nn.Linear(h1, h2)
        self.film1 = nn.Sequential(nn.Linear(self.z_dim, h1), nn.ELU(), nn.Linear(h1, 2 * h1))
        self.film2 = nn.Sequential(nn.Linear(self.z_dim, h2), nn.ELU(), nn.Linear(h2, 2 * h2))
        self.act = nn.ELU()

        self.res_head = nn.Linear(h2, self.out_dim)
        nn.init.zeros_(self.res_head.weight)
        nn.init.zeros_(self.res_head.bias)

    def _get_obs_dim(self, obs, obs_groups, obs_set):
        assert Z_PHYS_KEY in obs_groups[obs_set], f"IMPFiLMModel requires '{Z_PHYS_KEY}'"
        groups = [g for g in obs_groups[obs_set] if g not in (Z_PHYS_KEY, G_ANOM_KEY)]
        return groups, sum(obs[g].shape[-1] for g in groups)

    def forward(self, obs: TensorDict, masks=None, hidden_state=None, stochastic_output=False):
        latent = self.get_latent(obs, masks, hidden_state)
        z_phys = obs[Z_PHYS_KEY]

        h = self.act(self.res_fc1(latent))
        g1, b1 = self.film1(z_phys).chunk(2, dim=-1)
        h = (1.0 + 0.5 * torch.tanh(g1)) * h + b1

        h = self.act(self.res_fc2(h))
        g2, b2 = self.film2(z_phys).chunk(2, dim=-1)
        h = (1.0 + 0.5 * torch.tanh(g2)) * h + b2

        out = self.res_head(h)
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(out)
                return self.distribution.sample()
            return self.distribution.deterministic_output(out)
        return out

    def as_jit(self):
        raise NotImplementedError("IMPFiLMModel export not needed")

    def as_onnx(self, verbose):
        raise NotImplementedError("IMPFiLMModel export not needed")
