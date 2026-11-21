"""E01 fault environment: Unitree Go2 flat velocity tracking with injected actuator faults (Isaac Lab 3.0, Newton).

Fault placement (see faults.py and results/e01/predictions.txt SPEC):
  WEAK      : in the actuator (driver side), tau_est sees it.
  BACKLASH  : in the actuator (PD dead zone).                    [TEST-only, not used in E01]
  LOCK      : engine joint limits clamped to q(t_f) +- 0.01 rad at onset (gearbox side).
  FRICTION  : engine frictionloss + viscous friction at onset (gearbox side).

Arms differ only in the observation set (cfg.arm in {"blind", "healthnet", "resid"}); HealthNet itself lives in
the training wrapper (e01_train.py), here we only expose the true health h as a privileged obs group.
"""
from __future__ import annotations

import math
import os
import sys

import gymnasium as gym
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import faults as F  # noqa: E402

from isaaclab.actuators import DCMotor, DCMotorCfg
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

import isaaclab_tasks.core.velocity.mdp as mdp
from isaaclab_tasks.core.velocity.config.go2.flat_env_cfg import UnitreeGo2FlatEnvCfg
from isaaclab_tasks.core.velocity.config.go2.agents.rsl_rl_ppo_cfg import UnitreeGo2FlatPPORunnerCfg

# Go2 joint-side torque limits (unitree.py): hip/thigh 23.7, calf 45.43
LEG_NAMES = ["FL", "FR", "RL", "RR"]


# ----------------------------------------------------------------------------------------------------------------
# Actuator
# ----------------------------------------------------------------------------------------------------------------
class FaultyDCMotor(DCMotor):
    """DC motor + driver-side faults. Exposes tau_cmd (healthy output) and tau_est (motor torque sensor)."""

    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        n, j, dev = self._num_envs, self.num_joints, self._device
        z = torch.zeros(n, j, device=dev)
        self.fp = F.FaultParams(ftype=z.long(), k=z + 1.0, q_lock=z.clone(), c_coulomb=z.clone(),
                                b_visc=z.clone(), w_backlash=z.clone(), onset=z + 1e9)
        self.t = torch.zeros(n, 1, device=dev)          # time since episode start [s]
        self.physics_dt = cfg.physics_dt
        # BENCH_SPEC v1 faults handled here: BIAS (driver-side additive torque, Nm) and DELAY (position-target delay
        # in physics substeps). Ring buffer of past targets, newest at index 0; per-env count of valid entries.
        self.f_bias = z.clone()
        self.q_offset = z.clone()                         # E17: bias-observer compensation added to the PD target
        self.f_delay = torch.zeros(n, j, dtype=torch.long, device=dev)
        self.max_delay = 24                              # 120 ms at 5 ms physics dt
        self._qbuf = torch.zeros(self.max_delay + 1, n, j, device=dev)
        self._qbuf_valid = torch.zeros(n, dtype=torch.long, device=dev)
        # BENCH_SPEC v2: sensor-side encoder faults (ENC_FREEZE, ENC_OFFSET) & motor comm faults (COMM_BURST, COMM_LOSS)
        self.f_enc_off = z.clone()
        self.f_q_frozen = z.clone()
        self.f_qd_frozen = z.clone()
        self.f_tau_frozen = z.clone()
        self.f_qdes_hold = z.clone()
        self._enc_latched = torch.zeros(n, j, dtype=torch.bool, device=dev)
        self._comm_latched = torch.zeros(n, j, dtype=torch.bool, device=dev)
        self.comm_p_up = torch.zeros(n, 1, device=dev)
        self.comm_p_down = torch.zeros(n, 1, device=dev)
        self.comm_dropped = torch.zeros(n, j, dtype=torch.bool, device=dev)
        self.q_meas = z.clone()
        self.qd_meas = z.clone()
        self._meas_valid = False
        self.has_v2_sensor_fault = False
        self.enc_guard_mode = 0                          # E22b: +1 zero-PD guard on frozen encoder, -1 NEG control, 0 off
        self.enc_guard_mask = torch.zeros(n, j, dtype=torch.bool, device=dev)
        self.kp_scale = torch.ones(n, j, device=dev)     # E23: fault-conditioned variable impedance (1.0 when healthy)
        self.kd_scale = torch.ones(n, j, device=dev)
        self.tau_cmd = z.clone()
        self.tau_est = z.clone()
        self.tau_est_sum = z.clone()     # summed over the physics substeps of one policy step
        self.tau_cmd_sum = z.clone()
        self.n_sub = 0
        self.n_compute_calls = 0

    def reset(self, env_ids):
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        self.t[env_ids] = 0.0
        self._qbuf_valid[env_ids] = 0
        self.q_offset[env_ids] = 0.0
        self.f_enc_off[env_ids] = 0.0
        self._enc_latched[env_ids] = False
        self._comm_latched[env_ids] = False
        self.comm_p_up[env_ids] = 0.0
        self.comm_p_down[env_ids] = 0.0
        self.comm_dropped[env_ids] = False
        self._meas_valid = False
        self.enc_guard_mask[env_ids] = False
        self.kp_scale[env_ids] = 1.0
        self.kd_scale[env_ids] = 1.0

    def start_policy_step(self, gen=None):
        self.tau_est_sum.zero_(); self.tau_cmd_sum.zero_(); self.n_sub = 0
        if self.has_v2_sensor_fault:
            fp = self.fp
            active = self.t >= fp.onset
            cb = active & (fp.ftype == F.COMM_BURST)
            if bool(cb.any()):
                # 2-state Markov chain at 50 Hz (1 coin flip per env, applied to all 3 joints of the faulted leg)
                u = torch.rand(self._num_envs, 1, generator=gen, device=self._device)
                cur = self.comm_dropped.any(dim=1, keepdim=True)
                nxt = torch.where(cur, u >= self.comm_p_up, u < self.comm_p_down)
                self.comm_dropped = torch.where(cb, nxt.expand_as(cb), self.comm_dropped & ~cb)
            cl = active & (fp.ftype == F.COMM_LOSS)
            if bool(cl.any()):
                self.comm_dropped = torch.where(cl, torch.ones_like(cl), self.comm_dropped)

    def mean_tau(self):
        n = max(self.n_sub, 1)
        return self.tau_est_sum / n, self.tau_cmd_sum / n

    def compute(self, control_action, joint_pos, joint_vel):
        self.n_compute_calls += 1
        fp = self.fp
        active = self.t >= fp.onset
        w = torch.where(active & (fp.ftype == F.BACKLASH), fp.w_backlash, torch.zeros_like(fp.w_backlash))
        q_tgt = control_action.joint_positions + self.q_offset
        self._qbuf = torch.roll(self._qbuf, 1, dims=0)
        self._qbuf[0] = q_tgt
        self._qbuf_valid = (self._qbuf_valid + 1).clamp(max=self.max_delay + 1)
        dl = torch.where(active & (fp.ftype == F.DELAY), self.f_delay, torch.zeros_like(self.f_delay))
        if bool((dl > 0).any()):
            dl = torch.minimum(dl, (self._qbuf_valid - 1).unsqueeze(1))       # not older than the episode
            q_tgt = torch.gather(self._qbuf, 0, dl.unsqueeze(0)).squeeze(0)
        q_pd, qd_pd = joint_pos, joint_vel
        if self.has_v2_sensor_fault:
            ef = active & (fp.ftype == F.ENC_FREEZE)
            if bool(ef.any()):
                new_ef = ef & ~self._enc_latched
                self.f_q_frozen = torch.where(new_ef, joint_pos, self.f_q_frozen)
                self._enc_latched = self._enc_latched | new_ef
                q_pd = torch.where(ef, self.f_q_frozen, q_pd)
                qd_pd = torch.where(ef, torch.zeros_like(qd_pd), qd_pd)
            eo = active & (fp.ftype == F.ENC_OFFSET)
            if bool(eo.any()):
                q_pd = torch.where(eo, joint_pos + self.f_enc_off, q_pd)
            cb_drop = active & (fp.ftype == F.COMM_BURST) & self.comm_dropped
            cl_drop = active & (fp.ftype == F.COMM_LOSS)
            drop = cb_drop | cl_drop
            # Update held command when link is UP; hold ZOH command when COMM_BURST is dropped
            self.f_qdes_hold = torch.where(~cb_drop, q_tgt, self.f_qdes_hold)
            if bool(cb_drop.any()):
                q_tgt = torch.where(cb_drop, self.f_qdes_hold, q_tgt)
        if self.enc_guard_mode != 0 and bool(self.enc_guard_mask.any()):
            tgt_g = q_pd if self.enc_guard_mode > 0 else (2.0 * q_tgt - q_pd)
            q_tgt = torch.where(self.enc_guard_mask, tgt_g, q_tgt)
        tau_pd = F.pd_torque(torch, q_tgt, q_pd,
                             qd_pd - control_action.joint_velocities,
                             self.stiffness * self.kp_scale, self.damping * self.kd_scale,
                             w_backlash=w) + control_action.joint_efforts
        self.computed_effort = tau_pd
        tau_cmd = self._clip_effort(tau_pd, qd_pd)           # healthy DC-motor output
        # torque-level faults only (LOCK / FRICTION are applied by the engine, so mask them to healthy here)
        torque_ftype = torch.where((fp.ftype == F.WEAK), fp.ftype, torch.zeros_like(fp.ftype))
        fp_t = F.FaultParams(ftype=torque_ftype, k=fp.k, q_lock=fp.q_lock, c_coulomb=fp.c_coulomb,
                             b_visc=fp.b_visc, w_backlash=fp.w_backlash, onset=fp.onset)
        tau_joint, tau_est = F.apply_faults(torch, tau_cmd, joint_pos, joint_vel, fp_t, self.t, tau_max=1e9)
        b = torch.where(active & (fp.ftype == F.BIAS), self.f_bias, torch.zeros_like(self.f_bias))
        tau_joint, tau_est = tau_joint + b, tau_est + b          # driver side: the current sensor sees the bias
        if self.has_v2_sensor_fault:
            cl_drop = active & (fp.ftype == F.COMM_LOSS)
            if bool(cl_drop.any()):
                tau_joint = torch.where(cl_drop, torch.zeros_like(tau_joint), tau_joint)
            # Host telemetry (q_meas, qd_meas, tau_est): encoder faults already in (q_pd, qd_pd); comm drops freeze
            cb_drop = active & (fp.ftype == F.COMM_BURST) & self.comm_dropped
            drop = cb_drop | cl_drop
            q_tel, qd_tel = q_pd, qd_pd
            if bool(drop.any()):
                new_drop = drop & ~self._comm_latched
                self.f_q_frozen = torch.where(new_drop, q_tel, self.f_q_frozen)
                self.f_qd_frozen = torch.where(new_drop, qd_tel, self.f_qd_frozen)
                self.f_tau_frozen = torch.where(new_drop, tau_est, self.f_tau_frozen)
                self._comm_latched = drop
                q_tel = torch.where(drop, self.f_q_frozen, q_tel)
                qd_tel = torch.where(drop, self.f_qd_frozen, qd_tel)
                tau_est = torch.where(drop, self.f_tau_frozen, tau_est)
            else:
                self._comm_latched.zero_()
            self.q_meas = q_tel
            self.qd_meas = qd_tel
            self._meas_valid = True
        self.tau_cmd, self.tau_est = tau_cmd, tau_est
        self.tau_est_sum += tau_est; self.tau_cmd_sum += tau_cmd; self.n_sub += 1
        self.applied_effort = tau_joint
        control_action.joint_efforts = tau_joint
        control_action.joint_positions = None
        control_action.joint_velocities = None
        self.t += self.physics_dt
        return control_action


@configclass
class FaultyDCMotorCfg(DCMotorCfg):
    class_type: type = FaultyDCMotor
    physics_dt: float = 0.005


# ----------------------------------------------------------------------------------------------------------------
# Observation terms
# ----------------------------------------------------------------------------------------------------------------
def _act(env) -> FaultyDCMotor:
    return env.scene["robot"].actuators["base_legs"]


def _meas_q_qd(env):
    """Joint (q, qd) as seen by host (policy obs, SPD twin, Hou disc): true state on v1, corrupted on v2 sensor/comm."""
    d = env.scene["robot"].data
    if getattr(env, "_fault_ready", False):
        act = _act(env)
        if act.has_v2_sensor_fault and act._meas_valid:
            return act.q_meas, act.qd_meas
    return d.joint_pos.torch, d.joint_vel.torch


def obs_joint_pos_rel_meas(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    q, _ = _meas_q_qd(env)
    return q - env.scene["robot"].data.default_joint_pos.torch


def obs_joint_vel_meas(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    _, qd = _meas_q_qd(env)
    return qd - env.scene["robot"].data.default_joint_vel.torch


def _tau_max(env):
    """(12,) joint torque limits; computed lazily because obs terms are evaluated inside env.__init__."""
    tm = getattr(env, "_fault_tau_max", None)
    if tm is None:
        names = env.scene["robot"].joint_names
        tm = torch.tensor([45.43 if "calf" in nm else 23.7 for nm in names], device=env.device)
        env._fault_tau_max = tm
    return tm


def obs_tau_est(env):
    te, _ = _act(env).mean_tau()
    return te / _tau_max(env)


def obs_r_tau(env):
    te, tc = _act(env).mean_tau()
    return (te - tc) / _tau_max(env)


def obs_r_id(env):
    env._update_r_id()
    return env._r_id / _tau_max(env)


def obs_true_health(env):
    """Privileged target for HealthNet: k for active WEAK joints, 0 for other active faults (E24b steelman FullCov), 1 healthy."""
    a = _act(env)
    active = a.t >= a.fp.onset
    h = torch.where(active & (a.fp.ftype == F.WEAK), a.fp.k, torch.ones_like(a.fp.k))
    return torch.where(active & (a.fp.ftype != 0) & (a.fp.ftype != F.WEAK), torch.zeros_like(h), h)


def joint_acc_l2_policy_dt(env):
    """Joint-acceleration penalty with the acceleration finite-differenced over one POLICY step (20 ms).

    Isaac Lab's mdp.joint_acc_l2 differences over the time since the last scene update. On the Python actuator
    path the scene updates every 5 ms physics substep, which makes the estimate ~10x larger than on the native
    path the stock rewards were tuned for (measured 2026-11-23: sum -44.5 vs -4.6 on identical trajectories).
    """
    qd = env.scene["robot"].data.joint_vel.torch
    prev = getattr(env, "_qd_prev_policy", None)
    if prev is None or prev.shape != qd.shape:
        return torch.zeros(qd.shape[0], device=qd.device)
    acc = (qd - prev) / env.step_dt
    return torch.sum(acc ** 2, dim=1)


def _healthy_mask(env):
    """1.0 where no fault is active yet in the env (healthy env, or before onset), else 0.0."""
    a = _act(env)
    return (~(a.t >= a.fp.onset).any(dim=1)).float()


def _ground_z(env):
    """Terrain height under the robot: median height-scan hit (rough), 0 on the flat plane."""
    if "height_scanner" in env.scene.sensors:
        hits = env.scene.sensors["height_scanner"].data.ray_hits_w
        hits = hits.torch if hasattr(hits, "torch") else hits
        z = hits[..., 2]
        z = torch.where(torch.isfinite(z), z, torch.zeros_like(z))
        return z.median(dim=1).values
    return torch.zeros(env.num_envs, device=env.device)


def gait_clearance_healthy(env, target_height: float = 0.08, std: float = 0.05, tanh_mult: float = 2.0):
    """Swing feet should reach target_height above the local ground (exp kernel, in [0, 1]); healthy phase only."""
    robot = env.scene["robot"]
    ids = getattr(env, "_foot_body_ids", None)
    if ids is None:
        ids, _ = robot.find_bodies(".*_foot")
        env._foot_body_ids = ids
    pz = robot.data.body_pos_w.torch[:, ids, 2] - _ground_z(env).unsqueeze(1)
    v = robot.data.body_lin_vel_w.torch[:, ids, :2].norm(dim=2)
    err = torch.square(pz - target_height) * torch.tanh(tanh_mult * v)
    return torch.exp(-err.sum(dim=1) / std) * _healthy_mask(env)


def gait_clearance_penalty_healthy(env, target_height: float = 0.08, tanh_mult: float = 2.0):
    """Penalty (use a NEGATIVE weight): moving feet below target_height above the local ground. Unlike the exp-kernel
    reward above, a robot that stands still gets nothing from this term (E02g _gait2 learned to stand still)."""
    robot = env.scene["robot"]
    ids = getattr(env, "_foot_body_ids", None)
    if ids is None:
        ids, _ = robot.find_bodies(".*_foot")
        env._foot_body_ids = ids
    pz = robot.data.body_pos_w.torch[:, ids, 2] - _ground_z(env).unsqueeze(1)
    v = robot.data.body_lin_vel_w.torch[:, ids, :2].norm(dim=2)
    under = torch.clamp(target_height - pz, min=0.0)
    return (torch.square(under) * torch.tanh(tanh_mult * v)).sum(dim=1) * _healthy_mask(env)


def air_time_variance_healthy(env, command_name: str, sensor_cfg: SceneEntityCfg, max_time: float = 0.5):
    return mdp.feet_air_time_variance(env, command_name, sensor_cfg, max_time) * _healthy_mask(env)


def feet_slide_healthy(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    return mdp.feet_slide(env, sensor_cfg, asset_cfg) * _healthy_mask(env)


from isaaclab_tasks.contrib.velocity.config.spot.mdp.rewards import GaitReward as _GaitReward  # noqa: E402


class TrotHealthy(_GaitReward):
    """Isaac Lab's Spot trot reward (diagonal pairs in sync, others out of sync), healthy phase only."""

    def __call__(self, env, std, max_err, velocity_threshold, synced_feet_pair_names, asset_cfg, sensor_cfg):
        r = super().__call__(env, std, max_err, velocity_threshold, synced_feet_pair_names, asset_cfg, sensor_cfg)
        return r * _healthy_mask(env)


def add_gait_rewards(cfg, w_trot=0.5, w_clear=0.5, w_var=-1.0, w_slide=-0.1, w_air=0.25):
    """Gait shaping applied identically to every arm; masked to the healthy phase so a faulted robot may use any
    gait (crawl, hop) to keep tracking the command."""
    feet_sensor = SceneEntityCfg("contact_forces", body_names=".*_foot")
    cfg.rewards.gait_trot = RewTerm(func=TrotHealthy, weight=w_trot, params={
        "std": 0.1, "max_err": 0.2, "velocity_threshold": 0.3,
        "synced_feet_pair_names": (("FL_foot", "RR_foot"), ("FR_foot", "RL_foot")),
        "asset_cfg": SceneEntityCfg("robot"), "sensor_cfg": SceneEntityCfg("contact_forces")})
    # w_clear > 0: exp-kernel reward (E02g _gait, _gait2; exploitable by standing still); w_clear < 0: penalty form
    clear_fn = gait_clearance_healthy if w_clear > 0 else gait_clearance_penalty_healthy
    cfg.rewards.gait_clearance = RewTerm(func=clear_fn, weight=w_clear, params={"target_height": 0.08})
    cfg.rewards.gait_air_var = RewTerm(func=air_time_variance_healthy, weight=w_var,
                                       params={"command_name": "base_velocity", "sensor_cfg": feet_sensor})
    cfg.rewards.gait_slide = RewTerm(func=feet_slide_healthy, weight=w_slide,
                                     params={"sensor_cfg": feet_sensor,
                                             "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot")})
    cfg.rewards.feet_air_time.weight = w_air


# ----------------------------------------------------------------------------------------------------------------
# E04: phase-clock trot (Walk These Ways 2212.03238 / Siekmann 2011.01387 style periodic reward)
# ----------------------------------------------------------------------------------------------------------------
# phase offsets per foot; foot phase in [0, 1): stance for [0, duty), swing for [duty, 1)
GAIT_OFFSETS = {"trot": {"FL": 0.0, "RR": 0.0, "FR": 0.5, "RL": 0.5}}


def _foot_ids(env):
    ids = getattr(env, "_foot_body_ids", None)
    if ids is None:
        ids, _ = env.scene["robot"].find_bodies(".*_foot")
        env._foot_body_ids = ids
    return ids


def _foot_sensor_ids(env):
    ids = getattr(env, "_foot_sensor_ids", None)
    if ids is None:
        ids, names = env.scene["contact_forces"].find_bodies(".*_foot")
        env._foot_sensor_ids = ids
    return ids


def gait_state(env):
    """(foot_phase (N,4), desired_contact (N,4) in [0,1], walking (N,) bool). Lazily initialised; the phase is
    advanced in FaultEnv.step and re-randomised on reset. Standing command (|v_xy| < 0.1 and |w_z| < 0.1):
    desired contact = 1 on all feet (stand still, no stepping in place)."""
    cfg = env.cfg
    n, dev = env.num_envs, env.device
    if getattr(env, "_gphase", None) is None:
        env._gphase = torch.rand(n, device=dev)
        names = [nm.split("_")[0] for nm in env.scene["robot"].body_names]
        ids = _foot_ids(env)
        off = GAIT_OFFSETS[cfg.gait_pattern]
        env._goff = torch.tensor([off[names[i]] for i in ids], device=dev)
    cmd = env.command_manager.get_command("base_velocity")
    walking = (cmd[:, :2].norm(dim=1) > 0.1) | (cmd[:, 2].abs() > 0.1)
    env._fp_obs = None
    if getattr(cfg, "gait_realloc", False):
        if getattr(cfg, "fault_detector", False) and getattr(cfg, "det_reward_oracle", False):
            # E09: the policy's clock follows the detector; the reward (target schedule + masks) follows the
            # privileged oracle, so triggering the detector cannot change the reward (E08 reward hacking).
            off_o, _, _ = _realloc(env)                       # detector -> sets env._gcm (clock obs mask)
            gcm_obs = env._gcm
            env._fp_obs = torch.remainder(env._gphase.unsqueeze(1) + off_o, 1.0)
            off, d, env._glm = _realloc(env, leg_fault_oracle(env))
            env._gcm = gcm_obs
        else:
            off, d, env._glm = _realloc(env)
    else:
        off, d, env._glm = env._goff.unsqueeze(0), cfg.gait_duty, None
    env._gd = d
    fp = torch.remainder(env._gphase.unsqueeze(1) + off, 1.0)
    kappa = 0.07
    nrm = torch.distributions.Normal(torch.tensor(0.0, device=dev), torch.tensor(kappa, device=dev))
    # smooth indicator of fp in [0, d) on the unit circle (WTW smoothing)
    c = nrm.cdf(fp) * (1 - nrm.cdf(fp - d)) + nrm.cdf(fp - 1) * (1 - nrm.cdf(fp - 1 - d))
    c = torch.where(walking.unsqueeze(1), c, torch.ones_like(c))
    return fp, c, walking


def track_lin_vel_xy_asym_fault(env, std: float, beta: float = 0.5, command_name: str = "base_velocity",
                                asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """E26b Formulation B: exact exponential tracking when healthy; asymmetric floor-to-full tracking when a fault is
    active (oracle fault mask -> zero detector reward hacking). Standing still (v_along=0) gets ~0; slowing down to
    beta*||v_cmd|| still earns >=0.70 while easy faults keep the +0.30 full-speed bonus."""
    asset = env.scene[asset_cfg.name]
    cmd_xy = env.command_manager.get_command(command_name)[:, :2]
    v_xy = asset.data.root_lin_vel_b.torch[:, :2]
    var = std * std
    r_std = torch.exp(-torch.sum((cmd_xy - v_xy) ** 2, dim=1) / var)
    cmd_norm = torch.linalg.norm(cmd_xy, dim=1)
    faulty = leg_fault_oracle(env).any(dim=1)
    use_asym = faulty & (cmd_norm >= 0.1)
    if not bool(use_asym.any()):
        return r_std
    safe_norm = torch.clamp(cmd_norm, min=1e-4)
    u = cmd_xy / safe_norm.unsqueeze(1)
    v_along = (v_xy * u).sum(dim=1)
    v_perp_sq = torch.clamp((v_xy ** 2).sum(dim=1) - v_along ** 2, min=0.0)
    r_floor = torch.clamp(v_along / (beta * safe_norm), 0.0, 1.0)
    r_full = torch.exp(-((v_along - cmd_norm) ** 2) / var)
    r_fault = torch.exp(-v_perp_sq / var) * (0.7 * r_floor + 0.3 * r_full)
    return torch.where(use_asym, r_fault, r_std)


def obs_gait_clock(env):
    """sin/cos of each foot's phase (8), zeroed when the command is 'stand'. With gait_realloc the entries of
    feet whose leg is excluded from the gait (faulty leg; all legs on a multi-leg fault) are zero too."""
    fp, _, walking = gait_state(env)
    if getattr(env, "_fp_obs", None) is not None:          # E09: clock observation from the detector schedule
        fp = env._fp_obs
    if getattr(env.cfg, "delay_obs", 0) != 0 and getattr(env, "_det_dhat", None) is not None:
        fl, _ = _foot_maps(env)
        dh = env._det_dhat[:, fl]
        sign = 1.0 if int(env.cfg.delay_obs) > 0 else -1.0
        fp = torch.remainder(fp + sign * env.cfg.gait_freq * dh * env.step_dt, 1.0)
    w = walking.float().unsqueeze(1)
    if env._glm is not None:
        w = w * env._gcm
    return torch.cat([torch.sin(2 * math.pi * fp) * w, torch.cos(2 * math.pi * fp) * w], dim=1)


# ---- E06: oracle fault-leg information and fault-conditioned gait reallocation ----
CYC = {"FL": 0, "FR": 1, "RR": 2, "RL": 3}       # legs in cyclic order around the body


def leg_fault_active(env):
    """(N, 4) bool in LEG_NAMES order: the leg the policy/gait treats as faulty. Oracle by default; with
    cfg.fault_detector (E08) the latched healthy-twin detector output (no oracle)."""
    if getattr(env.cfg, "fault_detector", False):
        lat = getattr(env, "_det_latch", None)
        if lat is None:
            return torch.zeros(env.num_envs, 4, dtype=torch.bool, device=env.device)
        return lat
    return leg_fault_oracle(env)


def leg_fault_oracle(env):
    """(N, 4) bool in LEG_NAMES order: the leg has a fault whose onset has passed (oracle)."""
    if getattr(env, "_leg_joints", None) is None:            # manager init, before FaultEnv.__init__ finishes
        return torch.zeros(env.num_envs, 4, dtype=torch.bool, device=env.device)
    a = _act(env)
    act = (a.t >= a.fp.onset) & (a.fp.ftype != 0)
    if act.dim() == 1:
        act = act.unsqueeze(0)
    return act[:, env._leg_joints].any(dim=-1)


def leg_rigid_oracle(env):
    """(N, 4) bool in LEG_NAMES order: the leg has an active rigid lock fault (oracle)."""
    if getattr(env, "_leg_joints", None) is None:
        return torch.zeros(env.num_envs, 4, dtype=torch.bool, device=env.device)
    a = _act(env)
    locked = (a.t >= a.fp.onset) & (a.fp.ftype == F.LOCK)
    if locked.dim() == 1:
        locked = locked.unsqueeze(0)
    return locked[:, env._leg_joints].any(dim=-1)


def leg_rigid_active(env):
    """(N, 4) bool in LEG_NAMES order: rigid-lock channel of OP-RL 2-bit capability (fault_l, rigid_l).
    Oracle during training; at deployment, zero-label proprioceptive mobility: latched leg with at least one joint
    under non-trivial PD torque (|tau|_ema > 0.12) yet near-zero motion (|dq|_ema < 0.008)."""
    if getattr(env.cfg, "fault_detector", False):
        rg = getattr(env, "_det_rigid", None)
        if rg is None:
            return torch.zeros(env.num_envs, 4, dtype=torch.bool, device=env.device)
        return rg
    return leg_rigid_oracle(env)


def obs_fault_leg(env):
    """Fault-leg observation: 4-dim binary flag by default; 8-dim 2-bit physical capability [fault_l, rigid_l]
    when cfg.cap_obs=True (E21b OP-RL)."""
    fl = leg_fault_active(env).float()
    if getattr(env.cfg, "cap_obs", False):
        return torch.cat([fl, leg_rigid_active(env).float()], dim=1)
    return fl


def hip_dev_healthy(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=".*_hip_joint")):
    """Hip deviation L1 penalty masked to healthy steps only (E21b: unlocks post-fault lateral abduction/CoM shift)."""
    return mdp.joint_deviation_l1(env, asset_cfg=asset_cfg) * _healthy_mask(env)


def _foot_maps(env):
    if getattr(env, "_foot_leg", None) is None:
        names = [nm.split("_")[0] for nm in env.scene["robot"].body_names]
        ids = _foot_ids(env)
        env._foot_leg = torch.tensor([LEG_NAMES.index(names[i]) for i in ids], device=env.device)
        env._foot_cyc = torch.tensor([CYC[names[i]] for i in ids], device=env.device)
    return env._foot_leg, env._foot_cyc


def _realloc(env, lf_src=None):
    """Per-env per-foot (offset, duty, reward/clock mask). Healthy: the trot. Exactly one faulty leg: the three
    healthy legs walk a 3-beat gait (offsets 0, 1/3, 2/3 in cyclic order starting after the faulty leg, duty
    realloc_duty, so swings never overlap when duty > 2/3); the faulty leg is free (no gait reward, zero clock).
    Two or more faulty legs: no gait reward and zero clock on all legs. lf_src: (N,4) LEG_NAMES-order fault flags
    (default leg_fault_active)."""
    cfg = env.cfg
    fl, cyc = _foot_maps(env)
    lf = (leg_fault_active(env) if lf_src is None else lf_src)[:, fl]   # (N, 4) foot-slot order
    nf = lf.sum(dim=1)
    single = (nf == 1).unsqueeze(1)
    kc = cyc[torch.argmax(lf.float(), dim=1)]             # cyclic index of the faulty leg
    rank = torch.remainder(cyc.unsqueeze(0) - kc.unsqueeze(1) - 1, 4)   # 0,1,2 healthy; 3 faulty
    off = torch.where(single, rank.float() / 3.0, env._goff.unsqueeze(0).expand_as(lf).float())
    d = torch.where(single, torch.full_like(off, cfg.realloc_duty), torch.full_like(off, cfg.gait_duty))
    lm = torch.where(nf.unsqueeze(1) == 0, torch.ones_like(off), torch.where(single, (~lf).float(),
                                                                             torch.zeros_like(off)))
    # clock-observation mask. E06 used lm (zero clock on multi-leg faults = the 'stand' encoding -> M1 stood still
    # on 2-leg faults). realloc_v2 (E07): multi-leg faults keep the trot clock visible (rewards still masked).
    env._gcm = torch.where(single, (~lf).float(), torch.ones_like(off)) if getattr(cfg, "realloc_v2", False) else lm
    return off, d, lm


def _gait_mask(env):
    """Reward mask, (N,1) per env or (N,4) per foot (gait_realloc)."""
    if getattr(env, "_glm", None) is not None:
        return env._glm
    m = _healthy_mask(env) if env.cfg.gait_healthy_only else torch.ones(env.num_envs, device=env.device)
    return m.unsqueeze(1)


def clock_swing_force(env, sigma: float = 100.0):
    """Penalty (negative weight): contact force on feet that should be in swing. Mean over feet, in [0, 1]."""
    _, c, _ = gait_state(env)
    f = env.scene["contact_forces"].data.net_forces_w
    f = (f.torch if hasattr(f, "torch") else f)[:, _foot_sensor_ids(env), :].norm(dim=-1)
    return ((1 - c) * (1 - torch.exp(-f ** 2 / sigma)) * _gait_mask(env)).mean(dim=1)


def clock_stance_vel(env, sigma: float = 10.0):
    """Penalty (negative weight): foot velocity on feet that should be in stance. Mean over feet, in [0, 1]."""
    _, c, _ = gait_state(env)
    v = env.scene["robot"].data.body_lin_vel_w.torch[:, _foot_ids(env), :].norm(dim=-1)
    return (c * (1 - torch.exp(-v ** 2 / sigma)) * _gait_mask(env)).mean(dim=1)


def clock_swing_height(env, swing_height: float = 0.08, foot_radius: float = 0.022):
    """Penalty (negative weight): squared error to a triangular swing-height profile (peak swing_height at mid-swing)
    on feet in swing, height above the local ground. Summed over feet."""
    fp, c, walking = gait_state(env)
    d = env._gd
    s = torch.clamp((fp - d) / (1 - d), 0.0, 1.0)            # 0..1 through swing
    prof = 1 - torch.abs(1 - 2 * s)                           # triangle, 1 at mid-swing
    target = swing_height * prof + foot_radius
    pz = env.scene["robot"].data.body_pos_w.torch[:, _foot_ids(env), 2] - _ground_z(env).unsqueeze(1)
    err = torch.square(target - pz) * (1 - c) * walking.float().unsqueeze(1)
    return (err * _gait_mask(env)).sum(dim=1)


def add_clock_gait(cfg, w_force=-4.0, w_vel=-4.0, w_height=-30.0, swing_height=0.08, freq=2.0, duty=0.5,
                   base_h=0.32, w_hip=-0.2, w_coll=-1.0, healthy_only=True, w_air=0.0, w_slide=0.0,
                   fault_obs=False, realloc=False, realloc_duty=0.72, realloc_v2=False, detector=False,
                   det_reward_oracle=False, fault_group=False, det_max_latch=1, bias_obs=0, delay_obs=0,
                   cap_obs=False, hip_healthy_only=False, enc_guard=0, var_imp=False):
    """Phase-clock trot. Adds the clock observation (8 dims) and the periodic rewards; sets the base-height target
    (the stock Go2 target 0.4 m needs nearly straight legs; the Go2 standing height is ~0.32 m), a hip-deviation
    penalty and a thigh/calf collision penalty; turns off the stock air-time reward (its 0.5 s threshold penalises
    the ~0.25 s swing of a 2 Hz trot)."""
    cfg.gait_clock, cfg.gait_freq, cfg.gait_duty = True, freq, duty
    cfg.gait_healthy_only = healthy_only
    cfg.gait_realloc, cfg.realloc_duty = bool(realloc or realloc_v2), float(realloc_duty)
    cfg.realloc_v2 = bool(realloc_v2)
    cfg.fault_detector = bool(detector)          # E08: twin detector replaces the oracle (twin_path set by caller)
    cfg.det_reward_oracle = bool(det_reward_oracle)   # E09: rewards from the oracle, observations from the detector
    cfg.det_max_latch = int(det_max_latch)             # E16: SPD detector may latch a 2nd leg
    cfg.bias_obs = int(bias_obs)                       # E17: +1 bias compensation, -1 NEG control, 0 off
    cfg.delay_obs = int(delay_obs)                     # E21a: +1 delay gate + clock phase-lead, -1 NEG lag, 0 off
    cfg.cap_obs = bool(cap_obs)                        # E21b: 8-dim 2-bit capability [fault_l, rigid_l]
    cfg.enc_guard = int(enc_guard)                     # E22b: +1 zero-PD frozen-encoder guard, -1 NEG, 0 off
    cfg.var_imp = bool(var_imp)                        # E23: fault-gated per-leg variable Kp/Kd impedance (8 extra dims)
    if cfg.var_imp:
        cfg.actions.var_imp = PassThroughActionCfg(dim=8)
    if fault_group:
        cfg.observations.fault_flags = _FaultFlagsCfg()
    cfg.observations.policy.gait_clock = ObsTerm(func=obs_gait_clock)
    if fault_obs or cap_obs:
        cfg.observations.policy.fault_leg = ObsTerm(func=obs_fault_leg)
    if getattr(cfg, "pth_flag", False):
        for nm in ("gait_clock", "fault_leg"):
            t = getattr(cfg.observations.policy, nm, None)
            if t is not None:
                t.history_length = cfg.history
                t.flatten_history_dim = True
    cfg.rewards.clock_force = RewTerm(func=clock_swing_force, weight=w_force)
    cfg.rewards.clock_vel = RewTerm(func=clock_stance_vel, weight=w_vel)
    cfg.rewards.clock_height = RewTerm(func=clock_swing_height, weight=w_height,
                                       params={"swing_height": swing_height})
    cfg.rewards.base_height_l2.params["target_height"] = base_h
    if w_hip != 0:
        hip_fn = hip_dev_healthy if hip_healthy_only else mdp.joint_deviation_l1
        cfg.rewards.hip_dev = RewTerm(func=hip_fn, weight=w_hip,
                                      params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_joint")})
    if w_coll != 0:
        cfg.rewards.leg_collision = RewTerm(func=mdp.undesired_contacts, weight=w_coll, params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_thigh", ".*_calf"]), "threshold": 1.0})
    cfg.rewards.feet_air_time.weight = w_air
    if w_slide != 0:
        cfg.rewards.gait_slide = RewTerm(func=feet_slide_healthy, weight=w_slide, params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot")})


# ----------------------------------------------------------------------------------------------------------------
# E04 CPG arm: the policy drives a 4-oscillator CPG (cpg.py); foot targets -> IK -> joint position targets
# ----------------------------------------------------------------------------------------------------------------
import cpg as _cpg  # noqa: E402


def _cpg_of(env):
    c = getattr(env, "_cpg", None)
    if c is None:
        cfg = env.cfg
        c = _cpg.CPG(env.num_envs, env.device, w=cfg.cpg_w, d_step=cfg.cpg_dstep, h=cfg.cpg_h, g_c=cfg.cpg_gc,
                     g_p=cfg.cpg_gp, x_off=cfg.cpg_xoff, psi_max=cfg.cpg_psimax)
        c.reset(torch.arange(env.num_envs, device=env.device))
        env._cpg = c
    return c


def obs_cpg_state(env):
    return _cpg_of(env).obs()


from isaaclab.managers import ActionTerm as _ActionTerm, ActionTermCfg as _ActionTermCfg  # noqa: E402


class PassThroughAction(_ActionTerm):
    """Extra policy outputs that the env reads directly (CPG-LIMP channels); applies nothing to the robot."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._raw = torch.zeros(env.num_envs, cfg.dim, device=env.device)

    @property
    def action_dim(self):
        return self.cfg.dim

    @property
    def raw_actions(self):
        return self._raw

    @property
    def processed_actions(self):
        return self._raw

    def process_actions(self, actions):
        self._raw[:] = actions

    def apply_actions(self):
        pass

    def reset(self, env_ids=None):
        self._raw[env_ids if env_ids is not None else slice(None)] = 0.0


@configclass
class PassThroughActionCfg(_ActionTermCfg):
    class_type: type = PassThroughAction
    asset_name: str = "robot"
    dim: int = 8


def limp_healthy_l2(env):
    """Penalty (negative weight): use of the CPG-LIMP channels while no fault is active."""
    a = getattr(env, "_cpg_raw", None)
    if a is None or a.shape[1] < 20:
        return torch.zeros(env.num_envs, device=env.device)
    return torch.sum(a[:, 12:20] ** 2, dim=1) * _healthy_mask(env)


def obs_cpg_action(env):
    a = getattr(env, "_cpg_raw", None)
    return torch.zeros(env.num_envs, 12, device=env.device) if a is None else a


def cpg_action_rate_l2(env):
    a, b = getattr(env, "_cpg_raw", None), getattr(env, "_cpg_raw_prev", None)
    if a is None or b is None:
        return torch.zeros(env.num_envs, device=env.device)
    return torch.sum((a - b) ** 2, dim=1)


def add_cpg(cfg, h=0.30, g_c=0.08, g_p=0.01, d_step=0.15, x_off=0.0, w=10.0, base_h=None, w_air=0.0, psi_max=math.pi, limp=False, w_limp=-0.5,
            w_coll=-1.0, w_hip=0.0):
    """CPG action space (CPG-RL 2211.00458 / AllGaits 2411.04787 style). No style rewards; the stock air-time term
    is off (its 0.5 s threshold fights the CPG's swing time); base-height term off unless base_h is given."""
    cfg.cpg = True
    cfg.cpg_h, cfg.cpg_gc, cfg.cpg_gp, cfg.cpg_dstep, cfg.cpg_xoff, cfg.cpg_w = h, g_c, g_p, d_step, x_off, w
    cfg.cpg_psimax = psi_max
    cfg.cpg_limp = bool(limp)
    if limp:
        cfg.actions.limp = PassThroughActionCfg(dim=8)
        cfg.rewards.limp_healthy = RewTerm(func=limp_healthy_l2, weight=w_limp)
    cfg.observations.policy.cpg_state = ObsTerm(func=obs_cpg_state)
    # the action manager stores the IK joint targets; the policy should see / be penalised on its own CPG action
    cfg.observations.policy.actions = ObsTerm(func=obs_cpg_action)
    cfg.rewards.action_rate_l2.func = cpg_action_rate_l2
    cfg.rewards.action_rate_l2.params = {}
    if getattr(cfg, "pth_flag", False):
        for t in (cfg.observations.policy.cpg_state, cfg.observations.policy.actions):
            t.history_length = cfg.history
            t.flatten_history_dim = True
    cfg.rewards.feet_air_time.weight = w_air
    if base_h is None:
        cfg.rewards.base_height_l2.weight = 0.0
    else:
        cfg.rewards.base_height_l2.params["target_height"] = base_h
    if w_coll != 0:
        cfg.rewards.leg_collision = RewTerm(func=mdp.undesired_contacts, weight=w_coll, params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_thigh", ".*_calf"]), "threshold": 1.0})
    if w_hip != 0:
        cfg.rewards.hip_dev = RewTerm(func=mdp.joint_deviation_l1, weight=w_hip,
                                      params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_joint")})


def bad_orientation(env, limit: float = 1.0):
    g = env.scene["robot"].data.projected_gravity_b.torch  # (N,3), (0,0,-1) when upright
    roll = torch.atan2(g[:, 1], -g[:, 2])
    pitch = torch.atan2(-g[:, 0], torch.sqrt(g[:, 1] ** 2 + g[:, 2] ** 2))
    return (roll.abs() > limit) | (pitch.abs() > limit)


# ----------------------------------------------------------------------------------------------------------------
# Env cfg
# ----------------------------------------------------------------------------------------------------------------
@configclass
class FaultGo2FlatEnvCfg(UnitreeGo2FlatEnvCfg):
    arm: str = "blind"                 # blind | healthnet | resid
    fault_mode: str = "train"          # train | none | eval_weak | eval_lock | eval_friction
    healthy_frac: float = 0.2
    onset_range: tuple = (1.0, 4.0)
    history: int = 5
    gait_clock: bool = False
    gait_pattern: str = "trot"
    gait_freq: float = 2.0
    gait_duty: float = 0.5
    gait_healthy_only: bool = True
    gait_realloc: bool = False
    realloc_duty: float = 0.72
    realloc_v2: bool = False
    fault_detector: bool = False
    det_reward_oracle: bool = False
    hou_disc_path: str = ""
    hou_stage1: bool = False
    det_max_latch: int = 1
    bias_obs: int = 0
    twin_path: str = ""
    pth_flag: bool = False
    cpg: bool = False
    cpg_h: float = 0.30
    cpg_gc: float = 0.08
    cpg_gp: float = 0.01
    cpg_dstep: float = 0.15
    cpg_xoff: float = 0.0
    cpg_w: float = 10.0
    cpg_psimax: float = 3.141592653589793
    cpg_limp: bool = False

    def __post_init__(self):
        super().__post_init__()
        apply_fault_cfg(self, per_term_history=False)


@configclass
class _HealthCfg(ObsGroup):
    h = ObsTerm(func=obs_true_health)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


# ---- Hou 2402.08996 (BENCH_SPEC v1 baseline): status one-hot for hard head selection (3 or 7 tasks) ----
def hou_true_status(env):
    """(N,) long. Default 3 tasks: 0 healthy, 1 lock, 2 weak/other.
    With cfg.hou_n_tasks == 7 (E22c steelman Full-Coverage): 0 healthy, 1 lock, 2 weak, 3 friction, 4 bias, 5 delay, 6 2leg."""
    if getattr(env, "_leg_joints", None) is None:
        return torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    a = _act(env)
    act = (a.t >= a.fp.onset) & (a.fp.ftype != 0)
    if int(getattr(env.cfg, "hou_n_tasks", 3)) == 7:
        n_legs = act[:, env._leg_joints].any(dim=-1).sum(dim=1)
        s = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        s = torch.where(act.any(dim=1), torch.full_like(s, 2), s)                    # default: weak / unseen
        s = torch.where((act & (a.fp.ftype == F.LOCK)).any(dim=1), torch.full_like(s, 1), s)
        s = torch.where((act & (a.fp.ftype == F.FRICTION)).any(dim=1), torch.full_like(s, 3), s)
        s = torch.where((act & (a.fp.ftype == F.BIAS)).any(dim=1), torch.full_like(s, 4), s)
        s = torch.where((act & (a.fp.ftype == F.DELAY)).any(dim=1), torch.full_like(s, 5), s)
        s = torch.where(n_legs >= 2, torch.full_like(s, 6), s)                       # 2-leg overrides
        return s
    lock = (act & (a.fp.ftype == F.LOCK)).any(dim=1)
    return torch.where(lock, 1, torch.where(act.any(dim=1), 2, 0)).long()


def hou_disc_input(env):
    d = env.scene["robot"].data
    q, qd = _meas_q_qd(env)
    return torch.cat([q - d.default_joint_pos.torch, 0.05 * qd,
                      env.action_manager.action], dim=1)                      # (N, 36)


def obs_hou_status(env):
    """Training / oracle: the true status. With cfg.hou_disc_path: the GRU discriminator's argmax (no oracle).
    The GRU state is advanced here once per observation computation and reset at episode start."""
    nt = int(getattr(env.cfg, "hou_n_tasks", 3))
    path = getattr(env.cfg, "hou_disc_path", "")
    if getattr(env.cfg, "hou_stage1", False):          # Stage 1: every env drives the shared (healthy) head
        return torch.nn.functional.one_hot(torch.zeros(env.num_envs, dtype=torch.long, device=env.device), nt).float()
    if not path or getattr(env, "_leg_joints", None) is None:
        return torch.nn.functional.one_hot(hou_true_status(env), nt).float()
    if getattr(env, "_hou_disc", None) is None:
        from hou_model import HouDisc
        ck = torch.load(path, map_location=env.device, weights_only=False)
        env._hou_disc = HouDisc(n_tasks=int(ck.get("n_tasks", nt))).to(env.device)
        env._hou_disc.load_state_dict(ck["state_dict"])
        env._hou_disc.eval()
        env._hou_h = torch.zeros(env.num_envs, env._hou_disc.hidden, device=env.device)
    fresh = (env.episode_length_buf == 0).unsqueeze(1)
    env._hou_h = torch.where(fresh, torch.zeros_like(env._hou_h), env._hou_h)
    with torch.no_grad():
        env._hou_h, logits = env._hou_disc.step(hou_disc_input(env), env._hou_h)
    env._hou_pred = torch.argmax(logits, dim=1)
    return torch.nn.functional.one_hot(env._hou_pred, nt).float()


@configclass
class _HouStatusCfg(ObsGroup):
    s = ObsTerm(func=obs_hou_status)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class _FaultFlagsCfg(ObsGroup):
    """E16: fault-leg flags (oracle in training, detector latch at test) as a separate group for gating only."""
    u = ObsTerm(func=obs_fault_leg)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


def set_terrain(env_cfg, kind, seed, curriculum=False):
    """E17b/E18: replace the plane with a generated terrain; observations unchanged (no height scan).
    kind: flat | slope (pyramid + inverted, 0.10-0.25 rad) | rough (uniform noise 2-6 cm) | mix (1/3 each; training)."""
    if kind == "flat":
        return
    import isaaclab.terrains as tg
    from isaaclab.terrains import TerrainGeneratorCfg
    slope = lambda p: tg.HfPyramidSlopedTerrainCfg(proportion=p, slope_range=(0.10, 0.25), platform_width=2.0,
                                                    border_width=0.25)
    slope_inv = lambda p: tg.HfInvertedPyramidSlopedTerrainCfg(proportion=p, slope_range=(0.10, 0.25),
                                                               platform_width=2.0, border_width=0.25)
    rough = lambda p: tg.HfRandomUniformTerrainCfg(proportion=p, noise_range=(0.02, 0.06), noise_step=0.01,
                                                   border_width=0.25)
    sub = {"slope": {"slope": slope(0.5), "slope_inv": slope_inv(0.5)},
           "rough": {"rough": rough(1.0)},
           "mix": {"slope": slope(1 / 3), "slope_inv": slope_inv(1 / 3), "rough": rough(1 / 3)}}[kind]
    env_cfg.scene.terrain.terrain_type = "generator"
    env_cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        size=(8.0, 8.0), border_width=20.0, num_rows=8, num_cols=8, horizontal_scale=0.1, vertical_scale=0.005,
        slope_threshold=0.75, use_cache=False, curriculum=curriculum, difficulty_range=(0.0, 1.0), sub_terrains=sub,
        seed=seed)
    env_cfg.scene.terrain.max_init_terrain_level = 2 if curriculum else None
    if curriculum:                                  # E19: rows = difficulty levels; promote/demote by distance walked
        from isaaclab.managers import CurriculumTermCfg as CurrTerm
        env_cfg.curriculum.terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)
    # E18 fix: terrain-relative heights for the REWARDS only (base height, clock swing height via _ground_z). The height
    # scanner is a privileged training signal; it is NOT added to the observations (flat-task obs unchanged).
    from isaaclab.sensors import RayCasterCfg, patterns
    env_cfg.scene.height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base", offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw", pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        mesh_prim_paths=["/World/ground"], update_period=env_cfg.decimation * env_cfg.sim.dt)
    env_cfg.rewards.base_height_l2.params["sensor_cfg"] = SceneEntityCfg("height_scanner")


def add_hou(cfg, disc_path="", n_tasks=3):
    cfg.observations.hou_status = _HouStatusCfg()
    cfg.hou_disc_path = disc_path
    cfg.hou_n_tasks = int(n_tasks)


def apply_fault_cfg(cfg, per_term_history: bool):
    """Fault-env settings shared by the flat (E01) and rough (E03) tasks.

    per_term_history=False (E01, flat): history on the whole policy group (unchanged from E01).
    per_term_history=True (E03, rough): history on every policy term EXCEPT height_scan (187 rays x 5 would
    dominate the input), set per term.
    """
    cfg.sim.use_newton_actuators = False
    cfg.episode_length_s = 10.0
    cfg.commands.base_velocity.resampling_time_range = (1e6, 1e6)   # one command per episode
    old = cfg.scene.robot.actuators["base_legs"]
    cfg.scene.robot.actuators = {"base_legs": FaultyDCMotorCfg(
        joint_names_expr=old.joint_names_expr,
        actuator_effort_limit=old.actuator_effort_limit, saturation_effort=old.saturation_effort,
        actuator_velocity_limit=old.actuator_velocity_limit, stiffness=old.stiffness, damping=old.damping,
        friction=old.friction, physics_dt=cfg.sim.dt)}
    # BENCH_SPEC v2: route policy joint_pos/joint_vel through host telemetry (bit-for-bit identical on v1)
    cfg.observations.policy.joint_pos.func = obs_joint_pos_rel_meas
    cfg.observations.policy.joint_vel.func = obs_joint_vel_meas
    # termination on large roll/pitch, same for every arm. It needs a penalty: without one the policy learns
    # to tip over on purpose to escape the negative per-step penalties (observed 2026-11-23, nominal run).
    cfg.terminations.bad_orientation = DoneTerm(func=bad_orientation, params={"limit": 1.0})
    cfg.rewards.termination_penalty = RewTerm(func=mdp.is_terminated, weight=-200.0)
    # parity fix: acceleration penalty over the policy step (see joint_acc_l2_policy_dt)
    cfg.rewards.dof_acc_l2.func = joint_acc_l2_policy_dt
    cfg.rewards.dof_acc_l2.params = {}
    if cfg.arm == "resid":
        cfg.observations.policy.tau_est = ObsTerm(func=obs_tau_est)
        cfg.observations.policy.r_tau = ObsTerm(func=obs_r_tau)
        cfg.observations.policy.r_id = ObsTerm(func=obs_r_id)
    cfg.pth_flag = per_term_history
    if per_term_history:
        pol = cfg.observations.policy
        for name in list(vars(pol)):
            term = getattr(pol, name)
            if isinstance(term, ObsTerm) and name != "height_scan":
                term.history_length = cfg.history
                term.flatten_history_dim = True
    else:
        cfg.observations.policy.history_length = cfg.history
        cfg.observations.policy.flatten_history_dim = True
    cfg.observations.health = _HealthCfg()


# ----------------------------------------------------------------------------------------------------------------
# Env with fault manager
# ----------------------------------------------------------------------------------------------------------------
class FaultEnv(ManagerBasedRLEnv):
    cfg: FaultGo2FlatEnvCfg

    def __init__(self, cfg, render_mode=None, **kwargs):
        self._fault_ready = False
        super().__init__(cfg, render_mode=render_mode, **kwargs)
        robot = self.scene["robot"]
        act = _act(self)
        assert isinstance(act, FaultyDCMotor), type(act)
        self._joint_ids = act.joint_indices
        names = [robot.joint_names[i] for i in range(robot.num_joints)]
        _tau_max(self)
        # joint index per (leg, joint-in-leg)
        self._leg_joints = torch.tensor([[names.index(f"{leg}_{p}_joint") for p in ("hip", "thigh", "calf")]
                                         for leg in LEG_NAMES], device=self.device)
        self._default_limits = robot.data.joint_pos_limits.torch.clone()
        self._onset_applied = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._fault_gen = torch.Generator(device=self.device)
        self._fault_gen.manual_seed(int(cfg.seed) + 12345 if cfg.seed is not None else 12345)
        self._fault_ready = True
        self._sample_faults(torch.arange(self.num_envs, device=self.device))

    # -------- fault sampling --------
    def _u(self, n, lo, hi):
        return lo + (hi - lo) * torch.rand(n, generator=self._fault_gen, device=self.device)

    def _sample_faults(self, env_ids):
        act, n, mode = _act(self), len(env_ids), self.cfg.fault_mode
        fp = act.fp
        fp.ftype[env_ids] = 0
        fp.k[env_ids] = 1.0
        fp.c_coulomb[env_ids] = 0.0
        fp.b_visc[env_ids] = 0.0
        fp.onset[env_ids] = 1e9
        fp.w_backlash[env_ids] = 0.0
        act.f_bias[env_ids] = 0.0
        act.f_delay[env_ids] = 0
        if mode == "none":
            return
        if mode == "train_mix":
            self._sample_faults_mix(env_ids)
            return
        if mode.startswith("bench:") or mode.startswith("benchtrain:"):
            self._sample_bench(env_ids, mode)
            return
        ftype = {"train": F.WEAK, "eval_weak": F.WEAK, "eval_lock": F.LOCK, "eval_friction": F.FRICTION,
                 "eval_weak_severe": F.WEAK, "eval_2leg": F.WEAK}[mode]
        k_hi = 0.3 if mode in ("eval_weak_severe", "eval_2leg") else 1.0
        faulty = torch.ones(n, dtype=torch.bool, device=self.device)
        if mode == "train":
            faulty = torch.rand(n, generator=self._fault_gen, device=self.device) >= self.cfg.healthy_frac
        leg = torch.randint(0, 4, (n,), generator=self._fault_gen, device=self.device)
        two = torch.rand(n, generator=self._fault_gen, device=self.device) < 0.5
        perm = torch.argsort(torch.rand(n, 3, generator=self._fault_gen, device=self.device), dim=1)
        onset = self._u(n, *self.cfg.onset_range)
        rows = env_ids
        for slot in range(2):
            use = faulty & (two | (slot == 0))
            jid = self._leg_joints[leg, perm[:, slot]]              # (n,)
            r, c = rows[use], jid[use]
            fp.ftype[r, c] = ftype
            fp.onset[r, c] = onset[use]
            m = int(use.sum())
            if ftype == F.WEAK:
                fp.k[r, c] = self._u(m, 0.0, k_hi)
            elif ftype == F.FRICTION:
                fp.c_coulomb[r, c] = self._u(m, 0.15, 0.40) * self._fault_tau_max[c]
                fp.b_visc[r, c] = self._u(m, 0.5, 2.0)
        if mode == "eval_2leg":
            # second leg (always different from the first): one locked joint, same onset
            leg2 = (leg + torch.randint(1, 4, (n,), generator=self._fault_gen, device=self.device)) % 4
            j2 = torch.randint(0, 3, (n,), generator=self._fault_gen, device=self.device)
            c2 = self._leg_joints[leg2, j2]
            fp.ftype[rows, c2] = F.LOCK
            fp.onset[rows, c2] = onset

    def _sample_faults_mix(self, env_ids):
        """E05 training mix (robustness, not unseen-type generalisation): healthy healthy_frac; of the faulty envs
        45% WEAK k~U(0,1) on 1-2 joints of one leg, 35% LOCK on 1-2 joints of one leg, 20% 2-leg (WEAK k~U(0,0.3) on
        1-2 joints of one leg + one LOCKED joint on another leg). Onset U(onset_range)."""
        act, n, dev, g = _act(self), len(env_ids), self.device, self._fault_gen
        fp = act.fp
        faulty = torch.rand(n, generator=g, device=dev) >= self.cfg.healthy_frac
        u = torch.rand(n, generator=g, device=dev)
        is_lock = faulty & (u >= 0.45) & (u < 0.80)
        is_2leg = faulty & (u >= 0.80)
        is_weak = faulty & (u < 0.45)
        leg = torch.randint(0, 4, (n,), generator=g, device=dev)
        two = torch.rand(n, generator=g, device=dev) < 0.5
        perm = torch.argsort(torch.rand(n, 3, generator=g, device=dev), dim=1)
        onset = self._u(n, *self.cfg.onset_range)
        k_hi = torch.where(is_2leg, torch.full((n,), 0.3, device=dev), torch.ones(n, device=dev))
        for slot in range(2):
            use = faulty & (two | (slot == 0))
            jid = self._leg_joints[leg, perm[:, slot]]
            r, c = env_ids[use], jid[use]
            ft = torch.where(is_lock[use], torch.full_like(c, F.LOCK), torch.full_like(c, F.WEAK))
            fp.ftype[r, c] = ft
            fp.onset[r, c] = onset[use]
            fp.k[r, c] = torch.where(ft == F.WEAK, torch.rand(len(c), generator=g, device=dev) * k_hi[use],
                                     torch.ones(len(c), device=dev))
        leg2 = (leg + torch.randint(1, 4, (n,), generator=g, device=dev)) % 4
        j2 = torch.randint(0, 3, (n,), generator=g, device=dev)
        c2 = self._leg_joints[leg2, j2]
        r2, cc2 = env_ids[is_2leg], c2[is_2leg]
        fp.ftype[r2, cc2] = F.LOCK
        fp.onset[r2, cc2] = onset[is_2leg]

    # -------- BENCH_SPEC v1 + v2 (comms/BENCH_SPEC.md) --------
    BENCH_TYPES = ("weak", "lock_1j", "lock_2j", "friction", "bias", "delay_60", "delay_100", "backlash", "fricbias",
                   "2leg_front", "2leg_hind", "2leg_diag", "2leg_side",
                   "enc_freeze", "enc_offset", "comm_burst", "comm_loss")
    _PAIRS = {"2leg_front": ((0, 1),), "2leg_hind": ((2, 3),), "2leg_diag": ((0, 3), (1, 2)),
              "2leg_side": ((0, 2), (1, 3))}                     # LEG_NAMES = FL, FR, RL, RR

    def _sample_bench(self, env_ids, mode):
        """mode 'bench:<type>' (eval, every env faulty) or 'benchtrain:<t1>+<t2>+...' (training mix: healthy_frac
        healthy, the rest one type drawn uniformly from the list). Per-joint faults on 1-2 joints of one leg unless
        the type says otherwise; onset ~ U(onset_range)."""
        act, fp, dev, g = _act(self), _act(self).fp, self.device, self._fault_gen
        n = len(env_ids)
        train = mode.startswith("benchtrain:")
        types = mode.split(":", 1)[1].split("+")
        for t in types:
            assert t in self.BENCH_TYPES, f"unknown bench fault type {t}"
        faulty = torch.ones(n, dtype=torch.bool, device=dev)
        if train:
            faulty = torch.rand(n, generator=g, device=dev) >= self.cfg.healthy_frac
        tsel = torch.randint(0, len(types), (n,), generator=g, device=dev)
        onset = self._u(n, *self.cfg.onset_range)
        leg = torch.randint(0, 4, (n,), generator=g, device=dev)
        perm = torch.argsort(torch.rand(n, 3, generator=g, device=dev), dim=1)
        two = torch.rand(n, generator=g, device=dev) < 0.5
        dt_phys = act.physics_dt
        for ti, t in enumerate(types):
            sel = faulty & (tsel == ti)
            if not bool(sel.any()):
                continue
            if t.startswith("2leg"):
                pairs = torch.tensor(self._PAIRS[t], device=dev)                    # (P, 2)
                pi = torch.randint(0, len(pairs), (n,), generator=g, device=dev)
                flip = torch.rand(n, generator=g, device=dev) < 0.5
                la = torch.where(flip, pairs[pi, 1], pairs[pi, 0])
                lb = torch.where(flip, pairs[pi, 0], pairs[pi, 1])
                for slot in range(2):                                              # leg A: weak k~U(0,0.3)
                    use = sel & (two | (slot == 0))
                    r, c = env_ids[use], self._leg_joints[la, perm[:, slot]][use]
                    fp.ftype[r, c] = F.WEAK
                    fp.k[r, c] = self._u(int(use.sum()), 0.0, 0.3)
                    fp.onset[r, c] = onset[use]
                jb = torch.randint(0, 3, (n,), generator=g, device=dev)            # leg B: one locked joint
                r, c = env_ids[sel], self._leg_joints[lb, jb][sel]
                fp.ftype[r, c] = F.LOCK
                fp.onset[r, c] = onset[sel]
                continue
            if t.startswith("delay"):                                              # all 3 joints of the leg
                d = int(round((0.060 if t == "delay_60" else 0.100) / dt_phys))
                for jj in range(3):
                    r, c = env_ids[sel], self._leg_joints[leg, jj][sel]
                    fp.ftype[r, c] = F.DELAY
                    act.f_delay[r, c] = d
                    fp.onset[r, c] = onset[sel]
                continue
            if t in ("comm_burst", "comm_loss"):                                   # BENCH_SPEC v2: all 3 joints of leg
                m = int(sel.sum())
                ft_code = F.COMM_BURST if t == "comm_burst" else F.COMM_LOSS
                if t == "comm_burst":
                    L = self._u(m, 3.0, 8.0)                                       # 60-160 ms mean burst at 50 Hz
                    p_up = 1.0 / L
                    p_down = (0.30 / 0.70) * p_up                                  # 30% target dropout duty
                    act.comm_p_up[env_ids[sel], 0] = p_up
                    act.comm_p_down[env_ids[sel], 0] = p_down
                for jj in range(3):
                    r, c = env_ids[sel], self._leg_joints[leg, jj][sel]
                    fp.ftype[r, c] = ft_code
                    fp.onset[r, c] = onset[sel]
                act.has_v2_sensor_fault = True
                continue
            nj = {"lock_1j": 1, "lock_2j": 2, "fricbias": 2}.get(t)
            for slot in range(2):
                use = sel & ((two | (slot == 0)) if nj is None else torch.full_like(sel, slot < nj))
                if not bool(use.any()):
                    continue
                r, c = env_ids[use], self._leg_joints[leg, perm[:, slot]][use]
                m = int(use.sum())
                kind = t if t != "fricbias" else ("friction" if slot == 0 else "bias")
                fp.onset[r, c] = onset[use]
                if kind == "weak":
                    fp.ftype[r, c] = F.WEAK
                    fp.k[r, c] = self._u(m, 0.0, 1.0)
                elif kind.startswith("lock"):
                    fp.ftype[r, c] = F.LOCK
                elif kind == "friction":
                    fp.ftype[r, c] = F.FRICTION
                    fp.c_coulomb[r, c] = self._u(m, 0.15, 0.40) * self._fault_tau_max[c]
                    fp.b_visc[r, c] = self._u(m, 0.5, 2.0)
                elif kind == "bias":
                    fp.ftype[r, c] = F.BIAS
                    sgn = torch.where(torch.rand(m, generator=g, device=dev) < 0.5, -1.0, 1.0)
                    act.f_bias[r, c] = sgn * self._u(m, 8.0, 15.0)
                elif kind == "backlash":
                    fp.ftype[r, c] = F.BACKLASH
                    fp.w_backlash[r, c] = self._u(m, 0.10, 0.25)
                elif kind == "enc_freeze":
                    fp.ftype[r, c] = F.ENC_FREEZE
                    act.has_v2_sensor_fault = True
                elif kind == "enc_offset":
                    fp.ftype[r, c] = F.ENC_OFFSET
                    sgn = torch.where(torch.rand(m, generator=g, device=dev) < 0.5, -1.0, 1.0)
                    act.f_enc_off[r, c] = sgn * self._u(m, 0.15, 0.45)
                    act.has_v2_sensor_fault = True

    def _restore_engine(self, env_ids):
        robot = self.scene["robot"]
        robot.write_joint_position_limit_to_sim_index(limits=self._default_limits[env_ids], env_ids=env_ids,
                                                      warn_limit_violation=False)
        z = torch.zeros(len(env_ids), robot.num_joints, device=self.device)
        robot.write_joint_friction_coefficient_to_sim_index(joint_friction_coeff=z, joint_viscous_friction_coeff=z,
                                                           env_ids=env_ids)

    def _apply_onsets(self):
        """Engine-side faults (LOCK, FRICTION) switch on at the first policy step after their onset time."""
        act, robot = _act(self), self.scene["robot"]
        fp = act.fp
        t = self.episode_length_buf.float().unsqueeze(1) * self.step_dt
        engine = (fp.ftype == F.LOCK) | (fp.ftype == F.FRICTION)
        due = (engine & (t >= fp.onset)).any(dim=1) & ~self._onset_applied
        ids = due.nonzero(as_tuple=False).squeeze(-1)
        if len(ids) == 0:
            return
        q = robot.data.joint_pos.torch[ids]
        lim = self._default_limits[ids].clone()
        lock = (fp.ftype[ids] == F.LOCK)
        fp.q_lock[ids] = torch.where(lock, q, fp.q_lock[ids])      # logged lock angle
        lim[..., 0] = torch.where(lock, q - 0.01, lim[..., 0])
        lim[..., 1] = torch.where(lock, q + 0.01, lim[..., 1])
        robot.write_joint_position_limit_to_sim_index(limits=lim, env_ids=ids, warn_limit_violation=False)
        fr = (fp.ftype[ids] == F.FRICTION)
        robot.write_joint_friction_coefficient_to_sim_index(
            joint_friction_coeff=torch.where(fr, fp.c_coulomb[ids], torch.zeros_like(q)),
            joint_viscous_friction_coeff=torch.where(fr, fp.b_visc[ids], torch.zeros_like(q)), env_ids=ids)
        self._onset_applied[ids] = True

    # -------- inverse-dynamics residual --------
    def _update_r_id(self):
        """r_id = (M qdd + passive forces)_joints - mean tau_est over the last policy step.

        qdd is a finite difference over one policy step (step_dt). The base-dof velocity convention
        (root_lin_vel_w, root_ang_vel_w) must match the mass matrix; e01_check.py validates this against
        J_foot^T F_contact on a healthy standing robot before any training run.
        """
        stamp = self._sim_step_counter
        if getattr(self, "_rid_stamp", None) == stamp:
            return
        self._rid_stamp = stamp
        d = self.scene["robot"].data
        qd_full = torch.cat([d.root_lin_vel_w.torch, d.root_ang_vel_w.torch, d.joint_vel.torch], dim=1)
        if getattr(self, "_prev_qd_full", None) is None:
            self._prev_qd_full = qd_full.clone()
        qdd = (qd_full - self._prev_qd_full) / self.step_dt
        self._prev_qd_full = qd_full.clone()
        M = d.mass_matrix.torch                      # (N, 18, 18), base dofs first
        g = d.gravity_compensation_forces.torch      # (N, 18)
        tau_model = torch.einsum("nij,nj->ni", M[:, 6:, :], qdd) + g[:, 6:]
        te, _ = _act(self).mean_tau()
        self._r_id = tau_model - te
        self._last_qdd, self._last_tau_model = qdd, tau_model

    # -------- overrides --------
    def step(self, action):
        self._qd_prev_policy = self.scene["robot"].data.joint_vel.torch.clone()
        if self._fault_ready:
            self._apply_onsets()
            _act(self).start_policy_step(self._fault_gen)
        det = getattr(self.cfg, "fault_detector", False)
        if det:
            s_prev = self._det_state()                 # state at t (clock before this step's advance)
        if self.cfg.gait_clock:
            gait_state(self)
            self._gphase = torch.remainder(self._gphase + self.cfg.gait_freq * self.step_dt, 1.0)
        if self.cfg.cpg:
            action = self._cpg_to_joint_action(action)
        if getattr(self.cfg, "var_imp", False) and self._fault_ready:
            # E23: fault-gated per-leg variable Kp/Kd impedance (1.0 exact when healthy -> zero healthy-gait tax!)
            fault_on = leg_fault_active(self).any(dim=1).float().unsqueeze(1)          # (N, 1)
            kp_leg = torch.exp(0.7 * torch.tanh(action[:, 12:16]) * fault_on)          # [0.50, 2.01] -> Kp [12.4, 50.3]
            kd_leg = torch.exp(0.7 * torch.tanh(action[:, 16:20]) * fault_on)          # [0.50, 2.01] -> Kd [0.25, 1.01]
            act = _act(self)
            act.kp_scale[:, self._leg_joints] = kp_leg.unsqueeze(-1).expand(-1, 4, 3)
            act.kd_scale[:, self._leg_joints] = kd_leg.unsqueeze(-1).expand(-1, 4, 3)
        out = super().step(action)
        if det:
            self._det_update(s_prev)
        return out

    # -------- E08: healthy-twin fault detector (no oracle) --------
    def _det_load(self):
        tw = torch.load(self.cfg.twin_path, map_location=self.device, weights_only=False)
        n = self.num_envs
        if tw.get("kind") == "spd":                 # E15: control-affine per-leg SPD twin (spd_twin.py)
            import spd_twin
            net = spd_twin.CATwin().to(self.device)
            net.load_state_dict(tw["state_dict"])
            net.eval()
            self._det = dict(kind="spd", net=net, mu=tw["mu"].to(self.device), sd=tw["sd"].to(self.device),
                             thr=float(tw["thr"]), a=float(tw["alpha"]), lam=float(tw["lam"]), warm=int(tw["warm"]),
                             mod=spd_twin)
            self._det_er = torch.zeros(n, 4, device=self.device)
            self._det_ed = torch.zeros(n, 4, device=self.device)
            self._det_u = torch.zeros(n, 4, device=self.device)
            self._det_qprev = None
            self._det_ewma = torch.zeros(n, 12, device=self.device)      # unused by spd (kept for loggers)
            self._det_latch = torch.zeros(n, 4, dtype=torch.bool, device=self.device)
            self._det_t = torch.full((n,), float("inf"), device=self.device)
            self._bias_obs = None
            if getattr(self.cfg, "bias_obs", 0) != 0:     # E17: M19v3 torque-space bias observer
                net.return_B = True
                self._bias_obs = spd_twin.BiasObserver(n, self.device)
            self._delay_obs = None
            self._det_delayed = torch.zeros(n, 4, dtype=torch.bool, device=self.device)
            self._det_dhat = torch.zeros(n, 4, device=self.device)
            self._det_dq_ema = torch.zeros(n, 4, 3, device=self.device)
            self._det_tau_ema = torch.zeros(n, 4, 3, device=self.device)
            self._det_rigid = torch.zeros(n, 4, dtype=torch.bool, device=self.device)
            self._enc_still_cnt = torch.zeros(n, 12, dtype=torch.long, device=self.device)
            if getattr(self.cfg, "enc_guard", 0) != 0:
                _act(self).enc_guard_mode = int(self.cfg.enc_guard)
            if getattr(self.cfg, "delay_obs", 0) != 0:    # E21a: 1-pass 0-MLP lagged Rayleigh delay observer
                net.return_B = True
                self._delay_obs = spd_twin.DelayObserver(n, self.device)
            return
        net = torch.nn.Sequential(torch.nn.Linear(41, 128), torch.nn.ELU(), torch.nn.Linear(128, 64), torch.nn.ELU(),
                                  torch.nn.Linear(64, 12)).to(self.device)
        net.load_state_dict(tw["state_dict"])
        net.eval()
        self._det = dict(kind="dense", net=net, mu=tw["mu"].to(self.device), sd=tw["sd"].to(self.device),
                         thr=float(tw["thr"]), norm=tw["norm"].to(self.device), a=float(tw.get("a", 0.2)),
                         warm=int(tw.get("warm", 25)))
        n = self.num_envs
        self._det_ewma = torch.zeros(n, 12, device=self.device)
        self._det_latch = torch.zeros(n, 4, dtype=torch.bool, device=self.device)
        self._det_t = torch.full((n,), float("inf"), device=self.device)   # episode time of the alarm

    def _det_state(self):
        if getattr(self, "_det", None) is None:
            self._det_load()
        d = self.scene["robot"].data
        qm, qdm = _meas_q_qd(self)
        if self._det["kind"] == "spd":
            q0 = d.default_joint_pos.torch
            q = qm - q0
            if self._det_qprev is None:
                self._det_qprev = q.clone()
            dqp = q - self._det_qprev
            self._det_qprev = q.clone()
            return torch.cat([q, qdm, dqp, d.projected_gravity_b.torch], 1)   # (N, 39)
        ph = self._gphase if getattr(self, "_gphase", None) is not None else torch.zeros(self.num_envs,
                                                                                         device=self.device)
        q0 = d.default_joint_pos.torch
        return torch.cat([qm - q0, qdm, d.projected_gravity_b.torch,
                          torch.sin(2 * math.pi * ph).unsqueeze(1), torch.cos(2 * math.pi * ph).unsqueeze(1)], 1)

    def _det_update(self, s_prev):
        D_ = self._det
        if D_["kind"] == "spd":
            return self._det_update_spd(s_prev)
        d = self.scene["robot"].data
        q0 = d.default_joint_pos.torch
        qdes = self.action_manager.get_term("joint_pos").processed_actions
        inp = torch.cat([s_prev[:, :24], qdes - q0, s_prev[:, 24:29]], 1)
        with torch.no_grad():
            pred = D_["net"]((inp - D_["mu"]) / D_["sd"])
        res = (pred - (d.joint_pos.torch - q0 - s_prev[:, :12])).abs()
        elb = self.episode_length_buf
        fresh = (elb <= 1).unsqueeze(1)                 # just reset inside super().step: residual is meaningless
        self._det_ewma = torch.where(fresh, torch.zeros_like(res), (1 - D_["a"]) * self._det_ewma + D_["a"] * res)
        leg = self._det_ewma[:, self._leg_joints].amax(-1)                     # (N, 4)
        alarm = (elb >= D_["warm"]) & ~self._det_latch.any(1) & (leg.amax(1) > D_["thr"])
        if alarm.any():
            k = torch.argmax(leg / D_["norm"], dim=1)
            self._det_latch[alarm] = torch.nn.functional.one_hot(k[alarm], 4).bool()
            self._det_t[alarm] = elb[alarm].float() * self.step_dt

    def _det_update_spd(self, s_prev):
        """s_prev = [q_t - q0, qd_t, dq_prev_t, grav_t] captured before this step; now q_{t+1} and qdes_{t+1}."""
        D_ = self._det
        d = self.scene["robot"].data
        q0 = d.default_joint_pos.torch
        qm, qdm = _meas_q_qd(self)
        qdes = self.action_manager.get_term("joint_pos").processed_actions - q0
        q_now = qm - q0
        lj = self._leg_joints
        S, tau, qdl, sg = D_["mod"].leg_features(s_prev[:, 0:12], s_prev[:, 12:24], qdes, s_prev[:, 24:36],
                                                  s_prev[:, 36:39], lj)
        with torch.no_grad():
            outs = D_["net"]((S - D_["mu"]) / D_["sd"], tau, qdl)
        pred, da = outs[0], outs[1]
        Y = (q_now - s_prev[:, 0:12])[:, lj] * sg
        r = pred - Y
        elb = self.episode_length_buf
        fresh = (elb <= 1).unsqueeze(1)                  # just reset inside super().step: no valid transition
        if self._bias_obs is not None:
            self._bias_obs.reset(fresh.squeeze(1))
            b_comp = self._bias_obs.step(pred - da, outs[2], tau, Y)          # (N, 4, 3) mirrored, Nm
            off = torch.zeros_like(q_now)
            off[:, lj] = -float(self.cfg.bias_obs) * (b_comp * sg) / D_["mod"].KP
            act = _act(self)
            act.q_offset[:] = torch.where(fresh, torch.zeros_like(off), off)
            self._bias_comp = b_comp * sg                                      # joint space, for logging
        if self._delay_obs is not None:
            self._delay_obs.reset(fresh.squeeze(1))
            is_del, d_hat = self._delay_obs.step(pred - da, outs[2], S[..., 0:3], qdl, qdes[:, lj] * sg, Y)
            self._det_delayed = torch.where(fresh, torch.zeros_like(is_del), is_del)
            self._det_dhat = torch.where(fresh, torch.zeros_like(d_hat), d_hat)
            if bool(self._det_delayed.any()):
                self._det_latch = self._det_latch & ~self._det_delayed
        a = D_["a"]
        self._det_er = torch.where(fresh, torch.zeros_like(self._det_er), (1 - a) * self._det_er + a * (r * da).sum(-1))
        self._det_ed = torch.where(fresh, torch.zeros_like(self._det_ed), (1 - a) * self._det_ed + a * (da ** 2).sum(-1))
        if bool(fresh.any()):
            self._det_qprev = torch.where(fresh, q_now, self._det_qprev)
        self._det_u = torch.clamp(self._det_er / (self._det_ed + D_["lam"]), -0.5, 1.5)
        u_gate = torch.where(self._det_delayed, torch.full_like(self._det_u, -1e9), self._det_u) \
            if self._delay_obs is not None else self._det_u
        n_lat = self._det_latch.sum(1)
        alarm = (elb >= D_["warm"]) & (n_lat == 0) & (u_gate.amax(1) > D_["thr"])
        if alarm.any():
            k = torch.argmax(u_gate, dim=1)
            self._det_latch[alarm] = torch.nn.functional.one_hot(k[alarm], 4).bool()
            self._det_t[alarm] = elb[alarm].float() * self.step_dt
        if getattr(self.cfg, "det_max_latch", 1) >= 2:
            # E16: a second leg may latch >= 0.3 s after the first, if its own deficit crosses the same threshold
            u_free = torch.where(self._det_latch, torch.full_like(u_gate, -1e9), u_gate)
            since = elb.float() * self.step_dt - self._det_t
            alarm2 = (n_lat == 1) & ~alarm & (since >= 0.3) & (u_free.amax(1) > D_["thr"])
            if alarm2.any():
                k2 = torch.argmax(u_free, dim=1)
                self._det_latch[alarm2] = self._det_latch[alarm2] | torch.nn.functional.one_hot(k2[alarm2], 4).bool()
        # E21b: zero-label rigid-lock mobility channel (high PD torque yet near-zero joint motion on a latched leg)
        f3 = fresh.unsqueeze(-1)
        self._det_dq_ema = torch.where(f3, torch.zeros_like(Y), 0.90 * self._det_dq_ema + 0.10 * Y.abs())
        self._det_tau_ema = torch.where(f3, torch.zeros_like(tau), 0.90 * self._det_tau_ema + 0.10 * tau.abs())
        stuck_j = (self._det_dq_ema < 0.008) & (self._det_tau_ema > 0.12)
        self._det_rigid = self._det_latch & stuck_j.any(dim=-1)
        if getattr(self.cfg, "enc_guard", 0) != 0:
            eg_m = int(self.cfg.enc_guard)
            if eg_m == 2:
                # E24a FAST-ENC-SHIELD: direct 40 ms exact-frozen encoder detection + 0 Nm PD + direct leg latch
                still = ((q_now - s_prev[:, 0:12]).abs() < 1e-5) & (qdm.abs() < 1e-4)
                self._enc_still_cnt = torch.where(fresh | ~still, torch.zeros_like(self._enc_still_cnt),
                                                  self._enc_still_cnt + 1)
                frozen_j = (elb >= D_["warm"]).unsqueeze(1) & (self._enc_still_cnt >= 2)
                _act(self).enc_guard_mask[:] = frozen_j
                frozen_leg = frozen_j[:, lj].any(dim=-1)
                if bool(frozen_leg.any()):
                    need = frozen_leg.any(dim=1) & (self._det_latch.sum(1) == 0)
                    if bool(need.any()):
                        kf = torch.argmax(frozen_leg.float(), dim=1)
                        self._det_latch[need] = torch.nn.functional.one_hot(kf[need], 4).bool()
                        self._det_t[need] = elb[need].float() * self.step_dt
            else:
                still = ((q_now - s_prev[:, 0:12]).abs() < 1e-4) & (qdm.abs() < 1e-3)
                self._enc_still_cnt = torch.where(fresh | ~still, torch.zeros_like(self._enc_still_cnt),
                                                  self._enc_still_cnt + 1)
                lat_12 = torch.zeros(self.num_envs, 12, dtype=torch.bool, device=self.device)
                lat_12[:, lj] = self._det_latch.unsqueeze(-1).expand(-1, 4, 3)
                _act(self).enc_guard_mask[:] = lat_12 & (self._enc_still_cnt >= 4)

    def _cpg_to_joint_action(self, action):
        c = _cpg_of(self)
        raw = action.clamp(-1.0, 1.0)
        prev = getattr(self, "_cpg_raw", None)
        self._cpg_raw_prev = raw.clone() if prev is None else prev
        self._cpg_raw = raw.clone()
        c.set_action(raw)
        c.integrate(self.step_dt)
        qt = c.joint_targets()                                    # leg-major FL, FR, RL, RR x (hip, thigh, calf)
        robot = self.scene["robot"]
        if getattr(self, "_cpg_perm", None) is None:
            names = robot.joint_names
            self._cpg_perm = torch.tensor([names.index(f"{leg}_{p}_joint") for leg in LEG_NAMES
                                           for p in ("hip", "thigh", "calf")], device=self.device)
            self._cpg_scale = float(self.cfg.actions.joint_pos.scale)
        lim = robot.data.soft_joint_pos_limits.torch if hasattr(robot.data.soft_joint_pos_limits, "torch") \
            else robot.data.soft_joint_pos_limits
        q = torch.zeros_like(qt)
        q[:, self._cpg_perm] = qt
        q = torch.max(torch.min(q, lim[..., 1]), lim[..., 0])
        d = robot.data.default_joint_pos.torch
        ja = (q - d) / self._cpg_scale
        if action.shape[1] > 12:                                   # CPG-LIMP channels pass through
            ja = torch.cat([ja, raw[:, 12:]], dim=1)
        return ja

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if getattr(self, "_fault_ready", False):
            if not isinstance(env_ids, torch.Tensor):
                env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
            env_ids = env_ids.long()
            self._restore_engine(env_ids)
            self._onset_applied[env_ids] = False
            if self.cfg.cpg and getattr(self, "_cpg", None) is not None:
                self._cpg.reset(env_ids)
                if getattr(self, "_cpg_raw", None) is not None:
                    self._cpg_raw[env_ids] = 0.0
                    self._cpg_raw_prev[env_ids] = 0.0
            if self.cfg.gait_clock and getattr(self, "_gphase", None) is not None:
                self._gphase[env_ids] = torch.rand(len(env_ids), device=self.device)
            if getattr(self, "_det_latch", None) is not None:
                self._det_latch[env_ids] = False
                self._det_ewma[env_ids] = 0.0
                self._det_t[env_ids] = float("inf")
                if getattr(self, "_det_delayed", None) is not None:
                    self._det_delayed[env_ids] = False
                    self._det_dhat[env_ids] = 0.0
                if getattr(self, "_det_rigid", None) is not None:
                    self._det_rigid[env_ids] = False
                    self._det_dq_ema[env_ids] = 0.0
                    self._det_tau_ema[env_ids] = 0.0
                    self._enc_still_cnt[env_ids] = 0
            self._sample_faults(env_ids)


@configclass
class E01PPOCfg(UnitreeGo2FlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "e01"


@configclass
class FaultGo2FlatEnvCfg_blind(FaultGo2FlatEnvCfg):
    arm: str = "blind"


@configclass
class FaultGo2FlatEnvCfg_healthnet(FaultGo2FlatEnvCfg):
    arm: str = "healthnet"


@configclass
class FaultGo2FlatEnvCfg_resid(FaultGo2FlatEnvCfg):
    arm: str = "resid"


ARM_CFGS = {"blind": FaultGo2FlatEnvCfg_blind, "healthnet": FaultGo2FlatEnvCfg_healthnet,
            "resid": FaultGo2FlatEnvCfg_resid}

for _arm in ARM_CFGS:
    gym.register(
        id=f"E01-Go2-Fault-{_arm}",
        entry_point=f"{__name__}:FaultEnv",
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}:FaultGo2FlatEnvCfg_{_arm}",
                "rsl_rl_cfg_entry_point": f"{__name__}:E01PPOCfg"},
    )


# ----------------------------------------------------------------------------------------------------------------
# E03: rough terrain (stock Isaac Lab Go2 rough task + the same fault machinery)
# ----------------------------------------------------------------------------------------------------------------
from isaaclab_tasks.core.velocity.config.go2.rough_env_cfg import UnitreeGo2RoughEnvCfg  # noqa: E402
from isaaclab_tasks.core.velocity.config.go2.agents.rsl_rl_ppo_cfg import UnitreeGo2RoughPPORunnerCfg  # noqa: E402


@configclass
class FaultGo2RoughEnvCfg(UnitreeGo2RoughEnvCfg):
    arm: str = "blind"
    fault_mode: str = "train"
    healthy_frac: float = 0.2
    onset_range: tuple = (1.0, 4.0)
    history: int = 5
    gait_clock: bool = False
    gait_pattern: str = "trot"
    gait_freq: float = 2.0
    gait_duty: float = 0.5
    gait_healthy_only: bool = True
    gait_realloc: bool = False
    realloc_duty: float = 0.72
    realloc_v2: bool = False
    fault_detector: bool = False
    det_reward_oracle: bool = False
    hou_disc_path: str = ""
    hou_stage1: bool = False
    det_max_latch: int = 1
    bias_obs: int = 0
    twin_path: str = ""
    pth_flag: bool = False
    cpg: bool = False
    cpg_h: float = 0.30
    cpg_gc: float = 0.08
    cpg_gp: float = 0.01
    cpg_dstep: float = 0.15
    cpg_xoff: float = 0.0
    cpg_w: float = 10.0
    cpg_psimax: float = 3.141592653589793
    cpg_limp: bool = False

    def __post_init__(self):
        super().__post_init__()
        apply_fault_cfg(self, per_term_history=True)


@configclass
class FaultGo2RoughEnvCfg_blind(FaultGo2RoughEnvCfg):
    arm: str = "blind"


@configclass
class E03PPOCfg(UnitreeGo2RoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "e03"


@configclass
class FaultGo2RoughEnvCfg_resid(FaultGo2RoughEnvCfg):
    arm: str = "resid"


ROUGH_ARM_CFGS = {"blind": FaultGo2RoughEnvCfg_blind, "resid": FaultGo2RoughEnvCfg_resid}
for _arm in ROUGH_ARM_CFGS:
    gym.register(
        id=f"E03-Go2-RoughFault-{_arm}",
        entry_point=f"{__name__}:FaultEnv",
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}:FaultGo2RoughEnvCfg_{_arm}",
                "rsl_rl_cfg_entry_point": f"{__name__}:E03PPOCfg"},
    )
