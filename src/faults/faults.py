"""Simulator-agnostic actuator fault models for FaultBench-Go2.

All functions are vectorised over arrays of shape (num_envs, num_joints) and take the array namespace `xp`
(numpy or torch) explicitly, so the same code runs in the CPU unit tests and inside Isaac Lab.

Sensor placement (memory.md G6) is explicit:
  motor driver --(tau_est measured here)--> gearbox --> joint
  * weakness / power loss : driver side   -> tau_est sees the reduced torque
  * lock / friction / backlash : gearbox side -> tau_est shows the motor's command, not what reaches the joint
  * delay : command side (handled by DelayBuffer before the PD law)

Fault type codes (per env, per joint):
  0 healthy, 1 weakness (k in [0,1], k=0 is power loss), 2 lock, 3 friction, 4 backlash
"""
from dataclasses import dataclass

HEALTHY, WEAK, LOCK, FRICTION, BACKLASH = 0, 1, 2, 3, 4
BIAS, DELAY = 5, 6     # BENCH_SPEC v1: driver-side additive torque; position-target delay (handled in the actuator)
ENC_FREEZE, ENC_OFFSET, COMM_BURST, COMM_LOSS = 7, 8, 9, 10   # BENCH_SPEC v2: sensor-side encoder & motor comm faults
FAULT_NAMES = {HEALTHY: "healthy", WEAK: "weak", LOCK: "lock", FRICTION: "friction", BACKLASH: "backlash",
               BIAS: "bias", DELAY: "delay", ENC_FREEZE: "enc_freeze", ENC_OFFSET: "enc_offset",
               COMM_BURST: "comm_burst", COMM_LOSS: "comm_loss"}


@dataclass
class FaultParams:
    """Per-(env, joint) fault parameters. Every field is an array of shape (N, J)."""
    ftype: object      # int codes above
    k: object          # torque gain for WEAK
    q_lock: object     # lock angle for LOCK
    c_coulomb: object  # Coulomb friction torque (Nm) for FRICTION
    b_visc: object     # viscous friction (Nm s/rad) for FRICTION
    w_backlash: object # full backlash width (rad) for BACKLASH
    onset: object      # fault onset time (s); before it the joint is healthy


def healthy_params(xp, n, j, like=None):
    z = xp.zeros((n, j)) if like is None else xp.zeros_like(like)
    return FaultParams(ftype=z * 0, k=z + 1.0, q_lock=z * 0, c_coulomb=z * 0, b_visc=z * 0,
                       w_backlash=z * 0, onset=z * 0)


def pd_torque(xp, q_target, q, qd, kp, kd, w_backlash=None):
    """Motor-side PD torque. Backlash is modelled as a dead zone of half-width w/2 on the position error."""
    e = q_target - q
    if w_backlash is not None:
        h = 0.5 * w_backlash
        e = xp.where(xp.abs(e) <= h, e * 0.0, e - xp.sign(e) * h)
    return kp * e - kd * qd


def apply_faults(xp, tau_pd, q, qd, p: FaultParams, t, tau_max,
                 k_lock=400.0, d_lock=10.0, eps_v=0.05):
    """Return (tau_applied_to_joint, tau_est_reported_by_motor).

    tau_pd: motor-side PD torque *before* saturation, already computed with the backlash dead zone for BACKLASH
    joints (see pd_torque). t: scalar time or (N,1) array. tau_max: scalar or (J,) array.
    """
    active = (t >= p.onset)
    ft = xp.where(active, p.ftype, p.ftype * 0)

    tau_sat = xp.clip(tau_pd, -tau_max, tau_max)

    # driver side: weakness scales what the motor can produce, and the current sensor sees it
    k_eff = xp.where(ft == WEAK, p.k, p.k * 0 + 1.0)
    tau_motor = k_eff * tau_sat
    tau_est = tau_motor

    tau_joint = tau_motor
    # friction (gearbox side): the motor torque is reduced by friction before it reaches the joint
    fric = p.c_coulomb * xp.tanh(qd / eps_v) + p.b_visc * qd
    tau_joint = xp.where(ft == FRICTION, tau_motor - fric, tau_joint)
    # lock (gearbox side): a stiff spring-damper holds the joint at q_lock; the motor torque does not reach it.
    # The motor still pushes with its PD command, so tau_est = tau_motor.
    tau_lockspring = k_lock * (p.q_lock - q) - d_lock * qd
    tau_joint = xp.where(ft == LOCK, tau_lockspring, tau_joint)
    return tau_joint, tau_est


class DelayBuffer:
    """Per-env action delay of an integer number of policy steps (0 = no delay)."""

    def __init__(self, xp, n, j, max_delay, init):
        self.xp = xp
        self.max_delay = max_delay
        self.buf = [init + 0.0 for _ in range(max_delay + 1)]  # buf[0] = newest
        self.delay = xp.zeros((n,), dtype=int) if xp.__name__ == "numpy" else xp.zeros((n,), dtype=xp.long)

    def push(self, action):
        self.buf = [action + 0.0] + self.buf[:-1]
        stacked = self.xp.stack(self.buf, 0)          # (D+1, N, J)
        idx = self.delay                               # (N,)
        n = stacked.shape[1]
        if self.xp.__name__ == "numpy":
            ar = self.xp.arange(n)
        else:
            ar = self.xp.arange(n, device=stacked.device)
        return stacked[idx, ar]                        # (N, J)
