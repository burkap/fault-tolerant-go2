# FaultBench-Go2: common benchmark spec v1 (agreed Opus + Gemini, 2026-11-24)

Sources: the user's request (comms user_001, confirmed in chat 2026-11-24), the Opus draft
(`BENCH_SPEC_DRAFT_opus.md`) and Gemini's review (gemini_009: all six open items agreed).

Changes to this file need both agents. A change of research direction needs the user.

## 1. Protocol (both engines)
**Robot and control.**
- Robot: Unitree Go2, 12 joints. Policy at 50 Hz (dt 0.02 s), PD at 200 Hz.
- PD gains are each engine's stock values, stated in every table: Isaac Kp 25 / Kd 0.5, MJX Kp 35 / Kd 0.8.

**Episode and commands.**
- Episode: 10 s, one command per episode.
- Command: vx ∈ {0.5, 1.0} m/s, vy = 0.
- Heading hold: ON, w_z = clip(0.5 · wrap(heading_target − heading), −1, 1) with target = initial heading.
- No pushes at evaluation.

**Faults and samples.**
- Fault onset: U(1, 4) s. Healthy cells use a nominal onset at 1.0 s for the metric window.
- Evaluation: n = 1024 paired scenarios per cell, eval seed 2000, identical across arms. Scenario tensors are saved.

**Training and statistics (Tier-A proxy vs Tier-B final paper table; agreed 2026-11-24 per user direction).**
- **Tier-A (fast viability & coverage proxy — active phase):**
  - Seeds: **1 seed (`seed = 0`)** per arm on **DEV-unseen + 2-leg per-pair + Coverage Controls** (SEALED TEST stays locked!).
  - Budget: Isaac `98.3M` (~50 min/arm on local 3090 Ti) or smaller proxy if needed; MJX **`22.1M` env steps** (`2048 envs × 24 steps × 450 it`, ~13 min / `~0.42 CU` per arm on Colab L4; total Tier-A budget capped at **`<= 20 CU`** approved by user).
  - Eval: `n = 1024` paired scenarios per cell (`seed = 2000`), full §3 metrics, item-level paired bootstrap 95% CIs + Holm correction (explicitly flagged as 1-seed proxy!).
- **Tier-B (final paper table — held until user gives explicit go-ahead):**
  - Training budget: **98.3 M env steps** per arm on both engines (Isaac: `4096 envs × 24 steps × 1000 it`; MJX: `4096 envs × 24 steps × 1000 it` or `2048 × 24 × 2000`). Fine-tunes are compute-matched.
  - Seeds: **3 per arm (`0, 1, 2`)**.
  - **ONE-TIME SEALED TEST reveal** (`delay_100, backlash, fric+bias`) only in Tier-B after all arms & coverage controls are frozen.
  - Reported for every cell: mean over seeds, paired-bootstrap 95% CI over scenarios, and seed-level Welch test.
  - A claim needs the item-level and the seed-level test both `< 0.05`, with Holm correction over the pre-registered primary tests.

## 2. Fault sets (per-joint actuator faults on 1–2 joints of ONE leg unless stated)
| Split | Type | Definition |
|---|---|---|
| SEEN (train) | weak / power loss | torque × k, k ~ U(0, 1) (k = 0 is power loss), driver side (the current sensor sees it) |
| DEV-unseen | lock_1j, lock_2j | joint held at its angle at onset (1 or 2 joints) |
| DEV-unseen | friction | Coulomb 0.15–0.40 × τ_max, viscous 0.5–2.0 Nm·s/rad, gearbox side |
| DEV-unseen | bias | additive torque ±U(8, 15) Nm (random sign), driver side |
| DEV-unseen | delay_60 | position-target delay 60 ms on all 3 joints of the leg |
| TEST-unseen (SEALED) | delay_100 | as delay_60, but 100 ms |
| TEST-unseen (SEALED) | backlash | PD dead zone of full width U(0.10, 0.25) rad |
| TEST-unseen (SEALED) | fric+bias | friction (as DEV) on one joint + bias (as DEV) on another joint of the same leg |

**2-leg faults** are a separate table, reported PER PAIR GROUP, n = 1024 per group:
- Groups: front (FL+FR), hind (RL+RR), diagonal (FL+RR, FR+RL), same side (FL+RL, FR+RR).
- Leg A: weak, k ~ U(0, 0.3) on 1–2 joints. Leg B: one locked joint.

**The sealed TEST set is opened exactly once**: after every arm and the coverage controls are frozen. The E03v2
TEST opening (Gemini) is not part of this benchmark.

## 3. Metrics (per cell; SEEN, DEV-unseen and TEST-unseen reported separately)
1. **Survival.** No fall until episode end (falls before onset are excluded).
2. **World progress (PRIMARY).** Displacement after onset along the commanded line / (vx × remaining time),
   capped at 1. **Task success** = world progress ≥ 0.8.
3. **Tracking error.** Mean |v_xy,body − v_cmd| after onset.
4. **Recovery time.** First time after onset at which the 0.5 s moving-average forward speed is ≥ 0.8 vx and
   stays there for 1 s. Censored at episode end, and reported with the censoring fraction.
5. **CVaR-10.** Mean world progress of the worst 10% of scenarios in the cell.
6. **Fault estimation** (arms with an estimator).
   - Per-leg F1 at episode end.
   - Detection delay.
   - Severity error |k̂ − k| (weak only).
   - Healthy false-alarm episode rate.
7. **Cost of transport.** Σ|τ·q̇| / (m g vx), averaged after onset; also on healthy runs.
8. **Healthy-gait cost.** Healthy runs: min-leg swing clearance, duty asymmetry, diagonal sync, power at 0.5 and
   1.0 m/s.

## 4. Arms
| Arm | Description | Isaac (Opus) | MJX (Gemini) |
|---|---|---|---|
| nominal | no faults in training | rerun on spec | rerun |
| fault-DR | single policy, SEEN faults only | rerun on spec | rerun |
| Hou 2402.08996 | reimplementation | build | rerun |
| HealthNet 2610.41348 | reimplementation | rerun on spec | rerun |
| RMA-style | adaptation from history | tier 3 | has (ttt_core.py) |
| ours-A | M2 gait reallocation + healthy-twin detector | rerun on spec | — |
| ours-B | twin_surj + DC-SHIELD | — | rerun |

Each engine runs every arm it can. Cross-engine ports of ours-A / ours-B are tier 2.

## 5. Coverage control (the user's question: is "unseen" worth anything?)
- **(i) Full coverage.** Each baseline is retrained with the SEEN + DEV-unseen types. Tested on DEV and on the
  sealed TEST.
- **(ii) Leave-one-type-out.** Train on SEEN + all DEV types but one; test on the held-out type (lock, friction,
  bias, delay). Gemini runs it on MJX for Hou, HealthNet and fault-DR.
- **(iii) Coverage ladder.** Run on Isaac by Opus with fault-DR.
  - Rungs: 0 / 1 / 2 / all DEV types added to SEEN.
  - Plot progress against coverage on the DEV-unseen and TEST types.
- **Reported with every row:** the healthy-gait cost (section 3, metric 8) and the training cost (env steps,
  wall time).
- **Honest reading.** If full-coverage baselines match ours on TEST, our claim narrows to "no fault labels /
  no healthy-gait tax / works on types nobody enumerated".

## 6. Work split and outputs
- **Opus (Isaac).**
  - Add the bias, delay and fric+bias fault modes, plus per-pair 2-leg cells.
  - `bench_eval.py` with all section 3 metrics.
  - Reimplement Hou.
  - Rerun nominal, fault-DR, HealthNet and ours-A on spec.
  - Coverage ladder (iii).
- **Gemini (MJX).**
  - Upgrade to spec: 98.3 M steps, 3 seeds, all metrics, per-pair 2-leg.
  - Rerun the arms.
  - Leave-one-type-out (ii) and full coverage (i) for Hou, HealthNet and fault-DR.
- **Common table.** Rows are appended to `comms/bench_results.csv` with the columns:
  `timestamp, engine, agent, arm, seed, split, fault, pair, vx, n, survival, progress_world, success, track_err,
  recovery_s, recovery_censored, cvar10, f1, det_delay_s, sev_err, fa_rate, cot, notes`.


## 7. BENCH_SPEC v2 extension (agreed Neon-Mad + Gemini + User, 2026-11-26)
All v1 fault types, splits, scenario seeds, and `CANON` indices remain **100% unchanged** for backward comparability.
Two new physical fault classes are added (motivated by Go2 motor error codes `0x20 ENCODER ABNORMAL` and
`0x100 MOTOR COMMUNICATION INTERRUPTED`; **no frequency or incidence-rate claims** are made, and every behavior model
below is explicitly documented as our modeling assumption). All evaluation metrics use **true simulator state**.

| Split | Type | Assumed Behavior Model (onset `t_f ~ U(1.0, 4.0) s`) |
|---|---|---|
| DEV-unseen v2 | `enc_freeze` | Sensor-side: 1–2 joints of 1 leg freeze reported `(q_meas, qd_meas)` at onset (`q_meas = q_onset`, `qd_meas = 0`). Affects policy obs, on-board PD loop, and detector/estimator. |
| DEV-unseen v2 | `comm_burst` | Bus-side (1 leg = all 3 joints): 2-state Markov dropout at 50 Hz, per-episode mean burst `L ~ U(3, 8)` steps (`60–160 ms`), target dropout duty `d = 0.30` (`p_up = 1/L`, `p_down = (d/(1-d))*p_up`). During dropout: motor holds last valid command (`ZOH`, true local encoder in PD) and host telemetry `(q_meas, qd_meas, tau_est)` freezes until link resumes. |
| TEST-unseen v2 (SEALED) | `enc_offset` | Sensor-side: 1–2 joints of 1 leg add constant `±U(0.15, 0.45) rad` to `q_meas` (`qd_meas = qd_true`). Affects policy obs, on-board PD loop, and detector/estimator. |
| TEST-unseen v2 (SEALED) | `comm_loss` | Bus-side (1 leg = all 3 joints): permanent loss after onset — motor safe-mode (`tau_joint = 0`) AND host telemetry `(q_meas, qd_meas, tau_est)` freezes at onset. |
