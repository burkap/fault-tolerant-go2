# Fault-Tolerant Quadruped Locomotion (Unitree Go2)

Label-free fault-tolerant locomotion for the Unitree Go2 quadruped in Isaac Lab 3.0 (Newton). The controller maintains locomotion under mid-stride actuator, encoder, and communication failures without training on fault-class labels or unseen failure modes.

**Simultaneous two-leg diagonal fault (FL weak + RR locked at `t = 2.0 s`):** Nominal falls at `3.4 s`, Hou-7Head falls at `6.7 s`, Ours walks `6.7 m` without falling.

![3-Robot Race: 2-Leg Diagonal Fault](assets/race_3robots_2leg_diag_film_flat.gif)

![Benchmark Overview](assets/benchmark_overview.png)

## Method

Standard fault-tolerant RL controllers rely either on multi-head routing with a supervised fault classifier or on explicit per-joint health estimation. Both assume that deployment failures fall within the training fault taxonomy, which breaks down under unmodeled dynamics or sensor-side faults (e.g., frozen encoders or bursty motor-bus packet loss).

This implementation decouples fault detection from fault taxonomy via three components:

1. **Terrain-calibrated anomaly detection (`src/detectors/spd_twin.py`):** A lightweight learned dynamics twin tracks per-leg tracking residuals against healthy proprioceptive rollouts across flat and uneven terrains. Any sustained leg-level residual excursion latches a binary leg-fault indicator, independent of the underlying failure mechanism.
2. **Gait-clock reallocation and encoder shielding (`src/env/go2_fault_env.py`):** Upon a leg latch, the gait-clock phase offsets reallocate from a 2-beat diagonal trot to a 3-beat tripod schedule so the three healthy legs carry stance load. In parallel, a 40 ms stasis check detects exact-frozen joint encoders and zeroes PD torque on the affected joints to prevent runaway actuation against stale measurements.
3. **Fault-gated impedance modulation (`src/models/imp_film_model.py`, `src/detectors/imp_film_observer.py`):** Keeping the nominal position policy frozen, a zero-initialized FiLM adapter conditioned on a 48-dim multi-leg physics signature modulates joint stiffness (`Kp`) and damping (`Kd`) strictly when the fault gate is active. This preserves nominal gait efficiency (0% healthy-gait tax).

At deployment, an optional detector-triggered velocity governor (`v_cmd <- 0.75 * v_cmd` on latch) provides a zero-retraining stability-speed trade-off for severe faults.

---

## Side-by-Side Comparisons

All four controllers start from identical initial poses and gait phases in a shared Isaac Lab environment, receiving the same fault injection at `t = 2.0 s`. Fallen robots have motor torque cut to `0 Nm` rather than auto-resetting.

Lanes (left to right):
- **Nominal:** standard locomotion policy without fault tolerance
- **Hou-7Head:** 7-head multi-policy baseline with a DAgger GRU fault classifier
- **HealthNet:** supervised baseline regressing 12-dim joint health (`h`), trained on all single- and two-leg actuator faults
- **Ours:** gait-clock reallocation + 40 ms encoder shield + fault-gated variable `Kp/Kd` (trained only on basic weakness/locking, zero fault labels)

**Unseen encoder freeze (knee + thigh, flat ground):** Nominal falls at `3.3 s`, Hou-7Head stalls, HealthNet falls at `6.7 s`, Ours completes `6.7 m` without falling.

![4-Robot Race: Encoder Freeze](assets/race_4robots_enc_freeze_flat.gif)

**Two-joint hard lock (rough terrain):** Nominal `4.4 m`, Hou-7Head `5.6 m`, HealthNet `7.5 m`, Ours `8.0 m`.

![4-Robot Race: 2-Joint Lock Rough](assets/race_4robots_lock_2j_rough.gif)

**Turning (`vx = 0.5 m/s, wz = 0.8 rad/s`) under unseen encoder freeze:** Nominal falls at `3.6 s`, Hou-7Head falls at `6.9 s`, HealthNet `3.5 m`, Ours `4.4 m`.

![4-Robot Race: Turning under Encoder Freeze](assets/race_4robots_enc_freeze_turn_flat.gif)

---

## Results (Rough Terrain, Isaac Lab 3.0)

Normalized forward progress (`N = 1,024` episodes/cell, seed 0) and nominal flat-ground mechanical power at `1.0 m/s`:

| Method | Healthy Power | 1-Leg Faults (6 types) | 2-Leg Faults (4 pairs) | Unseen Encoder Freeze | Unseen Comm Dropouts |
|---|:---:|:---:|:---:|:---:|:---:|
| Hou-7Head (full coverage) | `102 W` | `73.6%` | `27.1%` | `44.3%` | `84.8%` |
| HealthNet (full coverage) | `124 W` | `85.2%` | `58.1%` | `60.9%` | `90.6%` |
| **Ours** | **`93 W`** | **`89.8%`** | **`60.9%`** | **`70.3%`** | **`95.4%`** |

Across omnidirectional rough-terrain commands (`straight vx=1.0`, `lateral vy=0.5`, `turn vx=0.5 / wz=0.8`, `backward vx=-0.5`; `N = 512/cell`, 5-fault mean), Ours achieves `83.0%` progress (`96.1%` survival) vs `81.8%` (`95.4%`) for HealthNet and `58.6%` (`95.1%`) for Hou-7Head.

---

## Repository Structure

- `src/faults/`: actuator, encoder, and communication fault physics (`faults.py`)
- `src/env/`: Isaac Lab 3.0 Go2 fault environment and gait-clock rewards (`go2_fault_env.py`)
- `src/detectors/`: dynamics twin anomaly detector (`spd_twin.py`) and 48-dim physics signature observer (`imp_film_observer.py`)
- `src/models/`: fault-gated FiLM impedance adapter (`imp_film_model.py`) and Hou multi-head baseline (`hou_model.py`)
- `scripts/`: PPO training (`train.py`, `train_m2_film.py`), batched evaluation (`eval_bench.py`, `eval_omni_derate.py`, `eval_gait.py`), and multi-robot rendering (`render_race_4robots.py`)
- `docs/BENCH_SPEC.md`: fault definitions and evaluation protocol
- `tests/`: CPU unit tests for fault physics

## Usage

```bash
# Unit tests (CPU)
python tests/test_bench_v2.py

# Train base policy (flat -> mixed terrain curriculum)
python scripts/train.py --arm blind --terrain flat --iters 400 --alive 2.0 --clock "fault_obs=true,realloc_v2=true"

# Evaluate on rough terrain
python scripts/eval_bench.py --run <run_dir> --set all --terrain rough

# Render 4-robot comparison clip
python scripts/render_race_4robots.py --fault enc_freeze --terrain flat --mode straight
```
