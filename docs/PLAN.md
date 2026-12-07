# Research log: trained analog reflexes for a 2D robot

This file is the research log of the project from October to December
2026: the original plan and design decisions, then one dated entry per
experiment, including negative results and later corrections. The entries
are in the order the work was done up to "State at the end of the project
(Dec 6)"; four older sections stand after it, at the end of the file: "WR3
work (Nov 6)", "Plan of record (Oct 24, 2026)", "Milestones" and "Risks".
It is not a summary. Every entry describes the
state on its date; plans, schedules and words such as "next" or "open"
in an entry refer to that date, and later entries supersede earlier ones.
The final numbers are in `docs/results/` (start from
`docs/results/manifest.md` and `docs/results/wr4_tables.md`). The project
ended in December 2026; what was left as future work is listed in the
entry "State at the end of the project".

## Question

Can a robot's reflexes be stored in the physical parameters of a small analog
circuit, trained offline with Shem, and stay reliable under real hardware
imperfections (mismatch, noise, few-bit programming)? And where does a
trained *dynamical* circuit beat a hand-designed reflex?

## Initial design decisions (October)

**1. Analog controller circuit, not a mechanical body.**

| | Mechanical body (morphological computation) | Analog controller circuit (chosen) |
|---|---|---|
| Where the computation happens | The body's physics: springs, masses, soft materials (Nakajima 2015, Hauser 2011, Lee 2022, the gyroscope blog post) | Voltages and currents in a small circuit between sensors and motors |
| What gets trained | Stiffness, damping, mass, geometry | Coupling conductances, bias currents, time constants |
| Changing it after it's built | Hard: refabricate, or use tunable-stiffness parts | Easy: couplings are set by DACs or programmable devices |
| Modelling | Contact, friction and deformation are hard to model and differentiate | Differential equations with well-studied nonidealities (mismatch, thermal noise) |
| Fit with Shem/Ark and the lab | Possible (Ark takes any ODE graph) but outside the lab's focus | Exactly what Shem/Ark were built for |

Both match the thesis (learned parameters live in a physical system). The
circuit is the better first target because it stays inside Shem's modelling
strengths and Prof. Achour's research.

The robot body is still in the loop: its motion is part of the simulated
dynamics, it's just not trained. Co-optimizing one body parameter, such as sensor angle or wheel base, alongside the circuit was not attempted in this project and remains a possible extension.

**2. Offline learning first.** The parameters are trained in simulation and
then fixed. Learning on the robot itself (in situ) is future work.

**3. Simulator: our own differentiable 2D simulator in JAX + diffrax.**
* **Why:** Shem compiles circuits into JAX/diffrax modules. Writing the robot
  in the same stack makes robot + sensors + circuit one ODE (an SDE when
  noise is on), so gradients flow through the whole closed loop.
* **Alternatives considered:**
  * Box2D / PyBullet: not differentiable, so we'd lose Shem's gradient
    advantage.
  * MuJoCo-MJX / Brax: differentiable but 3D, heavier, and contact
    gradients are noisy. Overkill for a planar reflex.

**4. Robot.** A differential-drive (two-wheel) robot, 8 cm radius, in a
2 m × 2 m walled arena.
* **Sensors:** two forward proximity sensors at ±0.5 rad. Each reading
  rises smoothly from 0 to 1 as the wall gets closer (decay length 10 cm).
  Smooth sensing avoids the gradient problems of hard contact.

**5. Controller.** A continuous-time recurrent network: the kind of dynamics
an analog circuit implements natively.
* **Cells:** two motor cells by default, optional hidden cells.
* **Inputs:** sensors feed the cells through trainable couplings g.
* **Recurrence:** cells feed back through trainable couplings w.
* **Bias:** each cell has a trainable bias z.
* **Output:** motor command = tanh(cell state).
* **Nonidealities:** mismatch is modelled per instance (Ark
  `AttrDefMismatch`), and transient noise per cell (Ark `noise_exp`).
* **How it plugs into the closed loop:** `closed_loop.py` calls the compiled
  module's `make_args`, `ode_fn` and `noise_fn`, overwriting the sensor
  nodes with live sensor readings at every step.

## First findings (Oct 20)

1. **The pipeline works.** A training run (150–300 Adam steps, 32 rollouts
   of 12 s each) takes 15–25 s on a 2-core CPU. No GPU needed.
2. **Random starts find loopholes.**
   * **First loss (collision + minimum speed):** loss reached 0 because the
     robot drove in circles in the middle of the arena, never meeting a
     wall.
   * **Fix attempt:** a turn penalty reduced this, but from random starts
     the circuit still settles on circling (7–20% collisions on unseen
     hardware instances, depending on loss weights).
   * **Hand-tuned turn-away reflex:** 0% collisions.
3. **The empty box is too easy.**
   * **Hand reflex inside the circuit:** the hand-designed reflex,
     implemented in the same analog circuit, has 0% collisions at 5%
     mismatch and 0.8% at 30% mismatch.
   * **Training from it** mostly trades speed for clearance: this first
     loss (the Oct 20 loss) lets it slow to 0.15 m/s for free.
   * **Implication:** wall avoidance in an empty box can't show Shem's
     value. We need tasks where a hand-designed, memoryless reflex
     struggles.

## Findings, Oct 24 (Phase 0: setup reproduced from a fresh clone)

Setup, tests and both training scripts were reproduced from a fresh clone on
a 4-core Linux CPU box (jax 0.7.2, Python 3.12). `pytest -q`: 6/6 in 32 s.
Default 60-step runs: ~19 s (ODE) and ~44 s with transient noise on (SDE;
one Adam step costs 0.05 s vs 0.40 s, i.e. noise makes training ~8x slower
per step). JIT compile is ~8 s (ODE) / ~11 s (SDE); evaluating 128 rollouts
takes ~1.5 s.

1. **The circling loophole reproduces on every seed.** Random init, 60 steps,
   5 % mismatch, 128 held-out poses and hardware instances:

   | seed | collisions | min clearance | speed | mean abs turn rate |
   |---|---|---|---|---|
   | 0 | 0 % | 0.31 m | 0.160 m/s | 0.97 rad/s |
   | 1 | 1.6 % | 0.28 m | 0.193 m/s | 1.24 rad/s |
   | 2 | 25.8 % | 0.11 m | 0.221 m/s | 0.67 rad/s |
   | hand reflex (digital) | 0 % | 0.095 m | 0.200 m/s | 0.28 rad/s |

   All three converge to the same mechanism: biases z ~ +0.3 / -0.3 on the
   two motor cells spin the robot at ~1 rad/s whether or not a wall is near.
   The collision rate is then set by where the circle happens to sit, so it
   varies a lot across seeds (0 % to 26 %) although the behaviour is the same
   bad reflex. Collision rate alone cannot distinguish "learned the reflex"
   from "learned to circle"; Phase 2 needs a speed- and turning-aware
   criterion.
2. **Warm start from the hand reflex drifts to the loss's flat region.**
   Starting from `--init turn_away` (0 % collisions, 0.200 m/s, 0.084 m
   clearance in the circuit), 60 steps of training end at 0 % collisions but
   0.153 m/s and 0.051 m clearance: exactly the `target_speed` (0.15) and
   `margin` (0.05) below which the loss starts to care. The loss is zero on
   a whole region of behaviours and the optimizer wanders to its edge: a
   slower robot that hugs the walls. Same result with noise 0.02.
3. **Timing implication for the robustness sweep.** With noise on, a
   300-step run is ~2 min instead of ~25 s, so the Phase 3 grid should train
   the noisy cells with fewer steps or in parallel processes.

## Decisions and findings, Oct 24 (Phases 1–3)

### Decisions

* **Evaluation protocol.** Every method is evaluated on the committed set
  `wall_avoid_v1`: 64 mismatched hardware instances × 32 start poses (2048
  rollouts; 32 distinct rollouts when the hardware is ideal and noise is off).
  A separate `wall_avoid_val_v1` (16 × 16) is used for any tuning. Training
  draws hardware and noise seeds from [0, 900 000); the evaluation sets use
  1e6+ / 2e6+ and the validation set 3e6+ / 4e6+, so nothing overlaps.
  Collision rates come with a Wilson interval and the larger of the per-chip
  and per-pose cluster standard errors (collisions cluster by pose more than
  by chip). Comparisons between methods are paired on identical (chip, pose)
  cells. Results over seeds are reported as mean ± std with the per-seed
  counts.
* **Objective (primary loss, "barrier").** Per rollout, mean over time of
  100·relu(0.05 − c)² + 100·(v − 0.20)² + 1.0·q·ω² + 1.0·exp(−(max(c, −0.03) − 0.05)/0.03),
  with c the clearance, v the forward speed, ω the turn rate and
  q = exp(−(sL + sR)/0.02) the "sensors are quiet" gate. Adam, lr 0.05,
  batch 32, 300 steps, global-norm clip 10. The cruise term is deliberately
  ungated and weighted 100 (see the ablations below).
* **Hand baseline gain = 6** for Phase 3, chosen on the validation set by
  the pre-registered rule "smallest gain in {2, 3, 4, 6, 8} with the fewest
  collisions at 30 % mismatch" (gain 2 → 7.8 %, 3 → 3.1 %, 4 → 1.6 %,
  6 and 8 → 0 %). Gain 2, the Oct 20 baseline, is kept as the historical row.
* **Grid extensions.** Mismatch 0.4 and 0.5 and noise 0.2 and 0.5 were added
  (Oct 24) because nothing breaks inside the original
  grid.

### Phase 1: infrastructure (done)

`RunConfig` → `runs/<name>/` with config, metrics, parameters, per-rollout
arrays, plots and optional video; sweep runner with core-pinned workers.
Costs on the 4-core Linux box with 4 pinned workers: a 300-step ODE training
takes 7–8 s (0.024 s/step) plus a 15 s compile per worker; with noise on
(SDE) 62–76 s. The 80-run Phase 3 core sweep took 8.9 min wall.

### Phase 2: the objective (goal met)

Random init, 5 % mismatch, 300 steps, five seeds: **0 / 2048 collisions on
every seed**, speed 0.197–0.199 m/s, quiet-time turn rate 0.04–0.12 rad/s,
min clearance 0.10–0.12 m, biases ≈ 0.01 (the Oct 20 circler had ±0.3).
Paired against the gain-6 hand reflex in the circuit on the same cells the
95 % upper bound of the collision difference is 0 pp on all five seeds; all
five pass the acceptance test (upper bound ≤ 1 pp, |v − 0.20| ≤ 0.01,
quiet |ω| ≤ 0.15; needed 4 of 5). Warm start from the hand reflex stays at
0 collisions, 0.198–0.200 m/s and 0.14 m clearance: the drift to the slow,
wall-hugging corner is gone. Trained and evaluated with noise 0.05: 0 / 2048
on all three seeds.

What did not work (3 seeds each, same evaluation; full tables in
`docs/results/phase2_objective.md`):

| arm | collisions / 2048 | what it shows |
|---|---|---|
| no barrier (hinge + cruise + gated turn) | 12, 101, 54 | the hinge alone lets grazing be free |
| no barrier, no gate | 0, 27, 121 | worse again |
| legacy loss, 300 steps | 0, 0, 1 but 0.15 m/s, quiet \|ω\| 0.16–0.19 | more steps do not fix the Oct 20 loss: it still slows down and circles |
| barrier, cruise weight 30 | 0, 0, 0 but 0.192 m/s | the slow loophole reopens when cruise is cheap |
| barrier, gated cruise | 0, 0, 0 but 0.184 m/s | gating the cruise term lets it slow near walls |
| barrier, no turn term | 0, 0, 0 but 3.5 rad/s, clearance 0.45 m | pure circling in the middle at cruise speed: the gated turn term is what kills the Oct 20 loophole |
| barrier, ungated turn | 0, 0, 0 but 0.192 m/s, quiet \|ω\| 0.20 | penalising all turning is worse than gating |
| hinge margin 0.10 instead of barrier | 0, 1, 0 | two seeds hug the wall (0.06 m), one turns in open space (0.32 rad/s) |
| spec clone (gain 2 / 4) | 0, 0, 0 | no collisions but 0.16–0.23 rad/s quiet turning: the 2-cell circuit cannot copy the memoryless map exactly and cannot beat its target by construction |

Validation grid (val set, 150 steps, 2 seeds): gate 0.01–0.05, turn weight
0.3–3, barrier length 0.02–0.05 all give 0 collisions; 600 steps lowers the
quiet-time turning to 0.03 rad/s. The result is not finely tuned.

### Phase 3: robustness (figures in `docs/results/`)

Collision rate (%) on `wall_avoid_v1`, mean over 3 training seeds for the
trained rows (per-seed counts in `docs/results/phase3_robustness.md`):

| mismatch rstd | 0 | 0.05 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 |
|---|---|---|---|---|---|---|---|
| (a) hand reflex, digital, gain 6 | 0 | – | – | – | – | – | – |
| (b) hand reflex in circuit, gain 6 | 0 | 0 | 0 | 0 | 0 | 0.15 | 7.0 |
| (b') hand reflex in circuit, gain 2 | 0 | 0 | 0 | 0.20 | 1.6 | 7.3 | 14.8 |
| (c) trained under the cell's mismatch | 0 | 0 | 0 | 0.03 | 0.23 | 3.9 | 13.1 |
| (d) trained ideally, evaluated mismatched | 0 | 0 | 0 | 0.18 | 2.05 | 10.4 | 18.2 |
| (c) with loss margin 0.10 m | 0 | – | – | – | 0.02 | 1.2 | 6.9 |
| (c) with loss margin 0.15 m | 0 | – | – | – | 0 | 0.26 | 3.1 |

1. **Training under mismatch is what Shem buys.** At 30 % mismatch the
   circuit trained under mismatch collides in 0.23 % of rollouts (3, 2, 9 of
   2048) against 2.05 % (12, 29, 85) for the same circuit trained ideally,
   about 9× fewer; at 40 % it is 3.9 % vs 10.4 %. The ideally trained circuit
   degrades like the gain-2 hand reflex. The mismatch-trained circuit beats
   the gain-2 hand reflex at every mismatch ≥ 0.2.
2. **Where hand design breaks.** Gain 2 breaks at 20–30 % mismatch (0.2 %,
   1.6 %), gain 6 only at 40–50 % (0.15 %, 7.0 %). Neither is affected by
   noise up to std 0.5 at ideal hardware.
3. **A conservative hand reflex beats the default-trained circuit beyond
   30 % mismatch, and the reason is clearance.** The loss's optimum keeps
   0.10–0.11 m clearance (barrier length 0.03 m); the gain-6 reflex keeps
   0.18 m. Raising the loss margin to 0.10 m makes the trained circuit match
   gain 6 (0.02 / 1.2 / 6.9 % at 0.3 / 0.4 / 0.5); margin 0.15 m beats it
   (0 / 0.26 / 3.1 %) but at 0.187–0.196 m/s and 0.24–0.86 rad/s of
   open-space turning. Robustness in the empty box is a conservatism dial on
   both sides (hand gain, loss margin); it does not separate trained from
   hand-designed reflexes.
4. **Noise is a null axis.** Up to noise std 0.5 at ideal hardware every
   controller stays at 0–0.05 %; at 30 % mismatch noise 0.5 adds a little
   (gain 6: 0.1 %, mismatch-trained 0.7 %, gain 2: 2.3 %, ideal-trained
   4.1 %). With τ = 0.2 s the stationary cell-state std is σ·√(τ/2) = 0.016
   at σ = 0.05 and 0.16 at σ = 0.5, further squashed by tanh and the 0.3 m/s
   wheel gain. The originally planned noise range of 0 → 0.05 cannot show anything.
5. **Implication.** The empty-box task rewards conservatism, which hand
   design supplies as easily as training. The trained dynamical circuit's
   advantage has to come from tasks a memoryless map cannot solve by being
   more careful: timing and memory (reflex 2, ledge avoidance) or a
   speed/clearance constraint (a corridor). That keeps reflex 2 as the
   WR3→WR4 centrepiece; the Phase 3 result itself is the honest "mismatch
   awareness matters, conservatism matters more" finding for WR3.

### Phase 4: few-bit programming of the parameters (Oct 24)

Programming each coupling conductance and bias current through a b-bit
converter: a signed two's-complement DAC over the parameter range
[−10, 10] (2^b levels including 0, step 20/2^b). Evaluation on
`wall_avoid_v1`; details in `docs/results/phase4_fewbit.md`.

**Post-hoc rounding.** Rounding the analog solution trained at 5 % mismatch:

| bits | 2 | 3 | 4 | 5 | 6 | 8 | analog |
|---|---|---|---|---|---|---|---|
| trained analog, rounded, at 5 % mismatch (5 seeds) | 100 % | 0.98 % | 0 % | 0.01 % | 0 % | 0 % | 0 % |
| same, evaluated at 30 % mismatch | 100 % | 9.2 % | 2.3 % | 4.2 % | 1.4 % | 1.7 % | 1.5 % |
| hand gain 6 in circuit, rounded, 5 % / 30 % | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| hand gain 2 in circuit, rounded, 5 % / 30 % | 100 / 100 | 0 / 0.6 | 0 / 0.6 | 0 / 2.1 | 0 / 2.1 | 0 / 1.5 | 0 / 1.6 |

Rounding is lossless from 6 bits, erratic at 3–5 bits (the 4-bit circuit
drives at 0.180 m/s; at 5 bits one seed collides), and fatal at 2 bits,
where the step of 5 sends every coupling below 2.5 to zero. The gain-6 hand
circuit survives even 2 bits (6 → 5) and the gain-2 one dies there (2 → 0).

**Training with Shem's digital trainables** (each parameter a choice among
the DAC levels, Gumbel-softmax relaxation, temperature annealed 1 → 0.1 over
300 steps, levels read out by argmax; 5 % mismatch during training):

| bits | 2 | 3 | 4 | 6 |
|---|---|---|---|---|
| soft sampling, random init: collisions at 5 % / speed | 0.05 % / 0.16 m/s | 0 % / 0.17 | 7.3 % / 0.18 | 0 % but circling (1.2 rad/s, 0.37 m clearance) |
| straight-through for the last third, random init | 0.05 % / 0.16 | 0 % / 0.17 | 2.8 % / 0.18 | 3.2 % |
| **warm start from the rounded analog solution + straight-through** | **0 % / 0.193** | **0 % / 0.196** | **0 % / 0.201** | **0 % / 0.198** |
| the same, evaluated at 30 % mismatch | 0.05 % | 0.24 % | 2.2 % | 1.7 % |

1. **Shem trains working 2-bit circuits where rounding fails completely.**
   With four levels per parameter (−10, −5, 0, 5) the warm-started circuit
   has 0 / 2048 collisions on all three seeds at cruise speed (0.193 m/s,
   0.2 m clearance); rounding the analog solution to 2 bits gives 100 %.
   At every bit count the warm-started few-bit circuit matches the analog
   one at 5 % mismatch, and at 30 % mismatch it is within the analog
   circuit's own 1.5 % (2 bits: 0.05 %, 3 bits: 0.24 %).
2. **The relaxation alone is not enough.** From a random start the soft
   Gumbel optimum is not the hard read-out's optimum: the 4-bit circuits
   wall-hug (clearance 0.03 m, 7 %) and the 6-bit ones circle. Straight-
   through sampling late in training helps only a little; the warm start
   (logits peaked at the level nearest each analog parameter, sharpness 8)
   is what makes it work. The annealed-soft phase then acts as a local
   search around the rounded solution and the hard phase fixes the
   train/read-out mismatch.
3. **Negative result recorded:** the first implementation recompiled the
   training step at every temperature (a Python float is a static argument
   under `filter_jit`); the sweep ran 14 min per run and died in LLVM out
   of memory. Traced scalar now; a test guards it.
4. **Hardware reading.** A 2-bit DAC per parameter means 10 parameters × 2
   bits = 20 bits of configuration for the whole reflex, against the
   ADC/DAC pair plus a processor that a digital controller would need; the
   digital comparison (step 5 of the Oct 24 plan of record) was deferred at
   this date; it was taken up on Nov 6 as the sampled digital controller
   B4 (section "WR3 work (Nov 6)").

## Reflex 2: ledge avoidance (design, Oct 24)

Revised Oct 24 evening. Numbers marked *toy* are design-stage estimates from simplified numpy Euler models that are not part of this repository, not from the JAX simulator; the JAX re-measurement done before any training run is `scripts/ledge_calibrate.py` → `docs/results/ledge_calibration.md` (see "Day-1 calibration" below).
Changes from the first version of this design (rev. 1, not kept in this file): the fall price (a latched term), the turn gate (geometric, controller-independent), the success criterion (heading-aware, judged when the robot resumes cruising), the hand timer's structure (A0 + latch, direction-aware digital timer), the memory-demand argument (a time, not a distance: `DC` fixed at 0.04), the scope (Stage D, the hangover/logistic ablations and the `DC` sweep are cut), and reflex-1 isolation (clipping and cache keys).
Rejected: `l_c` as a replacement geometry knob (adds a factor to Stage A for no hypothesis; kept only as a fallback if H1 fails).

Status (Oct 24): this design was adopted as the plan of record; the build
started the same evening with the design's defaults and leaves reflex 1
bit-identical. The choices in section 8 are the defaults. The schedule in
section 7 was written for a build after WR3 and served as the order of
work; its calendar dates were not used.

**Why this reflex.** Phases 2–3 showed the empty box rewards conservatism, which hand design supplies as easily as training. At a ledge the robot must reverse for a while and then turn; once it has backed off, the cliff reading is gone, so a memoryless map `m = f(sensors)` parks at the edge (head-on: stable equilibrium with `v = 0`, *toy*) or edge-follows at 5 mm wheel margin (oblique: the turn term's sliding mode, *toy*). Any solution needs the manoeuvre to continue ≈ 1.5–4 s after the reading vanishes; a circuit with a self-coupled cell (a timer) can do that. The trained dynamical circuit should beat hand design here, and the hand *analog* timer should break under mismatch because its time constant is a pole near 1; that is the thesis in one task.

#### 1. Task and simulator changes

**1.1 Body constants (unchanged, `robot.py`).** Radius `r = 0.08`, wheel base `b = 0.16`, wheel speed `v_i = 0.2 + 0.3 m_i`, `m_i = tanh(x_i)`. Cruise `(0, 0)`: 0.20 m/s; full reverse `(−1, −1)`: −0.10 m/s; a wheel stops at `m = −2/3` (`x = −0.805`); in-place turn `(−1, −1/3)`: 1.25 rad/s (CCW; `(−1/3, −1)` is CW), 90°/135°/180° in 1.26/1.88/2.51 s. `v = 0.2 + 0.15 (m_L + m_R)`, `ω = 1.875 (m_R − m_L)`.

**1.2 Arena (`arena.py` unchanged).** The table is the same square `[−L, L]²` with its boundary read as a floor edge instead of a wall: `ledge_distance(x, y) := wall_distance(x, y)` (signed margin inside the floor). No per-side ledge flags and no `FAR` ray split: with `sensor_angles = ()` the proximity rays are never cast, so the circuit's only inputs are the two cliff sensors and the loss has no wall terms. The mixed walls + ledges arena is cut (section 7); if it ever returns it needs the per-side ray split of rev. 1.

**1.3 Cliff sensors, wheels, falling (`robot.py`).** `RobotParams` gains `cliff_sensors: tuple = ()` of body-frame `(forward, lateral)` floor spots and `cliff_len: float = 0.01` (`l_c`); `sensor_angles` may be `()` (`n_sensors = len(sensor_angles) + len(cliff_sensors)`).
```
spot_k  = (x, y) + R(θ) · (f_k, l_k)                       body_points(state, points) -> (n, 2)
d_k     = ledge_distance(spot_k)                            signed distance of the spot inside the floor (+ = on the table)
c_k     = u²(3 − 2u),  u = clip(0.5 − d_k / l_c, 0, 1)     smoothstep: 0.5 on the edge, exactly 0 for d_k ≥ l_c/2, 1 for d_k ≤ −l_c/2, C¹, slope ≤ 1.5/l_c = 150/m
wheel_k = (x, y) + R(θ) · (0, ±b/2);  μ_w = min_k ledge_distance(wheel_k)       wheel margin (m); FALL iff μ_w < 0 (no castor)
sensor_readings = concat(proximity_readings, cliff_readings)                      == today's readings when cliff_sensors == ()
```
Layout, **fixed: `cliff_sensors = ((0.04, +0.08), (0.04, −0.08))`**, `DC = 0.04`: two downward sensors 4 cm ahead of the wheel axle, in line with the wheels (spots 8.9 cm from the centre, 0.9 cm outside the rim: front-corner sensors, a change to the robot body). Detection leads the leading wheel by `DC cos φ ≥ 2.8 cm` for `|φ| ≤ 45°` (`φ` = angle between heading and the outward normal), against a stop lag of 0.2–0.9 cm for direct couplings `|g| ≥ 4` (*toy*: lag ≈ `0.2 · τ ln(1/(1 − 0.805/g))` = 0.9 cm at `g = 4`, 0.2 cm measured at 10), so the lag margin is ≥ 2 cm at every approach angle.
Compact support is deliberate: a logistic tail times the DC gain of a self-coupled cell would detect the edge early and let a tail-triggered circuit turn in place with no memory. The logistic sensor and the "hangover" fall mode of rev. 1 are cut (no `cliff_model`, no `fall_mode` field).
Falling: **drive-through**, as collisions in reflex 1 (no post-fall physics; the loss keeps a bounded gradient after a fall, metrics are masked to `pre = cummin_t μ_w ≥ 0`). `diffrax.Event` termination stays deferred.

**1.4 Memory demand is a time, not a distance.** After the stop the spots are back on the table within ≈ 1 cm of backing, and the reading is exactly zero from then on. Everything that follows (finish backing, rotate to ≥ 100° from the outward normal, resume) must run without input: `T_req` ≈ 0.5 s reverse + rotation/`|ω|` ≈ **1.5–4 s** (rotation 100°–225° at 1–1.25 rad/s), independent of `DC`; `DC` only sets the lag margin (1.3). A cell with no recurrence remembers `t_τ = τ ln(|x_peak|/0.805) ≤ 0.2 ln(20/0.805) = 0.64 s`, in practice ≈ 0.3 s because reversing kills the reading; so `M = T_req/t_τ ≳ 3` for any geometry.
Rev. 1's `d_req(φ) = (b/2)(1 − |sin φ|) − DC cos φ + lag` described only an in-place turn about the centre; a pivot about the near wheel needs no backing at all. Consequence: the `DC` sweep, its geometry rule and F2's `d_req` axis are dropped; F2 bins first encounters by `|φ|` (required rotation 100° + `|φ|` for a fixed-direction turn, 100° − `|φ|` for a direction-aware one).
Memory can sit in a hidden cell (`τ_eff = τ/(1 − w_hh)`) **or in a motor cell's own self-coupling** (*toy*: a 0-hidden circuit with `g = −10`, `w_RR = 0.9`, `w_LL = 0.3` completes reverse → turn → resume in 4–6 s with 1.0 cm wheel margin), so the trained 0-hidden circuit T0 is a dynamical controller, not the τ-only map A0 (see H2).

**1.5 Start poses, episode.** Mixture (`sample_poses_ledge`): approach poses (`approach_fraction = 0.75`): side uniform over the four edges; distance `D ~ U[0.3, 0.6]` m of the centre from that edge (geometric onset at 1–3.5 s, so ≥ 8 s of rollout remain); lateral offset `s ~ U[−0.4, 0.4]` (so a 45° approach cannot reach the adjacent edge first: `(D − 0.1) tan 45° + 0.4 ≤ 0.9`); `φ ~ U[−45°, 45°]`. Random poses (0.25; rev. 1 called them "free"): uniform interior with 0.3 m margin, uniform heading; they feed the cruise metrics through the quiet mask and count for falls only. Episode 12 s, **`dt = 0.025`** (the smoothstep ramp is 1 cm = 0.05 s at cruise: two Heun steps; the build-day check against `dt = 0.0125` found `dt = 0.025` not converged, so every ledge run uses `dt = 0.0125`; see "Day-1 calibration" below), `n_save = 241`.

**1.6 Code changes (reflex 1 stays bit-identical; its configs re-run unchanged).**
```
robot.py       RobotParams(+cliff_sensors, cliff_len); body_points, wheel_points; proximity_readings (today's body; shape (0,) for sensor_angles=());
               cliff_readings(state, arena, p); sensor_readings = concat; wheel_margin(state, arena, p); n_sensors
closed_loop.py make_rollout: assert len(ctrl.sens_idx) == robot.n_sensors; save the "hidden" trace (ctrl.hidden_idx);
               make_stateful_policy_rollout(policy, n_state, arena, robot, sim) with policy(s, h) -> (m, dh/dt): extra ODE states, same solver (D1)
baselines.py   cliff_memoryless_policy(k_r, k_t) (D0); cliff_timer_policy(T_rev, T_turn, T_h=3, kappa=100, slope=50) (D1: two states, direction latch, 3.1)
controller.py  ControllerConfig += clip_params: bool = False (-> OptCompiler.compile(do_clipping=...)), w_range: tuple = (-10, 10): recurrent couplings get
               their own EdgeType R with AnalogAttr(w_range) (Ark clips each trainable to its own attribute range: verified in opt_compiler); build_controller(cfg,
               n_sensors, sens_names=("cliffL", "cliffR")); CompiledController.hidden_idx. Defaults reproduce today's compile; no new init strings
tasks.py       LedgeTask (fields of 4), LEDGE_METRIC_NAMES, sample_poses_ledge, ledge_signals, gate_scan + episodes (lax.scan), ledge_loss_terms, ledge_loss,
               ledge_metrics; dispatch: sample_poses(task, key, n, arena), loss_fn(task), metrics_fn(task), metric_names(task)
config.py      RobotCfg(sensor_angles, cliff_sensors, cliff_len), HandCfg(kind: a0|a0w|a1|d0|d1, g0, kt0, w_hh, G, A, B, w_LL, w_RR, k_r, k_t, T_rev, T_turn),
               CtrlCfg(+clip_params=False, w_range=(-10, 10)), RunConfig(+task_name="wall_avoid"|"ledge", robot, hand, ledge: LedgeTask); ctrl.init="hand" =
               inject methods.hand_params(names, cfg.hand) by parameter name before training (eval-only with train.steps=0; warm start otherwise);
               method += digital_cliff_memoryless, digital_cliff_timer; _from_dict/_coerce turn JSON lists into tuples (frozen dataclasses are hashed)
methods.py     build_analog passes n_sensors, sens_names, clip_params, w_range; hand_params(names, hand); train/eval fns take loss_fn/metrics_fn(task);
               make_policy_eval_fn(cfg, arena, robot, policy, n_state=0) replaces the turn-away-only fn
experiment.py  Arena/RobotParams/task from cfg; _cache_key += (task_name, cfg.robot, cfg.ledge, clip_params, w_range) (workers pack several cells into one
               process); the trajectory plot's hand baseline dispatched by task_name (turn-away on the table would run on the cliff readings); failure=
seeds.py       LEDGE_EVAL_* (chips 5e6+i, noise 6e6+1000i+j, poses PRNGKey(20261210)), LEDGE_VAL_* (7e6, 8e6, PRNGKey(20261120)); training_batch ->
               tasks.sample_poses(task) with the wall task's key consumption unchanged (same split/uniform calls)
evalset.py     make_eval_set(..., task); JSON gains "task"; standard_sets += ledge_v1 (32 x 64), ledge_val_v1 (16 x 16)
summary.py     summarize_run(metrics, n_distinct, failure="collided"|"fell"); encounter_summary (ratio estimator, chip/pose cluster SE); paired deltas generalised
sweep.py       COST factors for dt and hidden cells; cell += task_name, robot, ledge, clip_params, w_range; CONFIG_COLUMNS += task_name, ctrl.n_hidden, hand.*
plotting/video table edges hatched, cliff spots coloured by reading, fall marker, trace strip with cliff + hidden channels; rays only for proximity sensors
scripts/       ledge_calibrate.py (day-1 JAX measurements and pricing), analyze_ledge.py (clone of analyze_phase3.py); configs/ledge_base.json (clip_params true,
               w_range (-5, 5), dt 0.025, task_name ledge), configs/sweeps/ledge_{A,B,val,C}.json
tests/test_ledge.py  (1) sensor_readings with cliff_sensors=() bit-equal to today's; (2) cliff reading 0.5 on the edge, exactly 0 at d ≥ l_c/2, gradient finite;
               (3) wheel_margin < 0 iff a wheel crosses (head-on, 45°); (4) sampler bounds, |φ| ≤ 45°, 75/25 split, approach onsets ≤ 3.5 s; (5) loss ranks timer <
               park < edge-follow < brief fall < fall on synthetic trajectories (4.2 table); (6) episode outcomes on synthetic (μ_w, v, ω, θ) series incl. an
               over-rotating one; (7) loss and gradients finite with n_hidden=1, non-zero w.r.t. w[hidden0->hidden0], |w| clipped to 5 in make_args; (8) ledge eval
               sets committed and regenerable; (9) _cache_key and sweep cell differ for configs differing only in robot.cliff_sensors or ctrl.w_range;
               (10) reflex-1 regression: history.csv of a 3-step seed-0 wall_avoid run equals the reference recorded before the change (wall_avoid_v1 sha is already
               covered by test_infra); (11) tiny run_experiment end to end for task_name="ledge" with analog, digital_cliff_memoryless, digital_cliff_timer
```

As built: there is no `configs/ledge_base.json` and no `ledge_val.json`; every ledge sweep uses `configs/wall_avoid_base.json` with these values as overrides.

#### 2. Circuit

**2.1 Equations (as compiled today; `closed_loop.drift` divides by `sim.tau`).** `τ ẋ_i = −x_i + mm_i (z_i + Σ_j g_ij s_j + Σ_k w_ik tanh x_k)`, inputs `s = (c_L, c_R)`, motor cells L, R, hidden cells `hidden{i}` (`n_hidden` already supported): `(2 + n_hidden)(5 + n_hidden)` parameters, 10 today, 18 with one hidden cell. Ark's mismatch draws every `g`, `w` and cell `mm` independently as `N(nominal, rstd·|nominal|)` per chip, so an effective self-coupling is a **two-draw** product `w_eff = w_hh (1 + r ξ_g)(1 + r ξ_mm)`, relative std `√2 r`.
Ledge task: `clip_params = True` (straight-through clip of every trainable to its attribute range inside `make_args`), `g`, `z` in `±10`, **recurrent `w` in `±5`** (`w_range`): with three cells the quiet-state Jacobian `(−I + W)/τ` has `‖·‖∞ ≤ (1 + 15)/0.2 = 80/s`, `dt·λ ≤ 2.0` at `dt = 0.025` = Heun's real-axis stability limit (0.75 for the hand designs); four cells (T2) exceed it, so T2 runs at `dt = 0.0125`; the NaN guard stays and `dt = 0.0125` is the fallback if any run dies with `|w| > 4`. Reflex-1 runs stay as reported (unclipped, `±10`, `dt 0.05`).

**2.2 Hand analog designs (`ctrl.init = "hand"`, `train.steps = 0`; parameters by name via `hand_params`).** All share the fast stop `g = [[−g0 + kt0, −g0 − kt0], [−g0 − kt0, −g0 + kt0]]` (rows motorL/R, columns `c_L/c_R`; `x_L → −g0 a + kt0 d`, `x_R → −g0 a − kt0 d`, `a = c_L + c_R`, `d = c_L − c_R`), `g0 = 10` unless gridded, `z = 0` everywhere (a negative hidden bias drives the motors at rest).
*A0 (τ-only map, `n_hidden = 0`, `w = 0`)*: reverse on any cliff, turn away from the firing side; memory = the motor cells' `τ`. *Toy*: parks head-on (`v → 0` at `μ_w ≈ 4 cm`), edge-follows obliquely.
*A0w (motor-cell latch, `n_hidden = 0`)*: A0 plus `w_LL`, `w_RR` self-couplings; the right motor cell is the timer and its own output is the reversed wheel. *Toy* (`w_RR 0.9`, `w_LL 0.3`): recovers head-on and on one oblique side in 4–6 s, 1.0 cm wheel margin. Cheap (eval-only) and it answers "why a hidden cell at all" with data.
*A1 (A0 + latch, `n_hidden = 1`)*: the hand analog timer, a strict superset of A0 so the comparison isolates what the memory adds:
```
τ ḣ   = −h   + mm_h ( G (c_L + c_R) + w_hh tanh h )                 cliff pumps the latch, w_hh holds it
τ ẋ_L = −x_L + mm_L ( −g0 a + kt0 d − B tanh h )                    direct coupling = fast stop (lag 0.2 cm); B = weak reverse drive
τ ẋ_R = −x_R + mm_R ( −g0 a − kt0 d − A tanh h ),  A > B            A = strong reverse drive; fixed CW turn (right wheel reversed longest)
```
Phases through two tanh thresholds: **reverse** while both `−g0 a − A tanh h` and `−g0 a − B tanh h` are below −0.805 (the direct term while the reading lasts, then the latch while `tanh h > 0.805/B`); **turn** while `0.805/A < tanh h < 0.805/B` (right wheel reversed, left forward: `|ω|` up to 0.99 rad/s at `A/B = 3.75`, *toy*; `m_R = −1` and `m_L = 0` never coincide); **resume** once `(A − B) tanh h < 0.16` (`|ω| < 0.3`). Small-`h` regime: `τ_eff = τ/(1 − mm_h w_hh)`, `T(h_a → h_b) = τ_eff ln(h_a/h_b)`; above `h ≈ 0.3` tanh saturation shortens every phase (rev. 1's 2.7 s turn was wrong: 1.6 s measured). The fast stop also starves the pump: `h_peak ≈ 0.7` at `G = 4`, 1.2–1.4 at `G = 8` (*toy*; 4.5 without the direct couplings, where the robot kept creeping over the void).
**Default `(w_hh, G, A, B) = (0.85, 4, 5, 1.3)`** (`A ≤ 5` fits `w_range`): *toy* at `DC 0.04`: `T_rev` 0.9–1.6 s, `T_turn` 2.0–3.1 s, max `|ω|` 1.0 rad/s, rotation 138° / 171° / 222° at `φ = −45° / 0 / +45°`, resume 4.2–5.9 s after onset, min wheel margin 1.7–2.8 cm, recovered at all three angles; `G = 8` over-rotates to ≈ 280° on the long-way side.
The one-state timer turns in a fixed direction, so the long-way side needs `100° + |φ|` and the short-way side tolerates at most `260° − |φ|`: the safe rotation band is ≈ 145°–215°, and the rotation is strongly `w_hh`-dependent (*toy*, `A 6, B 1.6`: 0.79 → 107–186°, 0.85 → 144–232°, 0.91 → ≈ 220–240° at every `φ`, over-rotating back toward the edge). A direction-aware analog timer needs a second hidden cell (sign latch): that is what T2 may learn; it is not hand-designed.
Why `w_hh`: with `w_hh = 0` the longest phase is `τ ln(h_peak/h₁) ≤ 0.7 s`, far below `T_req`; on uniform-τ hardware the timer must stretch its pole, which is the fragile mechanism of 2.3.
Grids, selected on `ledge_val_v1` (rule: max per-encounter success, then fewest falls, then **heading change in 145°–215° on the first encounter**, then smallest `w_hh`): A0 `g0 ∈ {4, 10} × kt0 ∈ {0, 1, 2, 4}` (8); A0w `w_RR ∈ {0.9, 0.95, 0.98} × w_LL ∈ {0, 0.3}` (6); A1 `w_hh ∈ {0.8, 0.85, 0.9} × G ∈ {4, 8} × (A, B) ∈ {(5, 1.3), (5, 1.6)}` (12).

**2.3 Pre-registered mismatch and noise predictions for A1 (`w_hh = 0.85`).** Timing sensitivity `d ln T / d ln w_eff = w/(1 − w) = 5.7`, so phase durations have relative std ≈ `5.7 · √2 r` = 40 % at `r = 0.05`. Per-chip fractions (10⁶ two-draw samples):

| r | 0.05 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|
| latched forever, `w_eff > 1` (crawls or spins; `stalled_rollout`, `latched`) | 0.8 % | 11 % | 26 % | 31 % |
| over-rotates, `w_eff > 0.90` (≈ 220–240°; fails on the short-way side) | 20 % | 33 % | 39 % | 41 % |
| under-rotates, `w_eff < 0.75` (< 100° on the long-way side) | 4 % | 21 % | 36 % | 43 % |

So A1 is already imperfect at the 5 % "baseline" cell (*toy* prediction: success 0.8–0.9); **its Stage A ideal and 5 % values on `ledge_v1` are the H3 reference, not 1.0**. Chips with weak `A_eff` reverse the right wheel less (rotation ↓, *toy*: `A 5.4 / B 1.44` still recovers); the fast stop no longer depends on `B`. Noise: the hidden state is an OU process with stationary std `σ √(τ_eff/2)` = 0.82 σ, amplified `1/√(1 − w_hh)` over a motor cell; at `σ = 0.2` that is 0.16 against the reverse threshold `h₁ = atanh(0.805/1.3) = 0.72` (a 4-σ excursion that must also persist ≈ 0.1 s): **probably null**; at `σ = 0.5` (0.41) spontaneous reversals (`false_triggers`) are predicted. Prediction for training under mismatch: it backs away from the pole (lower `w_hh`, over-driven `A`, or a motor-cell/hidden-cell split of the memory); the ideally trained circuit degrades like A1.

#### 3. Hypotheses and baselines

Per-encounter outcome (4.3): success = recovered / (recovered + fell + stalled + wrong_heading) over first encounters of approach poses; fall rate over all rollouts. All on `ledge_v1`; every hand design is selected on `ledge_val_v1` only.

| arm | controller | memory | hardware |
|---|---|---|---|
| D0 | digital memoryless `m = tanh([−k_r a + k_t d, −k_r a − k_t d])`; grid `k_r ∈ {2, 4, 8} × k_t ∈ {0, 1, 4}` (9) | none | ideal, hardware-independent |
| D1 | digital timer, **direction-aware**: `ḣ = κ a (1 − h) − h/T_h`, `ṡ = κ a (1 − h)(tanh(20 d) − s)` (sign latched at pulse start; head-on → CW), `κ = 100/s`, `T_h = 3 s`; `m = (−1, −1)` while `h > h_a`, turn away from the firing side `(−1/3, −1)` or `(−1, −1/3)` while `h_b < h ≤ h_a`, `(0, 0)` below (sigmoids of slope 50); `h_a = e^{−T_rev/T_h}`, `h_b = e^{−(T_rev + T_turn)/T_h}`; grid `T_rev ∈ {0.6, 1.0} × T_turn ∈ {1.2, 1.6, 2.0}` (6). *Toy* `(1.0, 1.6)`: 113° at every `φ`, recovered, 1.3–1.4 loss | two ideal states | ideal ("microcontroller") |
| A0 / A0w / A1 | hand analog designs of 2.2 | motor `τ` / motor self-coupling / hidden latch | circuit, mismatch + noise |
| T0 / T1 / (T2) | trained from random init (`init_scale 0.1`), `n_hidden ∈ {0, 1, 2}`; T2 optional, cut first | learned | trained in the evaluation cell (c) |
| T1w | T1 warm-started from the selected A1 | learned | trained in cell |
| (d) | T1 trained at mismatch 0, noise 0, evaluated per cell via `params_from` | learned | eval only |

* **H1 (task validity).** Best D0 has success ≤ 0.5 **or** fall rate ≥ 20 % while best D1 has success ≥ 0.9 and falls ≤ 2 %. (*Toy*: D0 parks (`k_t = 0`) or edge-follows at 5 mm with heading 87° (`k_t > 0`); D1 recovers at 0/±45°.)
* **H2 (the trained dynamical circuit learns the memory).** T1 (5 seeds) reaches success ≥ 0.9, falls ≤ 2 %, quiet speed 0.19–0.21 m/s, quiet `|ω| ≤ 0.1 rad/s` on ≥ 4 of 5 seeds, where the best D0 and A0 fail (H1 and Stage A). T0 (5 seeds) is reported on the same criteria with its memory mechanism read off `params.npz` (`w_LL`, `w_RR` → per-cell `τ_eff`; `|w|` at the clip; `d_τ` of the trained circuit); prediction: T0 also beats A0 but sits closer to the pole (`w ≈ 0.95`) with a smaller wheel margin, and T1 beats T0 on falls, min wheel clearance and seed-to-seed spread. If T0 matches T1 the hidden-cell claim is dropped and the result is "recurrence is the memory, wherever it sits". Rev. 1's H2a/H2b (`DC`-dependent crossover) are withdrawn (1.4).
* **H3 (the hand analog timer breaks under hardware non-idealities, the Shem-trained circuit holds).** Stated as a slope: failure(A1) rises monotonically with rstd from its Stage A reference while failure(T1 trained in cell) stays flat, and in the pre-named cells **(rstd 0.3, noise 0)** and **(rstd 0.3, noise 0.5)** failure(A1) − failure(T1(c)) exceeds the sum of their error bars (std over 3 seeds for T1; 95 % cluster CI for A1); (d) quantifies how much comes from training under mismatch (Phase 3 style).
Quantitative predictions: the per-chip latch / over- / under-rotation fractions of 2.3 (F4), false triggers at `σ = 0.5` only, A0w breaking the same way as A1 (its pole is in a motor cell). Honest caveat: the toy says A1's fixed-direction rotation already fails some chips at 5 %, so part of the contrast is trivial; the slope and the (d) arm are what carry the claim. If T1(c) degrades as fast as A1, that is the result.

#### 4. Loss and metrics

**4.1 Signals per saved step** (`ledge_signals`): `μ_w` (wheel margin), `v, ω = body_velocity(motor)`, `c = c_L + c_R`, onset indicator `g = sigmoid((0.10 − μ_w)/0.01)`, **geometric peak-hold gate** `h_{k+1} = max(h_k e^{−Δt/T_g}, g_k)` (`lax.scan`, `T_g = 1.5 s`), `q = exp(−h/h0)`, `h0 = 0.05`: every encounter opens the same free-turn window, held while `μ_w < 0.10` and lasting `T_g ln(1/0.035) = 5.0 s` after the robot leaves the onset band, independent of how fast or slowly the controller reacted (rev. 1 gated on the leaky integral of `c`, whose window scaled with the pulse area: 5.7 s for a slow stop, 0 s for the ideal pivot, whose whole turn was then penalised 0.94).

**4.2 Loss (`ledge_loss`; means over the 241 saved points; `LedgeTask` defaults in brackets).**
```
L = w_cruise · (v − v_c)²                                                                   [100, 0.20]  UNGATED (Phase 2: gating cruise reopened the slow loophole)
  + w_turn · q · ω²                                                                         [5]          free for the geometric window, penalised otherwise
  + w_fall · relu(m_f − max(μ_w, −D_cap))² + w_bl · exp(−(max(μ_w, −l_bl) − m_f)/l_bl)        [100, 0.02, 0.5; 2, 0.05] capped hinge + ledge barrier: pre-fall gradient
  + w_latch · cummax_t sigmoid(−μ_w / l_f)                                                   [20, 0.005]  LATCHED fall indicator: the primary fall price
```
Why the latch: with drive-through physics a late reaction that puts a wheel 1.5 cm over the edge for 0.4 s and backs out cost 0.36 under the hinge + barrier alone (less than the correct manoeuvre's cruise cost), so the optimiser had no reason to keep a lag margin; `cummax` makes any fall cost `≥ 20 · (remaining time)/12` (13 for a fall at 4 s) whatever its depth or duration, its gradient lands on the deepest point, and below the edge it doubles as a smooth closest-approach penalty (`μ_w = 1.4 cm` for the rest of the rollout costs 0.7). The barrier weight drops 5 → 2 so the 1–2 s the correct reflex legitimately spends within 5 cm of the edge is not its dominant cost. No wall terms (table). *Toy* pricing (12 s, start 0.5 m from the edge; the JAX values are in `docs/results/ledge_calibration.md`, section 2):

| behaviour | A1 hand default (0/±45°) | D1 | straight reverse, no turn (`A = B`) | park at the edge (A0, D0 `k_t = 0`) | edge-follow at 5 mm (D0 `k_t > 0`) | brief 1.5 cm fall + reverse | fall at 4 s, drive on | slow circle `ω 0.3`, no edge |
|---|---|---|---|---|---|---|---|---|
| loss | **1.2–2.0** (cruise 0.8–1.4, barrier 0.3–0.5, latch ≤ 0.4) | **1.3–1.4** | 4.2–4.3 | 4.1–4.3 | 6.1–6.2 (latch 3.9) | 13.6 | 36.8 | 0.45 |

The slow circle is cheap only if it never meets an edge; from approach poses (`D ≤ 0.6`, radius 0.67 m) it meets one on at least the side it turns towards, so it cannot replace the reflex and costs 0.45 more than driving straight between encounters.
**Pre-registered gate (day 1, JAX): the best hand manoeuvre must be ≥ 1.5× cheaper than every degenerate row (2.0× measured for the worst case, A1 head-on vs park) before any training run; otherwise re-weight on the val set first.**
Loss tier (B5, val set, 150 steps, 2 seeds): no gate (`T_g → 0`), `T_g = 2.5`, `w_turn ∈ {1, 10}`, `w_latch = 0` (hinge + barrier only: the brief-fall loophole on purpose), `w_bl = 5`. Gradient notes: smoothstep slope ≤ 150/m and zero outside the ramp (the `μ_w` terms carry the gradient there); `min` over wheels and `max` in the peak-hold are kinks like `wall_distance`; barrier capped at `μ_w = −l_bl`; a self-coupling near 1 propagates gradients over seconds (global-norm clip 10, watch `history.csv`); the bifurcation at `w_eff = 1` is a cliff in the ideal loss that mismatch sampling smooths over, worth a figure if observed.

**4.3 Metrics (`ledge_metrics`, per rollout, pre-failure mask unless stated; 18 scalars).**
```
fell, t_fall, min_wheel_clearance = min_t μ_w
episodes (lax.scan): onset when μ_w < 0.10 (geometric); reaction = first v < 0.15 or |ω| > 0.3 after onset; resume = first time after the reaction with v ≥ 0.15 and
    |ω| ≤ 0.3 held for 0.5 s. Outcome within 8 s of onset: recovered (no fall before resume; at resume heading ≥ 100° from the outward normal of the side actually
    hit and μ_w > 0.02; no new onset within 2 s after resume), fell, stalled (no resume: park, dither, latched spin), wrong_heading (resumed pointing < 100°: edge-
    following, under- or over-rotation, straight back-and-forth); cut (rollout ends first) reported as cut_fraction and excluded; a new onset needs μ_w > 0.15 first
    n_encounters, n_recovered, n_fell, n_stalled, n_wrong_heading, n_reentries (μ_w crossings of 0.10 inside an episode: dithering)
    [built Oct 24 as `n_onsets` with the hysteresis rule of the next line, so dithering inside the 0.10–0.15 band counts once; an encounter whose re-onset window does not fit in the rollout is cut; see the results section]
first encounter: outcome, recovery_time, heading_change = ∫ ω dt onset→resume (unwrapped, signed; under-rotation < 90°, over-rotation > 220°), reverse_dist = ∫ relu(−v) dt,
    approach_angle (heading vs the normal of the side hit, deg; binned for F2), t_detect − t_onset (first c > 0.3; negative = early trigger)
edge_follow_fraction (μ_w < 0.02 and v > 0.1), stall_fraction (|v| < 0.02)
quiet := q > 0.5 and μ_w > 0.25: quiet_speed, quiet_turn_rate; false_triggers (v < −0.01 for ≥ 0.2 s while quiet)
stalled_rollout (not fell and mean v over the last 4 s < 0.1); latched := stalled_rollout and |tanh h_hidden| > 0.5 at t_end (analog, n_hidden ≥ 1)
```
Summaries (`summary.py`): `fall_rate` and `failure_rate` with a Wilson interval on `n_distinct` and the larger of per-chip / per-pose cluster SE (as `collision_rate`); per-encounter success as a ratio estimator with chip- and pose-cluster SE (`encounter_summary`); paired deltas between arms on identical (chip, pose) cells; seeds as mean ± std with per-seed counts.
Headline: **per-encounter success and fall rate together** (fall rate alone scores "park forever" as a success; success alone would score a straight back-and-forth as recovered without the heading test). *Toy* check of the criterion: D1 head-on resumes at `μ_w = 0.05` heading 113° (recovered, so no `μ_w ≥ 0.15` test at resume); A1 `w_hh 0.91` passes 100° and keeps rotating to 75° (wrong_heading, which a "heading ≥ 100° at any moment" test missed); D0 `k_t > 0` resumes at 87° (wrong_heading); A0 and `A = B` never resume or resume at 0° (stalled / wrong_heading).

#### 5. Training and evaluation protocol

**5.1 Evaluation sets** (new seed families, disjoint from training `< 900 000` and from the wall-avoid sets): `ledge_v1` = 32 chips (`5 000 000 + i`) × 64 poses (48 approach + 16 random, interleaved, `PRNGKey(20261210)`; noise `6 000 000 + 1000 i + j`) = 2048 rollouts, 48 first encounters per chip; 64 poses because approach geometry drives this task and the digital baselines are hardware-independent (`n_distinct = 64`: Wilson upper bound 5.6 % for 0 falls). `ledge_val_v1` = 16 × 16 (12 + 4, `PRNGKey(20261120)`, chips `7e6`, noise `8e6`) for every selection and loss-weight decision. Training batches: same mixture via `training_batch(seed, step, batch, arena, task)` with `fold_in(seed, step)`.

**5.2 Optimiser.** Adam lr 0.05, batch 32, 300 steps, global-norm clip 10, trainables clipped (`±10`, recurrent `±5`); duration 12 s, `dt 0.025`, `n_save 241`; seeds: 5 for T0 and T1, 3 elsewhere. Hardware for Stage B: 5 % mismatch, no noise.

**5.3 Stages, grid, runtime.** Cost model: reflex-1 `sweep.COST` (ODE 0.05 s/step, SDE 0.4 s/step at batch 32, eval of 2048 rollouts 4 s / 15 s, compile 10 s) × 2 (`dt 0.025`) × 1.3 (hidden cell, four body points, scan metrics) → **ODE 0.13 s/step, SDE 1.0 s/step, eval 10 s / 40 s, compile 15 s**; a 300-step run ≈ 75 s (ODE) / ≈ 400 s (SDE); eval-only ≈ 25 s; a digital run ≈ 5 s; a val-set run (256 rollouts) ≈ 5 s. Measured Phase 3 costs with 4 pinned workers were about half the model (re-measured on the first build day: 0.17 s per ODE step at `dt 0.0125`, see the calibration section below).

| stage | content | runs | serial | wall (4 workers) |
|---|---|---|---|---|
| **A** task validity + hand designs (no training), Nov 19–20 | D0 9, D1 6, A0 8, A0w 6, A1 12 on `ledge_val_v1` (41 ideal; A0w/A1 also at 5 %: 18); the selected design per family on `ledge_v1` at ideal and 5 % (10) | 41 + 18 + 10 | ≈ 10 min | ≈ 3 min |
| **B** training, Nov 21–24 | B1 T0 × 5, B2 T1 × 5, B3 T1w × 3, B4 T1 600 steps × 2 (= 4 run-equivalents); B5 loss tier 6 variants × 2 seeds × 150 steps on the val set; B6 T2 × 3 at `dt 0.0125` (optional) | 15 (19 run-equivalents) + 12 + 3 | ≈ 40 min | ≈ 10 min |
| **C** robustness, Nov 27–Dec 1 | cells: rstd {0, 0.05, 0.1, 0.2, 0.3, 0.5} × noise 0 (6 ODE) + rstd {0, 0.05, 0.3} × noise {0.2, 0.5} (6 SDE) = 12. C1 A1, A0w, A0 eval-only × 12 (36); C2 D0/D1 once (2); C3 T1 trained in cell × 3 seeds (36: 18 ODE × 75 s + 18 SDE × 400 s = 2.4 h); C4 (d) = C3's rstd-0 seeds evaluated in the 11 other cells (33 eval-only) | 36 + 2 + 36 + 33 | ≈ 3.2 h (SDE 2.0 h) | ≈ 50 min |
| **C5/C6** optional, Dec 2–3 | T0 trained in cell × 3 seeds (+2.4 h); T2 likewise at `dt 0.0125` (+4.8 h) | 36 (+36) | 2.4 h each | 40 min each |

Core A + B + C ≈ 4 h serial ≈ 1.1 h wall: compute is not the constraint, engineering days are (section 7). If the measured SDE step exceeds 0.6 s, train the noisy C3 cells for 150 steps warm-started from the same-rstd noise-0 run before cutting cells. H1 is decided in Stage A, H2 in B, H3 in C. Stage A has no geometry rule any more (`DC` fixed, 1.4); if H1 fails on the current body the remaining knobs are `l_c` 0.01 → 0.005 (with `dt 0.0125`) and controller `τ` 0.2 → 0.1, in that order, each a re-run of Stage A.

#### 6. Planned figures and tables for WR4 (as of Oct 24)

* **F1 task and mechanism.** Table arena with the cliff spots; one approach each for D0 (park and edge-follow variants), D1, A1, T0, T1; trace strip `c_L, c_R`, hidden `h`, motor states, `v`, `ω`: the reverse → turn → resume sequence visible in the hidden cell, and where T0 keeps it (a trace-plot helper `plot_traces` was planned here and not built; `video.py` with hatched edges, sensor dots, fall marker).
* **F2 required rotation.** Per-encounter success and fall rate vs `|φ|` bin (0–15°, 15–30°, 30–45°) for D0, D1, A0, A0w, A1, T0, T1 (Stage A + B), split by long-way / short-way side for the fixed-direction designs. The figure that shows what a one-state timer cannot do and what the trained circuit learned.
* **F3 robustness.** Failure (fell + stalled + wrong_heading), fall rate, stall fraction, quiet speed, false-trigger rate vs mismatch (panels: noise 0 / 0.2 / 0.5) for D1, A0, A0w, A1, T1 (c), T1 (d); error bars = std over 3 seeds or 95 % cluster CI (`plot_sweep`).
* **F4 (optional) latch prediction.** Observed per-chip stall / over-rotation / under-rotation fractions vs the predicted `w_eff` fractions of 2.3 for A1; histogram of trained `w_hh` (T1) and `w_LL, w_RR` (T0) across seeds vs the hand values.
* **T1** per-arm metric table (fall %, success, recovery time, reverse distance, heading change, edge-follow fraction, quiet speed, quiet `|ω|`, false triggers) with CIs; **T2** what did not work (loss tier, hand designs that park / crawl / fall / over-rotate), Phase 2 format.

#### 7. Build order and risks (schedule as written on Oct 24)

The calendar dates in this section are the schedule written on Oct 24 and were not used: the build and Stages A-C were completed on Oct 24 and the follow-ups on Oct 31 (sections below).

| date | work (tests and `pytest -q` before every commit) |
|---|---|
| Sat Nov 14 | `robot.py` (body/wheel points, cliff readings, `wheel_margin`, concat); `tasks.py`: `LedgeTask`, pose sampler, signals, gate scan, loss; tests 1–5 (synthetic trajectories) |
| Sun Nov 15 | episodes and metrics (`lax.scan`), `summary.py` (failure column, `encounter_summary`); test 6; `baselines.py` (D0, D1), `closed_loop.make_stateful_policy_rollout` |
| Mon Nov 16 | `controller.py` (`sens_names`, `clip_params`, `w_range`/edge type R, `hidden_idx`), `hand_params`, `init="hand"`; config / methods / experiment / seeds / evalset / sweep plumbing (`task_name` dispatch, tuple coercion, cache keys, `COST`); reflex-1 regression reference recorded first; tests 7, 9, 10 |
| Tue Nov 17 | commit `ledge_v1`, `ledge_val_v1`; tests 8, 11; **end-to-end ledge test green; push**; `plot_traces`, video changes (F1) if time |
| Wed Nov 18 | `scripts/ledge_calibrate.py` in JAX: stop lag, `t_τ`, A1/A0w phase durations and heading change, the 4.2 pricing table and its 1.5× gate, `dt 0.025` vs `0.0125`, per-step costs → PLAN.md entry, `COST` update; slack day if Nov 17 slipped |
| Thu–Fri Nov 19–20 | Stage A sweeps, hand-design selection, H1 decided; F2 lower curves; PLAN.md entry (negatives included) |
| Sat–Tue Nov 21–24 | Stage B (B1–B4), B5 loss tier, B6 if time; H2 decided; F1 |
| Wed–Thu Nov 25–26 | buffer (Thanksgiving Nov 26): `scripts/analyze_ledge.py`, F1/F2 drafts, PLAN.md |
| Fri Nov 27 – Tue Dec 1 | Stage C (C1–C4), F3, F4 if time; H3 decided |
| Wed–Thu Dec 2–3 | C5 (T0 in cell), then C6 (T2), by remaining time |
| Fri–Sun Dec 4–6 | reruns, T1/T2 tables, figure polish, PLAN.md findings; **results freeze Dec 6** |
| Mon–Tue Dec 7–8 | WR4 write-up (due Thu Dec 10); figure regeneration only |

Cut now (not "by remaining time"): Stage D of rev. 1 (trainable per-cell `τ`, mixed arena, the separate `w_RR` ablation, which A0w now covers for free), the hangover and logistic ablations, the `DC` sweep. Cut order if behind: C6, C5, B6, B5 variants beyond the first three, F4; Stage A/B/C core must finish by Dec 3.

| risk | detection | mitigation / fallback |
|---|---|---|
| toy numbers wrong (lag, `t_τ`, A1 phases, pricing) | day-1 JAX calibration | nothing trained before the 1.5× gate passes; knob order of 5.3 |
| a memoryless map solves the task (H1 fails) | Stage A | `l_c` 0.005, `τ` 0.1; else report as negative |
| parks / dithers / edge-follows | `stall_fraction`, `n_reentries`, `edge_follow_fraction`, wrong_heading | priced by ungated cruise + barrier + latch; all scored as failure |
| brief falls stay cheap | `fell` with small `t_fall − recovery` | latched term (primary), `w_latch = 0` tier shows the loophole |
| memory via gain or an unstable solver | trained `|g|`, `|w|` at the clip; non-finite loss | `±10` / `±5` clips, NaN guard, `dt 0.0125` |
| T1 does not learn (H2) | Stage B | T1w warm start, 600 steps, 15 s duration; report |
| T0 matches T1 (hidden-cell claim falls) | Stage B, C5 | report "recurrence is the memory"; compare margins and spread |
| hand timer robust (H3 fails) | Stage C | slope + (d) arm; report the `|φ|` dependence and the noise axis |
| hand baselines unfairly weak or degenerate | Stage A | documented grids, val-set selection with the heading rule, D1 as the strong reference |
| SDE cost (18 runs × ~7 min) | day-1 `COST` | 150-step warm-started noisy cells; fewer noise levels |
| build surface | Nov 17 end-to-end test | one arena, one sensor model, one fall mode, 18 metrics; Nov 18 is slack |

#### 8. Design choices (defaults adopted on Oct 24)

1. **Body:** two downward cliff sensors at body-frame `(0.04, ±0.08)` (0.9 cm outside the rim, in line with the wheels); wheel-contact fall criterion (no castor). No wide-body option any more.
2. **Arena:** the table (the existing square read as a floor edge) as the only reflex-2 arena: two inputs, reflex 1 off. The mixed arena is cut.
3. **Solver and training settings for reflex 2:** `dt 0.025`, straight-through clipping on (`±10`, recurrent `±5`), hidden cells allowed (`n_hidden` 1–2; T2 at `dt 0.0125`). Reflex-1 results stay as reported (unclipped, `dt 0.05`); the defaults keep them bit-identical.
4. **Success criterion:** recovered = resumed cruising within 8 s of onset, heading ≥ 100° from the edge's outward normal, no fall, no re-onset for 2 s; headline = per-encounter success and fall rate together. Alternative: 90° (counts edge-following at 87° as near-success) or 120° (stricter on the hand timer).
5. **Hand analog timer:** fixed turn direction (one hidden cell) with the val-set grid choosing the rotation band 145°–215°, plus A0w as the no-hidden-cell hand alternative. A direction-aware analog timer is left to training (T2), not hand design.
6. **Scope:** Stage D (trainable per-cell `τ`, mixed arena) dropped from the plan; C5 (T0 in every cell) is the first thing to reinstate (run on Oct 31, see the follow-ups), then T2 (C6).

## Reflex 2: build and first results (Oct 24, evening)

Built the same day as the design (reflex-1 losses bit-identical,
regression test in `tests/test_ledge.py`).
Everything below is on the committed evaluation sets; selection decisions
on `ledge_val_v1` only. Analysis: `scripts/analyze_ledge.py` →
`docs/results/ledge_results.md`; calibration: `scripts/ledge_calibrate.py`
→ `docs/results/ledge_calibration.md`.

### Day-1 calibration (design 4.2 gate and the solver step)

* **`dt 0.025` is not converged for this task** (the design's step). A1
  positions differ by 439 / 31 / 12 mm (head-on / +45° / −45°) between
  `dt 0.025` and `0.0125`, and under the first metric rule the D1 head-on
  outcome flipped between the two; `0.0125` vs `0.00625` agree to
  45 / 5 / 1 mm with identical outcomes (the 45 mm is the head-on case,
  whose reversal timing is a knife edge). Reproduced by
  `scripts/ledge_calibrate.py` section 3 (under the final rule D1 head-on
  is `recovered` at every step size). **Every ledge config, test and the calibration
  use `dt 0.0125`** (`sim.n_save 241`), about 2× the design's cost: one
  hidden cell, batch 32: compile 9 s, **0.17 s per ODE step**, a 300-step
  run ≈ 60 s plus evaluation.
* **`latch_len` 0.005 → 0.003.** At 0.005 the latched fall price charged
  the hand timer 1.4 for a 1.1 cm near miss, so the pre-registered pricing
  gate failed (1.46× < 1.5×). At 0.003 the gate passes: cheapest degenerate
  behaviour (park, 4.06) / most expensive hand manoeuvre over A1 and D1
  (D1 head-on, 2.44; A1's worst is +45° at 1.89)
  = **1.66×**. Pricing table in `ledge_calibration.md`.
* **Metric rule fixed:** D1's head-on recovery resumes at wheel margin
  0.092 m while driving away, which the bare `μ_w < 0.10` re-onset test
  scored `wrong_heading`. The design's own rule ("a new onset needs
  `μ_w > 0.15` first") is now implemented as hysteresis
  (`_onsets_hysteresis`, `onset_rearm 0.15`) for both the re-onset check and
  `n_onsets`. Checked the same evening: with hysteresis alone a robot that
  resumes at 100° on a thin margin, swings back without re-arming and
  drives off the edge 1.5 s later was scored `recovered`; a fall inside
  the 2 s window now undoes the recovery (`wrong_heading`, as the bare
  rule scored it), with a regression test. The retired `reonset_margin`
  knob is gone (older `config.json` files still load). A second check
  found that the 2 s re-onset window of a resume later than 10 s was
  silently truncated by the end of the rollout (a third of the slow A0w
  design's recoveries, a tenth of the trained circuits' under noise); such
  encounters are now **cut** (excluded), as design 4.3 says, with a test.
  **Every ledge sweep was re-run under this final rule** (training is
  deterministic, so parameters are unchanged; only the per-encounter
  classification can differ), and all numbers in this section are from
  that re-run.

### Stage A: H1 supported, hand designs selected (59 eval-only runs, `ledge_val_v1`)

| family | best design (val set) | success | falls | note |
|---|---|---|---|---|
| D0 memoryless, digital | any | **0.00** | 0 (`k_t 0`, parks) / 1.0 (`k_t 4` with `k_r` 2 or 4, turns into the void; `k_r 8` edge-follows) | `k_t 1`: edge-follows at 4–6 mm, heading −21° |
| A0 motor-τ only, analog | any | **0.00** | 0 / 0.94 (`g0 4, kt0 4`) | parks or edge-follows like D0 |
| D1 two-state timer, digital | `T_rev 0.6, T_turn 1.6` | **1.00** | 0 | `T_turn 1.2` under-rotates (0.67) |
| A0w motor self-coupling, no hidden cell | `w_RR 0.95, w_LL 0` | **1.00** (ideal) → 0.74 at 5 % | 0 | `w_RR 0.9`: 1.00 → 0.96 at 5 %; `0.98` parks (latched spin) |
| A1 hidden-cell timer, analog | `w_hh 0.8, G 8, A 5, B 1.3` | **1.00** (ideal) → 0.95 at 5 % | 0 | all 12 designs ≥ 0.92 ideal; `w_hh 0.9` drops to 0.71–0.73 at 5 % (stalls) |

* **H1 holds exactly as predicted:** without memory the robot parks at the
  edge (success 0, stalled 1.0) or edge-follows (`wrong_heading`); both
  timers recover every encounter at every approach angle (0–15°, 15–30°,
  30–45° bins all 1.00).
* **A0w is a real no-hidden-cell hand design** (the design's 2.2 fallback):
  the motor cell's own self-coupling at 0.9–0.95 holds the reversal long
  enough. It is less robust than A1 at 5 % mismatch (0.75–0.96 vs
  0.90–0.97 for the `w_hh` ≤ 0.85 designs, 0.71–0.73 for `w_hh 0.9`) and
  runs 1 cm from the edge (min wheel margin 1.0–1.1 cm vs
  2.2 cm for A1), which is the Stage C question.
* Selected by the pre-registered rule (max success, fewest falls, heading
  change in 145–215°, smallest `w_hh`): D1 (0.6, 1.6), A0w (0.95, 0),
  A1 (0.8, 8, 1.3; heading change −154°). The rule selects on ideal
  hardware; at 5 % the best A1 is `(0.8, 4, 1.6)` at 0.97, within 0.02 of
  the selected one.

### Stage B: H2 NOT supported with the design's loss; the loophole is "brief reversal + slow circling" (negative result)

`ledge_B` (5 % mismatch, 300 steps, `ledge_v1`, 2048 rollouts per run):

| arm | success per seed | falls | quiet speed | quiet \|ω\| (rad/s) |
|---|---|---|---|---|
| T0 (no hidden cell) ×5 | 0.94, 0.00, 0.00, 0.00, 0.89 | 0 | 0.18 | 0.22–0.49 |
| T1 (one hidden cell) ×5 | 0.00, 0.00, 0.00, 0.28, 0.94 | 0 | 0.18 | 0.26–0.40 |
| T1, 600 steps ×2 | 0.00, 0.69 | 0 | 0.18 | 0.22–0.38 |
| T1w (warm start from the selected A1) ×3 | 0.12, 0.00, 0.00 (**from 0.90 at step 0**) | 0 | 0.19 | 0.30–0.45 |
| T2 (two hidden cells) ×3 | 0.90, 0.91, 0.89 | 0 | 0.18 | 0.26–0.31 |

* **No trained circuit falls** (0/2048 everywhere) and every one reacts to
  the cliff sensor (a 0.5 s hard reversal), but 11 of 18
  (8 of the 15 random-init runs and all 3 warm starts)
  runs score `stalled`: after the reversal they never meet the resume
  criterion (`v ≥ 0.15` and `|ω| ≤ 0.3` for 0.5 s) because they drive in
  a permanent 0.3–0.5 rad/s circle (quiet turn rate column). **The warm
  start proves it is the loss, not the optimiser:** from the A1 design
  (success 0.90, training loss 1.76–1.83) Adam descends to 1.26–1.39 and
  success 0–0.12. Loss decomposition on 16 val poses (weighted terms):

  | behaviour | total | cruise | turn (gated) | barrier | latch |
  |---|---|---|---|---|---|
  | A1 hand design, 5 % | 1.87 | **1.35** | 0.00 | 0.47 | 0.04 |
  | D1 digital timer (0.6, 1.6) | 1.78 | **1.34** | 0.00 | 0.43 | 0.01 |
  | T1 seed 0, trained (circles at 0.40 rad/s) | **1.22** | 0.32 | 0.43 | 0.26 | 0.22 |
  | T1 seed 4, trained (success 0.94, 0.26 rad/s) | 1.74 | 0.48 | 0.13 | 0.49 | 0.64 |

  The correct manoeuvre's cost is the **ungated cruise term during its
  own reversal and turn** (`v ≈ 0` for ~4 s of 12 s → 1.35), which the
  design's toy pricing counted but compared only against pure degenerate
  behaviours. The toy table's "slow circle, no edge: 0.45" row assumed a
  circle "cannot replace the reflex"; the optimiser found the combination:
  a 0.5 s reversal (cruise 0.3–0.5) plus a 0.4 rad/s circle whose gated
  turn cost is only 0.4 (the gate is open for 5 s after each encounter).
  Reflex 1's Finding 1 (circling) in a new coat, at a lower turn rate.
* **Mismatch is not the problem:** T1w's step-0 success on `ledge_v1` at
  5 % is 0.90, i.e. the hand design in the circuit is fine; training
  degrades it.
* **Loss tier B5** (val set, 150 steps, seeds 0 and 1 in seed order; `ledge_results.md`):
  `w_latch 0` → falls 0.72 / 1.00 (the latch is the fall price, as
  designed); `w_turn 1` → circling at 0.9–1.1 rad/s that rarely reaches
  an edge (mean min wheel margin 18–26 cm; seed 1 still falls in 5.5 % of
  rollouts); `w_turn 10` → 0.00 / 1.00 (seed 0 creeps at 0.10 m/s, seed 1
  cruises straight at 0.16 rad/s); gate `T_g 2.5` → 0.00 / 0.88; no gate,
  `w_bl 5` → no better than default. 150 steps are too few to separate
  variants (default itself 0.00 / 0.31 / 0.00 over seeds 0–2; seed 2 was
  added as the third stage-1 run for the two-stage tier).
* **Loss tier 2 (`ledge_B5b`, val set, 300 steps, 3 seeds): a stronger
  turn penalty alone does not work.** `w_turn 10` → 0.31 / 1.00 / 0.91
  (seed 0 falls 48 %, its loss never settles: 2.7–4.7); `w_turn` 20, 50,
  100 → **creep on every seed**: 0.05–0.07 m/s, little turning (0.03–0.06
  rad/s; `w_turn 20` seed 1 0.22), loss flat at 3.1
  from step 25, success 0 (stalled). The creep is a local minimum far
  above the hand design's cost at the same weights (A1 costs 1.87 at any
  `w_turn`, its turn being gated), so this is an optimisation failure, not
  a loophole: from a random circuit every speed increase is punished
  (encounters cost barrier and latch, turning away costs `w_turn`) and the
  coordinated reversal is not reachable by gradient.
* **Two-stage training fixes it (`ledge_B5c`, val set, 3 seeds).** Stage 1
  = 150 steps at `w_turn 5` (the circling solutions, every one of which
  already carries a working reversal reflex), stage 2 = 150 more steps
  from the stage-1 parameters at a higher `w_turn` (new flag
  `train.finetune` with `params_from`). The pilot that decided the weight
  replayed stage 1's batches (found and fixed the same evening with
  `train.batch_offset`): `w_turn 20` → 1.00 / 1.00 / 0.88, `w_turn 50` →
  0.92 / 1.00 / 0.00, `w_turn 10` → 0.97 / 0.00 / 0.00, and `w_turn 20`
  was adopted. **Re-run with fresh batches (the numbers of record):**
  `w_turn 10` → 0.45 / 1.00 / 1.00; `w_turn 20` → **0.92 / 1.00 / 0.00**
  (seed 2 keeps circling at 0.35 rad/s); `w_turn 50` → 0.56 / 1.00 / 0.12;
  0 falls everywhere. Circling is the stepping stone to the reflex and the
  turn weight then straightens it on 2 of 3 seeds at either 10 or 20; three
  seeds do not separate the two weights. **Decision (val set only): every
  trained arm is trained in two stages, `w_turn 5 → 20`** (Stage B
  `ledge_B2`: the existing 300-step runs + 150 steps; Stage C likewise).
  The successful two-stage circuits cost about the same as the hand design
  under the stage-2 loss (1.6–1.9 vs 1.87) and recover faster: a 5 cm
  reversal and a 100–160° turn, resume in 2.7–3.4 s (the Stage B2 runs
  below: 2.8–3.6 s) vs 4.8 s for the selected A1 and 3.1 s for D1.

### Stage B, stage 2 (`ledge_B2`: the 300-step runs + 150 steps at `w_turn 20`, `ledge_v1`, 5 % mismatch)

| arm | success per seed | falls | quiet speed | quiet \|ω\| | min wheel margin |
|---|---|---|---|---|---|
| T0 ×5 | 0.86, 0.88, 0.97, 0.89, 0.95 | 0 / 2048 each | 0.19–0.21 | 0.06–0.20 | 1.0–1.1 cm |
| T1 ×5 | 0.90, 0.87, 0.90, 0.87, 0.86 | 0 | 0.19–0.21 | 0.06–0.18 | 0.9–1.2 cm |
| T1w ×3 | 0.90, **0.00**, 0.93 | 0 | 0.16–0.20 | 0.04–0.10 (seed 1: 0.50, still circling) | 1.0 cm (seed 1: 11.5 cm) |
| T2 ×3 | 0.96, 0.89, **0.00** | 0 | 0.16–0.18 | 0.24–0.26 (seed 2: 0.50, still circling) | 1.9–2.4 cm (seed 2: 11.8 cm) |
| A1 hand design at 5 % (Stage A, val set, `w_hh` ≤ 0.85) | 0.90–0.97 | 0 | 0.20 | 0.00 | 1.7–2.8 cm |
| D1 digital timer | 1.00 | 0 | 0.20 | 0.00 | 2.5 cm |

* **H2 as written is not met** (success ≥ 0.9 on ≥ 4 of 5 T1 seeds: 2 of
  5, at exactly 0.90), but the two-stage circuits are **no longer
  degenerate**: 0 falls in 2048 rollouts for all 16 runs, and 14 of 16
  cruise at 0.19–0.21 m/s with quiet \|ω\| ≤ 0.26 after a reversal at the
  edge; T1w seed 1 and T2 seed 2 keep circling (0.50 rad/s, success 0).
  The residual failures of the 14 are `wrong_heading` (0.03–0.14 per
  run): the trained turn stops at 102–160° from the edge, close to the
  100° line, where A1 turns 154° and D1 118°. The loss has no reason to
  turn further; the metric's 100° is the design's choice (item 4 of design
  section 8 listed 90° / 120°).
* **T0 ≈ T1 (the hidden-cell claim falls, as the design allowed):** the
  no-hidden-cell circuit reaches the same success on all 5 seeds
  (0.86–0.97 vs 0.86–0.90);
  "recurrence is the memory, wherever it sits". T2 is not better. The
  read-out of where the memory sits is in `ledge_results.md`, "Trained
  parameters".
* **The trained circuits run 1 cm from the edge** (A1: 2.2 cm; D1: 2.5 cm):
  the latch (3 mm) and barrier (5 cm length) price proximity weakly, so the
  optimiser spends the margin. Stage C (below) tests whether that costs falls
  under mismatch and noise, where A1's advantage is exactly its margin.

### Stage C: robustness (H3), 12 cells, `ledge_v1`, 3 seeds for the trained arms

Sweeps `ledge_C` (hand designs eval-only in every cell, digital references,
T1 stage 1 in the six noise-free cells), `ledge_C2` (stage 2 in every cell;
the noisy cells start from the same-mismatch noise-free stage-1 run, since
an SDE step costs 1.5 s at `dt 0.0125`), `ledge_C4` ((d): the ideal cell's
two-stage circuit evaluated everywhere). Table and figures F3
(`ledge_C_{falls,success,margin,quiet_turn}_vs_mismatch.png`) in
`docs/results/ledge_results.md`. Wall time 29 min on 4 cores.

**Mismatch axis (noise 0), fall rate % / per-encounter success:**

| rstd | 0 | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|---|---|
| (a) digital timer D1 | 0 / 0.96 | same | same | same | same | same |
| (b) hand analog timer A1 | 0 / 0.98 | 0 / 0.90 | 1.7 / 0.73 | 8.2 / 0.59 | 6.2 / 0.43 | 18.9 / 0.28 |
| (b') hand A0w, no hidden cell | 0 / 0.98 | 0 / 0.54 | 0 / 0.48 | 0 / 0.34 | 0 / 0.29 | 12.4 / 0.19 |
| (c) trained in cell, two-stage (3 seeds) | 0 / 0.90 | 0 / 0.89 | 0 / 0.91 | 0 / 0.64 (0.95, 0.96, **0.00**) | 0.9 / 0.69 (0.63, 0.59, 0.86) | 32 / 0.00 |
| (d) trained ideally, evaluated in cell | 0 / 0.90 | 0 / 0.90 | 0 / 0.88 | 3.3 / 0.82 | 7.5 / 0.75 | 30 / 0.46 |

* **Where hand design breaks: at 10 % mismatch.** A1's falls appear at
  rstd 0.1 (1.7 %) and reach 6–8 % at 0.2–0.3; its success halves by 0.3.
  Its failure modes are `stalled` (the latch does not release: `w_hh` or
  `G` drift past the pole) and `fell_first` (a weak reversal); A0w (no
  hidden cell) loses success from 5 % on (stalls) but does not fall until
  0.5, because it never gets going again rather than falling off.
* **Training under mismatch removes the falls through rstd 0.3**: (c) has
  0 / 2048 at 0–0.2 and 0.9 % (0.34–2.25 % per seed) at 0.3, against
  A1's 1.7–8.2 % and (d)'s 3.3–7.5 %: the Phase 3 result (mismatch-aware
  training beats ideal training) holds in a task where the hand design
  cannot win by conservatism. The success difference is smaller because
  the trained circuits' residual failures are `wrong_heading` turns near
  the 100° line (Stage B).
* **H3 at the pre-registered margin: partly.** Cell (0.3, 0): falls
  6.2 ± 6.8 (A1, 95 % per-chip cluster CI; falls concentrate on a few
  chips) vs 0.9 ± 1.2 (T1(c), std over seeds): the difference (5.3) is
  inside the sum of the bars (8.0); at (0.2, 0) it is outside
  (8.2 ± 7.7 vs 0 ± 0). Cell (0.3, 0.5): falls 2.9 ± 1.9 vs 3.4 ± 1.9 (no
  difference); success 0.01 vs 0.32 ± 0.28 (outside, just). The slope
  statement holds for falls through 0.3 (A1 rises from 0.1, T1(c) flat at
  0 through 0.2) and fails at 0.5, where **in-cell training itself
  collapses**: stage 1 at rstd 0.5 circles at 0.69 rad/s with 17.7 % falls
  and stage 2 creeps at 0.06 m/s with 29–39 % falls on every seed; the
  ideally trained circuit (d) still works half the time there (0.46,
  30 % falls) and A1 a quarter (0.28, 18.9 %). One (c) seed at rstd 0.2
  creeps too (0.11 m/s, success 0): the two-stage recipe is not
  seed-proof under strong mismatch.
* **The trained circuits spend the margin**: min wheel margin 1.1–1.6 cm
  against A1's 2.2–2.5 cm at low mismatch. At 0.2–0.3 they still fall
  less than A1, so the margin is not what protects A1; at 0.5 nothing
  helps.

**Noise axis (mismatch 0 / 0.05 / 0.3), success and falls %:**

| noise std | (a) D1 | (b) A1 | (c) trained in cell | (d) trained ideally |
|---|---|---|---|---|
| 0.2 | 0.96 (noise-free by construction) | 0.28 / 0.26 / 0.21, falls 0.05 / 0.1 / 2.5 | 0.83 / 0.84 / 0.75, falls 0 / 0 / 0.9 | 0.83 / 0.83 / 0.71, falls 0 / 0 / 7.8 |
| 0.5 | 0.96 | 0.01 / 0.01 / 0.01, falls 1.1 / 1.4 / 2.9 | 0.52 / 0.52 / 0.32, falls 0 / 0 / 3.4 | 0.21 / 0.21 / 0.18, falls 0 / 0 / 8.4 |

* **Noise breaks the hand analog timer at std 0.2, far earlier than the
  design's toy prediction ("probably null at 0.2").** The failure is not
  spontaneous reversals (`false_reverse_fraction` ≤ 0.1) but `stalled`:
  the motor cells pass the state noise straight to the wheels (quiet
  \|ω\| 0.41 at 0.2, 0.64 at 0.5, against the resume criterion's 0.3),
  so after a correct reversal the robot never "cruises". The trained
  circuits filter it: quiet \|ω\| 0.15–0.20 at noise 0.2 for both (c) and
  (d), i.e. the filtering comes from the trained gains, not from training
  under noise; at 0.5 training under noise matters (0.23–0.26 vs
  0.39–0.41 rad/s, success 0.52 vs 0.21). Caveat: the
  resume criterion makes "success" partly a noise-filtering score; falls
  are the cleaner noise-axis metric, and there A1, (c) and (d) are all
  ≤ 3.4 % at mismatch ≤ 0.3. The digital timer's 0.96 under noise is by
  construction (an ideal microcontroller), not a measurement.

**Negative results worth keeping (Oct 24).** (1) The design's loss priced
the correct manoeuvre above "brief reversal + slow circle"; the toy
pricing missed the combination. (2) A stronger gated turn penalty alone
creates a creep minimum from random init. (3) The warm start from the
hand design does not stay near it. (4) In-cell training fails at 50 %
mismatch and on 1 of 3 seeds at 20 %. (5) `dt 0.025` is not converged.
(6) The hidden-cell claim (T1 > T0) is not supported. (7) Three seeds
do not separate stage-2 turn weights 10 and 20; a stage-2 seed can stay
in the circle (T1w seed 1, T2 seed 2, val `w_turn 20` seed 2).

**Open questions at this point (Oct 24).** The 100° heading
criterion (90° would move most of the trained circuits' `wrong_heading`
into success); the resume criterion under noise; whether
to re-tune the barrier/latch so the trained circuits keep A1's 2 cm
margin (`ledge.w_barrier`, `barrier_len`); C5 (T0 in cell, since T0 ≈ T1)
and a 5-seed repeat of the (0.2, 0) and (0.3, 0) cells for the H3 margin.
The Oct 31 follow-ups below take these up.

## Reflex 2 follow-ups (Oct 31)

The follow-ups below are the items the Stage C section listed as open.
Every ledge sweep was re-run once more (training is deterministic, so only
metrics change) because the per-rollout metrics now also record the
**resume heading and margin** and success at **90° and 120°** thresholds,
so the heading criterion (item 4 of design section 8) can be read off without further
runs. New arms: **five seeds** for T1 (c) and (d) in the six noise-free
cells (the H3 margin at rstd 0.2–0.3 rested on three); **C5, the
no-hidden-cell circuit T0 in every cell** (two-stage, 3 seeds, plus the
ideal-then-evaluated row), since T0 ≈ T1 in Stage B; and a **barrier /
latch tier on the validation set** (`ledge_B5d1` → `ledge_B5d`, two-stage,
3 seeds: `w_barrier 5`, `barrier_len 0.08`, `w_latch 40`,
`latch_len 0.006`) to see whether the trained circuits can be made to keep the hand
design's 2 cm margin. Wall time for everything: 1 h 22 min on 4 cores
(Oct 31); numbers below.
Stage A, stage 1, the Oct 24 three-seed Stage C rows and the earlier tiers
are unchanged by the re-run (the metric logic did not change, only fields
were added).

### Five seeds for T1 in the noise-free cells (`ledge_C2` / `ledge_C4`, seeds 0–4)

| rstd | (c) falls % per seed | (c) success per seed | (d) falls % | (d) success | A1 falls / success |
|---|---|---|---|---|---|
| 0 | 0, 0, 0, 0, 0 | 0.85, 0.90, 0.96, 0.96, **0.00** | 0 | 0.73 | 0 / 0.98 |
| 0.05 | 0 ×5 | 0.90, 0.87, 0.90, 0.87, 0.86 | 0 | 0.77 (seed 4: 0.27) | 0 / 0.90 |
| 0.1 | 0 ×5 | 0.85, 0.96, 0.93, **0.03**, 0.94 | 0 | 0.74 | 1.7 / 0.73 |
| 0.2 | 0 ×5 | 0.95, 0.96, **0.00**, 0.91, 0.93 | 2.0 ± 3.4 (2.1, 7.9, 0, 0, 0) | 0.71 | 8.2 / 0.59 |
| 0.3 | 2.2, 0.0, 0.3, 2.9, 1.4 = **1.4 ± 1.2** | 0.63, 0.59, 0.86, 0.71, 0.11 = 0.58 | 5.4 ± 5.4 (6.8, 14.2, 1.5, 3.2, 1.4) | 0.68 | 6.2 / 0.43 |
| 0.5 | 34 ± 6 | 0.00 | 28 ± 7 | 0.41 | 18.9 / 0.28 |

* **The fall result holds with five seeds:** in-cell training gives 0 falls
  on every seed through rstd 0.2 and 1.4 ± 1.2 % at 0.3, against A1's
  8.2 % / 6.2 % and (d)'s 2.0 % / 5.4 %. The H3 margin test is unchanged:
  (0.2, 0) is outside the bars (8.2 ± 7.7 vs 0 ± 0), (0.3, 0) inside
  (6.2 ± 6.7 vs 1.4 ± 1.2; difference 4.8, bars 8.0).
* **Success is seed-fragile:** one seed in five fails outright in three of
  the six cells (seed 4 at rstd 0, seed 3 at 0.1, seed 2 at 0.2; it stays
  in the circle or creeps), so the five-seed success means (0.73 / 0.88 /
  0.74 / 0.75 / 0.58) are lower than the three-seed ones at rstd 0, 0.1 and
  0.3, higher at 0.2 (the failing seed there was already among the first
  three) and unchanged at 0.05. Falls do not depend on this: a circling
  circuit does not fall.

### C5: the no-hidden-cell circuit T0 in every cell (`ledge_C5*`, 3 seeds)

| cell | (c0) T0 in cell: falls % / success | (d0) T0 ideal, evaluated: falls / success | (c) T1 (3 seeds, Oct 24) |
|---|---|---|---|
| rstd 0 / 0.05 / 0.1, noise 0 | 0 / 0.93, 0 / 0.90, 0 / 0.88 | 0 / 0.93, 0 / 0.76, 0 / 0.75 | 0 / 0.90, 0 / 0.89, 0 / 0.91 |
| rstd 0.2 | **0** / 0.74 (0.93, 0.42, 0.87) | 0 / 0.75 | 0 / 0.64 |
| rstd 0.3 | **0** / 0.29 (0.00, 0.01, 0.85) | 0.4 / 0.67 | 0.9 / 0.69 |
| rstd 0.5 | 23 / 0.03 | 21 / 0.41 | 32 / 0.00 |
| noise 0.2, rstd 0 / 0.05 / 0.3 | 0 / 0.85, 0 / 0.79, 0 / 0.22 | 0 / 0.83, 0 / 0.82, 0.4 / 0.71 | 0 / 0.83, 0 / 0.84, 0.9 / 0.75 |
| noise 0.5, rstd 0 / 0.05 / 0.3 | 0 / 0.58, 0 / 0.45, 0.1 / 0.23 | 0 / 0.29, 0 / 0.28, 0.5 / 0.25 | 0 / 0.51, 0 / 0.51, 3.4 / 0.32 |

* **T0 falls less than T1 everywhere it is trained** (0 falls through
  rstd 0.3 at noise 0, ≤ 0.1 % under noise, against T1's 0.9 % at 0.3 and
  3.4 % at (0.3, 0.5)) and matches T1's success through rstd 0.1 and under
  noise at rstd ≤ 0.05; **but its in-cell success collapses at rstd 0.3 in
  every cell (0.29 at noise 0, 0.22 at 0.2, 0.23 at 0.5)**: the
  stage-1 T0 circuits at rstd ≥ 0.2 circle at 0.4–0.8 rad/s with success 0
  on every seed, and stage 2 straightens only one of three. The ideal T0
  evaluated at 0.3 does better (0.67, 0.4 % falls) than T0 trained there,
  so this is in-cell training difficulty under strong mismatch, not a
  limit of the circuit. For the thesis: the memory can sit in the motor
  cells' self-coupling (10 parameters, no hidden cell) with the same
  robustness through 10 % mismatch and better fall rates; the hidden cell
  buys nothing on falls, nothing on success at 0.2, and +0.3–0.4 on success
  at 0.3 (where two of three T0 seeds stay circling).

### Criterion sensitivity (resume heading 90° / 100° / 120°; `ledge_results.md`)

* **90° changes little**: +0.00 to +0.01 for every controller at rstd
  ≤ 0.05 and for D1 everywhere; +0.01 to +0.08 for the trained circuits at
  rstd 0.3 (T1 (c): +0.08 at noise 0, +0.06 at noise 0.2; T1 (d) +0.02 and
  T0 (d0) +0.03 at (0.3, 0.2)); A1 +0.005 to +0.05. **120° costs the
  timers and the hidden-cell circuits**: D1 0.96 → 0.85, A1 at 5 %
  0.90 → 0.78, T1 (c) at 5 % 0.88 → 0.66; A1 at ideal hardware (0.98) and
  T0 (c0) at 5 % (0.90) are unchanged. The 100° criterion is kept; the 120° column is reported as the "turns well clear" variant.
* **Why the trained circuits' residual encounters fail** (offline from the
  stored resume heading and margin, table in `ledge_results.md`): at rstd
  ≤ 0.2, 90–100 % of their `wrong_heading` encounters resumed at ≥ 100°
  with a healthy margin and then **met the edge again within 2 s**
  (re-onset): they turn 110–140° and drive back into the next edge or the
  same one; the design's label is a misnomer for them. At rstd 0.3 the
  picture changes: T1 (c) seed 0 fails mostly by under-rotation (64 % at
  90–100°) and seed 1 half by re-onset (57 %), which is why 90° gains
  +0.08 there. A1's residual failures at 0.2–0.3 are counted margin-first:
  36–56 % resume within 2 cm of the edge (edge-following; most of those
  also turned less than 100°), a further 16–30 % turn 90–100° with a
  healthy margin, 15–18 % less than 90°. So the Oct 24 sentence "the
  trained turn stops close to the 100° line" was wrong in its explanation
  below 30 % mismatch: the turn is fine, the re-approach is what fails.

### Loss tier 4: barrier and latch on the validation set (`ledge_B5d1` → `ledge_B5d`, two-stage, 3 seeds)

| variant (stage 2 at `w_turn 20`) | success per seed | falls | quiet \|ω\| | min wheel margin (cm) |
|---|---|---|---|---|
| default (`w_barrier 2`, `barrier_len 0.05`, `w_latch 20`, `latch_len 0.003`) | 0.92, 1.00, **0.00** | 0 | 0.23 | 1.1, 2.5, 3.0 |
| `w_barrier 5` | 1.00, 0.88, 1.00 | 0 | 0.21 | 1.4, 2.4, 1.0 |
| `barrier_len 0.08` | **0.99, 1.00, 1.00** | 0 | 0.13 | 1.1, 1.5, 1.1 |
| `w_latch 40` | 0.67, 1.00, 0.00 | 0 | 0.21 | 5.7, 1.2, 11.0 |
| `latch_len 0.006` | 0.00, 0.00, cut | 0 | 0.09 | 8.8, 14.8, 13.5 (creeps at 0.06 m/s) |

* **A barrier does not buy margin** (1.0–2.5 cm whatever the weight or
  length: the optimiser spends it), **but a longer barrier (0.08 m) makes
  stage 2 succeed on all three seeds** (0.99 / 1.00 / 1.00, quiet \|ω\|
  0.13) where the default loses one seed to circling. A stronger latch
  (40) or a longer latch ramp (6 mm) makes things worse (creeping). This
  is a validation-set result on three seeds; adopting `barrier_len 0.08`
  as the default would re-run Stages B and C (≈ 1 h) and changes the
  primary loss; it was not adopted (the default stays 0.05).

**Decisions open on Oct 31, and how they were settled.** (1) The 100° criterion is kept (90° changes little below 30 % mismatch). (2) Falls are reported as the headline on the noise axis. (3) `barrier_len 0.08` (seed-robustness, not margin) was not adopted; the default stays 0.05. (4) The fragile seed (one in five) is reported per seed; selecting the deployed seed on the validation set was tested later (Nov 14 entry "Validation-selected training"). (5) Both T0 (fewer parameters, fewer falls, collapses at 0.3) and T1 (keeps 0.58 success at 0.3) are carried forward as trained circuits.

**Digital comparison (design note, deferred step 5 of the Oct 24 plan;
not a measurement).** The ledge circuit has 10 trainable parameters
without a hidden cell (2 biases, 4 sensor couplings, 4 recurrent
couplings) and 18 with one (3 + 6 + 9). In the loop it needs no converter:
the cliff sensors drive the cells as analog voltages and the cells drive
the motor amplifiers. Phase 4 showed the parameters themselves can be
programmed through 2–6-bit DACs once (wall task: lossless at 6 bits
post hoc, 0 collisions at 2 bits with Shem's digital training); the same few-bit question for the 18 ledge parameters was open at this date (answered on Nov 6, entry "E4 on T2, results": rounding after training needs 6 bits, few-bit training 3 bits). A digital D1 timer
needs two ADC channels (or two comparators, since the cliff readings are
nearly binary), a clock and a two-state machine, and two PWM or DAC
outputs; D0 the same without the state. The comparison that matters for
WR4 is therefore robustness per converter: D1 is immune to mismatch and
noise by construction (hardware independent in these sweeps) at the cost
of four converter channels and a clock, the analog timer needs none and
pays with the Stage C failure curves, and the Shem-trained circuit sits
in between (0 falls through 20 % mismatch, noise filtered at 0.2).

## Reflex 3: bump escape (design, Nov 7)

T3 in the Nov 5 plan (stretch task). The point of the task: the stimulus
is a contact pulse that ends as soon as the robot backs off a few
millimetres, so the action (reverse, pivot, resume) must outlast its
stimulus. (Correction, Nov 14: measured on the hand A1's rollouts on ideal
hardware, a contact pulse lasts 0.12–0.15 s and a cliff-reading pulse
0.11–0.23 s, so the two stimuli are about equally short; the design-time
estimate of a 0.4 s cliff reading and a 10× shorter contact pulse was
wrong.)

**Design.** The arena is the 2 m box with walls (`Arena.wall_distance`).
Two bumpers sit on the body rim at ±20° from the heading, body-frame
points (0.0752, ±0.0274) m for the 0.08 m radius (the front-most point of
the body meets a head-on wall only 0.5 cm before the bumpers do; at ±45°
it would be 2.3 cm). A bumper reads the same smoothstep as a cliff sensor
of its signed distance inside the arena: 0 clear, 0.5 at contact, 1 once
pressed 5 mm in (`robot.bump_readings`, ramp `bump_len` 0.01 m). The wall
is penetrable in the simulator (no contact model, as the ledge has no
fall model); the robot *crashes* when its body penetrates the wall by
more than `crash_depth` = 0.04 m (a bumper's travel). With the margin
signal mu = body margin + 0.04 m the ledge loss and per-encounter metrics
apply unchanged (`BumpTask(LedgeTask)` with `margin="body"`; the metric
names keep `fell` = crashed and `min_wheel_clearance` = min mu): the
free-turn gate opens when mu < 0.10 m (body within 6 cm of the wall), the
hinge charges when mu < 0.02 m (penetration beyond 2 cm), the barrier is
the same exponential in mu, the latch prices a crash, the encounter is
recovered on the same resume / heading / re-onset criteria. Stopping
distance from 0.2 m/s with an instant full reverse and τ = 0.2 s is 1.8
cm, so the 4 cm tolerance leaves ~2 cm for the reflex's own delay. Start
poses: the ledge sampler (75 % approaches a side within ±45° of its
normal at 0.3–0.6 m, 25 % random interior). Evaluation sets `bump_v1`
(32 instances × 64 poses) and `bump_val_v1` (16 × 16), committed, with
their own seed families (`seeds.py`). Hand designs: the ledge timers on
the two bump readings (`digital_cliff_memoryless`, `digital_cliff_timer`,
hand analog A0 / A0w / A1 with sensor names `bumpL`/`bumpR`); their
constants are re-selected on `bump_val_v1` (Stage A, `bump_A`). Trained:
T0 (2 cells), T1 (3 cells), T1r (3 cells, trainable τ), two-stage 300 +
150 steps as for the ledge, 5 seeds, `bump_v1` at 5 % mismatch (`bump_B`
→ `bump_B2`). Tests: `tests/test_bump.py` (bumper geometry, margin, the
loss ranks escape < stuck < crash, metrics score a synthetic escape).

**Smoke (Nov 7, ideal hardware, `bump_val_v1`).** Digital timer with the
default constants (T_rev 1.0, T_turn 1.6; the timer selected on the ledge
is 0.6, 1.6): success 1.00, 0 crashes, min mu 0.035 m (0.5 cm
penetration), cruise 0.134 m/s mean over the rollout. Hand analog A1
(g0 10, default latch w_hh 0.85, G 4, A 5, B 1.3; the ledge-selected latch
is w_hh 0.8, G 8): success 1.00, 0 crashes, min mu 0.030 m
(1 cm penetration).

**Stage A, hand designs on `bump_val_v1` (`bump_A`, Nov 7; full grids in
`docs/results/bump_results.md`).** H1 holds for the bump task: the
memoryless digital map D0 parks at the wall (k_t = 0, success 0.00,
stalled 1.00) or crashes on 81–88 % of rollouts (k_t > 0); the analog map
A0 parks, crashes, or at best (g0 4, kt0 4) recovers 0.69 with 0.31 wrong
heading. The digital timer D1 recovers every encounter with T_turn 1.6
or 2.0 s (T_rev 0.6 or 1.0; 0.46 at T_turn 1.2, wrong heading), 0
crashes, 0.5–0.7 cm penetration; the default constants (1.0, 1.6) are kept.
The motor-self-coupling latch A0w reaches 1.00 at w_RR 0.95 (ideal) but
penetrates 2.5–2.8 cm and drops to 0.62–0.66 at 5 % mismatch (stalled
0.3); w_RR 0.9 gives 0.92 ideal and 0.84–0.85 at 5 %. The hidden-cell
latch A1 reaches 1.00 on six grid points on ideal hardware (0 crashes,
heading change 158–214°); by the rule fixed for the ledge (highest
success, fewest falls, heading change within 145–215°) six tie, so the tie
is broken on the 5 % mismatch cell of the same validation set: **A1 = g0
10, w_hh 0.85, G 8, A 5, B 1.3** (ideal 1.00, 5 %: 0.84 success, 0.4 %
crashes, 3.4 cm min mu, i.e. 0.6 cm penetration, 6.7 cm reversal). At 5 %
mismatch every A1 point is at 0.62–0.84 with 0–6 % crashes, against 0.90
and 0 falls for the ledge's A1: the contact pulse is a harder stimulus
for the hand timer than the cliff reading. Selected timers on `bump_v1`
at 0 / 5 / 10 / 20 / 30 % mismatch: `bump_H`.

**Selected hand designs on `bump_v1` (`bump_H`, Nov 7; 32 instances × 64
poses).** Digital map D0 (k_r 4, k_t 1): success 0.00, crashes 96.9 %.
Digital timer D1 (T_rev 1.0, T_turn 1.6): success 0.93, 0 crashes, 0.6 cm
penetration (wrong heading 0.07). Hand analog timer A1 (selected above):
ideal 1.00 with 0 crashes and 0.3 cm penetration; at 5 / 10 / 20 / 30 %
mismatch success 0.67 / 0.49 / 0.32 / 0.19, crashes 1.8 / 5.2 / 14.3 / 24.6
%, with the reversal growing from 6.6 to 18 cm and the stalled fraction
to 0.32: the drifted latch either releases too late (stall, long
reversal) or too early (re-approach, crash). Motor-latch A0w (w_RR 0.9,
w_LL 0.3): 0.96 ideal, 0.83 / 0.55 / 0.34 / 0.24 at 5–30 %, crashes 0.3 /
0.3 / 17.8 / 20.0 %. Compared with the ledge (A1: 0.90 at 5 %, first falls
at 10 %), the hand analog timer loses more on the bump task: its success
shortfall is 3.3× the ledge's at 5 % (0.33 vs 0.10) and 1.9 / 1.7 / 1.4× at
10 / 20 / 30 %, and its crash rate is 3.1 / 1.7 / 4.0× its ledge fall rate
at 10 / 20 / 30 %. A0w is not worse in success than on the ledge (ledge
0.53 / 0.47 / 0.34 / 0.29 at 5–30 %) but crashes on 17.8–20.0 % at 20–30 %
where it never falls on the ledge. The cause is not established: for A1
the contact pulse and the cliff reading last about equally long
(0.12–0.15 s vs 0.11–0.23 s per pulse), so the pulse length does not
explain it (corrected Nov 14; the Nov 7 note said "3–5× faster" and
"5–10× shorter").

**Stage B, stage 1 on `bump_v1` at 5 % mismatch (`bump_B`, 300 steps at
w_turn 5, random init, 5 seeds, Nov 7).** Unlike the ledge, the first
stage alone produces the reflex on 13 of 15 runs: T0 (2 cells) success
0.93 / 0.94 / 0.95 / 0.95 / 0.94 with crashes 0 / 0 / 0.9 / 0.9 / 0 %; T1 (3
cells) 0.93 / 0.96 / 0.94 / 0.96 / 0.13 (seed 4 stalls) with crashes 1.1 /
0 / 3.3 / 1.5 / 0.5 %; T1r (trainable τ) 0.95 / 0.00 / 0.95 / 0.96 / 0.92
(seed 1 stalls) with crashes 0.5 / 0 / 0.5 / 3.5 / 0 %. The 13
recovering runs do not circle (quiet turning 0.01–0.07 rad/s for T0,
0.03–0.24 for the three-cell circuits); the two stalled seeds do (T1 seed
4 at 0.32 rad/s, T1r seed 1 at 0.52 rad/s). Cruise speeds are 0.19–0.21
m/s. The trained manoeuvre is
not the hand timer's: the circuits reverse only 0.1–0.4 cm (hand A1: 6.6
cm) and pivot while pressed 2.1–2.7 cm into the penetrable wall (min mu
1.3–1.9 cm against the 4 cm tolerance; A1 penetrates 0.3 cm), turning
120–150°. The loss allows this: the hinge charges only below 2 cm of
penetration and the barrier is weak there. Whether this is a loophole of the contact model or an acceptable bumper-pressed pivot is a task-design question; a sensitivity arm with `bump.crash_depth 0.02` (2 cm tolerance, hinge from 0 cm) was run as `bump_D1` → `bump_D2` on T0 and T1, 3 seeds (entry "Crash tolerance 2 cm" below). Stage 2 (`bump_B2`, w_turn 20) is the next entry.

**Stage B, stage 2 on `bump_v1` at 5 % mismatch (`bump_B2`, + 150 steps
at w_turn 20, Nov 7).** All 15 runs recover: T0 0.96 / 0.96 / 0.92 / 0.85 /
0.90 (crashes 0.5 / 0 / 0 / 0 / 0.5 %), T1 0.94 / 0.92 / 0.97 / 0.92 / 0.85
(0 / 0.2 / 0 / 0 / 0.1 %), T1r 0.94 / 0.97 / 0.95 / 0.98 / 0.94 (0.6 / 0 / 0 /
0.3 / 0.4 %); the second stage recovers the two seeds that stalled after
stage 1 (T1 seed 4, T1r seed 1) and brings quiet turning to 0.00–0.13
rad/s; cruise 0.17–0.21 m/s. Against the hand designs on the same set:
A1 0.67 (1.8 % crashes), A0w 0.83, digital timer 0.93 (ideal hardware).
So on the bump task the trained circuits beat the hand analog timer by
0.2–0.3 in success at 5 % mismatch and match or beat the digital timer,
where on the ledge they matched the hand timer (0.86–0.90 vs 0.90). The
manoeuvre stays the pressed pivot (min mu 1.5–2.0 cm, reversal 0.1–0.7
cm; the hand timer reverses 7 cm); the 2 cm tolerance arm (`bump_D1` → `bump_D2`, entry "Crash tolerance 2 cm" below) tested whether the circuits still learn when pressing is priced.

**B3 gate on the bump task (`bump_B3v1` → `bump_B3v2`, validation set,
MLP widths 8 / 32 / 128, 3 seeds, two-stage, Nov 7).** No run
recovers any encounter: per-encounter success is 0.00 on the 12 runs with
a valid encounter (6 of 9 at each stage) and undefined on the 6 with
none. After stage 1 the maps park at the wall (stalled 1.0, five runs),
do not reach it (three runs with no valid encounter: two creep at
0.04–0.06 m/s, h128 seed 2 circles at 0.20 m/s and 3.75 rad/s) or crash
(h8 seed 0: 37.5 %); after stage 2 five park, three have no valid
encounter (one of them, h128 seed 2, drives backwards at 0.10 m/s and
crashes on 18.8 % of rollouts), and h8 seed 1 crashes on 12.5 %. H1 holds for the
contact pulse as it did for the cliff reading: once the bumper is
released the reading is zero and the map cannot keep turning.

**Stage C, robustness on the bump task (`bump_C1` → `bump_C2`, trained
and evaluated in the 10 / 20 / 30 % mismatch cells, noise 0, 3 seeds,
two-stage, Nov 7).** After stage 2, fixed-τ T1: 10 %: 0.89 / 0.85 / 0.94
(crashes 0 / 2.1 / 0 %); 20 %: 0.97 / 0.94 / 0.38 (seed 2 stalls; 1.2 / 0 /
1.1 %); 30 %: 0.84 / 0.90 / 0.83 (0 / 2.5 / 2.7 %). Trainable-τ T1r: 10 %:
0.93 / 0.97 / 0.97 (0.3–0.6 %); 20 %: 0.93 / 0.01 / 0.91 (seed 1 stalls;
≤ 0.7 %); 30 %: 0.75 / 0.89 / 0.90 (4.4 / 0.5 / 1.6 %). The selected hand
analog timer on the same set: 0.49 / 0.32 / 0.19 with 5.2 / 14.3 / 24.6 %
crashes (`bump_H`). So on the bump task training under mismatch separates
from the hand design far more than on the ledge: at 30 % the trained
circuits keep 0.83–0.90 success on five of six runs and crash on at most
4.4 % of rollouts where the hand timer recovers 0.19 and crashes on a
quarter. One seed per arm ends stage 2 in the parked solution at 20 %
(the same seed-fragility as on the ledge). After stage 1 alone the cells
look worse (T1: 0.00–0.96 with two parked seeds; T1r: 0.13–0.95), so the
second stage matters at higher mismatch even though it was not needed at
5 %.

**Crash tolerance 2 cm (`bump_D1` → `bump_D2`, `bump.crash_depth 0.02`,
T0 and T1, 3 seeds, random init, two-stage, Nov 7).** Training fails on
all six runs at both stages: after stage 1 the circuits creep at
0.07–0.09 m/s and spin (quiet turning 0.3–0.7 rad/s), parked or stalled
0.46–1.00 with 0–19 % crashes; after stage 2 they creep at 0.05–0.08 m/s
and never reach the wall (min mu 6–24 cm above the tolerance), success
0.00, crashes 0.3–3.4 %. The hand timers penetrate 0.3–0.6 cm, so a 2 cm
tolerance is physically feasible; pricing penetration from 0 cm pushes
random-init training into the creeping minimum that the strong turn
weight produced on the ledge. The curriculum check, the 2 cm arm warm-started from the 4 cm stage-2 circuits (`bump_D3`: T0 and T1 from `bump_B2`, 150 steps at w_turn 20, 5 seeds), is the next entry.

**2 cm tolerance, warm start from the 4 cm stage-2 circuits (`bump_D3`,
T0 and T1, 5 seeds, 150 steps at w_turn 20, Nov 7).** Eight of ten runs
stall or creep (success 0.00–0.03, stalled 0.78–1.00) with 0–19 %
crashes; T1 seed 4 recovers 0.92 but crashes on 14.4 % of rollouts
(penetrating 1.7 cm against the 2 cm budget), T1 seed 3 recovers 0.29 with
47.5 % crashes. Reading: the pressed pivot learned under the 4 cm
tolerance does not shrink into 2 cm by gradient; the loss has no term
that rewards backing off before turning, which the hand design gets from
its fast stop (g0 = 10) and the digital timer from its reverse state. On
the ledge the cliff sensors' 4 cm of warning made the reversal emerge on
its own. A last check, training from the hand A1 under the 2 cm tolerance (`bump_D4` → `bump_D5`, 5 seeds, two-stage; as T1w on the ledge), is the next entry: the back-off does not survive training.

**2 cm tolerance, trained from the hand A1 (`bump_D4` → `bump_D5`, 5
seeds, two-stage, Nov 7).** Training destroys the hand reflex: after
stage 1 one seed keeps a 7 cm reversal but crashes on 65 % of rollouts,
the others park or creep (crashes 0.5–36 %); after stage 2 all five creep
at 0.05–0.06 m/s far from the wall (success 0.00, stalled 0.57–0.98, 3 %
crashes). Conclusion on Nov 7 (revised on Nov 14, when a tolerance
curriculum reached 2 cm: entries "Bump escape at 2 cm: diagnosis" and
"Bump escape at 2 cm: result" below): with the loss as designed, a tight
penetration budget (2 cm) is not learnable from any start tried (random,
the 4 cm solution, the hand design); every run falls into the creeping
minimum, because pricing penetration from 0 cm charges the approach
itself and nothing rewards backing off. The trained bump-escape result
therefore stands with the 4 cm tolerance and the pressed pivot
(0.85–0.98 success, ≤ 0.6 % crashes at 5 %; 0.83–0.97 through 30 % on five
of six runs), and the loss needs a back-off term or a tolerance
curriculum before a 2 cm claim can be made. Both were taken up on Nov 14 (entries "Bump escape at 2 cm" below).

**E6 in the noise cells (`ledge_E6n1` → `ledge_E6n2`, trainable τ, three
cells, trained and evaluated at mismatch 5 / 20 % × noise 0.2 / 0.5, 3
seeds, two-stage, Nov 7).** Stage-2 success per seed: 5 % / 0.2: 0.89 /
0.94 / 0.94; 5 % / 0.5: 0.72 / 0.78 / 0.74; 20 % / 0.2: 0.84 / 0.82 / 0.84;
20 % / 0.5: 0.67 / 0.75 / 0.73; falls 0 on 11 of 12 runs (0.4 % on one at
20 % / 0.5). The fixed-τ circuit trained in the same cells (`ledge_C2`
T1n): 5 % / 0.2: 0.92 / 0.81 / 0.79 (mean 0.84); 5 % / 0.5: 0.57 / 0.48 /
0.48 (mean 0.51, stalled 0.27–0.45), 0 falls; the 20 % noise cells had not been run for fixed τ at this date (run later as `ledge_E6nf1` → `ledge_E6nf2`, entry "Like-for-like noise comparison" below). So trainable time constants lift success under
transient noise from 0.84 to 0.92 at noise 0.2 and from 0.51 to 0.75 at
noise 0.5, with the stalled fraction at 0.5 dropping from 0.27–0.45 to
0.07–0.17; the hand timer sits at 0.27 at noise 0.2. After stage 1 alone
the noise cells mostly stall (success 0.00–0.86), so the second stage is
needed here as in every other cell.

## WR4 experimental block (plan, Nov 14)

Plan written on Nov 14, the day after WR3, for the experiments of the final write-up (WR4). All seven items were carried out; their results are the dated entries that follow.
Experiments for the final write-up, in priority order. Every arm keeps the
protocol: tuning and selection on the validation sets only, one run on
the held-out sets, five seeds, per-seed reporting.

1. **E6, recurrence ablation** (the one E6 ablation not run before Nov 14; result in the entry "E6, recurrence ablation" below). Two
   cells with every recurrent coupling clamped to zero
   (`ctrl.w_range 0,0` with `ctrl.clip_params`; the stored `w[...]` values drift but the
   rollout clips them to 0), with fixed τ and with trainable τ, on the
   ledge and the bump task (`ledge_E6r1` → `ledge_E6r2`, `bump_E6r1` →
   `bump_E6r2`). Question: is the memory in the recurrence, or can a
   saturated cell with a long time constant time the manoeuvre?
2. **Five seeds in every reported cell.** The three-seed cells (ledge sizes T2 / T1w / six cells, ledge noise cells, E6 noise cells, bump mismatch cells) were extended to seeds 0–4 (entries "Five seeds for the size arms", "Five seeds in the noise cells" and "Five seeds in the bump mismatch cells" below); the other three-seed arms stay at three seeds (future work).
3. **Validation-selected training.** One seed in five ends in a
   degenerate solution in several cells. Protocol to test: train K seeds,
   evaluate each on the validation set, deploy the best (highest
   validation success, then fewest falls), report its held-out result.
4. **Paired statistics.** Paired differences on identical (instance,
   pose) cells with cluster bootstrap intervals for trained vs hand and
   trained-in-cell vs trained-ideally.
5. **Derisking of the trained circuits** (evaluation only): halved solver
   step, 36 s rollouts with repeated encounters, unmodeled plant
   variation (wheel-gain asymmetry, sensor ramp width).
6. **Bump escape under a 2 cm crash tolerance.** Hypothesis to test: with
   `crash_depth` 0.02 the hinge, barrier and gate sit 2 cm deeper
   relative to the point where the bumper first fires, so the loss
   charges the approach itself; anchoring those thresholds at the same
   physical distances as in the 4 cm task and tightening only the crash
   latch should be learnable from the 4 cm circuits. (Refuted the same
   day as stated: the hinge is irrelevant and anchoring alone does not
   help; see "Bump escape at 2 cm: diagnosis" below.)
7. **E5 proper** (lowest priority): fastest safe cruise speed against the control period of the sampled digital controller (carried out as "E5 design: speed as a time scale" and the entries after it; the sampling-period sweep is in `docs/results/b4_period.md`, and extending it is future work).

**E6, recurrence ablation: recurrence is not needed (`ledge_E6r1` →
`ledge_E6r2`, `bump_E6r1` → `bump_E6r2`; two cells, every recurrent
coupling clamped to 0, 5 % mismatch, held-out sets, 5 seeds, two-stage;
Nov 14).** Ledge, stage 2: fixed τ (T0nr) success 0.94 / 0.34 / 0.94 /
0.87 / 0.00, trainable τ (T0nr_r) 0.95 / 0.98 / 1.00 / 0.96 / 0.00, 0 falls
on all ten runs (seed 4 creeps at 0.05 m/s in both arms; T0nr seed 1
stalls on 0.65). Bump, stage 2: T0nr 0.86 / 0.86 / 0.90 / 0.88 / 0.85
(crashes ≤ 1.2 %), T0nr_r 0.96 / 0.95 / 0.68 / 0.95 / 0.93 (≤ 1.3 %). The
recurrent two-cell circuit T0 reaches 0.86–0.97 on the ledge and
0.85–0.96 on the bump task, so removing every recurrent coupling costs
nothing on the seeds that train, and with trainable τ the four ledge
seeds that train (0.95–1.00) were the best ledge circuits up to that date (Nov 14). How it
works (parameters and traces of `ledge_E6r2`): one strong, slow path and
one weak path, e.g. T0nr_r seed 2 has g[cliffL→motorR] = −7.7 with
τ_R = 0.52 s against g[cliffL→motorL] = −1.4 with τ_L = 0.30 s, so the
right motor cell is driven deep into saturation and stays there while it
decays, long after the reading is gone; the robot reverses 4–5 cm,
pivots, re-triggers the cliff sensor once or twice while turning (the
edge is part of the loop), and leaves at 100–205°. The circuit always
turns the same way, whichever sensor fires. **Consequences for the
claims.** (1) "The task needs memory" stands in the sense of state: every
static map (hand D0, trained MLPs) fails; but the memory can be the leaky
cells themselves, and the Oct 24 statement that the motor-τ-only circuit
fails holds only for the hand grid A0 (symmetric gains ≤ 10, τ 0.2 s),
not for trained gains. (2) The hidden latch cell and the motor
self-couplings of the hand designs are one way to time the manoeuvre,
not a requirement; training finds a simpler one. (3) Timing by
saturation, t ≈ τ ln(g / θ), depends on the logarithm of a mismatched
gain where a latch depends on 1 / (1 − w), which predicts that the
feed-forward circuit tolerates mismatch at least as well as the
recurrent one; tested in the 10 / 20 / 30 % cells (`ledge_E6rc1` → `ledge_E6rc2`, next entry). The stored `w[...]` values of these runs are not zero
(the straight-through clip lets them drift); the rollout uses 0.

**E6, recurrence ablation in the mismatch cells: the prediction fails for
training from scratch, and holds for the circuit only with trainable
time constants and only through 20 % (`ledge_E6rc1` →
`ledge_E6rc2`; diagnosis `runs/ledge_val_E6r_mm*`, `ledge_E6rc3v`;
held-out `runs/ledge_transfer_mm*`, `ledge_E6rc3`; Nov 14).**
*Trained from scratch in the cell* (two-stage, held-out, five seeds),
success per seed. T0nr at 10 %: 0.91 / 0.79 / 0.95 / 0.81 / 0.88; 20 %:
0.60 / 0.66 / 0.73 / 0.23 / 0.44; 30 %: 0.18 / 0.04 / 0.02 / 0.64 / 0.24;
0 falls on 14 of 15 runs (0.2 % on one at 30 %). T0nr_r at 10 %: 0.92 /
0.00 / 0.95 / 0.96 / 0.94; 20 %: 0.00 on all five (stalled 1.00, 0
falls); 30 %: 0.00 / 0.00 / 0.07 / 0.00 / 0.00 with 7.0 / 7.4 / 5.8 / 7.9 /
0.5 % falls. The three-cell recurrent circuit in the same cells (T1)
holds 0.91–0.96 on four seeds at 20 %, so prediction (3) above is wrong
as a statement about training in the cell.
*Root cause, validation set (256 rollouts per circuit).* Through 20 % it
is not the circuit. The 5 % circuits of `ledge_E6r2`, evaluated at the
cell's mismatch without retraining, on seeds 0–3 (seed 4 creeps in both
arms; T0nr seed 1 already stalls on 0.65 of the encounters at 5 % and
sets the T0nr low ends at 10 % and 20 %): T0nr_r
0.93–0.99 at 10 %, 0.87–0.98 at 20 % (falls 0 / 0 / 7.0 / 0 %), 0.65–0.83
at 30 % (falls 7.0–25.0 %); T0nr 0.69–0.94, 0.67–0.86 (falls 0–3.5 %),
0.57–0.77 (falls 3.9–12.1 %). It is stage 1 from a random start. The
working T0nr_r circuits have their strongest coupling into a slow cell
(g[cliffL→motorR] = −7.2 to −8.7 with τ_R = 0.45–0.71 s at 5 %, biases
within ±0.05; the other cliff sensor drives the same cell more weakly,
g[cliffR→motorR] = −3.3 to −5.4). At 20 % and 30 % all ten stage-1 runs end elsewhere: the
strongest coupling is only −2.8 to −4.4, on nine of ten it drives the
right motor cell at the fastest allowed rate (r = 4, τ = 0.05 s) while
the left cell sits at the slowest (r = 0.25, τ = 0.8 s), and the biases
are −0.08 to −0.64 (slow cruise). Stage 2 rearranges these circuits
without reaching the working arrangement (strongest coupling −3.2 to
−6.3, biases −0.15 to −0.44, r_L still 0.25 on eight of ten; the right
cell leaves the fastest rate, r_R = 4 on one run of ten and 0.69–2.17 at
20 %, where on four seeds of five the strongest coupling moves to the
slow left cell, g[cliffL→motorL] = −4.2 to −5.3 with τ_L = 0.8 s), and at
20 % the robot parks at the edge on every seed (mean speed 0.058–0.059
m/s on all five, i.e. the distance to the edge over 12 s). At 10 % three
seeds also end stage 1 with a fast right cell (r_R = 3.4–3.7); stage 2
reverses the arrangement on two of them; seed 1 stays at 0.00 (it
circles at 0.11 m/s after stage 1; after stage 2 it parks at the edge on
about half the rollouts and keeps circling slowly on the rest).
*Warm start in the cell* (`ledge_E6rc3v` on the validation set, then the
same recipe once on the held-out set as `ledge_E6rc3`: 150 steps at turn
weight 20 in the cell, starting from the 5 % stage-2 circuit, fresh
batches). Held-out success per seed, T0nr_r: 10 %: 0.95 / 0.92 / 0.94 /
0.94 / 0.00; 20 %: 0.90 / 0.92 / 0.92 / 0.90 / 0.00; 30 %: 0.86 / 0.47 /
0.84 / 0.28 / 0.00; 0 falls on all 15 runs (seed 4 is the seed that
already creeps at 5 %). T0nr: 10 %: 0.00 / 0.93 / 0.92 / 0.94 / 0.00;
20 %: 0.13 / 0.81 / 0.80 / 0.67 / 0.00; 30 %: 0.69 / 0.13 / 0.65 / 0.61 /
0.00; 0 falls. Validation gave the same picture for T0nr_r (0.90–0.94 at
20 % on four seeds) but lower T0nr levels for the identical circuits of
seeds 2 and 3 (0.60 / 0.34 on validation against 0.80 / 0.67 held-out at
20 %; 0.30 / 0.23 against 0.65 / 0.61 at 30 %), whose turn ends close to
the 100° criterion. In the warm-started T0nr_r circuits the strong
coupling moves to the limit of the parameter range (−10.0 on all eight
runs of seeds 0–3 at 20 % and 30 %) with τ_R = 0.33–0.49 s, shorter than
at 5 % on every run, so the trained τ was not used to lengthen the
manoeuvre. The fixed-τ circuit's strong coupling is already −8.4 to
−10.0 at 5 % with τ = 0.2 s and −10.0 after the warm start in every cell
(seeds 0–3), so its saturation time τ ln(g / θ) cannot grow. It turns
less: mean resume heading 108–119° on seeds 1–3 at 20 % against 134–154°
for T0nr_r (criterion 100°), which accounts for the wrong-heading part
of T0nr's loss only. Its largest losses are stalls by circling (seed 0
at 10 % and 20 %, seed 1 at 30 %: stalled 1.00 / 0.86 / 0.85, quiet turn
rate 0.44 / 0.35 / 0.37 rad/s, above the 0.3 rad/s resume limit), which
the saturation time does not explain and which T0nr_r also shows at 30 %
(seeds 1 and 3: success 0.47 / 0.28, stalled 0.48 / 0.71). The gain
limit is at −10.0 in both feed-forward arms, working and failing runs
alike, so the headroom explanation is a hypothesis: no run has a wider
coupling range or a longer fixed τ.
*5 % circuits only evaluated in the cell, held-out, all five families*
(`runs/ledge_transfer_mm*`). Success per seed at 20 %: T0 0.90 / 0.90 /
0.86 / 0.91 / 0.76 with 0 falls on all five; T1 0.82 / 0.87 / 0.88 / 0.88 /
0.89 with 9.2 / 0.5 / 2.5 / 2.1 / 0.0 % falls; T1r 0.90 / 0.89 / 0.91 /
0.85 / 0.91 with 0.0 / 2.1 / 0.1 / 3.5 / 0.5 %; T0nr 0.82 / 0.37 / 0.84 /
0.55 / 0.00 with 4.0 / 11.3 / 3.2 / 6.9 / 0.0 %; T0nr_r 0.93 / 0.93 / 0.85 /
0.86 / 0.00 with 0 / 0 / 7.8 / 0 / 0 %. At 30 %: T0 0.60–0.87 with at most
2.7 % falls; T1 0.72–0.85 with 4.3–18.3 %; T1r 0.70–0.79 with 2.9–10.5 %;
T0nr_r 0.68–0.76 with 12.7–22.6 % on the four seeds that train. The hand
analog timer on the same set: 0.59 with 8.2 % falls at 20 %, 0.43 with
6.2 % at 30 %. Against the two-cell recurrent circuit T0 the prediction
therefore does not hold at 30 % or for fixed τ: at 30 % the 5 %
feed-forward circuits fall on 12.7–22.6 % of rollouts against at most
2.7 % for T0, and the fixed-τ circuit T0nr is already worse than T0 at
20 % (3.2–11.3 % falls on seeds 0–3 against 0).
**What this changes.** (a) "Recurrence is not needed" holds at 5 %
mismatch, and through 20 % for the circuit as built: a feed-forward
circuit with trained time constants, adapted in the cell, keeps
0.90–0.92 with 0 falls at 20 % on four seeds of five; at 30 % it does on
two seeds only (0.86 / 0.84). (b) From a random start at 20 % mismatch
the recurrent circuits train better than the feed-forward ones,
compared at matched τ: with trainable τ, T1r reaches 0.84–0.92 on four
seeds of five against 0.00 on five for T0nr_r; with fixed τ, T1 reaches
0.91–0.96 on four seeds and T0 0.42–0.93 (three seeds at 0.87–0.93)
against 0.23–0.73 for T0nr. The 0.00 of T0nr_r also reflects the
trainable time constants (the stage-1 basin above; fixed-τ T0nr is at
0.00 on no seed). Single factors are not resolved with five seeds:
recurrence at fixed τ, T0 against T0nr, means 0.73 against 0.53 with
overlapping seeds; hidden cell at fixed τ, T1 against T0, means 0.75
against 0.73; there is no two-cell recurrent arm with trainable τ
trained from scratch in the cells. At 10 % the feed-forward circuit
trains from scratch as well as the recurrent one (T0nr 0.79–0.95, T0
0.80–0.91). (c) Timing by saturation needs gain × time constant; with τ
fixed the gain sits at the edge of the ±10 range (as it does in the
warm-started trainable-τ circuits) and the fixed-τ circuit turns less
(108–119° against 134–154° at 20 %). Whether this is what limits the
fixed-τ feed-forward circuit under mismatch is untested; its largest
losses are circling stalls, which T0nr_r also shows at 30 %. (d) The two-cell recurrent circuit trained
at 5 % transfers to 20 % mismatch without a fall on any seed, where the
three-cell circuits trained at 5 % fall on 0–9 % of rollouts; training in
the cell is what removes those falls for T1 (0 falls on all five). (e)
The same warm start is the natural recipe for the recurrent circuits in
the cells, where training from scratch loses one seed in five; this was
run as `ledge_E6rc4`, together with two more seeds of T0 in the cells
(`ledge_C5` → `ledge_C5b`); results in the next entry.

**Mismatch warm start for the recurrent circuits, and five seeds of T0 in
the cells (`ledge_E6rc4`; `ledge_C5` → `ledge_C5b` seeds 3 and 4 added;
Nov 14).** The recipe is the one piloted above on the feed-forward
circuits (150 steps at turn weight 20 in the cell from the 5 % stage-2
circuit); it was fixed before these runs and each arm was evaluated once
on the held-out set. Success per seed, T0: 10 %: 0.87 / 0.88 / 0.27 /
0.95 / 0.99; 20 %: 0.89 / 0.91 / 0.84 / 0.88 / 0.90; 30 %: 0.88 / 0.90 /
0.91 / 0.83 / 0.80; 0 falls on all 15 runs. T1: 10 %: 0.93 / 0.93 / 0.88 /
0.92 / 0.98; 20 %: 0.93 / 0.87 / 0.88 / 0.88 / 0.89; 30 %: 0.69 / 0.85 /
0.90 / 0.87 / 0.88 with 3.1 / 0.0 / 0.0 / 1.7 / 0.5 % falls (0 falls at
10 and 20 %). T1r: 10 %: 0.96 / 0.18 / 0.94 / 0.95 / 0.97; 20 %: 0.92 /
0.55 / 0.92 / 0.90 / 0.91; 30 %: 0.89 / 0.24 / 0.88 / 0.66 / 0.85 with
0.0 / 1.5 / 0.0 / 0.6 / 0.0 % falls. For comparison, trained from scratch
in the cell: T0 (now five seeds) 10 %: 0.89 / 0.85 / 0.91 / 0.88 / 0.80;
20 %: 0.93 / 0.42 / 0.87 / 0.54 / 0.91; 30 %: 0.00 / 0.01 / 0.85 / 0.85 /
0.72, 0 falls through 30 %; T1 20 %: 0.95 / 0.96 / 0.00 / 0.91 / 0.93;
30 %: 0.63 / 0.59 / 0.86 / 0.71 / 0.11; T1r 20 %: 0.92 / 0.89 / 0.84 /
0.92 / 0.00; 30 %: 0.86 / 0.00 / 0.16 / 0.87 / 0.83. So the warm start
removes the lost seeds of T0 and T1 at 20 % (all ten runs 0.84–0.93 with
0 falls) and lifts 30 % from three runs of ten at or above 0.80 to nine
of ten for these two circuits (T0 0.80–0.91 on all five with 0 falls); the
hand analog timer is at 0.43 with 6.2 % falls there. It costs seeds
elsewhere: T0 seed 2 at 10 % (0.97 at 5 % → 0.27, stalled 0.72) and T1r
seed 1 in all three cells (0.96 at 5 % → 0.18 / 0.55 / 0.24), so a third
training stage can undo a working circuit as stage 2 sometimes does.
Validation-selected circuit of the warm-start arms, held-out, at 10 /
20 / 30 %: T0 0.99 / 0.84 / 0.80; T1 0.93 / 0.87 / 0.90; T1r 0.97 / 0.92 /
0.89; T0nr_r 0.94 / 0.92 / 0.86; 0 falls for all twelve; in every arm of
T0, T1 and T1r the selected circuit of any three seeds is at or above
0.80 (10 of 10 subsets), which training from scratch does not reach for
T0 at 20 and 30 % (7 of 10) or T1 at 30 % (6 of 10). With five seeds the
from-scratch results at 20 % are T1 (four seeds at 0.91–0.96, one parked
at 0.00; mean 0.75), T0 (three at 0.87–0.93, then 0.42 and 0.54; mean
0.73), T0nr (none above 0.73; mean 0.53) and T0nr_r (all parked). Only
the T0nr → T0nr_r step is free of seed overlap; T1 and T0 differ by one
seed. The recurrent couplings help training from a random start at
20–30 % mismatch in direction (T0 against T0nr, means 0.73 against 0.53
and 0.48 against 0.23; 0.87 against 0.87 at 10 %), while these runs do
not show that the hidden cell does (T1 against T0, means 0.74 against
0.87 at 10 %, where T1 loses a seed and T0 none; 0.75 against 0.73 at
20 %; 0.58 against 0.48 at 30 %, where T0 has two seeds at or above 0.80
and T1 one). Once training starts from the 5 % circuit the hidden cell
is not needed (T0 0.84–0.91 at 20 % and 0.80–0.91 at 30 % on all five
seeds, 0 falls), while a circuit without recurrent couplings keeps up
only with trainable time constants and only through 20 %: T0nr_r
0.90–0.92 at 20 % on four seeds of five, but 0.86 / 0.47 / 0.84 / 0.28 /
0.00 at 30 %; the fixed-τ feed-forward circuit T0nr stays below T0 at 20
and 30 % (best seed 0.81 and 0.69).

**The 50 % cell with the mismatch curriculum: a boundary (`ledge_E6rc5`,
5 % → 30 % → 50 %, 150 steps per level, held-out, five seeds, evaluated
once; Nov 14).** Success per seed (falls %). T0: 0.67 (11.3) / 0.67
(12.5) / 0.70 (10.4) / 0.16 (8.9) / 0.27 (9.2). T1: 0.58 (15.1) / 0.42
(14.9) / 0.55 (13.2) / 0.27 (13.6) / 0.55 (11.5). T1r: 0.52 (21.9) / 0.34
(22.8) / 0.46 (21.9) / 0.40 (23.5) / 0.23 (22.0). Trained from a random
start in the 50 % cell the same circuits are at 0.00–0.09 with 17.7–40.9 %
falls (T0, T1), and the hand analog timer is at 0.28 with 18.9 % falls.
So the curriculum stops the collapse of training at 50 % and the
fixed-τ circuits fall less than the hand timer (8.9–15.1 % against
18.9 %), but no circuit is safe there: every one falls on at least 8.9 %
of rollouts, and the validation-selected circuits are at 0.67 / 0.55 /
0.46 with 12.5 / 13.2 / 21.9 % falls. The usable range of this
controller family under the present loss ends between 30 % and 50 %
mismatch.

**Corrections to the two entries above (Nov 14).** Every number, count
and causal statement in the two recurrence-under-mismatch entries and in
the matching passages of `docs/results/wr4_notes.md` was recomputed from
the run directories. One number was wrong (τ_R of
T0nr_r seed 2: 0.52 s, not 0.53). Twenty statements said more than the
runs show and were narrowed in place: "the seeds that train" is now
"seeds 0–3" with the stalling T0nr seed named; stage 2 is described as
rearranging the circuit without reaching the working arrangement, not
as staying in the stage-1 one; the gain-headroom explanation for the
fixed-τ feed-forward circuit is marked as a hypothesis (its largest
losses are circling stalls); the hidden cell is no longer credited with
helping training under mismatch (T1 and T0 differ by one seed at 20 %);
"neither is needed after the warm start" is limited to trainable τ and
20 %; and the heading now says that the prediction holds for the
circuit only with trainable τ and only through 20 %.

**Corrections to the reported numbers (Nov 14).** Every quantitative
claim in the WR3 draft and in the bump-escape section of this file was
recomputed from the run data: 19 of 261 were wrong beyond rounding, all
corrected the same day. **Three were in the WR3 draft text**: the trained wall-avoidance
circuit keeps 0.11 m
from the walls, not 0.07 m (the hand circuit's 0.18 m is right; 0.07
entered with the first draft and matches no statistic of the runs); the
trained ledge circuits turn 102–160°, not 110–140°, and the hand timer
turns 164° on the held-out set, not 154° (154° is its validation-set
value); and the Figure 2 caption said five seeds for every panel where
the noise panels had three (now five, see below). The other 16 were in
this file: the T3 design premise that a contact pulse is 5–10× shorter
than a cliff reading (measured: about equal), "3–5× faster" degradation
of the hand timers on the bump task (holds only for A1 at 5 %), the B3
bump gate's run counts, "no run circles" in bump stage 1 (the two stalled
seeds do), the rounding grid (±10, not ±5), which timer constants the
bump smoke run used, and six ranges off by one unit in the last digit.

**Five seeds for the size arms (`ledge_B` → `ledge_B2`, `ledge_E2n6` →
`ledge_E2n6b`, seeds 3 and 4 added Nov 14; `ledge_v1`, 5 % mismatch).**
Four cells (T2): 0.96 / 0.89 / 0.00 / 0.90 / 0.99; trained from the hand
design (T1w): 0.90 / 0.00 / 0.93 / 0.95 / 0.89; six cells (T3): 0.00 / 0.94
/ 0.84 / 0.96 / 0.82; 0 falls on all fifteen runs. Each of these arms
loses exactly one seed in five (circling at 0.50 rad/s for T2 and T1w,
creeping at 0.06 m/s for T3), against none for the two-cell and
three-cell circuits: the size sweep stays flat from two cells, and the
larger circuits only add a failing seed.

**Validation-selected training, 5 % cells (`scripts/reeval.py` →
`runs/ledge_val_5pct`, `runs/bump_val_5pct`; `scripts/val_select.py` →
`docs/results/val_selection.md`; Nov 14).** Protocol: evaluate every
seed's final circuit on the validation set, deploy the seed with the
highest validation success after rounding to the nearest 0.005 (ties to
the lower validation fall rate, then the lower seed), report its
held-out result. (Until Nov 14 this was worded "ties within 0.005"; the
script has always rounded, which differs for two seeds closer than 0.005
on either side of a rounding step. In 3 of the 89 cells selected
the two readings pick different seeds: T0nr_r at 5 % (script seed 3,
held-out 0.96; worded rule seed 2, 1.00), T1n at 30 % mismatch and noise
0.5 (seed 1 or 2, both 0.47) and T1r at 20 % and noise 0.5 (script seed
2, 0.73; worded rule seed 1, 0.75). Reported numbers are the script's.)
The rule was
fixed before any held-out number was looked at for selection. Held-out
success (falls or crashes) of the selected circuit: ledge T0 0.97 (0),
T1 0.87 (0), T1r 0.96 (0), no-recurrence T0nr 0.87 (0) and T0nr_r 0.96
(0); bump T0 0.90 (0.5 %), T1 0.94 (0), T1r 0.94 (0.6 %), T0nr 0.86 (0),
T0nr_r 0.95 (1.1 %). The validation set rejects every degenerate seed:
the two no-recurrence arms each contain a seed at 0.00 held-out success
(validation 0.00) and T0nr one at 0.34 (validation 0.62), and none is
selected. With a budget of three restarts instead of five, the selected
circuit is at or above 0.85 held-out success in all ten subsets of every
arm. So the seed fragility of the two-stage schedule is a training-cost
issue (three to five restarts and 256 validation rollouts each), not a
reliability issue of the deployed circuit. The mismatch and noise cells
were selected by the same rule (`ledge_val_cells`, `bump_val_cells`,
`ledge_val_noise`; tables in `docs/results/val_selection.md`).

**Paired statistics (`scripts/paired_stats.py` →
`docs/results/paired_stats.md`, Nov 14).** Per-seed and pooled paired
differences on identical (instance, pose) cells with a two-way cluster
bootstrap over instances and poses. Ledge, trained in cell (T1) minus
hand A1, fall rate: 10 % mismatch −1.66 points (95 % interval −5.4 to
0.0), 20 % −8.20 (−16.3 to −1.7), 30 % −4.82 pooled (−12.5 to +1.6; per
seed −6.2 to −3.3). The intervals are wide because the hand timer's
falls sit on a few instances, which is why the 30 % difference is not
separated from zero and the 20 % one is. `docs/results/paired_stats.md` has five
seeds in every comparison; the pooled values above are the five-seed ones.

**Bump escape at 2 cm: diagnosis (Nov 14; from the code and the run
data, numbers checked against the pilots; nothing tuned on the held-out
set).** Corrections to the Nov 7 reading first. (1) The
hinge does not "charge the approach": it contributes at most 0.004 loss
units to any saved trajectory at either tolerance. The term that changes
is the latched crash price, 20·sigmoid(−mu / 3 mm) held to the end of the
rollout (0.1 per step already at mu = 1.6 cm). The fifteen 4 cm circuits
cost 0.60–1.05 under their own loss and 7.6–12.3 when priced at 2 cm
(6.3–11.6 of it latch), against 3.3–4.3 for creeping, 4.7 for parking at
the wall and 1.5–2.6 for the hand timer: everything between creeping and
a finished reflex is dearer than creeping, so 2 cm is a path problem,
not a mispriced optimum. (2) Anchoring `fall_margin` and the gate alone
does not help: random init with the anchored thresholds creeps on 6 of 6
(`bump_G1` → `bump_G2`, quiet speed 0.05–0.09 m/s). (3) The creeping
basin lives in the biases: the creeping circuits have motor biases of
−0.2 to −0.9 and zero gradient on every bumper coupling (they never
touch the wall), the working circuits have |z| ≤ 0.31. (4) The
hand-start failure (`bump_D4`, `bump_D5`) was a step-size artefact, not
evidence that the loss rejects backing off: the loss goes from 1.9–2.9
at step 0 to 8.4–9.1 at step 1 on all five seeds, because one Adam step
of 0.05 on the hidden cell's bias moves the latch's rest state and the
robot spins. (5) The 4 cm manoeuvre is not a pivot held against the
wall: the bumper releases at 1.3 cm and 56° on average, and the deepest
point (2.0 cm median) comes 1.0 s after contact, at 90° to the wall
normal, at 0.16 m/s forward with both bumpers silent on 98 % of
encounters. The depth is a forward arc flown blind after release.
(6) When `crash_depth` changes, the metric thresholds, which are in mu,
move physically with it (onset, re-arm, resume, quiet zone), and
`quiet_speed` is biased low (a rollout with no quiet sample counts as 0:
the digital timer at exactly 0.200 m/s scores 0.1875). The in-run tables
of the 2 cm arms are therefore not comparable with the 4 cm tables;
everything at 2 cm is now scored by evaluation only under one fixed,
physically anchored criterion (`scripts/bump2cm_score.py`,
`docs/results/bump_2cm.md`). (7) Stored parameters: `params.npz` holds
the optimiser's raw vector while the rollout clips it (for example a
stored g of −18.96 acts as −10, a stored rate of −2.94 as 0.25). Results
are unaffected; quoted parameter values must be the clipped ones. New
runs store them as `effective`, and `controller.effective_params` returns
them for old runs. Affected labels: the three hand A0 grid points with
g0 10 and kt0 > 0 in `ledge_A` and `bump_A` (one coupling, −10 − kt0, is
clipped to −10).

**Bump escape at 2 cm: tolerance curriculum, pilot on `bump_val_v1`
(`bump_F1` … `bump_F4`, Nov 14).** The smallest change the diagnosis
points to, with no change to the loss: fine-tune the 4 cm circuits
while the crash line moves in 0.5 cm stages (3.5, 3.0, 2.5, 2.0 cm; 150
steps each at w_turn 20 and learning rate 0.02 instead of 0.05;
`fall_margin` = `crash_depth` − 0.02 so that only the latch moves). T0,
T1, T1r, seeds 0–2. In-run numbers at the 2 cm stage: all nine circuits
keep the reflex (success 0.74–1.00, no creeping), mean maximum
penetration falls from 1.8–2.1 cm to 0.7–1.3 cm, whole-rollout crashes
are 3.5–15.6 %. The remaining crashes are later contacts at steep
incidence (49° or more, where a ±20° bumper fires late), not the judged
first encounter. Fixed before the further runs (their outcome is in the entry "Bump
escape at 2 cm: result" below): two alternative final
stages from the stage-3 circuits, a sharper latch (`bump_F4s`, latch
length 1.5 mm) and a longer, slower stage (`bump_F4l`, 300 steps at
learning rate 0.01), plus 150 and 300 more steps after stage 4
(`bump_F5`, `bump_F6`); a bias-free curriculum as a separate arm
(`bump_Fz1` … `bump_Fz4`). PASS per circuit on the validation set at 5 %
mismatch under the fixed criterion: success ≥ 0.85, first-encounter
crashes ≤ 2 %, whole-rollout crashes ≤ 5 % and not above the re-selected
hand analog timer's, stalled ≤ 0.05, quiet speed ≥ 0.17 m/s and quiet
turn rate ≤ 0.13 rad/s. The final stage was to be the candidate with the most
PASS circuits of nine (ties in the order F4, stage 3, F4l, F5, F6, F4s:
fewest departures from the 4 cm recipe first), then extended to five
seeds (confirmed with ≥ 3 of 5 PASS in an arm) and evaluated once on
`bump_v1` beside the re-selected hand designs.

**Minimal circuits: biases are needed to train, not to run (`ledge_E6z1`
→ `ledge_E6z2`, `runs/ledge_zeroz`; Nov 14).** (a) Two cells, no
recurrence and no biases trained from random init with the two-stage
schedule (`ctrl.z_range 0,0`; four couplings, or six parameters with
trainable τ; `ledge_v1`, 5 % mismatch, 5 seeds) fail the same way on
every seed: fixed τ success 0.00 with 55–58 % falls, trainable τ 0.47–0.48
with 47–50 % falls. The spread over seeds is under 2 points, so this is a
property of the optimisation problem, not seed luck. (b) The same
circuits trained *with* biases and then evaluated with every bias set to
zero (evaluation only, `scripts/reeval.py --set ctrl.z_range=0,0`, same
held-out set) keep the reflex: 0 falls on all 25 circuits, and success
changes by at most 0.06 on the recurrent arms (T0 0.85–0.97, T1 0.84–0.90,
T1r 0.94–0.97). For the no-recurrence arms: T0nr 0.88 / 0.94 / 0.93 / 0.97
/ 0.00 (seed 1 rises from 0.34 to 0.94 once its bias is removed; seed 4
is the creeping seed either way) and T0nr_r 0.95 / 1.00 / 0.97 / 0.98 /
0.00. So a finished ledge reflex needs neither recurrence nor biases:
**four sensor-to-motor couplings on two leaky cells** recover 0.88–0.97 of
encounters with no fall on four seeds of five, and with two trained time
constants 0.95–1.00. The biases matter during training: with them the
first stage can pass through the circling solution (a tonic turn needs a
bias when there is no recurrence), and without them every rollout
arrives at the edge at full speed from the first step and the optimiser
settles where about half the rollouts fall. This supports the reading of
the two-stage schedule as a stepping stone. On the bump task the
bias-free curriculum (`bump_Fz1` … `bump_Fz4`, validation pilot) keeps
the reflex on 5 of 9 circuits and parks the other four at the wall, as
predicted (no bias, no creeping, but parking instead).

**Bump escape at 2 cm: result (`bump_F1` → `bump_F2` → `bump_F3` →
`bump_F4s`; scored in `docs/results/bump_2cm.md`; Nov 14).** *Choice of
the final stage on the validation set* (PASS circuits of nine, seeds
0–2, fixed criterion): sharp latch 6, long-and-slow 3, stage 4 + 150
steps 3, + 300 steps 3, stage 3 3, plain stage 4 2, random init 0 of 6,
the 4 cm circuits 0 of 15; bias-free curriculum 2 of 9. By the rule
fixed beforehand the final stage is the sharp latch (crash-latch length
1.5 mm instead of 3 mm at the 2 cm stage only). *Five seeds on the
validation set:* T0 5 of 5 PASS (success 0.92–1.00, crashes 0–2.0 %), T1
4 of 5, T1r 3 of 5: confirmed (≥ 3 of 5 in an arm). The re-selected hand
analog timer is the same design as at 4 cm (w_hh 0.85, G 8, A 5, B 1.3:
validation 1.00 ideal, 0.81 with 9.0 % crashes at 5 %). *Held-out set
`bump_v1`, evaluated once (`runs/bump_test_2cm`), 5 % mismatch, success /
whole-rollout crashes per seed:* T0 0.90 / 0.91 / 0.90 / 0.88 / 0.89 with
5.2 / 2.2 / 4.9 / 4.2 / 3.2 %; T1 0.85 / 0.91 / 0.94 / 0.88 / 0.87 with
15.3 / 0.8 / 3.3 / 1.6 / 2.7 %; T1r 0.89 / 0.96 / 0.93 / 0.88 / 0.85 with
2.7 / 4.5 / 6.0 / 4.3 / 1.6 %; first-encounter crashes 0–3.5 %, cruise
0.17–0.20 m/s, mean maximum penetration 1.1–1.6 cm. PASS on the held-out
set: 10 of 15 (T0 4, T1 3, T1r 3); the five misses are one circuit with
15 % crashes (T1 seed 0, already failing on validation) and four within
1.2 points of a threshold. The validation-selected circuit of each arm
scores 0.90 (5.2 %), 0.94 (3.3 %) and 0.96 (4.5 %). Same set and
criterion: hand analog timer 1.00 with 0 crashes on ideal hardware, 0.65
with 8.4 % at 5 % mismatch, 0.44 / 18.7 %, 0.22 / 43.1 % and 0.09 / 58.1 %
at 10 / 20 / 30 %; digital timer (ideal) 0.93 with 3.1 %; the fifteen
4 cm circuits 0 of 15 PASS. **Reading.** A 2 cm crash tolerance is
learnable with the unchanged loss by moving the crash line in 0.5 cm
stages from the 4 cm circuits and sharpening the crash latch at the last
stage; at 5 % mismatch the trained circuits then beat the hand analog
timer by 0.2–0.3 in success with about half its crashes and match the
digital timer. What the tolerance costs: crashes of 1–6 % against ≤ 0.6 %
at 4 cm, mostly later contacts at steep incidence where a ±20° bumper
fires late (the digital timer has the same 3.1 %), and one bad seed in
fifteen. Not run at 2 cm at this date: the mismatch cells (run later for the
two-cell circuit, entry "Bump escape, two-cell circuit in the mismatch
cells, 4 cm and 2 cm" below) and the no-recurrence arm (never run at
2 cm). *Protocol note.* The recipe was chosen on `bump_val_v1` only. The
diagnosis that led to the candidates did read saved rollouts and
per-rollout results of the 4 cm circuits on `bump_v1` (to price them at
other tolerances); no candidate was scored on `bump_v1` before the single
run above.

**Minimal circuits on the bump task (`bump_E6z1` → `bump_E6z2`, two
cells, no recurrence, no biases, random init, `bump_v1` at 5 % mismatch,
4 cm tolerance, 5 seeds; Nov 14).** Here the bias-free circuit trains
from scratch: four couplings (T0min) give 0.85 / 0.84 / 0.85 / 0.85 / 0.85
with 0 crashes on every seed (all five seeds reach the same solution),
and with trainable τ (T0min_r) 0.90 / 0.92 / 0.83 / 0.77 / 0.90 with 0.1–4.7
% crashes. Unlike on the ledge, a robot that always arrives at the wall
keeps a pressed bumper, so the couplings get gradient from the first
step and no stepping stone is needed.

**Five seeds in the noise cells (`ledge_C2` T1n, `ledge_C4` T1dn,
`ledge_E6n2`; seeds 3 and 4 added Nov 14).** Fixed τ, second stage
trained in the noise cell (T1n), success per seed at 5 % mismatch: noise
0.2: 0.92 / 0.81 / 0.79 / 0.88 / 0.79 (mean 0.84); noise 0.5: 0.57 / 0.48 /
0.48 / 0.56 / 0.64 (mean 0.55); 0 falls. At 30 % mismatch: 0.72–0.77 with
0–2.2 % falls at noise 0.2 and 0.00–0.47 with 1.2–4.7 % at noise 0.5.
Trained without noise and evaluated in the cell (T1dn): 0.80 at noise 0.2
and 0.21 at noise 0.5 (5 % mismatch), so training in the noise is worth
0.04 at noise 0.2 and 0.34 at noise 0.5: the "noise in training" ablation
of E6 is positive only at the higher level. Hand analog timer: 0.26 and
0.01. Trainable τ, both stages in the cell (T1r): 5 % / 0.2: 0.89 / 0.94 /
0.94 / 0.93 / 0.88 (mean 0.92); 5 % / 0.5: 0.72 / 0.78 / 0.74 / 0.77 / 0.00
(seed 4 fails; 0.75 on the four that train); 20 % / 0.2: mean 0.85; 20 % /
0.5: mean 0.71. **Correction to the Nov 7 note:** "0.51 to 0.75 at noise
0.5" compared three seeds, and the two arms did not have the same
protocol (the fixed-τ arm trained its first stage without noise, the
trainable-τ arm trained both stages in noise). With five seeds the
fixed-τ arm is at 0.55; the like-for-like fixed-τ arm with both stages in
noise is `ledge_E6nf1` → `ledge_E6nf2`, reported in the next entry, which
replaces the Nov 7 claim.

**Like-for-like noise comparison: fixed against trainable τ, both stages
in the cell (`ledge_E6nf1` → `ledge_E6nf2` against `ledge_E6n1` →
`ledge_E6n2`; three-cell circuit, four mismatch × noise cells, five
seeds, held-out; Nov 14).** Success per
seed, fixed τ (T1f) then trainable τ (T1r). 5 % mismatch, noise 0.2:
0.00 / 0.78 / 0.81 / 0.83 / 0.86 against 0.89 / 0.94 / 0.94 / 0.93 / 0.88.
5 %, noise 0.5: 0.63 / 0.67 / 0.67 / 0.32 / 0.70 against 0.72 / 0.78 /
0.74 / 0.77 / 0.00. 20 %, noise 0.2: 0.87 / 0.84 / 0.81 / 0.71 / 0.00
against 0.84 / 0.82 / 0.84 / 0.88 / 0.86. 20 %, noise 0.5: 0.00 / 0.63 /
0.62 / 0.40 / 0.00 against 0.67 / 0.75 / 0.73 / 0.74 / 0.67. Falls: 0 on
all 40 runs except 0.4 % on one (T1r, 20 % / 0.5, seed 2). Means: 0.66
against 0.92, 0.60 against 0.60, 0.65 against 0.85, 0.33 against 0.71.
What holds: with trainable τ every run trains in three of the four cells
(the exception is seed 4 at 5 % / 0.5), while fixed τ loses one seed at
noise 0.2 in both mismatch cells and two at 20 % / 0.5; and seed by seed
the trainable-τ circuits are ahead wherever both train at noise 0.2 and
5 % (0.88–0.94 against 0.78–0.86) and at 20 % / 0.5 (0.67–0.75 against at
most 0.63). What does not hold: the Nov 7 size of the effect at 5 % /
0.5. The means there are equal (0.60), and on the seeds that train the
gap is 0.72–0.78 against 0.63–0.70 (one fixed-τ seed at 0.32), not 0.51
to 0.75. At 20 % / 0.2 the fixed-τ circuits that train are level with
the trainable ones (0.71–0.87 against 0.82–0.88). The supported
statement: from a random start with both stages in the noise cell,
trainable time constants lost fewer runs (1 of 20 at 0.00 against 4 of
20; by cell 0 / 1 / 0 / 0 against 1 / 0 / 1 / 2), a difference in
direction that five seeds per cell do not resolve: the four fixed-τ
losses are seeds 0 and 4, the direction is reversed at 5 % / 0.5, and
under the noise warm start neither arm loses a run. Where both arms
train cleanly, success is higher by about 0.1 at noise 0.2 with 5 %
mismatch, by about 0.1 at noise 0.5 with 20 % mismatch (seeds 1 and 2:
0.12 and 0.11; on seed 3 the gap is 0.34 against a fixed-τ circuit at
0.40 that stalls on half of its encounters), and by about 0.08 at 5 % /
0.5 (0.75 on trainable-τ seeds 0–3 against 0.67 on fixed-τ seeds 0, 1,
2 and 4). Stage 1 alone leaves most runs of
both arms stalled in the noise cells (below 0.5: 15 of 20 for fixed τ,
`ledge_E6nf1`, and 15 of 20 for trainable τ, `ledge_E6n1`; below 0.20:
13 and 10). Validation-selected circuit on the held-out
set (`runs/ledge_val_noise`, `val_selection.md`), in the order 5 % / 0.2,
5 % / 0.5, 20 % / 0.2, 20 % / 0.5: fixed τ 0.81 / 0.67 / 0.84 / 0.63,
trainable τ 0.94 / 0.78 / 0.82 / 0.73. With selection the lost seeds drop
out of both arms and trainable τ is ahead by 0.10–0.13 in three cells
and level (−0.02) at 20 % / 0.2.

**Noise warm start (`ledge_E6nw`: the 5 % noise-free stage-2 circuit,
150 steps at turn weight 20 in the noise cell; three cells, fixed and
trainable τ; held-out, five seeds, evaluated once; Nov 14).** The same
fixed recipe as the mismatch warm start. Success per seed, fixed τ (T1)
then trainable τ (T1r). 5 % mismatch, noise 0.2: 0.85 / 0.81 / 0.79 /
0.81 / 0.78 and 0.86 / 0.90 / 0.95 / 0.92 / 0.87. 5 %, noise 0.5: 0.70 /
0.66 / 0.69 / 0.59 / 0.65 and 0.81 / 0.49 / 0.80 / 0.68 / 0.69. 20 %, noise
0.2: 0.86 / 0.84 / 0.78 / 0.87 / 0.81 and 0.87 / 0.84 / 0.89 / 0.86 / 0.86.
20 %, noise 0.5: 0.53 / 0.42 / 0.39 / 0.61 / 0.58 and 0.38 / 0.55 / 0.70 /
0.60 / 0.64. Falls: 0 on 37 of 40 runs, at most 0.7 %. Means, in the same
cell order: fixed τ 0.81 / 0.66 / 0.83 / 0.51, trainable τ 0.90 / 0.69 /
0.87 / 0.58. Against both stages trained in the noise cell from a random
start (means, fixed τ 0.66 / 0.60 / 0.65 / 0.33, trainable τ 0.92 / 0.60 /
0.85 / 0.71): (1) no adapted run is lost (lowest of the 40 is 0.38),
where training in the cell from a random start loses four fixed-τ runs
and one trainable-τ run of twenty each to 0.00; (2) for fixed τ the
adapted circuit is ahead in every cell on the mean; (3) for trainable τ
it is level at noise 0.2, has a wider spread at 5 % / 0.5 (0.49–0.81 on
five seeds against 0.72–0.78 on the four that train), and is behind at
20 % / 0.5 (0.38–0.70 against 0.67–0.75): in the hardest cell 150 steps of adaptation do not
replace 450 steps of training in the noise. Fixed against trainable τ
under this recipe, where neither arm loses a seed: trainable τ is ahead
on the mean in all four cells, by 0.09 / 0.03 / 0.04 / 0.07.
Validation-selected circuit on the held-out set, same cell order: fixed
τ 0.79 / 0.69 / 0.84 / 0.58, trainable τ 0.90 / 0.80 / 0.84 / 0.70.

**E5 design: speed as a time scale (Nov 14; `ledge_E5a1` → `ledge_E5a2`,
`ledge_E5d1` → `ledge_E5d2`).** A robot k times faster (base speed and
wheel gain × k; every task time window and the rollout length ÷ k; every
speed and turn-rate threshold of the loss and the criteria × k, i.e.
cruise target 0.2 k m/s and resume thresholds 0.15 k m/s and 0.3 k
rad/s) is, after rescaling time, the same closed loop and the same task
as the unchanged robot with a controller k times slower.
So the fastest safe speed of a controller can be measured without
touching the robot or the task: train and evaluate with the controller's
time scale stretched by k = 2, 3, 4 (equivalent speeds 0.4, 0.6, 0.8
m/s). Analog circuit: `sim.tau` = 0.2 k s, two and three cells. Sampled
digital controller: cell time constant 0.2 k s and control period
12.5 k ms (the controller that matches the circuit at k = 1), continuous
weights. Ledge task, held-out set, two-stage, five seeds; 5 % mismatch
for the analog circuits, none for the sampled controller (it is
modelled without mismatch, so it has 64 distinct held-out rollouts, not
2048); k = 1 is `ledge_B2` and `ledge_B4t2`. The equivalence is exact
for the noise-free loop; the circuits' mismatch is unchanged by it. The
sampled controller is not the circuit's equation sampled: its cells are
h ← h + (T/τ)(−h + tanh(W_in s + W_rec h + b)) with a separate readout
m = tanh(W_out h + b_out), 26 weights clipped at ±4, where the circuit
has τ ẋ = −x + z + g s + w tanh x with couplings up to ±10 and reads the
motor cells directly.

**E5 result, random start at every time scale (`ledge_E5a2`,
`ledge_E5d2`; held-out, 5 % mismatch, five seeds; Nov 14): no speed limit
up to k = 4 on the seeds that train, but training from a random start
gets unreliable.** Success per seed ("–" = no valid encounter). Two
cells (T0), k = 2: 0.00 / 0.97 / 0.96 / 0.96 / 0.97; k = 3: 0.00 / – /
1.00 / 0.80 / 0.00; k = 4: – / 0.99 / 0.99 / 0.98 / 0.97. Three cells
(T1), k = 2: 0.92 / 0.99 / 0.90 / 0.96 / 0.94; k = 3: 0.00 / 0.00 / 1.00 /
0.00 / 0.99; k = 4: 0.85 / – / 0.99 / 0.00 / 0.00. Sampled digital
controller (period 12.5 k ms), k = 2: 0.94 / 0.00 / – / 0.91 / 0.00;
k = 3: – / 0.00 / – / 0.00 / 0.95; k = 4: – / 0.91 / – / 0.69 / 0.18.
Falls: 0 on 40 of 45 runs, at most 4.7 % (k = 1 for reference: T0
0.86–0.97, T1 0.86–0.90, sampled 0.84–0.94, 0 falls). The circuits that
train at k = 4 (cell time constant 0.8 s, four times the 0.2 s the robot
needs to cover the 4 cm from the cliff sensor to the wheel) do the
standard manoeuvre: T0 seeds 1–4 reverse 5.5–5.9 cm and turn 158–168°,
0.97–0.99 success, 0 falls. So the analog reflex itself has not reached
a speed limit at four times the cruise speed: a fast cell is not needed.
The strongest sensor coupling of these four circuits is 7.0–9.4 (inside
the ±10 range), no stronger than at k = 1 (7.6–9.7, T0 of `ledge_B2`),
which is consistent with a reaction time set by τ / |g| rather than by
τ; no run tests this. What degrades is training from a random
start, and not monotonically in k (seeds with success above 0.5: T0
4 / 2 / 4, T1 5 / 2 / 2, sampled 2 / 1 / 2 of five at k = 2 / 3 / 4). Root cause of
the lost seeds (per-run metrics): all eleven failed analog runs creep at
a mean speed of 0.02–0.06 m/s, some so slowly that no onset comes within
the first 4 s, so that the 8 s episode window does not fit in the 12 s
rollout and no encounter can be judged (the "–" entries; these robots
still reach the edge on 15–49 % of rollouts, and T0 at k = 3 seed 1 and
k = 4 seed 0 creep off it on 4.2 % and 2.7 %); it is the creeping minimum
of Oct 24, reached in stage 2 (turn weight 20). What stage 2 starts from
does not by itself decide which runs end there. The six failed T1 runs
(k = 3 seeds 0, 1, 3; k = 4 seeds 1, 3, 4) start from a stage-1 circuit
that circles at 0.38–0.52 rad/s with little or no reversal (reverse
distance 0.000–0.005 m), but three T1 runs with the same stage-1
behaviour are straightened by stage 2 (k = 3 seed 2, k = 4 seeds 0 and
2: 1.00 / 0.85 / 0.99). Four of the five failed T0 runs (k = 2 seed 0,
k = 3 seeds 0 and 1, k = 4 seed 0) start from the usual circling circuit
that does reverse (2.2–3.3 cm), like the nine T0 runs that stage 2
straightens to 0.80–1.00 (1.8–3.0 cm); the fifth (k = 3 seed 4) is
already slow after stage 1 (0.06 m/s) and does not circle. For the
three-cell circuit stage 1 is where k bites: at k = 3 and 4 it ends
stage 1 without any reversal on nine runs of ten (falls up to 76 %),
while at k = 2 all five reverse and two of them circle afterwards. Of the ten sampled runs
at or below 0.5, six creep (0.04–0.05 m/s) as the analog ones do, three
circle at 0.3–0.4 rad/s, and one (k = 4, seed 4, 0.18) cruises at
0.21 m/s but stalls or resumes at the wrong heading and falls on 4.7 %
of rollouts. As a comparison of analog
against sampled digital the from-scratch table is therefore dominated by
seeds; a time-scale warm start (k = 1 → 2 → 3 → 4, the recipe of the
mismatch warm start) was therefore piloted on the validation set
(`ledge_E5w2v` → `ledge_E5w3v` → `ledge_E5w4v`; result in the next entry).

**E5 with a time-scale warm start: the analog circuits hold at k = 3 and
k = 4 on every seed (29 of 30 runs over k = 2–4), the sampled controller
loses seeds (`ledge_E5w2v` →
`ledge_E5w3v` → `ledge_E5w4v` on the validation set; the same circuits
once on the held-out set, `runs/ledge_E5w_test`; Nov 14).** Recipe: the
k = 1 stage-2 circuit, then 150 steps at turn weight 20 at k = 2, then
from that circuit at k = 3, then at k = 4 (fresh batches each time);
fixed before the pilot, not changed after it. Held-out success per seed.
Two cells (T0), k = 2: 0.94 / 0.98 / 0.96 / 0.96 / 0.14; k = 3: 0.99 /
0.99 / 1.00 / 0.96 / 0.90; k = 4: 0.96 / 1.00 / 1.00 / 0.92 / 0.94; falls
at most 0.4 %. Three cells (T1), k = 2: 0.94 / 0.95 / 0.96 / 0.94 / 0.97;
k = 3: 1.00 / 0.94 / 1.00 / 0.93 / 1.00; k = 4: 0.91 / 1.00 / 1.00 / 0.99 /
1.00; 0.0 % falls on all 15 runs (eleven with none, four with one fallen
rollout in 2048). Sampled digital controller (cell time
constant 0.2 k s, period 12.5 k ms), k = 2: 0.98 / 0.96 / 0.89 / 0.90 /
0.00; k = 3: 0.94 / 0.98 / 0.00 / 0.00 / 0.83; k = 4: 0.14 / 1.00 / 0.00 /
0.93 / 0.00 with 0.0 / 0.0 / 1.6 / 0.0 / 42.2 % falls. The sampled
controller is modelled without mismatch, so its rollouts are the same on
every hardware instance: its values rest on 64 distinct rollouts on the
held-out set (42.2 % is 27 of 64 start poses) and 16 on the validation
set, against 2048 and 256 for the analog circuits. The validation
pilot gave the same picture (T1 0.88–1.00 on all 15; sampled 0.00 on one,
two and two seeds at k = 2, 3, 4 and 0.27 on a third at k = 4).
Validation-selected circuit on the held-out set at k = 2 / 3 / 4: T0
0.98 / 0.99 / 1.00, T1 0.95 / 1.00 / 1.00, sampled 0.98 / 0.83 / 1.00.
Reading: (1) with the warm start the from-scratch seed lottery is gone
for the analog circuits (29 of 30 runs above 0.89, the exception is T0
seed 4 at k = 2, which stalls on 0.84 of encounters and recovers at
k = 3); (2) a robot four times faster relative to the cells is still
within reach of two or three analog cells, with at most one fallen
rollout in 2048 for the three-cell circuit; (3) the sampled controller
used here (three leaky cells whose summed drive passes through tanh, a
separate tanh readout, 26 weights hard-clipped at ±4, no mismatch, period
scaled with the speed) still has a working solution at k = 4 (the
selected seed reaches 1.00) but training keeps it above 0.5 on four,
three and two seeds of five at k = 2, 3, 4, and one k = 4 seed drives
off the table from 27 of the 64 start poses; (4) the slower the cells, the
longer the manoeuvre the analog circuits learn: reverse distance
3.7–4.8 cm at k = 1 against 5.1–8.1 cm at k = 4, turn 102–160° against
164–196°, which may be why success at k = 3 and 4 (0.90–1.00) is above
k = 1 (0.86–0.97; higher on 9 of 10 seeds at each k): the residual
failures at k = 1 were mostly re-approaches soon after resuming (Oct
31), which a longer reversal and a wider turn plausibly avoid (not
tested; the k = 3 and 4 circuits have also had two and three more
training stages than the k = 1 circuits). Check on the scoring: the sampled runs are
saved at their control period (481, 321, 241 points for k = 2, 3, 4)
and the analog runs at 241 points; re-scoring the thirty analog
warm-start runs on 961 saved points (`runs/ledge_E5w_test_ns961`)
changes no fall rate and no success value by more than 0.005, so the
difference between the controllers is not the save interval. Limits of
the comparison: one period per k for the
sampled controller (12.5 k ms, the period that matches the circuit at
k = 1), continuous weights, and k up to 4 only; no limit speed was found
for the analog circuit. The sampled controller also differs from the
circuit in more than sampling (its cell drive is bounded by tanh, its
weights are clipped at ±4 with no gradient beyond the clip, it has no
mismatch), and no run varies `sampled.weight_range`, so its lost seeds
cannot be attributed to sampling alone. In the warm-started analog
circuits at least one sensor coupling is at the ±10 limit on all 30
runs; whether the coupling range limits the speed beyond k = 4 is not
tested.

**Five seeds in the bump mismatch cells (`bump_C1` → `bump_C2`, seeds 3
and 4 added Nov 14; 4 cm tolerance).** Three cells, fixed τ (T1), success
per seed at 10 %: 0.89 / 0.85 / 0.94 / 0.94 / 0.97; 20 %: 0.97 / 0.94 / 0.38
/ 0.95 / 0.96; 30 %: 0.84 / 0.90 / 0.83 / 0.94 / 0.91; crashes at most
2.7 %. Trainable τ (T1r): 10 %: 0.93 / 0.97 / 0.97 / 0.94 / 0.92; 20 %:
0.93 / 0.01 / 0.91 / 0.97 / 0.95; 30 %: 0.75 / 0.89 / 0.90 / 0.79 / 0.91;
crashes at most 4.4 %. One seed in five stalls at 20 % in each arm; no
other run is below 0.75. Hand analog timer on the same set: 0.49 / 0.32 /
0.19 with 5.2 / 14.3 / 24.6 % crashes. The three-seed conclusion of Nov 7
stands.

**Validation-selected training in the mismatch cells (`runs/ledge_val_cells`,
`runs/bump_val_cells`; `docs/results/val_selection.md`; Nov 14).** Same
rule as at 5 %. Held-out result of the selected circuit, ledge, fixed τ
(T1): 0.90 / 0.87 / 0.96 / 0.96 / 0.86 at 0 / 5 / 10 / 20 / 30 % mismatch
with 0 falls through 20 % and 0.3 % at 30 %; trainable τ (T1r): 0.95 /
0.89 / 0.87 at 10 / 20 / 30 % with 0 falls. Bump (4 cm), T1: 0.94 / 0.96 /
0.94 at 10 / 20 / 30 % with 0.4 / 1.1 / 0.1 % crashes; T1r: 0.93 / 0.95 /
0.91 with 0.3 / 0.4 / 2.7 %. Every seed that fails on the held-out set
(0.00–0.38) also fails on the validation set and is never selected. For
comparison the hand analog timer: ledge 0.90 / 0.73 / 0.59 / 0.43 with
0 / 1.7 / 8.2 / 6.2 % falls at 5 / 10 / 20 / 30 %; bump 0.67 / 0.49 / 0.32 /
0.19 with 1.8 / 5.2 / 14.3 / 24.6 % crashes. With three restarts instead
of five the selected circuit stays at or above 0.83 in every cell except
ledge T1 at 30 % (6 of 10 subsets at 0.80 or more, lowest 0.59) and bump
T1r at 30 % (6 of 10, lowest 0.75). At 50 % ledge mismatch nothing
trains and selection cannot help. Noise cells, fixed τ: the selected
circuit scores 0.81–0.83 at noise 0.2 and 0.64 at noise 0.5. The robustness claim is reported in this form: per-seed tables for transparency, the validation-selected circuit as the deployed result.

**Derisking the final ledge circuits (`runs/ledge_derisk_*`, evaluation
only, `docs/results/derisk.md`; Nov 14).** The final circuits at 5 %
mismatch (T0, T1, T1r, no-recurrence T0nr_r; five seeds each), the hand
analog timer and the digital timer, re-evaluated on `ledge_v1` with one
setting changed. **Falls stay at or near zero in every setting:** of 220 evaluations of
2048 rollouts, 217 have no fall and three have exactly one fallen
rollout (0.05 %): the no-recurrence circuit T0nr_r seed 2 in the 36 s
rollouts and with the right wheel 5 % slow, and the hand analog timer
with the left wheel 10 % slow. T0, T1 and T1r never fall. Solver step halved: every success value is
unchanged to two decimals, so the 0.0125 s step is converged for the
final circuits. Rollouts three times longer (36 s, several encounters):
success within 0.02. Cliff-sensor ramp halved or doubled, and
sensors 1 cm closer to or farther from the wheels: success within 0.03.
Wheel-gain asymmetry, which the training never saw: at ±5 % success is
unchanged except for one seed each of T0 and T1 in one direction; at
±10 % it collapses for the circuits whose own slow drift adds to the
plant's (T0 0.02, T1 0.25 with the right wheel slow) and holds when the
two oppose (T0 0.94). The collapse is the criterion, not the reflex: a
10 % asymmetry alone makes the robot veer at 0.25 rad/s, the circuits add
0.1–0.2 rad/s of their own, and the per-encounter criterion only counts
"cruising" below 0.3 rad/s; those runs are scored stalled although they
reverse, turn 230–280° and do not fall. T1r (0.75–0.93) and the digital
timer (0.98–1.00), which drift least, are least affected; the hand
analog timer drops to 0.72–0.80. What this exposes: the trained circuits
cruise with a small steady turn (0.1–0.2 rad/s) that the gated turn
penalty tolerates, and it costs them margin against plant asymmetry.
(Corrected the same day: training with wheel asymmetry in the loop is not
a remedy for the veer itself. The circuit senses the edge only, so a
plant veer of unknown sign is invisible to it during cruise; what
training can change is the circuit's own drift, e.g. with a stronger
quiet-turn weight, which is the trade-off against creeping found on Oct
24. Not run.)

**Bump escape, two-cell circuit in the mismatch cells, 4 cm and 2 cm
(`bump_Cm1` → `bump_Cm2`; `bump_CmF1` → `CmF2` → `CmF3` → `CmF4s`;
`runs/bump_test_2cm_cells`; five seeds; Nov 14).** 4 cm tolerance, T0
trained from scratch in the cell, held-out success per seed at 10 %:
0.92 / 0.96 / 0.94 / 0.97 / 0.03; 20 %: 0.31 / 0.90 / 0.94 / 0.94 / 0.94;
30 %: 0.94 / 0.92 / 0.87 / 0.31 / 0.94; crashes at most 4.8 %. One seed in
five is lost in each cell, as for T1 at 20 %; the other twelve runs are
0.87–0.97 (hand analog timer 0.49 / 0.32 / 0.19). 2 cm tolerance: the
tolerance curriculum of the 5 % result, run unchanged from the cell's
4 cm circuits and scored once on the held-out set under the fixed 2 cm
criterion. Success per seed (crashes %): 10 %: 0.91 (3.3) / 0.83 (23.4) /
0.87 (5.7) / 0.92 (8.2) / 0.93 (2.8); 20 %: 0.87 (6.2) / 0.80 (15.2) /
0.86 (5.7) / 0.89 (12.1) / 0.86 (6.2); 30 %: 0.69 (20.2) / 0.67 (17.0) /
0.56 (26.0) / 0.61 (31.2) / 0.61 (22.4). Hand analog timer under the same
criterion: 0.44 (18.7) / 0.22 (43.1) / 0.09 (58.1). The curriculum
recovers the seed that was lost at 4 cm in the 10 % and 20 % cells
(under the fixed 2 cm criterion, seed 4: 0.00 → 0.93; seed 0: 0.11 →
0.87; their 4 cm scores before the curriculum were 0.03 and 0.31). Against the PASS criteria fixed for
the 5 % result (success ≥ 0.85, first-encounter crashes ≤ 2 %, crashes ≤
5 %), two circuits of five pass at 10 % (seeds 0 and 4) and none at 20 %
or 30 %: the trained circuits recover about 2, 4 and 6–8 times as often
as the hand timer at 10, 20 and 30 %, and crash less often on 14 of 15
runs (the exception is seed 1 at 10 %, 23.4 % against 18.7 %), but at
20 % mismatch every circuit crashes on more than 5 % of rollouts at this
tolerance. The 4 cm and 2 cm successes are under different criteria and
are not comparable with each other.
The 2 cm claim is therefore limited to 5 % mismatch; at 10 % two seeds
of five pass, and the cell circuits were not scored on the validation
set under the fixed 2 cm criterion, so there is no validation-selected
result there. 4 cm is the tolerance that holds through 30 %.

**Mismatch warm start on the bump task (`bump_Cw`, 4 cm tolerance,
held-out, five seeds; Nov 14).** Same fixed recipe as on the ledge (150
steps at turn weight 20 in the cell from the 5 % stage-2 circuit of
`bump_B2`), evaluated once. Success per seed, T0: 10 %: 0.96 / 0.90 /
0.94 / 0.92 / 0.97; 20 %: 0.90 / 0.94 / 0.94 / 0.95 / 0.95; 30 %: 0.87 /
0.90 / 0.96 / 0.87 / 0.84; crashes at most 4.2 %. T1: 10 %: 0.90 / 0.96 /
0.95 / 0.91 / 0.92; 20 %: 0.95 / 0.95 / 0.91 / 0.91 / 0.92; 30 %: 0.95 /
0.75 / 0.90 / 0.30 / 0.88; crashes at most 6.6 %. T1r: 10 %: 0.95 / 0.94 /
0.96 / 0.91 / 0.91; 20 %: 0.92 / 0.71 / 0.93 / 0.94 / 0.92; 30 %: 0.84 /
0.16 / 0.78 / 0.81 / 0.86; crashes at most 4.5 %. Against training from
scratch in the cell: for the two-cell circuit the warm start removes the
lost seed of every cell (all 15 runs 0.84–0.97, where from scratch one
run per cell is at 0.03 / 0.31 / 0.31); for the three-cell circuits it
removes the lost seed at 20 % with fixed τ (0.38 → all five 0.91–0.95)
and raises it with trainable τ (0.01 → 0.71), but at 30 % it is worse
than training from scratch (T1 from scratch 0.83–0.94 on all five, warm
start drops seeds 1 and 3 to 0.75 and 0.30; T1r from scratch 0.75–0.91,
warm start drops seed 1 to 0.16). Validation-selected circuit of the warm-start arms at 10 / 20 /
30 %: T0 0.94 / 0.95 / 0.96 (crashes 0.0 / 0.3 / 0.6 %); T1 0.95 / 0.95 /
0.95 (0.8 / 0.8 / 0.9 %); T1r 0.94 / 0.94 / 0.86 (0.2 / 0.2 / 1.2 %); in
every arm the selected circuit of any three seeds is at or above 0.80.
Runs below 0.5 over the three families, warm start against random
start: at 20 % none of 30 against 6 of 30 over both tasks; on the ledge
at 30 % 1 of 15 against 5; at 10 % the recipes are level (ledge 2
against 1, bump 0 against 1); on the bump task at 30 % 2 against 1. So
the warm start is the more reliable recipe at 20 % on both tasks and at
30 % on the ledge, not at 10 %, and not on the bump task at 30 %, where
the extra stage undoes one or two of the three-cell circuits.

**Corrections to the noise, bump and E5 entries (Nov 14).** The statements in the entries above, the matching notes, the manifest rows
and the two new figure functions were recomputed from the run
directories; 33 were wrong or too broad and were corrected or narrowed in place. The ones that
change a reading: (1) the sampled digital controller is not "the same
cell equation" as the circuit (tanh on the summed drive, separate
readout, weights clipped at ±4) and has no mismatch model, so its
results rest on 64 distinct rollouts and its lost seeds cannot be
attributed to sampling alone.
(2) The "–" entries of E5 are robots that creep to the edge too late
for an encounter to be judged, not robots that never reach it; two of
them creep off the edge. (3) "0 falls" of the three-cell circuit in E5
is 0.0 %: four runs have one fallen rollout in 2048. (4) The stage-1
circuit does not decide which E5 runs end up creeping. (5) "The warm
start is the more reliable recipe through 20 %" was too broad: it is at
20 % on both tasks and at 30 % on the ledge, level at 10 %, and worse on
the bump task at 30 %. (6) "Trainable time constants make training
under noise more reliable" is a difference in direction that five seeds
do not resolve. (7) The 2 cm bump result has no validation-selected
value in the mismatch cells. (8) The selection rule rounds validation
success to the nearest 0.005; its earlier wording ("ties within 0.005")
differs from that in 3 of 89 cells.

## Results of the experiments left open in WR3 (Nov 27 onward)

Run directories are not kept in git. For the experiments below the sweeps were regenerated from
the committed configs (environment: `scripts/setup_env.sh`);
the regenerated values compared on Nov 27 were identical to the committed tables (ledge
at 5 %, 20 of 20 per-seed values; three-cell circuit in the six mismatch
cells, 30 of 30; curriculum to 50 %, 15 of 15).

**The mismatch model has 18 factors per three-cell instance, not 21
(Nov 27).** Read back from the compiled circuit (`reflexbot.mismatch`,
tested): every cell gain, sensor coupling and recurrent coupling has its
own factor f ~ N(1, σ²); a bias has none and is scaled by its cell's
gain only (τ ẋ_i = −x_i + f_i (z_i + Σ f_ik g_ik s_k + Σ f_ji w_ji tanh
x_j)). With trainable time constants each rate has a factor as well. So
P(at least one negative factor) is 33.9 % at σ = 0.5 and 0.8 % at 0.3
(38.3 % and 0.9 % would be the values for 21 factors); on the 32
held-out instances 9 have a flip at 50 % and none at 30 %. The statement in WR3
that mismatch scales "every gain, bias, and coupling" by an
independent factor is not exact for the biases.

**50 % mismatch: sign flips explain the training collapse in falls, not
the lost recovery (`ledge_S1` → `ledge_S2`, `ledge_S3`, cross
evaluations `runs/ledge_S_*`; `scripts/mismatch50.py` →
`docs/results/mismatch50.md`; Nov 27–28).** New option
`train_hw.positive` / `eval_hw.positive`: every factor f is replaced by
|f| (same magnitudes, no sign flips), implemented by wrapping the
compiled circuit. (A first version gave zero gradient to parameters at
exactly 0, which froze the biases; found by reading the trained
parameters before any result was reported, fixed, tested, and all runs
redone.)
*(a) Split at test time, standard factors.* The circuit trained in the
50 % cell falls on 39.1 % of rollouts on the nine instances with a flip
and on 32.5 % on the others (mean over five seeds; every per-seed
interval of the difference includes 0), and only 33 % of its falls are
on flipped instances: at test time the flips do not explain its falls,
because it has no reflex anywhere (success at most 0.01 in both groups).
Circuits that do have the reflex show the split: hand analog timer
42.9 % against 12.2 % (Δ +30.7 points, −6.5 to +68.2; 7 of 32 instances
flipped, half of its falls); curriculum circuits (5 → 30 → 50 %) T1
24.4 % against 9.5 % and T0 26.0 % against 6.9 %. With 6–9 flipped
instances no single interval excludes 0. Against the smallest factor on
a cell gain or a strong coupling the curriculum circuits fall on 28–39 %
of rollouts when it is negative, on 19–20 % when it is between 0 and
0.25, and on 0.0 % when it is 0.25 or more: every residual fall is on an
instance where a critical quantity is flipped or weakened to under a
quarter.
*(b) Training with positive factors.* From a random start, two-stage,
five seeds, held-out: falls drop from 28.6–40.9 % (mean 34.4 %) to
12.3–14.3 % (mean 13.5 %), the hand timer's level on the same instances
(13.0 %; paired difference +0.5 points, −9.3 to +10.2). Evaluating the
standard-trained circuits on positive instances changes nothing (34.8 %),
and evaluating the positive-trained ones on standard instances little
(14.0 %): the flips act in training, not at test time. What training
learned: with standard factors a weak coupling of the wrong sign (+2.8
to +4.3), negative motor biases (nine of ten), a creep at 0.06–0.13 m/s
and no reversal
(first-encounter falls 0.69–0.88); with positive factors a reversal
coupling of −6.8 to −10.0, 3.6–9.9 cm of reversal and first-encounter
falls of 0.14–0.20. Reading: on an instance with a flipped gain or
reversal coupling a stronger reflex makes the fall worse, so with a
third of the training instances flipped the optimiser reduces falls by
not moving, which is the creeping minimum.
*What positive factors do not fix.* Recovery: success stays at
0.00–0.04 (the circuits reverse and then stall on 0.54–0.76 of
encounters), where the hand timer has 0.33 on the same instances. A
working reflex at 50 % needs the curriculum, with or without flips in
its last stage: three cells 0.27–0.58 success and 11.5–15.1 % falls
(standard), 0.37–0.56 and 6.7–14.7 % (positive last stage); two cells
0.16–0.70 and 8.9–12.5 %, 0.58–0.70 and 8.9–9.5 %.
*Against the hand timer at 50 %, standard factors, paired:* trained in
the cell +15.5 points of falls (−0.4 to +30.2): the 34 % against 19 % reported in
WR3 is not separated at the 95 % level. Curriculum, three cells
−5.2 (−13.1 to +1.7); two cells −8.4 (−18.8 to +1.4). (Intervals: seed
mean per cell, two-way bootstrap of the 32 × 64 grid; a first version
resampled the pose columns of each seed separately and differed by up to
0.4 points.)

**Tuned hand timer: on the ledge a retuned timer has no fall through
30 % and matches the trained circuits; on the bump task training keeps
its advantage at 20 and 30 % (`scripts/tune_hand.py` →
`docs/results/hand_tuning.md`; `configs/sweeps/ledge_Ht.json`,
`bump_Ht.json`; Nov 28).** The fixed hand timer (B1) had been chosen
once from twelve settings. Here its constants are searched per mismatch
level (5, 10, 20, 30 %) on the 16 × 16 validation sets only: latch
self-coupling w_hh ∈ {0.3, 0.45, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95}, latch
input gain G ∈ {4, 8}, reversal gains A ∈ {3, 5} and B ∈ {0, 0.2, 0.4,
0.8, 1.3, 2}, stop gain g0 ∈ {6, 10}, latch bias z_h ∈ {−0.5, 0, 0.5}:
1152 settings per level and task. (The grid first listed A = 7 as well;
the circuit clips recurrent couplings to ±5, so those rows were the
A = 5 circuits again, identical in every column, and were removed; no
selection changed.) Two earlier grids had their optimum on the lower
edge of w_hh and then of B and were extended before any held-out
evaluation; B = 0 is the bound of a reversal gain (the left wheel only
stops while the right one reverses, a pivot instead of a straight
back-up), and A = 5 the largest reversal gain the circuit holds. Selection rule per level: validation success rounded to
0.005, then fewer falls, then closest to B1. A second selection takes
one setting for every level (highest worst-level validation success).
Each selected setting was evaluated once on the held-out set.
*Ledge, held-out, success / falls at 5 / 10 / 20 / 30 %.* Fixed B1: 0.90
/ 0.0 %, 0.73 / 1.7 %, 0.59 / 8.2 %, 0.43 / 6.2 %. Tuned per level (w_hh
0.7 / 0.6 / 0.45 / 0.45, B 0.2 / 0 / 0 / 0): 0.91, 0.88, 0.90, 0.83, no
fall at any level. One setting for every level (w_hh 0.45, G 8, A 5,
B 0, g0 6, z_h 0): 0.99, 0.98, 0.90, 0.83, no fall. Three-cell circuit
trained in the cell minus the per-level tuned timer, recovery (mean over
five seeds, 95 % paired interval): −0.03 (−0.11 to +0.07), −0.14 (−0.23
to −0.02), −0.15 (−0.22 to −0.05), −0.25 (−0.39 to −0.11); its
validation-selected seed: +0.08 (−0.01 to +0.19) at 10 %, +0.06 (−0.02
to +0.16) at 20 %, +0.02 (−0.11 to +0.17) at 30 %; the 5 % circuit
adapted in the 30 % cell, all seeds: +0.00 (−0.10 to +0.13) with +1.0
points of falls (+0.0 to +3.3). So no trained arm is separated above the
tuned timer on the ledge, the five-seed means at 10–30 % are below it,
and the falls that B1 makes are a property of its constants (a 0.8
self-coupling latch and a straight back-up), not of hand design.
*Bump (4 cm), held-out, success / crashes.* Fixed B1: 0.67 / 1.8 %, 0.49
/ 5.2 %, 0.32 / 14.3 %, 0.19 / 24.6 %. Tuned per level: 0.96 / 0.1 %,
0.89 / 0.0 %, 0.61 / 5.7 %, 0.33 / 19.4 % (validation had 1.00, 0.98,
0.80, 0.68: the search overfits the 16 validation instances at 20 and
30 %). One setting: 0.95 / 0.0 %, 0.78 / 0.0 %, 0.58 / 3.9 %, 0.44 /
12.4 %. Three-cell circuit trained in the cell minus the tuned timer:
recovery −0.04 (−0.08 to −0.00) at 5 %, +0.02 (−0.03 to +0.07) at 10 %,
+0.22 (+0.11 to +0.34) at 20 %, +0.56 (+0.42 to +0.69) at 30 %; crashes
−0.0, +0.6 (+0.2 to +0.9), −5.0 (−9.5 to −1.3), −18.2 points (−29.6 to
−8.2). On the bump task the trained circuit is level with a tuned timer
at 5–10 % and clearly ahead at 20–30 %.
*Consequence for the claims made in WR3.* "Training under mismatch is what removes
the falls" and "instances that break a hand-tuned timer" hold against
B1 as fixed, and on the bump task at 20–30 % against a tuned timer; on
the ledge they do not hold against a timer tuned on the same validation
set. Not tested: the tuned timers under transient noise.

**Power at 30 % mismatch: 256 new instances (`ledge_power_v1`,
`runs/ledge_power30`, `scripts/power30.py` → `docs/results/power30.md`;
Nov 28).** New held-out set of 256 instances × the 64 held-out poses
(16384 rollouts per circuit; instance seeds from 13 000 000, noise seeds
from 14 000 000, used nowhere else; committed and regenerable). Saved
circuits re-evaluated, no retraining. Hand timer B1: success 0.42, falls
8.91 % (32 instances: 0.43, 6.20 %). Three cells trained in the 30 %
cell: falls 0.73–2.12 % (mean 1.30 %), success 0.07–0.84; paired against
B1, five seeds: falls −7.61 points (−10.92 to −4.59), recovery +0.147
(+0.084 to +0.208). On the 32 instances the same comparison gave −4.82
(−13.18 to +1.75) and +0.150 (−0.027 to +0.319): the larger set
separates what the 32 instances could not. 5 % circuit adapted in the
cell: three cells falls 0.31–1.18 % (mean 0.75 %), −8.16 points (−11.40
to −5.34), recovery +0.407 (+0.349 to +0.466); two cells 0.68–1.75 %
(mean 1.03 %), −7.89 (−11.31 to −4.84), +0.452 (+0.390 to +0.513). The
two-cell adapted circuits had 0 falls in 2048 rollouts on the 32
instances; on 256 instances every seed falls on 0.7–1.8 %, so "0 falls
at 30 %" is a small-sample statement. The hand timer tuned for 30 %
(above) on the same 256 instances: success 0.84, falls 0.39 %; trained
in the cell minus tuned: falls +0.91 points (+0.10 to +1.75), recovery
−0.278 (−0.328 to −0.228); adapted three cells +0.36 (−0.35 to +0.98)
and −0.018 (−0.060 to +0.027); adapted two cells +0.63 (−0.62 to +1.97)
and +0.027 (−0.023 to +0.076).

**Bump escape at a 2 cm crash tolerance: paired intervals
(`runs/bump_test_2cm`, `runs/bump_val_2cm`; `scripts/final_items.py` →
`docs/results/final_items.md`, section 2; Nov 28).** The curriculum
circuits (`bump_F1` → `F2` → `F3` → `F4s`) regenerated from the committed
sweeps give the Nov 14 values again. Held-out, 5 % mismatch, the fixed
2 cm criterion, five seeds: two cells 0.88–0.91 success with 2.2–5.2 %
crashes, three cells 0.85–0.94 with 0.8–15.3 %, three cells with
trainable τ 0.85–0.96 with 1.6–6.0 %; hand timer 0.65 with 8.4 %. Arm
against the hand timer on identical cells (mean over seeds, 95 % two-way
cluster bootstrap): recovery +0.25 (+0.12 to +0.38), +0.24 (+0.12 to
+0.37), +0.25 (+0.14 to +0.38); crashes −4.5 points (−8.8 to +0.2), −3.7
(−7.7 to +0.1), −4.6 (−8.4 to −1.1). The recovery advantage is separated
for all three families; the crash advantage only for trainable τ.
Validation-selected seed: T0 seed 0, 0.90 with 5.2 % crashes; T1 seed 2,
0.94 with 3.3 %; T1r seed 1, 0.96 with 4.5 %; recovery +0.25 (+0.13 to
+0.39), +0.29 (+0.16 to +0.42), +0.31 (+0.19 to +0.44); crashes −3.2
(−8.0 to +2.1), −5.1 (−10.0 to +0.7), −3.9 (−8.5 to +1.4), none
separated. PASS under the five-part criterion fixed before the held-out
run: 4, 3 and 3 of 5. The 4 cm circuits scored at 2 cm without the
curriculum: success 0.05–0.63, 0.11–0.80, 0.00–0.77 with 37–96 %, 63–97 %
and 27–100 % crashes. Caveat from the criterion re-scoring (partial: the re-scoring of every comparison was left as future work, `docs/results/criterion_sensitivity.md`): against the fixed hand timer these recovery differences
depend on the resume-speed threshold; at 0.18 m/s the T1r difference
reverses, because the T1r circuits cruise at 0.17–0.19 m/s (T1
0.18–0.20, T0 0.19–0.20, hand timer 0.20).

**No-recurrence two-cell circuits at 10, 20 and 30 % mismatch: paired
intervals (`ledge_E6rc2`, `ledge_E6rc3`, `runs/ledge_val_cells`;
`docs/results/final_items.md`, section 3; Nov 28).** Regenerated runs
give the Nov 14 per-seed values. Arm (five seeds) against the fixed hand
timer, recovery; every arm except the 30 % trainable-τ random start has
0 falls on all seeds, so its fall difference is the hand timer's fall
rate (−1.7 points, −5.7 to +0.0, at 10 %; −8.2, −16.9 to −1.7, at 20 %;
−6.2, −13.8 to −0.2, at 30 %).
10 %: fixed τ random start 0.79–0.95, +0.14 (+0.00 to +0.29); trainable
τ random start 0.00–0.96, +0.03 (−0.10 to +0.16); fixed τ adapted
0.00–0.94, −0.17 (−0.30 to −0.03); trainable τ adapted 0.00–0.95, +0.02
(−0.10 to +0.16); recurrent three cells 0.03–0.96, +0.01 (−0.11 to
+0.16).
20 %: 0.23–0.73, −0.06 (−0.21 to +0.10); 0.00 on five seeds, −0.59
(−0.72 to −0.45); adapted 0.00–0.81, −0.11 (−0.26 to +0.05); adapted
with trainable τ 0.00–0.92, +0.14 (−0.00 to +0.28); recurrent three
cells 0.00–0.96, +0.16 (+0.03 to +0.31).
30 %: 0.02–0.64, −0.20 (−0.37 to −0.05); 0.00–0.07 with 0.5–7.9 % falls,
−0.41 (−0.56 to −0.27); adapted 0.00–0.69, −0.01 (−0.18 to +0.15);
adapted with trainable τ 0.00–0.86, +0.06 (−0.12 to +0.23); recurrent
three cells 0.11–0.86, +0.15 (−0.03 to +0.32).
As an arm, no feed-forward variant is separated above the fixed hand
timer at 20 or 30 %: each loses one to three seeds. The
validation-selected seed is: adapted with trainable τ 0.94 / 0.92 / 0.86
at 10 / 20 / 30 %, +0.21 (+0.09 to +0.35), +0.33 (+0.19 to +0.48), +0.44
(+0.25 to +0.61); adapted with fixed τ 0.93 / 0.81 / 0.69, +0.20, +0.22
(+0.02 to +0.41), +0.26 (+0.05 to +0.46); random start with fixed τ 0.95
/ 0.60 / 0.64; random start with trainable τ 0.96 / 0.00 / 0.07;
recurrent three cells 0.96 / 0.96 / 0.86, +0.23, +0.38, +0.43. So the
feed-forward circuit holds the reflex under mismatch only when adapted
from its 5 % solution with trained time constants and selected on the
validation set, and a seed is lost in every cell.

**Minimal two-cell circuits without recurrence and without biases:
paired intervals (`ledge_E6z2`, `bump_E6z2`, `runs/ledge_zeroz`,
`runs/bump_zeroz`; `docs/results/final_items.md`, section 4; Nov 28).**
5 % mismatch, five seeds, against the fixed hand timer.
Ledge: trained bias-free, success 0.00 on every seed with 55.4–57.7 %
falls (+56.6 points, +45.4 to +67.5); with trainable τ 0.47–0.48 with
46.9–49.9 % falls (+48.3, +36.1 to +60.3). Biases removed after
training: 0.88 / 0.94 / 0.93 / 0.97 / 0.00, no fall; with trainable τ
0.95 / 1.00 / 0.97 / 0.98 / 0.00, no fall; the fifth seed has no reflex
with its biases either. As arms they are below the hand timer because of
that seed (−0.16, −0.22 to −0.07; −0.12, −0.18 to −0.04).
Bump: trained bias-free 0.84–0.85 with no crash on any seed (crashes
−1.8 points, −3.2 to −0.7; recovery +0.17, +0.03 to +0.32); with
trainable τ 0.77–0.92 with 0.1–4.7 % crashes (+0.4, −1.1 to +1.8; +0.19,
+0.08 to +0.32). Biases removed: 0.73–0.85, no crash (+0.13, −0.01 to
+0.28); with trainable τ 0.94–0.98, at most 0.8 % (+0.29, +0.18 to
+0.41).
So four couplings are enough for the bump reflex trained from scratch;
on the ledge the four-coupling circuit works when the biases are removed
after training and fails when it is trained without them (it drives off
the edge on about half the rollouts on every seed).

**State at the end of the project (Dec 6).** Finished: the 50 %
diagnosis (above), the tuned hand timer, the 30 % power check, the
solver-step convergence check (no value of a reported controller moves
by more than 0.0020 in success at 6.25 or 3.125 ms; the sampled
controller B4 does not change at all; one first-stage intermediate on
ideal hardware moves by 0.0204, one of its 49 distinct encounters;
`docs/results/b4_period.md`), the paired intervals for the 2 cm bump
curriculum, the no-recurrence circuits at 10–30 % and the minimal
circuits (entries above), and a first B4 sampling-period sweep at a
3.125 ms solver step (`ledge_P1` → `ledge_P2`,
`docs/results/b4_period.md`).
*Saved circuits.* The run directories of Nov 14 had not been kept, so
every sweep behind the paper's tables and figures was run again from its
committed definition and seeds (trained again where the sweep trains),
and the parameters of every run are now in `checkpoints/`.
`docs/results/number_changes.md` compares the regenerated tables with
those of Nov 14, cell by cell.
*Rounding (Dec 7).* `wr4_tables.py` and `val_select.py` now round every
value once, from the exact value in the run's `metrics.json`. Before,
the value was read from `runs.csv`, which keeps four significant digits,
and rounded again. Nine cells of `wr4_tables.md` and `val_selection.md`
move by one unit in the last printed digit and no run value changes
(`docs/results/number_changes.md` lists them). Three places in this file
printed two of the nine with the old digit and now carry the digit of
the tables: the falls of the selected two-cell circuit of `ledge_E6rc5`
(12.5 %, before 12.4; twice in the entry on the 50 % cell with the
mismatch curriculum) and the success of the selected fixed-τ circuit at
noise 0.2 (0.81–0.83, before 0.81–0.82).
*Few-bit check.* The few-bit circuits live on a grid over ±10 while the
circuit clips recurrent couplings to ±5; `docs/results/final_items.md`,
section 6, compares the stored and the used recurrent levels of every
bits-per-parameter run of E4.
*Validation-selected circuit against the tuned timers.*
`docs/results/hand_tuning.md` opens with this comparison at every level,
with paired intervals. Ledge: the selected three-cell circuit is not
separated from the timer tuned per level at 5, 10, 20 or 30 % (5 %: 0.87
against 0.91, Δ recovery −0.04, −0.15 to +0.08), and it is below the
one-setting timer at 5 % (0.87 against 0.99, −0.12, −0.22 to −0.03).
Bump: not separated from the per-level timer at 5 and 10 % with a random
start (the 5 % circuit adapted at 10 % crashes more, +0.73 points, +0.05
to +1.71), ahead at 20 and 30 %.
*Left as future work, not part of the reported results:* a wider
sampling-period study of B4, the re-scoring of every comparison under
other recovery criteria (`docs/results/criterion_sensitivity.md` and
`paired_all.md` cover only part of the comparisons), bits per parameter
and the sampled controller on the bump task, five seeds for the arms
that have three (T0p of the 50 % experiment among them), and one
uninterrupted run of `scripts/reproduce.py` from a clean clone.

## WR3 work (Nov 6)

The project plan of Nov 5 maps onto the repo as follows. T1 = wall
avoidance (Phases 1–4); T2 = ledge escape (reflex 2); B1 = the hand analog
timer A1 and the digital timer D1; B2 = the ideally trained circuit
evaluated under nonidealities ((d) in Stage C); E1 = the Phase 3 sweep;
E2 = Stage B's size sweep (T0 = 2 cells, T1 = 3, T2 = 4); E3 = Stage C;
E4 = Phase 4 on T1, now also on T2; E5 = the sampled digital controller
B4 on the test set (`ledge_B4t1` → `ledge_B4t2`); E6 = the trainable
time-constant ablation (`ledge_E6tau1` → `ledge_E6tau2`). Everything
reported in the paper is listed in `docs/results/manifest.md` with its
sweep config, seeds and columns.

**Gate (B3, trained memoryless map).** New method `mlp`
(`src/reflexbot/mlp.py`): a two-layer tanh MLP from the two cliff readings to the wheel
commands, trained with the same loss, batches and two-stage schedule as
the circuit, hardware-independent (an ideal digital map). Validation set,
widths 8 / 32 / 128, 3 seeds, 150 + 150 steps (`ledge_B3v1` →
`ledge_B3v2`): **per-encounter success 0.00 on all 9 runs at both
stages**. After stage 1 the maps park (stalled 1.0, six runs), edge-follow
(wrong_heading 1.0 at 0.5–2 cm, two runs) or drive off the edge (one run,
falls 1.0); after stage 2 at `w_turn 20` five of nine creep at 0.04 m/s
(cut: no valid encounter), one parks, one edge-follows, one keeps falling.
Root cause: with only the instantaneous readings the map cannot reverse
for longer than the reading lasts, so every loss minimum it can reach is
one of the degenerate behaviours the loss prices (park, edge-follow, creep)
or a fall; the two-stage schedule that rescues the circuit (circling as a
stepping stone) has nothing to build on. The test-set runs (`ledge_B3` →
`ledge_B3b`, 5 seeds, 300 + 150 steps) are the paper's numbers: **success
0.00 on all 15 runs at both stages**. After stage 1 (300 steps at
`w_turn 5`) twelve runs park or dither in front of the edge (stalled 1.0,
quiet speed 0.13–0.17 m/s, turning 0.3–0.6 rad/s), two edge-follow at
1 cm (widths 32 and 128, seed 3) and one drives off (width 128, seed 0,
falls 1.0). After stage 2 at `w_turn 20` eight of the fifteen no longer
reach the edge at all (seven creep at 0.03–0.06 m/s, one spins in place
at 3.75 rad/s), five still park (success 0.00 on 128–896 valid
encounters), and the two width-128 runs that reach the edge drive off it
(falls 1.0 on seeds 0 and 4). The Stage A hand-designed memoryless maps
(D0, A0) already scored 0, so H1's premise holds for hand-designed and
trained memoryless controllers alike.

**B4, sampled digital RNN.** New method `sampled`
(`src/reflexbot/sampled.py`): a discrete-time leaky-integrator RNN with the circuit's cell
equation, run at a control period `T_s` on a modeled microcontroller with
an 8-bit ADC on the readings, an 8-bit DAC on the wheel commands and 8-bit
weights (fake quantization, straight-through gradients), wheel commands
held between ticks (the robot ODE integrated with constant commands,
`lax.scan` over ticks). Three cells, `T_s` ∈ {50, 100, 200} ms on the
validation set first (`ledge_B4v1` → `ledge_B4v2`).

**E4 on T2.** `ledge_E4_round`: the stage-2 circuit rounded to 1 / 2 / 3 /
4 / 6-bit DAC levels, evaluation only, 5 seeds. `ledge_E4_train`: few-bit
training with Shem's digital trainables warm-started from the stage-2
circuit, 150 steps at `w_turn 20`, bits 1–4, 5 seeds.

**E1 with five seeds.** `phase3_ideal`, `phase3_core`, `phase3_ext` extended
to seeds 0–4 (the hand and digital rows are seed-free); figures regenerated
by `scripts/analyze_phase3.py`. Collision rate (%) at mismatch 0 / 0.05 /
0.1 / 0.2 / 0.3 / 0.4 / 0.5, noise 0: trained in cell 0 / 0 / 0 /
0.04 ± 0.02 / 0.21 ± 0.14 / 6.2 ± 5.1 / 11.6 ± 3.1; trained ideally then
evaluated 0 / 0 / 0 / 0.13 ± 0.16 / 1.57 ± 1.47 / 9.3 ± 3.6 / 17.2 ± 3.7;
hand circuit gain 6: 0 through 0.3, 0.15 at 0.4, 7.0 at 0.5; gain 2: 0.2 /
1.6 / 7.3 / 14.8 at 0.2 / 0.3 / 0.4 / 0.5; digital reflex 0 everywhere.
Noise 0.05 changes nothing beyond 0.1 points. The Oct 24 three-seed
conclusions stand: mismatch-aware training beats ideal training by 7.5×
at 30 % mismatch, the gain-6 hand circuit stays at 0 through 30 % because
it keeps a larger clearance, and noise is a null axis for T1.

**E2 at six cells (`ledge_E2n6` → `ledge_E2n6b`, four hidden cells, 3
seeds, two-stage, `ledge_v1` at 5 % mismatch):** success 0.00 / 0.94 / 0.84,
0 falls; seed 0 creeps at 0.06 m/s after stage 2 (stalled 1.0), the other
two cruise at 0.18–0.19 m/s. Six cells do not improve on three (0.86–0.90
on five seeds) or two (0.86–0.97); the size sweep is flat from two cells
up and the extra cells only add a seed that stays in a degenerate
solution.

**E4 on T2, results (`ledge_E4_round`, `ledge_E4_train`, `ledge_E4_cont`;
stage-2 three-cell circuit T1 from `ledge_B2`, `ledge_v1` at 5 % mismatch,
seeds 0–4).** Unrounded: success 0.90 / 0.87 / 0.90 / 0.87 / 0.86, 0 falls.
*Rounded after training* to a b-bit grid over ±10 (the parameter range,
step 20 / 2^b): 6 bits is lossless
(0.84 / 0.88 / 0.87 / 0.92 / 0.86, 0 falls); 4 bits keeps 0 falls but two
seeds lose the turn (0.88 / 0.23 / 0.93 / 0.88 / 0.59, wrong heading 0.77
and 0.41); 3 bits splits (1.00 / 1.00 / 0.00 / 0.87 / 0.00: seed 2 stalls
with 8.7 % falls, seed 4 edge-follows); 2 bits falls on three seeds
(98–100 %) and parks or edge-follows on the other two; 1 bit falls on
every seed (98–100 %). *Trained at b bits* (Shem's digital trainables
warm-started from the same circuit, 150 steps at `w_turn 20`, hard
sampling from step 100): 4 bits 1.00 / 0.97 / 0.88 / 0.92 / 0.86 and 3 bits
0.91 / 0.87 / 0.85 / 0.90 / 0.87, both with 0 falls on all seeds; 2 bits
0.93 / 0.98 / 0.00 / 0.93 / 0.84 with 0 falls (seed 2 parks at 0.05 m/s);
1 bit fails (three seeds park, two fall 98–100 %). Control
(`ledge_E4_cont`): the same 150 extra steps without quantization give
0.80 / 0.86 / 0.92 / 0.95 / 0.88 (mean 0.88, as before), so the 4-bit
mean of 0.93 is within the seed spread, not an improvement. Conclusion:
rounding needs 6 bits, few-bit training needs 3 bits (8 levels per
parameter, 18 parameters) for the ledge reflex, against 2 bits for wall
avoidance (Phase 4); 2 bits loses one seed in five to parking. Table:
`docs/results/paper/tab_e4.tex`.

**B4 diagnosis (validation set).** With the circuit's recipe shortened to
150 + 150 steps (`ledge_B4v1` → `ledge_B4v2`, three cells, 8-bit
converters and weights, periods 50 / 100 / 200 ms, 3 seeds) every run
parks or creeps (success 0.00, stalled 0.6–1.0, speeds 0.06–0.19 m/s).
The stage-1 loss at 150 steps (2.1–2.6) matches the analog circuit's at
the same step (1.9), and the analog needed 300. Rerun with 300 + 150 steps
(`ledge_B4d1` → `ledge_B4d2`, periods 50 ms, hidden 3 and 8, continuous
and 8-bit): after stage 1 the continuous three-cell controller finds the
reflex on two seeds of three (success 1.00 and 0.92, 0 falls; seed 0
parks), the 8-bit one on one seed (0.75, but 37 % falls), and every
eight-cell controller parks (stalled 1.0) as the memoryless maps did.
After stage 2 the two working continuous seeds are scored stalled
(success 0.00) at a lower loss (2.20 → 1.59). Their rollouts show the
manoeuvre intact (reverse 3 cm, turn −171° on average, 0 falls) followed
by a cruise at exactly 0.150 m/s, where stage 1 cruised at 0.155 m/s and
the resume criterion requires ≥ 0.15 m/s for 0.5 s: the fixed criterion
sits on the controller's cruise speed. The analog circuit cruises at
0.196 m/s under the same loss. Whether the slower cruise is the cost of the 50 ms hold (the robot moves 1 cm per tick, the width of the sensor ramp) was checked with periods 12.5 / 50 / 100 / 200 ms (`ledge_B4p1` → `ledge_B4p2`; next entry).

**B4 control-period sweep (`ledge_B4p1` → `ledge_B4p2`, validation set,
three cells, 300 + 150 steps, periods 12.5 / 50 / 100 / 200 ms, continuous
(q0) and 8-bit converters and weights (q8), 3 seeds).** The 12.5 ms
variant samples at the simulator step (`sim.n_save 961`), so it holds no
command longer than the integrator does. After stage 2, q0 at 12.5 ms
succeeds on all three seeds (1.00 / 0.92 / 1.00, 0 falls, cruise 0.16–0.18
m/s); at 50 ms the two seeds that had the reflex after stage 1 cruise at
0.152 and 0.134 m/s and are scored stalled, the third creeps; at 100 ms
two seeds fall (31 %, 25 %) and one creeps; at 200 ms all three stall,
creep or fall. After stage 1 alone, q0 finds the reflex on 2 of 3 seeds
at 12.5 ms (1.00 at 0.197 m/s, 0.77) and at 50 ms (1.00, 0.92), and falls
on every seed at 100 and 200 ms (50–100 %, cruising at 0.32–0.36 m/s).
With 8-bit converters and weights no stage-1 run succeeds at any period
(12 runs: stall, creep or fall) and 2 of 12 stage-2 runs do (50 ms seed 0
at 1.00, 100 ms seed 2 at 0.92), against 4 of 12 and 3 of 12 continuous.
Reading: the sampled controller can do the job when it samples as fast as
the simulator integrates; a 50 ms hold (1 cm of travel per tick, the width
of the sensor ramp) already costs it a quarter of its cruise speed, and
100 ms costs it the reflex. Which of the ADC, DAC or weight quantization hurts training was checked next (`ledge_B4q1`, each alone at 50 ms; entry below), and the 12.5 ms and 50 ms arms were run on the test set with 5 seeds (`ledge_B4t1` → `ledge_B4t2`; entry below).

**B4 quantization ablation (`ledge_B4q1`, validation set, 50 ms, three
cells, stage 1 only, 3 seeds, one quantizer at a time).** 8-bit ADC on the
readings alone: 0 of 3 seeds recover (all stalled: they reverse and turn
−121° to −186° but do not resume within 8 s); 8-bit DAC on the commands
alone: 1 of 3 (0.91; one seed falls 100 %); 8-bit weights alone: 1 of 3
(0.92). The continuous arm at the same period recovers on 2 of 3 seeds and
all three quantizers together on 0 of 3. No single quantizer is the cause;
with three seeds per arm the counts only say that straight-through
fake quantization makes stage 1 less reliable for this controller. Not
investigated further: the test-set runs use the continuous controller at
12.5 and 50 ms and the 8-bit one at 12.5 ms.

**B4 on the test set (`ledge_B4t1` → `ledge_B4t2`, `ledge_v1` at 5 %
mismatch, three cells, 300 + 150 steps, seeds 0–4).** Continuous at 12.5
ms (sampled at the simulator step): after stage 2 success 0.94 / 0.88 /
0.84 / 0.92 / 0.90 with 0 falls on every seed, cruise 0.16–0.18 m/s (after
stage 1 alone 0.00 / 1.00 / 0.98 / 0.94 / 0.98; seed 0 circles after stage 1,
0.16 m/s at 0.59 rad/s, and stage 2 recovers it). Continuous at 50 ms: after stage 1 four of five
seeds have the reflex (0.98 / 1.00 / 0.94 / 0.98 at cruise 0.154–0.201
m/s; seed 0 parks), after stage 2 two of five (0.93, 0.94): seeds 1 and 2
still do the manoeuvre (reverse 0.6–3.8 cm, turn 136–185°, 0 falls) but
cruise at 0.152 and 0.134 m/s and are scored stalled, and seed 0 creeps.
8-bit converters and weights at 12.5 ms: 0.00 / 0.00 / – / 0.92 / 0.92
(two seeds stall, one creeps). Stage 2 lowers the continuous sampled
controller's cruise speed on every seed that has the reflex after stage 1
(by 0.002–0.052 m/s at 50 ms, 0.004–0.016 m/s at 12.5 ms; the one 8-bit
seed with the reflex after stage 1 speeds up, 0.169 → 0.186 m/s), which
the analog circuit does not show
(0.196 m/s after stage 2). No B4 run falls at either period. Reading
(E5): with the same cell equation, loss and schedule, the
digital controller matches the analog circuit only when it samples every
12.5 ms; at 50 ms its learned cruise sits at the resume threshold on two
seeds of five, and 8 bits cost it three seeds of five.

**Not in WR3 (Nov 6), recorded in this file only:** the E1 figure
(`docs/results/paper/fig_e1.pdf`), the E4 table (`tab_e4.tex`), the
ideal-hardware rows of the T2 table (`tab_validity.tex`), the warm-start
arm T1w, the 90/120° criterion sensitivity, the bump escape (future work
at that date; see "Reflex 3: bump escape (design, Nov 7)").

**E6, trainable time constant (`ledge_E6tau1` → `ledge_E6tau2`, three
cells, `ctrl.train_tau`, `ledge_v1` at 5 % mismatch, 300 + 150 steps,
seeds 0–4).** Each cell gets a trainable rate r_i = τ₀ / τ_i in [0.25, 4]
(τ_i from 0.8 s down to 0.05 s), mismatched like the gain; the default
compile is untouched (`tests/test_infra.py::test_trainable_tau_...`
checks that r = 1 reproduces the fixed-τ dynamics). After stage 1 four of
five seeds are scored stalled (they reverse and turn 150–220° but do not
resume within 8 s); after stage 2 **all five recover 0.97 / 0.96 / 0.99 /
0.93 / 0.98 of their encounters with 0 falls**, cruising at 0.19–0.21 m/s
with quiet turning rates of 0.01–0.13 rad/s and heading changes of
143–174°, against 0.86–0.90 for the fixed-τ three-cell circuit (T1,
wrong-heading re-approaches 0.10–0.14 vs 0.01–0.07 here), 0.86–0.97 for
the two-cell circuit, and 0.96 for the digital timer. The learned rates
are asymmetric between the motor cells on four seeds (e.g. seed 1: r =
0.33 / 3.72, i.e. τ = 0.60 / 0.054 s; seed 2: 0.46 / 2.86; seed 3: 1.10 /
0.31; seed 4: 0.60 / 0.40) with the hidden cell at r = 0.3–1.2 (seed 0's
hidden rate sits at the 0.25 bound; `params.npz` stores the raw value
−4.96, the rollout clips it straight-through like every other
parameter). Reading: with one slow and one fast motor cell the circuit
can time the pivot after the reversal in the cells' own time constants,
which the fixed-τ circuit had to build from couplings. Robustness of this arm in the 10 / 20 / 30 % mismatch cells: `ledge_E6c1` → `ledge_E6c2` (next entry).

**E6 in the mismatch cells (`ledge_E6c1` → `ledge_E6c2`, trainable τ,
three cells, trained and evaluated at 10 / 20 / 30 % mismatch, noise 0,
seeds 0–4, two-stage).** Stage-2 success per seed: 10 %: 0.87 / 0.83 /
0.95 / 0.96 / 0.97; 20 %: 0.92 / 0.89 / 0.84 / 0.92 / 0.00 (seed 4 parks
at 0.10 m/s); 30 %: 0.86 / 0.00 / 0.16 / 0.87 / 0.83 (seed 1 parks, seed
2 stalls). **Falls: 0 on all 15 runs**, where the fixed-τ circuit trained
in the same cells (`ledge_C2` T1) has 0 falls at 10 and 20 % and 2.2 / 0 /
0.3 / 2.9 / 1.4 % at 30 % (success 0.63 / 0.59 / 0.86 / 0.71 / 0.11). Fixed
τ loses one seed of five at 10 % (0.03) and at 20 % (0.00); trainable τ
loses none at 10 %, one at 20 %, two at 30 %. Reading: the trainable time
constants buy a fall-free manoeuvre through 30 % mismatch and higher
success on the seeds that escape, at the price of more seeds ending in
the parked solution at high mismatch; the mismatched rates (r scaled by
N(1, σ_m²) per instance) do not break the manoeuvre. After stage 1 alone
the picture is the usual one (stalling, circling), so stage 2 matters as
much here as for the fixed-τ circuit.


## Plan of record (Oct 24, 2026)

Phases planned on Oct 24 for the run-up to WR3 (Nov 13). Status at that date: Phases 1–3 done Oct 24 (see the findings above). Items 4 and 5 were done afterwards: the reflex 2 design and build ("Reflex 2: ledge avoidance (design, Oct 24)", "Reflex 2: build and first results (Oct 24, evening)"), few-bit couplings (Phase 4) and the digital comparison (the sampled controller B4, "WR3 work (Nov 6)").

1. **Phase 1, experiment infrastructure.** Every run reproducible: config +
   seed in, `metrics.json` / params / plots out under `runs/` (git-ignored).
   A sweep runner over several seeds that writes a summary CSV/markdown table
   with means and spread. Fixed, held-out evaluation sets (start poses and
   mismatched hardware instances) shared by every method.
   * Known gap on Oct 24, closed by Phase 1: in `scripts/train_wall_avoid.py` the 128 evaluation start poses were drawn from `--seed` (hardware and noise seeds were fixed), so runs with different seeds were evaluated on different poses. The Oct 24 seed table above should be read with that caveat. Since Phase 1 the script evaluates on a committed evaluation set (`--eval-set`, default `wall_avoid_v1`).
2. **Phase 2, fix the objective.** Remove the loopholes:
   penalize any deviation from cruise speed rather than only speed below a
   target, penalize turning only when the sensors are quiet, or define the
   reflex spec explicitly. Goal: training from a random start matches the
   hand reflex's collision rate at the same speed, across at least 3 seeds.
   Record what did not work.
3. **Phase 3, robustness sweep.** Mismatch rstd 0 → 0.3 and
   noise std 0 → 0.05. Four controllers: (a) the hand reflex, digital and
   ideal; (b) the hand reflex built into the analog circuit, untrained;
   (c) the circuit trained with Shem under mismatch and noise; (d) the circuit
   trained ideally, then evaluated with mismatch and noise. Plots with error
   bars; find where hand design breaks.
4. **Stretch, before WR3: design reflex 2, ledge avoidance** (design only in this plan; built the same evening, see "Reflex 2: build and first results"). A downward cliff sensor; on a ledge the robot must reverse for a while and then turn, so timing and memory matter and a dynamical circuit should beat a memoryless map. Wheel speeds can already go negative (base 0.2 m/s, gain 0.3 m/s). The design is the section "Reflex 2: ledge avoidance (design, Oct 24)" of this file.
5. **Deferred on Oct 24 until after Phase 3 (both done later: Phase 4, and the sampled digital controller B4).** Few-bit couplings (Shem's discrete
   trainables, Gumbel-softmax, 1–3-bit DAC settings; report how many
   converters a digital controller would need instead) and the digital
   comparison (a same-size Lechner-style digital continuous-time network
   trained ideally, then evaluated quantized and mismatched).

## Milestones

| Date | Deliverable |
|---|---|
| Fri Oct 30 | WR2 survey: trainable analog dynamical systems for low-power robot control |
| early Nov | Phases 2–3 (objective, robustness sweep) |
| Fri Nov 13, 11:59pm | WR3: initial prototype + write-up (Option B project) |
| late Nov | Experiments for the final write-up (plan of Nov 14) |
| Thu Dec 10, 5:50pm | WR4: final project write-up |

## Risks

* **Sim-to-real.** It's simulation only. Mitigation: model mismatch and
  noise explicitly, and report results across hardware instances.
* **Local minima and loopholes in the loss.** Mitigation: careful loss
  design, warm starts from hand-designed reflexes, several seeds.
* **Discontinuous contact.** Mitigation: smooth proximity sensing; no
  hard-contact signals in the gradient path.
* **Novelty.** Hand-wired reflexes are decades old (Braitenberg 1984, BEAM
  robots). The contribution must be the training under hardware
  nonidealities and the measured benefit over hand design.
