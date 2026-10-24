# Project plan: trained analog reflexes for a 2D robot

Last updated: Oct 24, 2026.

## Question

Can a robot's reflexes be stored in the physical parameters of a small analog
circuit, trained offline with Shem, and stay reliable under real hardware
imperfections (mismatch, noise, few-bit programming)? And where does a
trained *dynamical* circuit beat a hand-designed reflex?

## Decisions so far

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
dynamics, it's just not trained (yet). A later extension could co-optimize
one body parameter, such as sensor angle or wheel base, alongside the
circuit.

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
   * **Training from it** mostly trades speed for clearance: the current
     loss lets it slow to 0.15 m/s for free.
   * **Implication:** wall avoidance in an empty box can't show Shem's
     value. We need tasks where a hand-designed, memoryless reflex
     struggles.

## Findings, Oct 24 (Phase 0: setup reproduced on a second machine)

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
   digital comparison (PLAN step 5) is still deferred.

## Plan of record (Oct 24, 2026)

Phases planned on Oct 24 for the run-up to WR3 (Nov 13). Status: Phases 1–3 done Oct 24 (see
the findings above); reflex 2 design in progress.

1. **Phase 1, experiment infrastructure.** Every run reproducible: config +
   seed in, `metrics.json` / params / plots out under `runs/` (git-ignored).
   A sweep runner over several seeds that writes a summary CSV/markdown table
   with means and spread. Fixed, held-out evaluation sets (start poses and
   mismatched hardware instances) shared by every method.
   * Known gap (Oct 24): in `scripts/train_wall_avoid.py` the 128 evaluation
     start poses are drawn from `--seed` (hardware and noise seeds are
     fixed), so runs with different seeds are evaluated on different poses.
     The Oct 24 seed table above should be read with that caveat. Phase 1
     decouples them.
2. **Phase 2, fix the objective** (was next step 1). Remove the loopholes:
   penalize any deviation from cruise speed rather than only speed below a
   target, penalize turning only when the sensors are quiet, or define the
   reflex spec explicitly. Goal: training from a random start matches the
   hand reflex's collision rate at the same speed, across at least 3 seeds.
   Record what did not work.
3. **Phase 3, robustness sweep** (was next step 2). Mismatch rstd 0 → 0.3 and
   noise std 0 → 0.05. Four controllers: (a) the hand reflex, digital and
   ideal; (b) the hand reflex built into the analog circuit, untrained;
   (c) the circuit trained with Shem under mismatch and noise; (d) the circuit
   trained ideally, then evaluated with mismatch and noise. Plots with error
   bars; find where hand design breaks.
4. **Stretch, before WR3: design reflex 2, ledge avoidance** (design only,
   no build yet). A downward cliff sensor; on a ledge the robot must reverse
   for a while and then turn, so timing and memory matter and a dynamical
   circuit should beat a memoryless map. Wheel speeds can already go negative
   (base 0.2 m/s, gain 0.3 m/s). The design goes into this file.
5. **Deferred until after Phase 3.** Few-bit couplings (Shem's discrete
   trainables, Gumbel-softmax, 1–3-bit DAC settings; report how many
   converters a digital controller would need instead) and the digital
   comparison (a same-size Lechner-style digital continuous-time network
   trained ideally, then evaluated quantized and mismatched).

## Milestones

| Date | Deliverable |
|---|---|
| Fri Oct 30 | WR2 survey: trainable analog dynamical systems for low-power robot control |
| early Nov | Pitch to Prof. Achour (office hours or email); next steps 1–2 done |
| Fri Nov 13, 11:59pm | WR3: initial prototype + write-up (Option B project) |
| late Nov | Next steps 3–4 |
| Thu Dec 10, 5:50pm | WR4: final project write-up (no late days) |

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
