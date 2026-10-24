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

## Next steps, in order

1. **Loss design.** Penalize any deviation from cruise speed, not just
   speed below a target. Penalize turning only when the sensors are quiet.
   Retry training from a random start.
2. **Robustness sweep.** Vary mismatch from 0 to 30% and noise from 0 to
   0.05. Compare the hand reflex in the circuit against the Shem-trained
   circuit, and find where hand design breaks.
3. **Reflex 2: ledge avoidance.** Add a downward "cliff" sensor. On a ledge
   the robot must reverse for a while and then turn.
   * Timing and memory matter here, so a dynamical circuit should beat a
     memoryless map.
   * Wheel speeds can already go negative (base 0.2 m/s, gain 0.3 m/s).
4. **Few-bit couplings.** Use Shem's discrete trainables (Gumbel-softmax)
   for 1–3-bit DAC settings. Report how many converters a digital
   controller would need instead.
5. **Digital comparison.** Train a same-size digital continuous-time network
   (Lechner-style) in ideal conditions, then evaluate it quantized and
   mismatched.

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
