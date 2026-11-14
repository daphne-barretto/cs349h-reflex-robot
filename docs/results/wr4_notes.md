# Technical notes for the final write-up (Nov 14)

What the experiments support, what they do not, and where each number
lives. Numbers are quoted from the generated tables
(`docs/results/wr4_tables.md`, `bump_2cm.md`, `val_selection.md`,
`paired_stats.md`, `derisk.md`); the generated tables are
authoritative. Dated detail and negative
results are in `docs/PLAN.md`.

## Claims the runs support

1. **A timed reflex can be trained into a few analog cells, and a static
   map cannot do it.** Ledge escape: two- and three-cell circuits recover
   0.86–0.97 of first encounters with no fall in 2048 held-out rollouts
   on all ten seeds; every static map (hand-designed, trained MLPs of
   8–128 units) scores 0.00. Bump escape repeats it with a contact pulse.
   Tables "T2 ledge escape at 5 %" and "T3 bump escape, 4 cm".
2. **Training under mismatch removes the falls a hand-tuned timer makes.**
   Ledge: 0 falls through 20 % mismatch and about 1.4 % at 30 %, against
   1.7 / 8.2 / 6.2 % for the hand analog timer at 10 / 20 / 30 % and
   2–5 % for the same circuit trained ideally. Bump (4 cm): the three-cell
   circuit trained in the 10 / 20 / 30 % cells recovers 0.83–0.97 on 14 of
   15 runs (one seed stalls at 20 %) with at most 2.7 % crashes, against
   0.49 / 0.32 / 0.19 and 5.2 / 14.3 / 24.6 % crashes for the hand timer. Paired intervals: `paired_stats.md` (the 20 % ledge
   difference is separated from zero, the 30 % one is not).
3. **What carries the memory.** Not the recurrence and not the biases: two
   feed-forward leaky cells learn both reflexes, and with the biases
   deleted after training the ledge reflex still works (four couplings,
   0.88–0.97 on four seeds of five, 0 falls; 0.95–1.00 with two trained
   time constants). The timing comes from a strongly driven, saturated
   cell that decays after the reading ends, plus re-triggering at the
   edge. Biases are needed during training on the ledge only (bias-free
   training from scratch falls on about half the rollouts on every seed).
4. **Trainable time constants help.** Ledge success 0.93–0.99 on five
   seeds, 0 falls through 30 % mismatch, 0.92 at noise 0.2.
5. **Cost.** Bits: rounding needs 6 bits, training at b bits needs 3
   (ledge) against 2 (wall avoidance). Size: flat from two cells; larger
   circuits only add a failing seed. A sampled digital controller with
   the same cell equation matches the circuit at a 12.5 ms control period
   and loses seeds at 50 ms and with 8-bit converters.
6. **The seed fragility is a training cost, not a deployment risk.**
   One seed in five ends in a degenerate solution in several arms; the
   validation set rejects all of them, and the validation-selected
   circuit is at or above 0.85 on the held-out set in every 5 % arm, also
   with a budget of three restarts. In the mismatch cells the selected
   three-cell circuit holds 0.86–0.96 with at most 0.3 % falls through
   30 % on the ledge and 0.94–0.96 with at most 1.1 % crashes on the bump
   task (`val_selection.md`). The per-seed tables show the spread; the
   validation-selected circuit is the deployed result.
7. **A tighter crash tolerance on the bump task is learnable with a
   tolerance curriculum** (unchanged loss; crash line moved in 0.5 cm
   stages from the 4 cm circuits; sharper crash latch at the last stage):
   at 2 cm, 0.85–0.96 success with 1–6 % crashes on 14 of 15 held-out
   circuits, against 0.65 and 8.4 % for the hand analog timer and 0.93 and
   3.1 % for the digital timer (`bump_2cm.md`).

## What the runs do not support

* That recurrence is needed for the timed reflexes (it is not, item 3).
  "Continuous-time recurrent circuit" describes the trained family, not
  the mechanism.
* That the hand timer fails because the contact pulse is shorter than the
  cliff reading (measured: about equal).
* That the trained circuits beat a digital timer on ideal hardware (they
  match it); the comparison that separates is against the hand *analog*
  design under mismatch and noise.
* Anything about energy, a transistor-level circuit, or hardware.
* Random-init training directly at a 2 cm bump tolerance (it creeps); the
  2 cm result needs the curriculum and its extra 600 steps.
* The 0.51 → 0.75 improvement at noise 0.5 from trainable time constants
  quoted on Nov 7 (three seeds, unequal protocols); see the noise table
  with five seeds and the like-for-like fixed-τ arm.

## Caveats

* Simulation only; smooth sensors; no contact or fall dynamics (a fallen
  or crashed robot keeps moving and is scored after the fact); the bump
  wall is penetrable and "crash" is penetration beyond a tolerance.
* The per-encounter criterion is a design choice (resume speed, heading,
  windows). Its thresholds are distances in the margin signal; when the
  bump tolerance changes they are re-anchored physically, and only the
  fixed-criterion scores are comparable across tolerances.
* The two-stage schedule and the curriculum were chosen on validation
  sets; every held-out set was evaluated once per final recipe, except
  that the 2 cm diagnosis read per-rollout results of the 4 cm circuits
  on the held-out bump set (no candidate was scored there before the
  final run).
* Training collapses at 50 % mismatch on the ledge.
* Quoted parameter values are the clipped ones
  (`controller.effective_params`).

## Derisking (evaluation only, `derisk.md`)

* Under ten perturbations (halved solver step, 36 s rollouts, sensor
  ramp and position, wheel asymmetry up to ±10 %) the recurrent trained
  circuits (T0, T1, T1r) never fall; of 220 evaluations of 2048 rollouts
  three contain a single fallen rollout (the no-recurrence circuit twice,
  the hand timer once). The halved step reproduces every success value
  to two decimals.
* Success as defined is sensitive to wheel asymmetry at ±10 %: the robot
  then veers at 0.25 rad/s and circuits with their own steady drift
  exceed the criterion's 0.3 rad/s cruise threshold and count as stalled
  while completing the manoeuvre. This is a limit of both the
  criterion and the circuits' slow cruise drift. The circuit senses the
  edge only, so it cannot correct a plant veer during cruise; training
  could only lower its own drift (not run).

## Corrections to the WR3 draft text (Nov 14)

* Wall avoidance: the trained circuit keeps 0.11 m from the walls (not
  0.07 m); the hand circuit's 0.18 m is right.
* Ledge: the trained circuits turn 102–160° (not 110–140°) and the hand
  timer 164° on the held-out set (154° was its validation value).
* The size arms and the noise panels now have five seeds each; the
  four-cell and six-cell circuits each lose one seed of five.
