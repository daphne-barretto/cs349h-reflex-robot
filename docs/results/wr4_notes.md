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
   *Mismatch warm start* (ledge): starting the cell's training from the
   5 % circuit instead of a random start (150 steps in the cell) removes
   the lost seeds of T0 and T1 at 20 %, and costs a seed elsewhere: T0
   seed 2 at 10 % (0.27, where training from scratch keeps all five at
   0.80–0.91) and T1r seed 1 in all three cells (0.18 / 0.55 / 0.24).
   T0 and T1 at 20 %: 0.84–0.93 on all ten runs, 0 falls
   (from scratch one or two seeds of five are lost); at 30 % T0 holds
   0.80–0.91 with 0 falls on all five seeds and T1 0.85–0.90 on four
   (from scratch three runs of ten reach 0.80). The same circuits only
   evaluated at 20 % without any training in the cell fall on 0–9 % of
   rollouts (T1) or not at all (T0). On the bump task (4 cm) the same
   recipe keeps the two-cell circuit at 0.84–0.97 on all 15 runs
   (from scratch one seed of five is lost per cell) and removes the
   lost three-cell seed at 20 %, but at 30 % the three-cell circuits
   trained from scratch are better (0.83–0.94 on five seeds against two
   dropped seeds with the warm start): the warm start is the more
   reliable recipe through 20 %, not everywhere.
3. **What carries the memory.** Not the recurrence and not the biases: two
   feed-forward leaky cells learn both reflexes, and with the biases
   deleted after training the ledge reflex still works (four couplings,
   0.88–0.97 on four seeds of five, 0 falls; 0.95–1.00 with two trained
   time constants). The timing comes from a strongly driven, saturated
   cell that decays after the reading ends, plus re-triggering at the
   edge. Biases are needed during training on the ledge only (bias-free
   training from scratch falls on about half the rollouts on every seed).
   This holds at 5 % mismatch. At 20 % mismatch recurrence matters for
   *training*, not for the mechanism: trained from a random start in
   the 20 % cell the feed-forward circuit loses the reflex (fixed τ,
   0.23–0.73) or parks at the edge (trainable τ, 0.00 on five seeds),
   where the two-cell recurrent circuit keeps three seeds of five and
   the three-cell one four. The same feed-forward circuit with trained
   time constants, started from its 5 % solution and adapted in the
   cell, holds 0.90–0.92 with 0 falls at 20 % on four seeds of five. At
   30 % it holds on two seeds only (0.86 / 0.84; 0.47, 0.28 and 0.00 on
   the others, 0 falls), against 0.80–0.91 on all five for the two-cell
   recurrent circuit adapted the same way. Single factors are not
   resolved with five seeds: the two-cell and three-cell recurrent
   circuits differ by one seed at 20 %, and the two-cell recurrent and
   feed-forward ones overlap on two. After the warm start the strong
   coupling sits at the −10 limit of the parameter range in both
   feed-forward arms; with τ fixed at 0.2 s nothing else can lengthen
   the timing and the circuit turns less (108–119° against 134–154° at
   20 %), but its largest losses are circling stalls, so the gain limit
   as the cause is a hypothesis, not a result.
4. **Trainable time constants help.** Ledge success 0.93–0.99 on five
   seeds, 0 falls through 30 % mismatch, 0.92 at noise 0.2. Like for
   like under noise (both stages trained in the cell, five seeds): at
   5 % mismatch and noise 0.2, 0.88–0.94 on all five seeds against
   0.78–0.86 on four for fixed τ (the fifth stalls); at 20 % and noise
   0.5, 0.67–0.75 against 0.00–0.63. At 5 % and noise 0.5 the five-seed
   means are equal (0.60), each arm losing or nearly losing one seed.
   The cleanest comparison is under the noise warm start (5 % noise-free
   circuit adapted in the noise cell), where neither arm loses a seed:
   trainable τ is ahead on the five-seed mean in all four cells, 0.90 /
   0.69 / 0.87 / 0.58 against 0.81 / 0.66 / 0.83 / 0.51 (5 % / 0.2, 5 % /
   0.5, 20 % / 0.2, 20 % / 0.5). That warm start removes every lost seed
   under noise (lowest of 40 runs 0.38) but in the hardest cell (20 %,
   noise 0.5) the trainable-τ circuit trained in the cell from a random
   start is better (0.67–0.75 against 0.38–0.70).
5. **Cost.** Bits: rounding needs 6 bits, training at b bits needs 3
   (ledge) against 2 (wall avoidance). Size: flat from two cells; larger
   circuits only add a failing seed. A sampled digital controller with
   the same cell equation matches the circuit at a 12.5 ms control period
   and loses seeds at 50 ms and with 8-bit converters. Speed (E5, a
   robot k times faster = cells k times slower): with a time-scale warm
   start (k = 1 → 2 → 3 → 4) the three-cell circuit holds 0.91–1.00 with
   0 falls on all five seeds at every k and the two-cell circuit
   0.90–1.00 on 14 of 15 runs; the sampled controller with its period
   scaled to the speed keeps four, three and two seeds of five at k = 2,
   3, 4 (one k = 4 seed falls on 42 % of rollouts), although its
   validation-selected seed still reaches 0.83–1.00. Trained from a
   random start at each k every controller loses seeds to creeping and
   the table is not interpretable as a speed limit; the warm-start
   table is the one to read. No limit speed was found for the analog circuit up to k = 4.
6. **The seed fragility is a training cost, not a deployment risk.**
   One seed in five ends in a degenerate solution in several arms; the
   validation set rejects all of them, and the validation-selected
   circuit is at or above 0.85 on the held-out set in every 5 % arm, also
   with a budget of three restarts. In the mismatch cells the selected
   three-cell circuit holds 0.86–0.96 with at most 0.3 % falls through
   30 % on the ledge and 0.94–0.96 with at most 1.1 % crashes on the bump
   task (`val_selection.md`). With the mismatch warm start the selected
   circuit is 0.80–0.99 with 0 falls in every cell for T0, T1, T1r and
   the feed-forward T0nr_r, and for the three recurrent families any
   three seeds suffice (10 of 10 subsets at or above 0.80). The
   per-seed tables show the spread; the validation-selected circuit
   is the deployed result.
7. **A tighter crash tolerance on the bump task is learnable with a
   tolerance curriculum** (unchanged loss; crash line moved in 0.5 cm
   stages from the 4 cm circuits; sharper crash latch at the last stage):
   at 2 cm, 0.85–0.96 success with 1–6 % crashes on 14 of 15 held-out
   circuits, against 0.65 and 8.4 % for the hand analog timer and 0.93 and
   3.1 % for the digital timer (`bump_2cm.md`). In the mismatch cells
   (two-cell circuit, same curriculum from the cell's 4 cm circuits) the
   trained circuits stay far ahead of the hand timer (success 0.80–0.93
   at 10 and 20 % against 0.44 and 0.22) but only two circuits of five
   meet the crash criterion at 10 % and none at 20 %: the 2 cm
   result holds at 5 % mismatch, and 4 cm is the tolerance that holds through
   30 %.

8. **Training in the easy condition and adapting in the hard one is the
   reliable recipe.** Four cases share it: crash tolerance (4 → 2 cm,
   item 7), mismatch (5 % → the cell), noise (noise-free → the cell) and
   time scale (k = 1 → 2 → 3 → 4). In each, training from a random start
   in the hard condition loses seeds to parking, creeping or circling,
   and 150 steps per level from the easier circuit mostly do not: ledge
   at 20 % mismatch, all ten T0 and T1 runs at 0.84–0.93 with 0 falls;
   noise, no run of 40 lost; time scale, 29 of 30 analog runs above
   0.89. The price: in the hardest cells the adapted circuit can be
   worse than one that trained there and survived (three-cell circuits
   on the bump task at 30 %; trainable τ at 20 % mismatch with noise
   0.5), and the extra stage occasionally breaks a working circuit (T0
   seed 2 at 10 % mismatch, T1r seed 1 in three cells). With validation
   selection both recipes give a selected circuit of similar quality
   (`docs/results/paper/tab_selected.tex`); the warm start needs fewer
   seeds and 150 instead of 450 steps per cell.

## What the runs do not support

* That recurrence is needed for the timed reflexes (it is not, item 3),
  or that it is useless (it helps training from a random start under
  mismatch: at 20 % seven of the ten T0 and T1 runs reach 0.80 against
  none of the ten feed-forward runs, at 30 % three of ten against none).
  "Continuous-time recurrent circuit" describes the trained family, not
  the mechanism.
* That the hidden cell helps training under mismatch: T1 and T0 differ
  by one seed at 20 % and T0 is ahead at 10 %.
* That the feed-forward circuit tolerates mismatch better because its
  timing depends on the logarithm of a gain (the Nov 14 prediction): not
  shown. Trained from scratch in the 20 % and 30 % cells it is worse
  (level at 10 % with fixed τ), and evaluated without retraining at
  30 % the 5 % feed-forward circuits fall on 13–23 % of rollouts
  against at most 2.7 % for the two-cell recurrent circuit.
* That the hand timer fails because the contact pulse is shorter than the
  cliff reading (measured: about equal).
* That the trained circuits beat a digital timer on ideal hardware (they
  match it); the comparison that separates is against the hand *analog*
  design under mismatch and noise.
* Anything about energy, a transistor-level circuit, or hardware.
* Random-init training directly at a 2 cm bump tolerance (it creeps); the
  2 cm result needs the curriculum and its extra 600 steps.
* The 0.51 → 0.75 improvement at noise 0.5 from trainable time constants
  quoted on Nov 7 (three seeds, unequal protocols). Like for like with
  five seeds the means at 5 % mismatch and noise 0.5 are equal (0.60);
  the gain is at noise 0.2 and at 20 % mismatch (item 4).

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
