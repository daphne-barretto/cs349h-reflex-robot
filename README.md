# Trained analog reflexes

Code, saved circuits and results for the final project "Trained Analog
Reflexes: Learning Timed Reflexes in the Parameters of a Few Analog Cells".

Author: Daphne Barretto. Course: Stanford CS 349H, Autumn 2026.

## What this is

The project trains a few analog cells to produce timed robot reflexes. The
controller is a small analog circuit (two to six leaky cells) wired from the
sensors of a simulated differential-drive robot to its two wheels, with no
processor in the loop. The circuit is modeled in
[Ark](https://github.com/WangYuNeng/Ark) and its physical parameters (bias
currents, coupling conductances and, optionally, cell time constants) are
trained with Shem, through the closed loop of robot, sensors and circuit.
Training and evaluation include the nonidealities a fabricated circuit would
have: device mismatch, transient noise and a low bit precision of the
programmed parameters.

Three tasks, all in simulation:

* **T1, wall avoidance.** Two proximity sensors; a memoryless reflex is
  enough.
* **T2, ledge escape.** Two downward cliff sensors at the edge of a table.
  The robot has to reverse, turn and resume after the reading has ended, so
  the controller needs memory.
* **T3, bump escape.** Two bumpers on the body rim give a short contact pulse
  at a wall; again the manoeuvre outlasts the stimulus.

Baselines: a hand-designed analog circuit for each task (for the timed tasks
a hand timer with one latch cell, B1), the trained circuit when it is trained
on ideal hardware and only then evaluated on nonideal hardware (B2), a trained
memoryless map (B3), a sampled digital recurrent controller with converter
bits (B4), and two digital reference policies (a memoryless map and a
two-state timer).

## Setup

Linux or Apple Silicon macOS, CPython 3.11 to 3.14, CPU only.

```bash
bash scripts/setup_env.sh        # creates .venv and installs the package and its dependencies
source .venv/bin/activate
pytest -q -m "not slow"          # the fast tests; plain `pytest -q` adds the end-to-end runs
```

`pyproject.toml` pins jax 0.7.2 (with diffrax 0.7.0, equinox 0.13.8 and
optax 0.2.5) and installs Ark, which contains Shem, from GitHub at commit
`b7c92449685b`. numpy, scipy, lineax, optimistix, networkx and matplotlib are
not pinned; the versions used for the committed results are recorded in
`configs/paper.json`, and `reproduce.py` prints any that differ.

macOS note: install the Xcode Command Line Tools first
(`xcode-select --install`; pip needs `git` to fetch Ark). The Python must be a native arm64
build of 3.11 to 3.14; jaxlib 0.7.2 has no wheels for Intel Macs or for
Python 3.15, so `brew install python@3.12` if the default `python3` is newer.
The setup script picks a suitable interpreter and stops with a message if it
finds none.

## Layout

```
src/reflexbot/        the package
  arena.py, robot.py    arena geometry; robot kinematics and the proximity, cliff and bump sensors
  controller.py         the analog circuit: Ark specification, Shem compilation, parameter injection
  closed_loop.py        robot and circuit as one ODE/SDE (diffrax); rollouts of the baselines
  tasks.py              start poses, losses and per-encounter metrics of the three tasks
  baselines.py, mlp.py, sampled.py   hand-designed reflexes, trained memoryless map, sampled digital controller
  config.py             RunConfig: everything that determines a run, as JSON
  methods.py            builds the circuit for a config; compiled training and evaluation functions
  seeds.py, evalset.py  seed families; the fixed held-out and validation sets (evalsets/*.json)
  experiment.py         one run: train, evaluate, write runs/<sweep>/<run>/
  sweep.py              expand a sweep definition, run it in worker processes, summarize
  mismatch.py, rescore.py, summary.py, plotting.py, video.py   analysis and output helpers
scripts/              command-line entry points (see the table below)
configs/sweeps/       one JSON file per sweep: variants, grids, seeds
configs/wall_avoid_base.json   the base config of every sweep (the ledge and bump sweeps override it)
configs/paper.json    the frozen pipeline: sweeps in dependency order, re-evaluations, report scripts
checkpoints/          parameters, config and headline numbers of every saved run (two files per sweep)
docs/results/         result tables and figures; manifest.md maps each reported number to its source
docs/PLAN.md          the research log: plans, one dated entry per experiment, corrections
tests/                pytest suite
```

Run directories (`runs/`) are large and are not kept in git. What cannot be
recomputed without training, the trained parameters, is in `checkpoints/`.

## Regenerating the paper's tables and figures from `checkpoints/`

No training is involved: each saved circuit is evaluated again under its own
config (on the held-out set, or on the validation set for the twelve sweeps
that were evaluated there), and the tables and figures are rebuilt from those
evaluations and from the re-evaluations of stage 2.

```bash
python scripts/reproduce.py --list            # the steps of configs/paper.json, in order
python scripts/reproduce.py                   # all of it: unpack, evaluate, re-evaluate, report
python scripts/reproduce.py --only reports    # only the tables and figures, from runs already under runs/
python scripts/reproduce.py --check           # generated tables against the committed ones
```

`reproduce.py` runs three stages, which can also be run by hand:

1. **Saved circuits.** `python scripts/checkpoints.py unpack` writes
   `runs/<sweep>/<run>/` with the parameters and config of every saved run.
   `python scripts/sweep.py run configs/sweeps/<sweep>.json --restore` then
   evaluates each run from its own parameters and compares its headline
   numbers with the ones stored in the checkpoint; a deviation above 1e-6 is
   reported and leaves a `MISMATCH` file in the run directory. Before the two
   sweeps of the re-tuned hand timer (`ledge_Ht`, `bump_Ht`) the stage also
   runs `python scripts/tune_hand.py grid ledge bump` (the search on the
   validation sets, kept in `docs/results/hand_grid/`; a finished grid is not
   computed again) and `python scripts/tune_hand.py select` (writes the two
   sweep definitions).
2. **Re-evaluations.** `scripts/reeval.py` evaluates saved circuits under
   changed evaluation settings (the validation sets, other mismatch levels, a
   finer solver step, and so on) into directories named in `configs/paper.json`.
3. **Reports.** Each script writes the output named in its row. All of them
   read `runs/`, except `system_figure.py`, which draws the robot and the
   circuit from the robot parameters; `number_changes.py` also reads
   `docs/results/nov14/` and the current `wr4_tables.md`, `val_selection.md`,
   `paired_stats.md`, `derisk.md` and `paper/tab_*.tex`, so it runs after the
   scripts that write them; `tune_hand.py` also reads
   `docs/results/hand_grid/`.

| Output (under `docs/results/`) | Script |
|---|---|
| `wr4_tables.md`: the main result tables, with per-seed values | `scripts/wr4_tables.py` |
| `paper/fig_e1`, `fig_e3`, `fig_e5`, `fig_selected`, `fig_warmstart` (PDF and PNG); `paper/tab_validity.tex`, `tab_t2.tex`, `tab_t2_full.tex`, `tab_e2.tex`, `tab_e4.tex`, `tab_selected.tex` | `scripts/paper_figures.py` |
| `system_figure.pdf`, `.png` | `scripts/system_figure.py` |
| `val_selection.md`: the seed selected on the validation set, per arm | `scripts/val_select.py` |
| `paired_stats.md`: paired comparisons with cluster bootstrap intervals | `scripts/paired_stats.py` |
| `derisk.md`: the final ledge circuits under ten perturbations | `scripts/derisk_table.py` |
| `hand_tuning.md`: the hand timer re-tuned per mismatch level | `scripts/tune_hand.py` |
| `mismatch50.md`: the 50 % mismatch cell and sign flips | `scripts/mismatch50.py` |
| `power30.md`: 30 % mismatch on 256 new instances | `scripts/power30.py` |
| `final_items.md`: 2 cm bump tolerance, circuits without recurrence or biases, few-bit check | `scripts/final_items.py` |
| `b4_period.md`: solver-step check and the sampling period of the sampled controller | `scripts/b4_period.py` |
| `number_changes.md`: every value that differs from the tables of Nov 14 | `scripts/number_changes.py` |

Every report script runs without arguments, except `val_select.py`, which
takes the five validation directories (`python scripts/reproduce.py --list`
prints each command in full).

Other scripts: `train_wall_avoid.py` and `run_experiment.py` run a single
experiment, `make_video.py` renders a video of a finished run,
`seed_counts.py` writes the seed-count section of `manifest.md`,
`analyze_*.py`, `bump2cm_score.py` and `ledge_calibrate.py` wrote the older
result documents, and `criterion_sweep.py` is a partial sensitivity study
that is not part of the reported results.

A sweep can also be trained from its definition
(`python scripts/sweep.py run configs/sweeps/<sweep>.json`, or
`python scripts/reproduce.py --retrain --only sweeps` for the 72 sweeps of the
pipeline; without `--only sweeps` the re-evaluations and reports run as
well). Runs that are already finished under `runs/` are skipped, so remove
`runs/<sweep>/` first. Training is deterministic given the definition and the
seed.

Limits. The stages above were run one by one to produce the committed
tables; a single uninterrupted run of `reproduce.py` from a clean clone has
not been done. Some older result documents were generated from runs that
were not kept and cannot be rebuilt from `checkpoints/`;
`docs/results/manifest.md` lists them.

## Terms used in the tables

* **Success** (also called recovery) is judged per rollout, on the first
  encounter with the table edge (T2) or the wall (T3). The encounter starts
  when the margin drops below 10 cm; the margin is the distance of the nearer
  wheel inside the table edge, and on the bump task the gap between the body
  and the wall plus the crash tolerance (4 cm unless a table says 2 cm). The
  rollout is a success when, within 8 s, the robot resumes cruising (forward
  speed at least 0.15 m/s and turn rate at most 0.3 rad/s, held for 0.5 s)
  without having fallen or crashed, heading at least 100° away from the
  outward normal of the edge, with a margin above 2 cm, and with no new
  encounter and no fall in the following 2 s. A rollout without an encounter,
  or one that ends before these windows have passed, is not judged. The
  success of a run is the fraction of its judged rollouts that succeed. A run
  without a judged rollout has no success value: the per-seed columns show
  "–" (or "nan"), and the run counts as 0 in the means, ranges, Δ recovery
  and validation selection of `wr4_tables.md`, `final_items.md` and
  `val_selection.md`.
* In the 2 cm tables of `wr4_tables.md`, `final_items.md` and `bump_2cm.md`,
  three thresholds are lowered by 2 cm together with the tolerance, which
  keeps them at the same gap to the wall: the encounter starts below 8 cm,
  the resume needs a margin above 0, and quiet needs a margin above 0.23 m.
* **Falls** (crashes on the bump task) are the fraction of rollouts in which
  the margin becomes negative: a wheel leaves the table, or the body pushes
  into the wall by more than the tolerance.
* **Stalled** is the fraction of judged rollouts in which the robot neither
  falls nor resumes cruising within the 8 s (it parks, creeps or circles).
* **Quiet speed** and **quiet turn** are the mean forward speed and the mean
  absolute turn rate before the first fall or crash, while the margin is
  above 0.25 m and the free-turn window of the training loss is closed (the
  window stays open for about 5 s after the margin was last below about
  10 cm): the cruising behaviour away from any stimulus.
* **Mismatch** levels (5 % to 50 %) are the relative standard deviation of
  every coupling and cell gain and, in the arms with trainable time
  constants, of every cell's rate (the inverse of its time constant), drawn
  once per fabricated instance of the circuit. **Noise** levels (0.2 and 0.5 on the ledge task) are the amplitude
  `noise_std` of the white noise on every cell state.
* **Spread over seeds.** The "mean ± sd" columns of the tables print the
  population standard deviation over the seeds (n in the denominator). The
  error bars of `paper/fig_e1` and `paper/fig_e3` are the sample standard
  deviation (n - 1) for a trained series, which is 1.118 times the table
  value at five seeds, and 1.96 times the cluster standard error over the
  rollouts of the single run for a hand design.
* **Cell** has four uses. An analog cell is one leaky state of the
  circuit. In the tables and notes, a cell of an experiment ("mismatch
  cells", "trained in the cell") is one condition: a mismatch level and a
  noise level. In the paired comparisons, an "(instance, pose) cell" is one
  pair of a fabricated instance of the circuit and a start pose of the
  evaluation set. In the seed-count table of `manifest.md`, a cell is one
  grid point of an arm (for the hand and digital designs of `ledge_A`, one
  parameter setting).
* **Circuit arms** (these are not the task labels T1 to T3): `T0` has two
  cells (the two motor cells), `T1` three (one hidden cell), `T2` four and
  `T3` six. Suffixes: `r`, trainable time constants (`T1r`); `nr`, recurrent
  couplings fixed at 0 (`T0nr`); `min`, no recurrent couplings and no biases
  (`T0min`); `d`, trained on ideal hardware and only evaluated in the
  condition (baseline B2, `T1d`); `_m5` to `_m50` and `_n2`, `_n5`, the
  mismatch level in percent and the noise level (0.2, 0.5) of the condition;
  `_w_`, the 5 % circuit trained for 150 more steps in the condition (for
  `_w_m50`, the `_w_m30` circuit trained for 150 more steps at 50 %); `_k2`
  to `_k4`, the controller slowed down by that factor (cell time constant
  0.2 k s; for the sampled controller also a period of 12.5 k ms); `T1w`,
  three cells initialised from the hand timer. Other arm names are spelled
  out in the row labels of the tables and in `docs/results/manifest.md`.
* **Hand and digital designs:** `A1` is the hand analog timer (baseline B1);
  `A0` and `A0w` are hand circuits without a latch cell; `D0` is the digital
  memoryless map and `D1` the digital two-state timer. `h8`, `h32` and `h128`
  are the trained memoryless map (B3) with that many hidden units. `p12q0`,
  `p12q8` and `p50q0` are the sampled digital controller (B4) with a 12.5 or
  50 ms period and continuous values (`q0`) or 8-bit converters and weights
  (`q8`).
* **Sweep names** of the ledge and bump tasks are `<task>_<stage>` (the
  wall-avoidance sweeps are `phase<n>_<name>`, after the project phases in
  `docs/PLAN.md`): stage `A` holds the hand designs, `B` the training at 5 %
  mismatch (`ledge_B` is its first stage, `ledge_B2` its second), `C` the
  robustness over mismatch and noise, and `E2` and `E4` to `E6` the numbered
  experiments (of E2 only the six-cell arm, `ledge_E2n6*`; its other sizes
  are in stage `B`). The sweeps with other stage letters are listed with
  their experiments in `docs/results/manifest.md`. Apart from `ledge_B3*`,
  `ledge_B4*`, `bump_B3*` and `bump_B4*`, the stage letter is not a baseline
  label.

## Where the results are

* `docs/results/manifest.md` maps every reported number, table and figure
  to its sweep definition, variants, seeds and source file.
* `docs/results/wr4_tables.md` and `docs/results/paper/` hold the paper's
  tables and figures; `docs/results/number_changes.md` lists what changed
  in them since Nov 14.
* `docs/PLAN.md` is the research log: design decisions, every experiment
  with its date, negative results and corrections.

## References

* Wang & Achour, *Optimization of Emerging Analog Compute Systems with
  Shem*, ICONS 2026. The optimizer used here.
* Wang, Cowan, Rührmair & Achour, *Design of Novel Analog Compute Paradigms
  with Ark*, ASPLOS 2024. The modelling language.
* Bull & Achour, *Machine Learning with Dynamics*, Unconventional AI blog,
  2026.
* Wright et al., *Deep physical neural networks trained with
  backpropagation*, Nature 2022.
* Lechner et al., *Neural circuit policies enabling auditable autonomy*,
  Nature Machine Intelligence 2020.
* Braitenberg, *Vehicles: Experiments in Synthetic Psychology*, 1984.
