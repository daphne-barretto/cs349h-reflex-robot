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
a hand timer with one latch cell, B1), the same circuit trained on ideal
hardware and then evaluated on nonideal hardware (B2), a trained memoryless
map (B3), a sampled digital recurrent controller with converter bits (B4),
and two digital reference policies (a memoryless map and a two-state timer).

## Setup

Linux or Apple Silicon macOS, CPython 3.11 to 3.14, CPU only.

```bash
bash scripts/setup_env.sh        # creates .venv and installs the package with its pinned dependencies
source .venv/bin/activate
pytest -q -m "not slow"          # the fast tests; plain `pytest -q` adds the end-to-end runs
```

`pyproject.toml` pins jax 0.7.2 (with diffrax 0.7.0, equinox 0.13.8 and
optax 0.2.5) and installs Ark, which contains Shem, from GitHub at commit
`b7c92449685b`.

macOS note: install the Xcode Command Line Tools first (`xcode-select
--install`; pip needs `git` to fetch Ark). The Python must be a native arm64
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
configs/paper.json    the frozen pipeline: sweeps in dependency order, re-evaluations, report scripts
checkpoints/          parameters, config and headline numbers of every saved run (two files per sweep)
docs/results/         result tables and figures; manifest.md maps each reported number to its source
docs/PLAN.md          the research log, in the order the work was done
tests/                pytest suite
```

Run directories (`runs/`) are large and are not kept in git. What cannot be
recomputed without training, the trained parameters, is in `checkpoints/`.

## Regenerating the paper's tables and figures from `checkpoints/`

No training is involved: each saved circuit is evaluated again on its
held-out set, and the tables and figures are rebuilt from those evaluations.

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
   reported and leaves a `MISMATCH` file in the run directory.
2. **Re-evaluations.** `scripts/reeval.py` evaluates saved circuits under
   changed evaluation settings (the validation sets, other mismatch levels, a
   finer solver step, and so on) into directories named in `configs/paper.json`.
3. **Reports.** Each script reads `runs/` and writes one output:

| Output (under `docs/results/`) | Script |
|---|---|
| `wr4_tables.md`: every table behind the paper's numbers | `scripts/wr4_tables.py` |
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

Other scripts: `train_wall_avoid.py` and `run_experiment.py` run a single
experiment, `make_video.py` renders a video of a finished run,
`seed_counts.py` writes the seed-count section of `manifest.md`,
`analyze_*.py`, `bump2cm_score.py` and `ledge_calibrate.py` wrote the older
result documents, and `criterion_sweep.py` is a partial sensitivity study
that is not part of the reported results.

A sweep can also be trained from its definition
(`python scripts/sweep.py run configs/sweeps/<sweep>.json`, or
`python scripts/reproduce.py --retrain` for all of them); training is
deterministic given the definition and the seed.

Limits. The stages above were run one by one to produce the committed
tables; a single uninterrupted run of `reproduce.py` from a clean clone has
not been done. Some older result documents were generated from runs that
were not kept and cannot be rebuilt from `checkpoints/`;
`docs/results/manifest.md` lists them.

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
