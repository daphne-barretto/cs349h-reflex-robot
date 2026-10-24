# cs349h-reflex-robot

CS 349H (Stanford, Autumn 2026) project, Daphne Barretto.

**Idea.** A robot's reflexes can live in the physical properties of its
own dynamical system, rather than in software. Here the physical system is a
small **analog controller circuit**, wired directly from the robot's
proximity sensors to its wheel motors, with no digital processor or
converters in the loop. Its physical parameters (bias currents and coupling
conductances) are trained offline in simulation with
[Shem](https://github.com/WangYuNeng/Ark) (Wang & Achour, ICONS 2026), so
the circuit itself *is* the learned reflex. Shem models the hardware
nonidealities a real circuit would have: device mismatch and transient
noise.

**Status (Oct 20, 2026): setup done, first reflex runs end to end.**
* A 2D differential-drive robot with two proximity sensors drives in a square
  arena.
* Its controller is a 2-cell analog circuit described in Ark.
* Shem's gradients flow through the whole closed loop (robot + sensors +
  circuit).
* A training run takes about 15–25 s on a laptop CPU.

See [docs/PLAN.md](docs/PLAN.md) for the plan, the design decisions and the
first findings.

## Setup (Apple Silicon macOS or Linux, Python 3.11–3.14)

macOS notes: install the Xcode Command Line Tools first (`xcode-select
--install`; pip needs `git` to fetch Ark). The setup script picks the first of
`python3.12`, `python3.11`, `python3.13`, `python3.14` on your PATH and must
use a native arm64 Python. Homebrew's unversioned `python3` is 3.15 as of
Oct 2026, which the pinned jaxlib does not support, so `brew install
python@3.12` if you have no other Python. Re-running the script rebuilds
`.venv` from scratch. Intel Macs are not supported (jaxlib ships no wheels).

```bash
git clone https://github.com/daphne-barretto/cs349h-reflex-robot.git
cd cs349h-reflex-robot
bash scripts/setup_env.sh          # creates .venv and installs everything (incl. Ark/Shem)
source .venv/bin/activate
pytest -q                          # 25 tests, about 2 minutes (-m "not slow" skips the end-to-end runs)
```

## Run the first reflex (wall avoidance)

```bash
python scripts/train_wall_avoid.py                      # barrier loss, random start, 5% mismatch, 300 steps
python scripts/train_wall_avoid.py --init turn_away     # start from the hand-designed reflex
python scripts/train_wall_avoid.py --loss legacy --steps 60   # the Oct 20 objective (Phase 0)
python scripts/train_wall_avoid.py --mismatch 0.3 --noise 0.05   # harsher hardware
```

Each run writes `runs/<timestamp>/` (or `--out DIR`):
* `metrics.json`: summaries for the initial and the trained circuit on the
  fixed evaluation set `wall_avoid_v1` (64 unseen mismatched hardware
  instances × 32 unseen start poses = 2048 rollouts): collision rate with a
  Wilson interval and per-chip / per-pose cluster standard errors, speed,
  clearance, quiet-time turn rate, cruise fraction, and more; plus the config,
  environment and timings. `digital_baseline.json` has the ideal hand reflex
  on the same poses.
* `params.npz`: initial and trained physical parameters with names.
* `eval_rollouts.npz` (every metric per rollout), `history.csv` (loss per
  step), `trajectories.png`, `loss.png`.
* `video.mp4` (or `video.gif` if ffmpeg is not installed): the initial
  circuit, the trained circuit and the hand reflex driving the same six
  robots side by side, with sensor rays, collisions and a sensor/motor trace
  strip. Simulating and rendering it takes ~15 s; skip it with `--no-video`.

## Experiments: configs and sweeps

Every result comes from a `RunConfig` (`src/reflexbot/config.py`): the
method (`analog` circuit or `digital_turn_away` policy), the seed, the
circuit, the training and the evaluation hardware (mismatch, noise), the task
(loss variant and weights), training and simulation settings, the evaluation
set, and optionally `params_from` (evaluate another run's parameters under
different hardware). Any field can be overridden on the command line.

```bash
python scripts/run_experiment.py configs/wall_avoid_base.json --set train.steps=300 --set seed=1 --out runs/x
python scripts/sweep.py run configs/sweeps/phase2_tier1.json --dry-run   # counts and a runtime estimate
python scripts/sweep.py run configs/sweeps/phase2_tier1.json --jobs 4    # run, then summarize
python scripts/sweep.py summarize runs/phase2_tier1                      # runs.csv, summary.csv, summary.md
```

A sweep file lists variants (overrides), optional grids and tied fields,
and seeds; runs are skipped when their `DONE` marker exists, so a sweep can
be resumed. Workers are pinned to cores on Linux. The evaluation sets live
in `src/reflexbot/evalsets/` and are read only through `evalset.load`.

Loss variants (`task.loss`): `barrier` (primary: cruise-speed penalty, turn
penalty gated by sensor quietness, and an exponential wall barrier),
`cruise_gated` (no barrier), `spec` (clone a turn-away policy), `legacy`
(the Oct 20 loss).

## Videos of any run

```bash
python scripts/make_video.py runs/<dir>                      # mp4 if ffmpeg is on the PATH, else gif
python scripts/make_video.py runs/<dir> --n 8 --speed 0.5    # more robots, slow motion
python scripts/make_video.py runs/<dir> --which trained,hand --fps 30 --format gif
```

The run's circuit is rebuilt from the run's config and `params.npz` and
re-simulated on the run's own evaluation poses and hardware instances.
Collided robots freeze where they touched the wall and turn solid red (the
simulator has no contact and would drive on); the trace strip follows the
robot that gets closest to a wall (black edge). For MP4 output install
ffmpeg (`brew install ffmpeg` on macOS); without it the script writes an
animated GIF at 10 fps, which is larger and holds every frame in RAM (about
2 bytes per pixel per frame, so keep GIFs short or use `--which`/`--no-traces`).
Videos are git-ignored.

## Layout

```
src/reflexbot/
  arena.py        square arena geometry (differentiable ray casting)
  robot.py        differential-drive kinematics + smooth proximity sensors
  controller.py   the analog controller: Ark spec, graph, Shem compile, parameter injection
  closed_loop.py  robot + circuit as one ODE/SDE (diffrax), plus baseline rollouts
  tasks.py        start poses, loss variants and metrics for the wall-avoidance reflex
  baselines.py    hand-designed reflexes (turn-away, Braitenberg)
  config.py       RunConfig: everything that affects a result, JSON in/out, overrides, hash
  seeds.py        seed families for training vs evaluation
  evalset.py      fixed held-out evaluation sets (evalsets/*.json)
  methods.py      build the circuit for a config; jitted train/eval functions
  experiment.py   run one config -> runs/<name>/ (metrics, params, rollouts, plots, video)
  sweep.py        expand a sweep JSON, run it in worker processes, summarize
  summary.py      Wilson intervals, cluster standard errors, aggregation, CSV/markdown
  plotting.py     trajectory, loss and sweep plots
  video.py        render rollouts as mp4/gif (arena, sensor rays, collisions, traces)
scripts/
  setup_env.sh          create .venv and install
  train_wall_avoid.py   single run with the familiar flags (+ digital baseline + video)
  run_experiment.py     single run from a config file with overrides
  sweep.py              run / summarize a sweep
  make_video.py         video of any finished run from its params.npz
configs/                base config and sweep definitions (configs/sweeps/)
tests/                  test_smoke.py (pipeline), test_video.py, test_infra.py
docs/PLAN.md            project plan, decisions, findings, milestones
```

## Key references

* Wang & Achour, *Optimization of Emerging Analog Compute Systems with
  Shem*, ICONS 2026. The optimizer used here.
* Wang, Cowan, Rührmair & Achour, *Design of Novel Analog Compute Paradigms
  with Ark*, ASPLOS 2024. The modelling language.
* Bull & Achour, *Machine Learning with Dynamics*, Unconventional AI blog,
  2026. Physical properties as the "program".
* Wright et al., *Deep physical neural networks trained with
  backpropagation*, Nature 2022.
* Lechner et al., *Neural circuit policies enabling auditable autonomy*,
  Nature Machine Intelligence 2020.
* Braitenberg, *Vehicles: Experiments in Synthetic Psychology*, 1984. The
  classic hand-wired reflexes this project must beat.
