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
pytest -q                          # 6 smoke tests, under a minute
```

## Run the first reflex (wall avoidance)

```bash
python scripts/train_wall_avoid.py                      # random start, 5% mismatch
python scripts/train_wall_avoid.py --init turn_away     # start from the hand-designed reflex
python scripts/train_wall_avoid.py --mismatch 0.3 --noise 0.02   # harsher hardware
```

Each run writes `runs/<timestamp>/`:
* `metrics.json`: collision rate, clearance, speed and turn rate, for the
  initial circuit, the trained circuit and the hand-tuned baseline. Measured
  on 128 unseen start poses and unseen mismatched hardware instances.
* `params.npz`: the trained physical parameters.
* `trajectories.png` and `loss.png`.

## Layout

```
src/reflexbot/
  arena.py        square arena geometry (differentiable ray casting)
  robot.py        differential-drive kinematics + smooth proximity sensors
  controller.py   the analog controller: Ark spec, graph, Shem compile
  closed_loop.py  robot + circuit as one ODE/SDE (diffrax), plus baseline rollouts
  tasks.py        start poses, loss and metrics for each reflex
  baselines.py    hand-designed reflexes (turn-away, Braitenberg)
scripts/
  setup_env.sh          create .venv and install
  train_wall_avoid.py   train + evaluate + plot the wall-avoidance reflex
tests/test_smoke.py     compile, rollout, gradients, learning, noise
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
