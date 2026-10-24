"""Train the analog controller's physical parameters for the wall-avoidance reflex (single run).

A thin front end to reflexbot.experiment with the familiar flags. Writes
runs/<timestamp>/ (or --out): config.json, metrics.json, params.npz,
history.csv, eval_rollouts.npz, trajectories.png, loss.png, video.mp4 (or
.gif without ffmpeg; --no-video to skip) and digital_baseline.json.

Examples:
    python scripts/train_wall_avoid.py                        # barrier loss, random init, 5 % mismatch, 300 steps
    python scripts/train_wall_avoid.py --init turn_away       # start from the hand reflex
    python scripts/train_wall_avoid.py --loss legacy --steps 60   # the Oct 20 objective (Phase 0)
    python scripts/train_wall_avoid.py --mismatch 0.3 --noise 0.05
"""

import argparse
import json
import time
from pathlib import Path

from reflexbot.config import RunConfig
from reflexbot.experiment import run_experiment
from reflexbot.tasks import LOSSES


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--steps", type=int, default=300, help="gradient steps (0 = evaluate the initial circuit)")
    p.add_argument("--batch", type=int, default=32, help="rollouts per step")
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--loss", choices=LOSSES, default="barrier")
    p.add_argument("--mismatch", type=float, default=0.05, help="relative std of device mismatch (0 = ideal)")
    p.add_argument("--noise", type=float, default=0.0, help="transient noise std on each cell (0 = none)")
    p.add_argument("--eval-mismatch", type=float, default=None, help="evaluation mismatch (default: same as --mismatch)")
    p.add_argument("--eval-noise", type=float, default=None, help="evaluation noise (default: same as --noise)")
    p.add_argument("--hidden", type=int, default=0, help="extra cells beyond the two motor cells")
    p.add_argument("--init", choices=["random", "turn_away"], default="random")
    p.add_argument("--hand-gain", type=float, default=2.0, help="gain of the hand reflex (digital baseline and --init turn_away)")
    p.add_argument("--duration", type=float, default=12.0, help="seconds per rollout")
    p.add_argument("--eval-set", default="wall_avoid_v1", help="committed evaluation set (reflexbot/evalsets/)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default=None, help="output directory (default runs/<timestamp>)")
    p.add_argument("--no-video", action="store_true", help="skip rendering video.mp4/.gif (saves ~15 s)")
    p.add_argument("--set", action="append", default=[], help="extra override a.b=value (repeatable)")
    return p.parse_args()


def main():
    a = parse_args()
    out = Path(a.out or f"runs/{time.strftime('%Y%m%d-%H%M%S')}")
    ovs = [f"train.steps={a.steps}", f"train.batch={a.batch}", f"train.lr={a.lr}", f"task.loss={a.loss}",
           f"train_hw.mismatch_rstd={a.mismatch}", f"train_hw.noise_std={a.noise}",
           f"eval_hw.mismatch_rstd={a.mismatch if a.eval_mismatch is None else a.eval_mismatch}",
           f"eval_hw.noise_std={a.noise if a.eval_noise is None else a.eval_noise}",
           f"ctrl.n_hidden={a.hidden}", f"ctrl.init={a.init}", f"ctrl.turn_away_gain={a.hand_gain}",
           f"hand_gain={a.hand_gain}", f"sim.duration={a.duration}", f"sim.n_save={int(a.duration * 10) + 1}",
           f"eval.eval_set={a.eval_set}", f"seed={a.seed}", f"name={out.name}", f"video={not a.no_video}"] + a.set
    cfg = RunConfig().with_overrides(ovs)
    print(f"Run {out}: loss {cfg.task.loss}, init {cfg.ctrl.init}, train hw {cfg.train_hw}, eval hw {cfg.eval_hw}")
    m = run_experiment(cfg, out)
    # The ideal digital hand reflex on the same evaluation poses, for reference.
    dig = run_experiment(cfg.with_overrides(["method=digital_turn_away", "video=false", "name=digital"]),
                         out / "digital_baseline", log=lambda *x: None)
    (out / "digital_baseline.json").write_text(json.dumps(dig["results"]["trained"], indent=2))
    for label, r in (("initial", m["results"]["initial"]), ("trained", m["results"]["trained"]),
                     ("digital hand reflex", dig["results"]["trained"])):
        print(f"  {label:20s} collisions {r['n_collided']:4d}/{r['n_rollouts']} ({100 * r['collision_rate']:5.1f} %)  "
              f"speed {r['mean_speed_mean']:.3f} m/s  min clearance {r['min_clearance_mean']:.3f} m  "
              f"quiet |omega| {r['quiet_turn_rate_mean']:.3f} rad/s")
    print("Trained parameters:")
    for n, v in m["params"]["trained"].items():
        print(f"  {n:24s} {v:+.3f}")
    print(f"Saved results to {out}/")


if __name__ == "__main__":
    main()
