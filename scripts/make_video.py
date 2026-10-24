"""Render a video of a finished run.

New-format runs (written by reflexbot.experiment / scripts/run_experiment.py /
scripts/sweep.py) have config.json + params.npz; Phase 0 runs of the old
train_wall_avoid.py have metrics.json with a flat "config" dict. Both work.

Examples:
    python scripts/make_video.py runs/phase2_tier1/B_random__s0
    python scripts/make_video.py runs/phase0_random --n 8 --fps 30 --speed 0.5 --format gif
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from reflexbot.arena import Arena
from reflexbot.baselines import turn_away_policy
from reflexbot.closed_loop import SimConfig, make_policy_rollout, make_rollout
from reflexbot.controller import ControllerConfig, build_controller, load_params, with_params
from reflexbot.robot import RobotParams
from reflexbot.tasks import WallAvoidTask, eval_set
from reflexbot.video import choose_format, render_run, render_video, simulate_panels, summarize_panels, video_sim


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--n", type=int, default=6, help="robots (start poses) shown per panel")
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time, 0.5 = slow motion)")
    p.add_argument("--format", choices=["auto", "mp4", "gif"], default="auto")
    p.add_argument("--no-traces", action="store_true", help="omit the sensor/motor trace strip")
    p.add_argument("--which", default="initial,trained,hand",
                   help="comma-separated panels from: initial, trained, hand")
    p.add_argument("--out", type=Path, default=None, help="output file (default <run_dir>/video.<fmt>)")
    return p.parse_args()


def legacy_run(a):
    cfg = json.loads((a.run_dir / "metrics.json").read_text())["config"]
    params, names = load_params(a.run_dir / "params.npz")
    arena, robot, task = Arena(), RobotParams(), WallAvoidTask()
    sim = video_sim(SimConfig(duration=cfg["duration"]), a.fps, a.speed)
    ctrl = build_controller(ControllerConfig(n_hidden=cfg["hidden"], mismatch_rstd=cfg["mismatch"],
                                             noise_std=cfg["noise"], init=cfg["init"], seed=cfg["seed"]))
    if names != ctrl.param_names:
        raise SystemExit(f"params.npz names {names} do not match the rebuilt controller {ctrl.param_names}")
    trained = with_params(ctrl.model, params)
    rollout = make_rollout(ctrl, arena, robot, sim)
    base = make_policy_rollout(turn_away_policy(), arena, robot, sim)
    starts, args_seeds, noise_seeds = eval_set(cfg["seed"], cfg["eval_n"], arena, task)
    n = min(a.n, cfg["eval_n"])
    available = {"initial": (f"Analog controller, initial ({cfg['init']})", lambda r0, s_a, s_n: rollout(ctrl.model, r0, s_a, s_n)),
                 "trained": ("Analog controller, trained (Shem)", lambda r0, s_a, s_n: rollout(trained, r0, s_a, s_n)),
                 "hand": ("Hand-tuned turn-away reflex (digital)", lambda r0, s_a, s_n: base(r0))}
    controllers = [available[w.strip()] for w in a.which.split(",") if w.strip()]
    t0 = time.time()
    panels = simulate_panels(controllers, starts[:n], args_seeds[:n], noise_seeds[:n])
    print(f"[{time.time() - t0:5.1f}s] simulated {len(panels)} panels x {n} robots x {sim.n_save} frames")
    for title, row in summarize_panels(panels, arena, robot).items():
        print(f"   {title:42s} collided {row['collided']}/{row['n']}, mean speed {row['mean_speed_m_per_s']:.3f} m/s")
    out = a.out or a.run_dir / f"video.{choose_format(a.format)}"
    render_video(panels, out, arena, robot, fps=a.fps, traces=not a.no_traces,
                 title=f"{a.run_dir.name}: mismatch {cfg['mismatch']}, noise {cfg['noise']}, {a.speed:g}x speed")
    print(f"[{time.time() - t0:5.1f}s] wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


def main():
    a = parse_args()
    if (a.run_dir / "config.json").exists():
        render_run(a.run_dir, n=a.n, fps=a.fps, speed=a.speed, fmt=a.format, traces=not a.no_traces,
                   which=[w.strip() for w in a.which.split(",") if w.strip()], out=a.out)
    else:
        legacy_run(a)


if __name__ == "__main__":
    main()
