"""Train the analog controller's physical parameters for the wall-avoidance reflex.

Example:
    python scripts/train_wall_avoid.py --steps 60 --mismatch 0.05

Writes to runs/<timestamp>/: params.npz, metrics.json, trajectories.png, loss.png
and video.mp4 (or video.gif without ffmpeg; skip with --no-video).
"""

import argparse
import json
import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optax

from reflexbot.arena import Arena
from reflexbot.baselines import turn_away_policy
from reflexbot.closed_loop import SimConfig, make_policy_rollout, make_rollout
from reflexbot.controller import ControllerConfig, build_controller
from reflexbot.robot import RobotParams
from reflexbot.tasks import WallAvoidTask, eval_set, sample_start_poses, wall_avoid_loss, wall_avoid_metrics
from reflexbot.video import choose_format, render_controllers, video_sim


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=60, help="gradient steps")
    p.add_argument("--batch", type=int, default=32, help="rollouts per step")
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--mismatch", type=float, default=0.05, help="relative std of device mismatch (0 = ideal)")
    p.add_argument("--noise", type=float, default=0.0, help="transient noise std on each cell (0 = none)")
    p.add_argument("--hidden", type=int, default=0, help="extra cells beyond the two motor cells")
    p.add_argument("--init", choices=["random", "turn_away"], default="random",
                   help="start from random couplings or from the hand-designed turn-away reflex")
    p.add_argument("--duration", type=float, default=12.0, help="seconds per rollout")
    p.add_argument("--eval-n", type=int, default=128, help="rollouts for evaluation")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default=None, help="output directory (default runs/<timestamp>)")
    p.add_argument("--no-video", action="store_true", help="skip rendering video.mp4/.gif (saves ~15 s)")
    p.add_argument("--video-n", type=int, default=6, help="robots shown in the video")
    p.add_argument("--video-fps", type=int, default=20)
    p.add_argument("--video-format", choices=["auto", "mp4", "gif"], default="auto",
                   help="auto = mp4 if ffmpeg is installed, else gif")
    return p.parse_args()


def main():
    a = parse_args()
    out = Path(a.out or f"runs/{time.strftime('%Y%m%d-%H%M%S')}")
    out.mkdir(parents=True, exist_ok=True)

    arena, robot, task = Arena(), RobotParams(), WallAvoidTask()
    sim = SimConfig(duration=a.duration, n_save=int(a.duration * 10) + 1)
    ctrl = build_controller(ControllerConfig(n_hidden=a.hidden, mismatch_rstd=a.mismatch,
                                             noise_std=a.noise, init=a.init, seed=a.seed))
    rollout = make_rollout(ctrl, arena, robot, sim)
    print(f"Controller: {len(ctrl.param_names)} trainable physical parameters, "
          f"{ctrl.n_state} state variables")

    def batch_loss(model, starts, args_seeds, noise_seeds):
        def one(r0, s_a, s_n):
            return wall_avoid_loss(rollout(model, r0, s_a, s_n), arena, robot, task)
        return jnp.mean(jax.vmap(one)(starts, args_seeds, noise_seeds))

    opt = optax.adam(a.lr)

    @eqx.filter_jit
    def step(model, opt_state, starts, args_seeds, noise_seeds):
        loss, grads = eqx.filter_value_and_grad(batch_loss)(model, starts, args_seeds, noise_seeds)
        updates, opt_state = opt.update(grads, opt_state, model)
        return eqx.apply_updates(model, updates), opt_state, loss

    @eqx.filter_jit
    def evaluate(model, starts, args_seeds, noise_seeds):
        trajs = jax.vmap(lambda r0, s_a, s_n: rollout(model, r0, s_a, s_n))(starts, args_seeds, noise_seeds)
        return trajs, jax.vmap(lambda tr: wall_avoid_metrics(tr, arena, robot))(trajs)

    # Fixed evaluation set: new start poses AND new hardware instances (mismatch draws).
    key, _ = jax.random.split(jax.random.PRNGKey(a.seed))   # the training key stream starts here
    eval_starts, eval_args, eval_noise = eval_set(a.seed, a.eval_n, arena, task)

    def summarize(metrics):
        return {"collision_rate": float(jnp.mean(metrics["collided"])),
                "mean_min_clearance_m": float(jnp.mean(metrics["min_clearance"])),
                "mean_speed_m_per_s": float(jnp.mean(metrics["mean_speed"])),
                "mean_abs_turn_rate_rad_per_s": float(jnp.mean(metrics["mean_abs_turn_rate"]))}

    model = ctrl.model
    t0 = time.time()
    init_trajs, init_metrics = evaluate(model, eval_starts, eval_args, eval_noise)
    results = {"initial": summarize(init_metrics)}
    print(f"[{time.time() - t0:5.1f}s] initial  {results['initial']}")

    opt_state = opt.init(eqx.filter(model, eqx.is_array))
    losses = []
    for i in range(a.steps):
        key, k_start, k_seed = jax.random.split(key, 3)
        starts = sample_start_poses(k_start, a.batch, arena, task)
        seeds = jax.random.randint(k_seed, (2, a.batch), 0, 900_000)  # training hardware instances
        model, opt_state, loss = step(model, opt_state, starts, seeds[0], seeds[1])
        losses.append(float(loss))
        if i % 10 == 0 or i == a.steps - 1:
            print(f"[{time.time() - t0:5.1f}s] step {i:4d}  loss {float(loss):.4f}")

    trained_trajs, trained_metrics = evaluate(model, eval_starts, eval_args, eval_noise)
    results["trained"] = summarize(trained_metrics)
    print(f"[{time.time() - t0:5.1f}s] trained  {results['trained']}")

    base_rollout = make_policy_rollout(turn_away_policy(), arena, robot, sim)
    base_trajs = jax.jit(jax.vmap(base_rollout))(eval_starts)
    base_metrics = jax.vmap(lambda tr: wall_avoid_metrics(tr, arena, robot))(base_trajs)
    results["turn_away_baseline"] = summarize(base_metrics)
    print(f"[{time.time() - t0:5.1f}s] baseline {results['turn_away_baseline']}")

    params = np.asarray(model.a_trainable)
    np.savez(out / "params.npz", analog=params, names=np.array(ctrl.param_names))
    results["config"] = vars(a)
    results["params"] = dict(zip(ctrl.param_names, map(float, params)))
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    print("Trained parameters:")
    for n, v in results["params"].items():
        print(f"  {n:24s} {v:+.3f}")

    # Trajectory plot: the same 8 start poses under each controller.
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    L = arena.half_width
    for ax, trajs, title in [(axes[0], init_trajs, f"Analog controller, initial ({a.init})"),
                             (axes[1], trained_trajs, "Analog controller, trained (Shem)"),
                             (axes[2], base_trajs, "Hand-tuned turn-away reflex (digital)")]:
        ax.add_patch(plt.Rectangle((-L, -L), 2 * L, 2 * L, fill=False, lw=2))
        for k in range(min(8, a.eval_n)):
            xy = np.asarray(trajs["robot"][k, :, :2])
            ax.plot(xy[:, 0], xy[:, 1], lw=1.2)
            ax.plot(*xy[0], "ko", ms=3)
        ax.set_xlim(-L - 0.1, L + 0.1); ax.set_ylim(-L - 0.1, L + 0.1)
        ax.set_aspect("equal"); ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(out / "trajectories.png", dpi=130)

    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(losses); ax.set_yscale("log"); ax.set_xlabel("step"); ax.set_ylabel("training loss")
    fig.tight_layout(); fig.savefig(out / "loss.png", dpi=130)

    if not a.no_video:
        # Same start poses and hardware instances as the plots, re-simulated at the video frame rate.
        t_v = time.time()
        vsim = video_sim(sim, a.video_fps)
        v_rollout = make_rollout(ctrl, arena, robot, vsim)
        v_base = make_policy_rollout(turn_away_policy(), arena, robot, vsim)
        n = min(a.video_n, a.eval_n)
        controllers = [(f"Analog controller, initial ({a.init})", lambda r0, s_a, s_n: v_rollout(ctrl.model, r0, s_a, s_n)),
                       ("Analog controller, trained (Shem)", lambda r0, s_a, s_n: v_rollout(model, r0, s_a, s_n)),
                       ("Hand-tuned turn-away reflex (digital)", lambda r0, s_a, s_n: v_base(r0))]
        path = render_controllers(controllers, eval_starts[:n], eval_args[:n], eval_noise[:n],
                                  out / f"video.{choose_format(a.video_format)}", arena, robot,
                                  fps=a.video_fps, title=f"{out.name}: mismatch {a.mismatch}, noise {a.noise}")
        print(f"[{time.time() - t0:5.1f}s] video    {path} ({time.time() - t_v:.0f} s to render)")
    print(f"Saved results to {out}/")


if __name__ == "__main__":
    main()
