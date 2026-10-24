"""Reflex tasks: start poses, training losses and evaluation metrics.

Reflex 1, wall avoidance: drive around the arena without touching a wall.
The loss combines three terms so the controller cannot cheat:
  * collision: penalise the body coming within `margin` of a wall
  * progress: penalise forward speed below `target_speed`
    (otherwise stopping or spinning in place would avoid every wall)
  * turning: penalise turn rate, so the robot drives straight in open space
    and turns only when a wall is near (otherwise circling forever in the
    middle of the arena also avoids every wall: the first prototype found
    exactly this loophole)
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from .arena import Arena
from .robot import RobotParams, body_velocity


EVAL_ARGS_SEED_BASE = 1_000_000    # hardware instances of the evaluation set
EVAL_NOISE_SEED_BASE = 2_000_000   # noise realizations of the evaluation set
# Training draws hardware and noise seeds from [0, 900_000), so the sets never overlap.


@dataclass(frozen=True)
class WallAvoidTask:
    margin: float = 0.05         # desired clearance between body and wall (m)
    target_speed: float = 0.15   # forward speed below this is penalised (m/s)
    w_collision: float = 100.0
    w_progress: float = 30.0
    w_turn: float = 0.1
    start_margin: float = 0.3    # start at least this far from every wall (m)


def sample_start_poses(key, n, arena: Arena = Arena(), task: WallAvoidTask = WallAvoidTask()):
    """n random start poses (x, y, theta) inside the arena."""
    k_xy, k_th = jax.random.split(key)
    lim = arena.half_width - task.start_margin
    xy = jax.random.uniform(k_xy, (n, 2), minval=-lim, maxval=lim)
    th = jax.random.uniform(k_th, (n, 1), minval=-jnp.pi, maxval=jnp.pi)
    return jnp.concatenate([xy, th], axis=1)


def eval_set(seed, n, arena: Arena = Arena(), task: WallAvoidTask = WallAvoidTask()):
    """The held-out evaluation set of scripts/train_wall_avoid.py: n start poses
    and the fixed hardware-instance and noise seeds that go with them.

    Known gap (Oct 24): the poses are drawn from `seed`, so runs with different
    seeds are evaluated on different poses; the hardware and noise seeds are
    fixed. Phase 1 decouples the poses from the training seed.
    """
    _, k_eval = jax.random.split(jax.random.PRNGKey(seed))
    starts = sample_start_poses(k_eval, n, arena, task)
    return starts, jnp.arange(n) + EVAL_ARGS_SEED_BASE, jnp.arange(n) + EVAL_NOISE_SEED_BASE


def wall_avoid_loss(traj, arena: Arena = Arena(), robot: RobotParams = RobotParams(),
                    task: WallAvoidTask = WallAvoidTask()):
    """Scalar loss for one rollout (see module docstring)."""
    x, y = traj["robot"][:, 0], traj["robot"][:, 1]
    clearance = arena.wall_distance(x, y) - robot.radius
    collision = jnp.mean(jax.nn.relu(task.margin - clearance) ** 2)
    v, omega = jax.vmap(lambda m: body_velocity(m, robot))(traj["motor"])
    progress = jnp.mean(jax.nn.relu(task.target_speed - v) ** 2)
    turning = jnp.mean(omega ** 2)
    return task.w_collision * collision + task.w_progress * progress + task.w_turn * turning


def wall_avoid_metrics(traj, arena: Arena = Arena(), robot: RobotParams = RobotParams()):
    """Per-rollout metrics: collided (bool), min clearance (m), mean forward
    speed (m/s), mean |turn rate| (rad/s) and net distance travelled (m)."""
    x, y = traj["robot"][:, 0], traj["robot"][:, 1]
    clearance = arena.wall_distance(x, y) - robot.radius
    v, omega = jax.vmap(lambda m: body_velocity(m, robot))(traj["motor"])
    return {"collided": jnp.min(clearance) < 0.0,
            "min_clearance": jnp.min(clearance),
            "mean_speed": jnp.mean(v),
            "mean_abs_turn_rate": jnp.mean(jnp.abs(omega)),
            "displacement": jnp.hypot(x[-1] - x[0], y[-1] - y[0])}
