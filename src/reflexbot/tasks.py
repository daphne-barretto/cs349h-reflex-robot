"""Reflex tasks: start poses, training losses and evaluation metrics.

Reflex 1, wall avoidance: drive around the arena at cruise speed without
touching a wall, turning only when a wall is near.

Loss variants (`WallAvoidTask.loss`), all means over the saved time points:
  legacy        100*hinge + 30*relu(0.15 - v)^2 + 0.1*omega^2        the Oct 20 loss (kept for ablations)
  cruise_gated  100*hinge + w_cruise*(v - cruise)^2 + w_turn*q*omega^2
  barrier       cruise_gated + w_barrier*exp(-(max(c, -l) - margin)/l)  the primary loss (Oct 24 decision)
  spec          100*hinge + w_spec*||m - m*(s)||^2, m* = turn-away policy   explicit reflex spec (clone)
with hinge = relu(margin - c)^2, c = clearance, v = forward speed,
omega = turn rate, q = exp(-(sL + sR)/gate_s0) the "sensors are quiet" gate.

The legacy loss has two loopholes the others close: it is zero on a whole
region of behaviours (any speed above 0.15 m/s, any clearance above 0.05 m)
so training wanders to a slow, wall-hugging robot, and its turn penalty is
not gated so bias-driven circling in the middle of the arena is cheap.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from .arena import Arena
from .baselines import turn_away_policy
from .robot import RobotParams, body_velocity

EVAL_ARGS_SEED_BASE = 1_000_000    # legacy evaluation set of scripts/train_wall_avoid.py (Phase 0 runs)
EVAL_NOISE_SEED_BASE = 2_000_000
LOSSES = ("legacy", "cruise_gated", "barrier", "spec")


@dataclass(frozen=True)
class WallAvoidTask:
    loss: str = "barrier"
    margin: float = 0.05            # desired clearance between body and wall (m)
    cruise_speed: float = 0.20      # forward speed the circuit should hold in open space (m/s)
    w_collision: float = 100.0
    w_cruise: float = 100.0         # 30 reopens the slow loophole (settles at 0.19 m/s)
    w_turn: float = 1.0
    gate_s0: float = 0.02           # q = exp(-(sL + sR)/gate_s0): 0.08 at one sensor 0.3 m from a wall, 0.72 at 0.5 m
    turn_gate: str = "soft"         # "soft" (gated by q) or "none" (penalize all turning)
    cruise_gated: bool = False      # gating the cruise term reopens a "park near the wall" loophole
    w_barrier: float = 1.0
    barrier_len: float = 0.03       # barrier exp(-(c - margin)/len): 1 at the margin, 0.007 at 0.2 m, capped at c = -len
    w_spec: float = 1.0
    spec_gain: float = 2.0          # gain of the turn-away policy cloned by loss="spec"
    legacy_target_speed: float = 0.15
    legacy_w_progress: float = 30.0
    legacy_w_turn: float = 0.1
    start_margin: float = 0.3       # start poses at least this far from every wall (m)
    quiet_threshold: float = 0.005  # metrics: sensor sum below this = "quiet" (each sensor > 0.53 m from a wall)
    open_clearance: float = 0.5     # metrics: clearance above this = open space
    near_wall: float = 0.15         # metrics: clearance below this = near a wall
    cruise_tol: float = 0.01        # metrics: |v - cruise| below this counts as cruising


def sample_start_poses(key, n, arena: Arena = Arena(), task: WallAvoidTask = WallAvoidTask()):
    """n random start poses (x, y, theta) inside the arena."""
    k_xy, k_th = jax.random.split(key)
    lim = arena.half_width - task.start_margin
    xy = jax.random.uniform(k_xy, (n, 2), minval=-lim, maxval=lim)
    th = jax.random.uniform(k_th, (n, 1), minval=-jnp.pi, maxval=jnp.pi)
    return jnp.concatenate([xy, th], axis=1)


def eval_set(seed, n, arena: Arena = Arena(), task: WallAvoidTask = WallAvoidTask()):
    """Legacy evaluation set of the Phase 0 script (poses depend on the seed; see evalset.py for the fixed sets)."""
    _, k_eval = jax.random.split(jax.random.PRNGKey(seed))
    starts = sample_start_poses(k_eval, n, arena, task)
    return starts, jnp.arange(n) + EVAL_ARGS_SEED_BASE, jnp.arange(n) + EVAL_NOISE_SEED_BASE


def rollout_signals(traj, arena: Arena = Arena(), robot: RobotParams = RobotParams()):
    """Per-time-step clearance c (m), forward speed v (m/s), turn rate omega (rad/s), sensor activity a = sL + sR."""
    x, y = traj["robot"][:, 0], traj["robot"][:, 1]
    c = arena.wall_distance(x, y) - robot.radius
    v, omega = jax.vmap(lambda m: body_velocity(m, robot))(traj["motor"])
    a = jnp.sum(traj["sensors"], axis=1)
    return c, v, omega, a


def wall_avoid_loss_terms(traj, arena: Arena = Arena(), robot: RobotParams = RobotParams(),
                          task: WallAvoidTask = WallAvoidTask()):
    """Unweighted loss terms of one rollout (dict), so every variant and ablation shares one code path."""
    c, v, omega, a = rollout_signals(traj, arena, robot)
    q = jnp.exp(-a / task.gate_s0)
    m_star = jax.vmap(turn_away_policy(task.spec_gain))(traj["sensors"])
    return {
        "hinge": jnp.mean(jax.nn.relu(task.margin - c) ** 2),
        "cruise": jnp.mean((v - task.cruise_speed) ** 2),
        "cruise_gated": jnp.mean(q * (v - task.cruise_speed) ** 2),
        "turn_soft": jnp.mean(q * omega ** 2),
        "turn_none": jnp.mean(omega ** 2),
        "barrier": jnp.mean(jnp.exp(-(jnp.maximum(c, -task.barrier_len) - task.margin) / task.barrier_len)),
        "spec": jnp.mean(jnp.sum((traj["motor"] - m_star) ** 2, axis=1)),
        "legacy_progress": jnp.mean(jax.nn.relu(task.legacy_target_speed - v) ** 2),
    }


def wall_avoid_loss(traj, arena: Arena = Arena(), robot: RobotParams = RobotParams(),
                    task: WallAvoidTask = WallAvoidTask()):
    """Scalar loss for one rollout (see module docstring)."""
    if task.loss not in LOSSES:
        raise ValueError(f"unknown loss {task.loss!r}; choose from {LOSSES}")
    t = wall_avoid_loss_terms(traj, arena, robot, task)
    if task.loss == "legacy":
        return task.w_collision * t["hinge"] + task.legacy_w_progress * t["legacy_progress"] + task.legacy_w_turn * t["turn_none"]
    if task.loss == "spec":
        return task.w_collision * t["hinge"] + task.w_spec * t["spec"]
    cruise = t["cruise_gated"] if task.cruise_gated else t["cruise"]
    turn = {"soft": t["turn_soft"], "none": t["turn_none"]}[task.turn_gate]
    loss = task.w_collision * t["hinge"] + task.w_cruise * cruise + task.w_turn * turn
    if task.loss == "barrier":
        loss = loss + task.w_barrier * t["barrier"]
    return loss


METRIC_NAMES = ("collided", "t_first_collision", "min_clearance", "mean_speed", "mean_abs_turn_rate",
                "displacement", "path_length", "cruise_fraction", "quiet_fraction", "quiet_turn_rate",
                "active_turn_rate", "open_turn_rate", "near_wall_fraction")


def wall_avoid_metrics(traj, arena: Arena = Arena(), robot: RobotParams = RobotParams(),
                       task: WallAvoidTask = WallAvoidTask()):
    """Per-rollout metrics (dict of scalars).

    `collided`, `min_clearance`, `mean_speed`, `mean_abs_turn_rate` and
    `displacement` are over the whole rollout (Phase 0 definitions). The rest
    are over the time before the first collision (the simulator has no
    contact, so a collided robot just drives through the wall):
      path_length (m); cruise_fraction (|v - cruise| < tol); quiet_fraction
      (sensor sum < threshold); quiet_turn_rate, active_turn_rate and
      open_turn_rate: mean |omega| while quiet / not quiet / clearance > open
      (rad/s); near_wall_fraction (clearance < near_wall).
    """
    c, v, omega, a = rollout_signals(traj, arena, robot)
    x, y, t = traj["robot"][:, 0], traj["robot"][:, 1], traj["t"]
    dt = t[1] - t[0]
    pre = jax.lax.cummin(c, axis=0) >= 0.0                 # before the first collision
    n_pre = jnp.maximum(jnp.sum(pre), 1)
    collided = jnp.min(c) < 0.0
    first = jnp.argmax(~pre)
    quiet = a < task.quiet_threshold
    open_ = c > task.open_clearance

    def rate(mask):
        return jnp.sum(jnp.abs(omega) * mask * pre) / jnp.maximum(jnp.sum(mask * pre), 1)

    return {"collided": collided,
            "t_first_collision": jnp.where(collided, t[first], t[-1]),
            "min_clearance": jnp.min(c),
            "mean_speed": jnp.mean(v),
            "mean_abs_turn_rate": jnp.mean(jnp.abs(omega)),
            "displacement": jnp.hypot(x[-1] - x[0], y[-1] - y[0]),
            "path_length": jnp.sum(v * dt * pre),
            "cruise_fraction": jnp.sum((jnp.abs(v - task.cruise_speed) < task.cruise_tol) * pre) / n_pre,
            "quiet_fraction": jnp.sum(quiet * pre) / n_pre,
            "quiet_turn_rate": rate(quiet),
            "active_turn_rate": rate(~quiet),
            "open_turn_rate": rate(open_),
            "near_wall_fraction": jnp.sum((c < task.near_wall) * pre) / n_pre}
