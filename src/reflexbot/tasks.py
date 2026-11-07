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


# ======================================================================================
# Reflex 2, ledge avoidance (the "table": the arena's boundary is a floor edge).
# A memoryless map parks at the edge or edge-follows once its cliff reading is gone; the
# manoeuvre (finish reversing, rotate, resume) must continue 1.5-4 s without input.
# Design and rationale: docs/PLAN.md, "Reflex 2: ledge avoidance (design, Oct 24)".
# ======================================================================================

from .robot import body_margin, wheel_margin  # noqa: E402

LEDGE_METRIC_NAMES = (
    "fell", "t_fall", "min_wheel_clearance", "has_encounter", "encounter_valid", "recovered", "fell_first",
    "stalled", "wrong_heading", "recovery_time", "heading_change_deg", "reverse_dist", "approach_angle_deg",
    "detect_delay", "n_onsets", "edge_follow_fraction", "stall_fraction", "quiet_speed", "quiet_turn_rate",
    "false_reverse_fraction", "stalled_rollout", "mean_speed", "mean_abs_turn_rate",
    # per-encounter detail for criterion sensitivity (offline): the resume heading and margin, and success at other
    # heading thresholds (everything else as in `recovered`)
    "resume_heading_deg", "resume_margin", "recovered_90", "recovered_120")


@dataclass(frozen=True)
class LedgeTask:
    # loss (section 4.2 of the design)
    w_cruise: float = 100.0
    cruise_speed: float = 0.20
    w_turn: float = 5.0
    gate_onset: float = 0.10       # wheel margin below which the free-turn window opens (m)
    gate_width: float = 0.01       # softness of the onset indicator (m)
    gate_T: float = 1.5            # peak-hold decay time of the window (s); window ~ 5 s after leaving the onset band
    gate_h0: float = 0.05          # q = exp(-h / gate_h0)
    w_fall: float = 100.0
    fall_margin: float = 0.02      # hinge on the wheel margin below this (m)
    fall_cap: float = 0.5          # wheel margin is clamped at -cap inside the hinge (bounded gradient after a fall)
    w_barrier: float = 2.0
    barrier_len: float = 0.05
    w_latch: float = 20.0          # latched fall indicator (cummax of sigmoid(-mu_w / latch_len)): the primary fall price
    latch_len: float = 0.003       # 0.005 charged the hand timer 1.4 for a 1.1 cm near miss (calibration, Oct 24)
    # start poses (section 1.5)
    approach_fraction: float = 0.75
    approach_dist: tuple = (0.3, 0.6)   # distance of the centre from the approached edge (m)
    approach_lateral: float = 0.4       # |lateral offset| along the edge (m)
    approach_angle: float = 0.7853981633974483   # |phi| <= 45 deg between heading and the outward normal
    random_margin: float = 0.3
    # metrics (section 4.3)
    onset_margin: float = 0.10
    reaction_speed: float = 0.15
    reaction_turn: float = 0.3
    resume_hold: float = 0.5       # s the cruise condition must hold to count as resumed
    episode_window: float = 8.0    # s after onset within which the outcome is judged
    heading_ok_deg: float = 100.0  # resume heading at least this far from the outward normal
    resume_margin: float = 0.02
    reonset_window: float = 2.0    # s after resume in which a new onset (or a fall) undoes the recovery
    onset_rearm: float = 0.15      # a new onset needs the wheel margin above this first (hysteresis, design 4.3)
    quiet_margin: float = 0.25
    edge_follow_margin: float = 0.02
    # margin signal: "wheel" (ledge: the nearer wheel's distance inside the floor) or "body" (bump: the body rim's
    # gap to the wall plus crash_depth, so that mu < 0 means a crash exactly as it means a fall on the ledge)
    margin: str = "wheel"
    crash_depth: float = 0.0


@dataclass(frozen=True)
class BumpTask(LedgeTask):
    """Reflex 3, bump escape: the square's boundary is a wall, two bumpers on the body rim read contact, and the
    robot "crashes" when its body penetrates the wall by more than crash_depth (a bumper's travel). The loss and
    the per-encounter metrics are the ledge task's with mu = body margin + crash_depth."""
    margin: str = "body"
    crash_depth: float = 0.04


def task_margin(state, arena: Arena, robot: RobotParams, task: LedgeTask):
    """The task's safety margin mu at one state: a fall (ledge) or a crash (bump) is mu < 0."""
    if task.margin == "body":
        return body_margin(state, arena, robot) + task.crash_depth
    return wheel_margin(state, arena, robot)


def sample_poses_ledge(key, n, arena: Arena = Arena(), task: LedgeTask = LedgeTask()):
    """Start poses: a mixture of approaches (an edge, distance, lateral offset, heading within +-45 deg of the
    outward normal) and uniform random interior poses."""
    L = arena.half_width
    k_type, k_side, k_dist, k_lat, k_phi, k_xy, k_th = jax.random.split(key, 7)
    approach = jax.random.uniform(k_type, (n,)) < task.approach_fraction
    side = jax.random.randint(k_side, (n,), 0, 4)
    dist = jax.random.uniform(k_dist, (n,), minval=task.approach_dist[0], maxval=task.approach_dist[1])
    lat = jax.random.uniform(k_lat, (n,), minval=-task.approach_lateral, maxval=task.approach_lateral)
    phi = jax.random.uniform(k_phi, (n,), minval=-task.approach_angle, maxval=task.approach_angle)
    normal = jnp.array([0.0, jnp.pi, jnp.pi / 2, -jnp.pi / 2])[side]
    # position: (L - dist) along the outward normal, lat along the edge direction (normal rotated by +90 deg)
    px = (L - dist) * jnp.cos(normal) - lat * jnp.sin(normal)
    py = (L - dist) * jnp.sin(normal) + lat * jnp.cos(normal)
    th = normal + phi
    lim = L - task.random_margin
    rxy = jax.random.uniform(k_xy, (n, 2), minval=-lim, maxval=lim)
    rth = jax.random.uniform(k_th, (n,), minval=-jnp.pi, maxval=jnp.pi)
    x = jnp.where(approach, px, rxy[:, 0]); y = jnp.where(approach, py, rxy[:, 1]); t = jnp.where(approach, th, rth)
    return jnp.stack([x, y, t], axis=1)


def ledge_signals(traj, arena: Arena = Arena(), robot: RobotParams = RobotParams(), task: LedgeTask = LedgeTask()):
    """Per step: wheel margin mu_w, forward speed v, turn rate omega, cliff activity c (sum of cliff readings),
    and the free-turn gate q (peak-hold of an onset indicator; the same window for every encounter)."""
    mu = jax.vmap(lambda r: task_margin(r, arena, robot, task))(traj["robot"])
    v, omega = jax.vmap(lambda m: body_velocity(m, robot))(traj["motor"])
    n_prox = len(robot.sensor_angles)
    c = jnp.sum(traj["sensors"][:, n_prox:], axis=1)      # cliff or bump activity (every non-proximity reading)
    g = jax.nn.sigmoid((task.gate_onset - mu) / task.gate_width)
    dt = traj["t"][1] - traj["t"][0]
    decay = jnp.exp(-dt / task.gate_T)

    def hold(h, gk):
        h = jnp.maximum(h * decay, gk)
        return h, h

    _, h = jax.lax.scan(hold, 0.0, g)
    q = jnp.exp(-h / task.gate_h0)
    return mu, v, omega, c, q


def ledge_loss_terms(traj, arena: Arena = Arena(), robot: RobotParams = RobotParams(), task: LedgeTask = LedgeTask()):
    mu, v, omega, c, q = ledge_signals(traj, arena, robot, task)
    return {
        "cruise": jnp.mean((v - task.cruise_speed) ** 2),
        "turn_gated": jnp.mean(q * omega ** 2),
        "fall_hinge": jnp.mean(jax.nn.relu(task.fall_margin - jnp.maximum(mu, -task.fall_cap)) ** 2),
        "barrier": jnp.mean(jnp.exp(-(jnp.maximum(mu, -task.barrier_len) - task.fall_margin) / task.barrier_len)),
        "latch": jnp.mean(jax.lax.cummax(jax.nn.sigmoid(-mu / task.latch_len), axis=0)),
    }


def ledge_loss(traj, arena: Arena = Arena(), robot: RobotParams = RobotParams(), task: LedgeTask = LedgeTask()):
    """Ungated cruise + gated turn + capped fall hinge + ledge barrier + latched fall price (design 4.2)."""
    t = ledge_loss_terms(traj, arena, robot, task)
    return (task.w_cruise * t["cruise"] + task.w_turn * t["turn_gated"] + task.w_fall * t["fall_hinge"]
            + task.w_barrier * t["barrier"] + task.w_latch * t["latch"])


def _first_index(mask, default):
    """Index of the first True in mask, or `default` when there is none."""
    return jnp.where(jnp.any(mask), jnp.argmax(mask), default)


def _onsets_hysteresis(mu, lo, hi):
    """Onset events with hysteresis: an onset fires when mu < lo while armed; it re-arms only once mu > hi."""
    def step(armed, m):
        onset = armed & (m < lo)
        return jnp.where(onset, False, armed | (m > hi)), onset
    _, onsets = jax.lax.scan(step, jnp.array(True), mu)
    return onsets


def _held(ok, n):
    """ok[t] has held for the last n steps (inclusive)."""
    cs = jnp.concatenate([jnp.zeros(1), jnp.cumsum(ok.astype(float))])
    idx = jnp.arange(len(ok))
    return (cs[idx + 1] - cs[jnp.maximum(idx + 1 - n, 0)]) >= n


def ledge_metrics(traj, arena: Arena = Arena(), robot: RobotParams = RobotParams(), task: LedgeTask = LedgeTask()):
    """Per-rollout metrics for the ledge task (design 4.3; one judged encounter per rollout, the first).

    Encounter: onset when the wheel margin drops below onset_margin; reaction
    = first slow-down or turn after onset; resume = cruise (v >= 0.15,
    |omega| <= 0.3) held for resume_hold. Outcome within episode_window of
    onset: recovered (no fall before resume, heading >= heading_ok_deg from
    the outward normal of the side hit, wheel margin > resume_margin at
    resume, no new onset and no fall within reonset_window; a new onset needs
    the margin above onset_rearm first), fell_first, stalled (no resume),
    wrong_heading.
    A rollout that ends before the episode window, or before the re-onset
    window of a resume, is "cut" (encounter_valid = 0) and does not count. Quiet = far from any edge with
    the gate closed; cruise metrics are measured there.
    """
    mu, v, omega, c, q = ledge_signals(traj, arena, robot, task)
    t = traj["t"]; T = len(t); dt = t[1] - t[0]
    rs = traj["robot"]
    steps = lambda sec: jnp.maximum(jnp.round(sec / dt).astype(int), 1)
    pre = jax.lax.cummin(mu, axis=0) >= 0.0
    fell = jnp.min(mu) < 0.0
    i_fall = _first_index(mu < 0.0, T - 1)
    idx = jnp.arange(T)

    has_onset = jnp.any(mu < task.onset_margin)
    i_on = _first_index(mu < task.onset_margin, T - 1)
    normal = arena.outward_normal_angle(rs[i_on, 0], rs[i_on, 1])
    heading_rel = lambda th: jnp.abs(jnp.arctan2(jnp.sin(th - normal), jnp.cos(th - normal)))
    approach_angle = heading_rel(rs[i_on, 2])
    after = idx >= i_on
    reacted = after & ((v < task.reaction_speed) | (jnp.abs(omega) > task.reaction_turn))
    i_react = _first_index(reacted, T - 1)
    cruise_ok = (v >= task.reaction_speed) & (jnp.abs(omega) <= task.reaction_turn)
    resumed_mask = (idx > i_react) & _held(cruise_ok, steps(task.resume_hold)) & (t <= t[i_on] + task.episode_window)
    has_resume = jnp.any(resumed_mask)
    i_res = _first_index(resumed_mask, T - 1)
    # cut: the episode window, and after a resume the re-onset window too, must fit in the rollout (design 4.3)
    valid = (has_onset & (t[i_on] + task.episode_window <= t[-1] + 1e-9)
             & (~has_resume | (t[i_res] + task.reonset_window <= t[-1] + 1e-9)))
    fell_before = fell & (i_fall <= jnp.where(has_resume, i_res, T - 1))
    resume_heading = heading_rel(rs[i_res, 2])
    heading_ok = resume_heading >= jnp.deg2rad(task.heading_ok_deg)
    margin_ok = mu[i_res] > task.resume_margin
    onsets = _onsets_hysteresis(mu, task.onset_margin, task.onset_rearm)   # a new onset needs mu > onset_rearm first
    re_window = (idx > i_res) & (t <= t[i_res] + task.reonset_window)
    no_reonset = ~jnp.any(re_window & (onsets | (mu < 0.0)))             # a fall right after "resuming" is no recovery
    recovered = valid & has_resume & ~fell_before & heading_ok & margin_ok & no_reonset
    recovered_at = lambda deg: valid & has_resume & ~fell_before & (resume_heading >= jnp.deg2rad(deg)) & margin_ok & no_reonset
    fell_first = valid & fell_before
    stalled = valid & ~fell_before & ~has_resume
    wrong_heading = valid & has_resume & ~fell_before & ~(heading_ok & margin_ok & no_reonset)
    episode = after & (idx <= jnp.where(has_resume, i_res, T - 1))
    heading_change = jnp.sum(omega * dt * episode)
    reverse_dist = jnp.sum(jax.nn.relu(-v) * dt * episode)
    i_detect = _first_index(after & (c > 0.3), T - 1)
    n_pre = jnp.maximum(jnp.sum(pre), 1)
    quiet = pre & (q > 0.5) & (mu > task.quiet_margin)
    n_quiet = jnp.maximum(jnp.sum(quiet), 1)
    last4 = t >= t[-1] - 4.0
    return {
        "fell": fell, "t_fall": jnp.where(fell, t[i_fall], t[-1]), "min_wheel_clearance": jnp.min(mu),
        "has_encounter": has_onset, "encounter_valid": valid, "recovered": recovered, "fell_first": fell_first,
        "stalled": stalled, "wrong_heading": wrong_heading,
        "recovery_time": jnp.where(has_resume, t[i_res] - t[i_on], task.episode_window),
        "heading_change_deg": jnp.rad2deg(heading_change), "reverse_dist": reverse_dist,
        "approach_angle_deg": jnp.rad2deg(approach_angle),
        "detect_delay": jnp.where(jnp.any(after & (c > 0.3)), t[i_detect] - t[i_on], jnp.nan),
        "n_onsets": jnp.sum(onsets & pre).astype(float),
        "edge_follow_fraction": jnp.sum(pre & (mu < task.edge_follow_margin) & (v > 0.1)) / n_pre,
        "stall_fraction": jnp.sum(pre & (jnp.abs(v) < 0.02)) / n_pre,
        "quiet_speed": jnp.sum(v * quiet) / n_quiet,
        "quiet_turn_rate": jnp.sum(jnp.abs(omega) * quiet) / n_quiet,
        "false_reverse_fraction": jnp.sum((v < -0.01) & quiet) / n_quiet,
        "stalled_rollout": ~fell & (jnp.sum(v * last4) / jnp.maximum(jnp.sum(last4), 1) < 0.1),
        "mean_speed": jnp.mean(v), "mean_abs_turn_rate": jnp.mean(jnp.abs(omega)),
        "resume_heading_deg": jnp.where(has_resume, jnp.rad2deg(resume_heading), jnp.nan),
        "resume_margin": jnp.where(has_resume, mu[i_res], jnp.nan),
        "recovered_90": recovered_at(90.0), "recovered_120": recovered_at(120.0),
    }
