"""Reflex 3, bump escape: bumper geometry, the body-margin crash criterion, and the shared loss/metrics."""

import jax
import jax.numpy as jnp
import numpy as np

from reflexbot.arena import Arena
from reflexbot.robot import RobotParams, body_margin, bump_readings, kinematics, sensor_readings
from reflexbot.tasks import BumpTask, LedgeTask, ledge_loss, ledge_metrics, task_margin

BUMPERS = ((0.0752, 0.0274), (0.0752, -0.0274))   # rim points at +-20 deg, radius 0.08
ROBOT = RobotParams(sensor_angles=(), bump_sensors=BUMPERS)
ARENA = Arena()


def test_bumper_readings_follow_contact():
    L, fwd = ARENA.half_width, BUMPERS[0][0]
    clear = jnp.array([L - fwd - 0.05, 0.0, 0.0])          # bumpers 5 cm from the wall, facing +x
    touch = jnp.array([L - fwd, 0.0, 0.0])                 # bumper points exactly on the wall
    pressed = jnp.array([L - fwd + 0.01, 0.0, 0.0])        # 1 cm in
    assert jnp.allclose(bump_readings(clear, ARENA, ROBOT), 0.0)
    assert jnp.allclose(bump_readings(touch, ARENA, ROBOT), 0.5, atol=1e-6)
    assert jnp.allclose(bump_readings(pressed, ARENA, ROBOT), 1.0)
    assert sensor_readings(clear, ARENA, ROBOT).shape == (2,) and ROBOT.n_sensors == 2
    # an oblique approach presses one bumper first
    oblique = jnp.array([L - fwd - 0.005, 0.0, 0.3])
    r = bump_readings(oblique, ARENA, ROBOT)
    assert r[0] < r[1] or r[1] < r[0]


def test_body_margin_and_task_margin():
    s = jnp.array([0.9, 0.0, 0.0])
    assert jnp.isclose(body_margin(s, ARENA, ROBOT), 1.0 - 0.9 - 0.08)
    task = BumpTask()
    assert task.margin == "body" and task.crash_depth == 0.04
    assert jnp.isclose(task_margin(s, ARENA, ROBOT, task), 1.0 - 0.9 - 0.08 + 0.04)
    assert LedgeTask().margin == "wheel"


def _rollout(motor_seq, start, dt=0.0125):
    """Euler-integrate the unicycle for a per-step motor sequence; returns a trajectory dict like the simulator's."""
    def step(s, m):
        s2 = s + dt * kinematics(s, m, ROBOT)
        return s2, s2
    _, states = jax.lax.scan(step, jnp.asarray(start, dtype=float), jnp.asarray(motor_seq, dtype=float))
    states = jnp.concatenate([jnp.asarray(start, dtype=float)[None], states[:-1]])
    sens = jax.vmap(lambda s: sensor_readings(s, ARENA, ROBOT))(states)
    t = jnp.arange(len(motor_seq)) * dt
    return {"t": t, "robot": states, "motor": jnp.asarray(motor_seq, dtype=float), "sensors": sens}


def _manoeuvre(reverse_steps, turn_steps, resume_steps, approach_steps=180):
    """Drive at the wall, reverse, pivot, cruise away."""
    cruise = [[0.0, 0.0]] * approach_steps
    rev = [[-1.0, -1.0]] * reverse_steps
    pivot = [[-1.0, -1.0 / 3.0]] * turn_steps     # 1.25 rad/s counter-clockwise in place
    out = [[0.0, 0.0]] * resume_steps
    return cruise + rev + pivot + out


def test_bump_loss_prefers_the_timed_escape_and_metrics_score_it():
    task = BumpTask()
    L, fwd = ARENA.half_width, BUMPERS[0][0]
    start = [L - fwd - 0.45, 0.0, 0.0]                      # 0.45 m from contact at 0.2 m/s: contact at step 180
    good = _rollout(_manoeuvre(reverse_steps=40, turn_steps=int(np.pi / 1.25 / 0.0125), resume_steps=400), start)
    crash = _rollout([[0.0, 0.0]] * 960, start)             # drives into the wall and keeps pushing
    stuck = _rollout([[0.0, 0.0]] * 190 + [[-2.0 / 3.0, -2.0 / 3.0]] * 770, start)   # stops in the wall, never leaves
    lg, lc, ls = (ledge_loss(tr, ARENA, ROBOT, task) for tr in (good, crash, stuck))
    assert lg < ls < lc, (lg, ls, lc)
    mg, mc = ledge_metrics(good, ARENA, ROBOT, task), ledge_metrics(crash, ARENA, ROBOT, task)
    assert bool(mg["has_encounter"]) and bool(mg["encounter_valid"]) and bool(mg["recovered"]) and not bool(mg["fell"])
    assert mg["min_wheel_clearance"] > 0 and bool(mc["fell"]) and bool(mc["fell_first"])
    assert abs(float(mg["heading_change_deg"])) > 150.0
