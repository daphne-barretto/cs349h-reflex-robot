"""Reflex 2 (ledge avoidance): sensors, wheel margin, poses, loss ranking, metrics, baselines."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from reflexbot.arena import Arena
from reflexbot.baselines import cliff_memoryless_policy, cliff_timer_policy
from reflexbot.closed_loop import SimConfig, make_policy_rollout, make_stateful_policy_rollout
from reflexbot.robot import RobotParams, body_points, cliff_readings, sensor_readings, wheel_margin, wheel_points
from reflexbot.tasks import LEDGE_METRIC_NAMES, LedgeTask, ledge_loss, ledge_metrics, sample_poses_ledge

TABLE = RobotParams(sensor_angles=(), cliff_sensors=((0.04, 0.08), (0.04, -0.08)))
SIM = SimConfig(duration=12.0, dt=0.025, n_save=241)


def test_readings_unchanged_without_cliff_sensors():
    arena = Arena()
    for state in ([0.0, 0.0, 0.0], [0.85, 0.0, 0.0], [-0.3, 0.7, 2.0]):
        a = sensor_readings(jnp.array(state), arena, RobotParams())
        x, y, th = state
        angles = th + jnp.array([0.5, -0.5])
        dist = jax.vmap(lambda ang: arena.ray_distance(x, y, ang))(angles)
        b = jnp.exp(-jnp.clip(dist - 0.08, 0.0) / 0.1)
        assert jnp.array_equal(a, b) and a.shape == (2,)
    assert RobotParams().n_sensors == 2 and TABLE.n_sensors == 2


def test_cliff_reading_shape_and_gradient():
    arena = Arena()
    # heading +x at x0: the spots sit at x0 + 0.04; distance to the +x edge d = 1 - (x0 + 0.04)
    def reading(x0):
        return cliff_readings(jnp.array([x0, 0.0, 0.0]), arena, TABLE)
    on_edge, inside, over = reading(0.96), reading(0.96 - 0.01), reading(0.96 + 0.01)
    assert jnp.allclose(on_edge, 0.5, atol=1e-9) and jnp.allclose(inside, 0.0) and jnp.allclose(over, 1.0)
    assert float(reading(0.5).max()) == 0.0
    g = jax.grad(lambda x0: reading(x0).sum())(0.957)
    assert np.isfinite(float(g)) and float(g) > 0
    s = sensor_readings(jnp.array([0.96, 0.0, 0.0]), arena, TABLE)
    assert s.shape == (2,) and jnp.allclose(s, 0.5, atol=1e-9)
    pts = body_points(jnp.array([0.0, 0.0, jnp.pi / 2]), [[1.0, 0.0], [0.0, 1.0]])
    assert jnp.allclose(pts, jnp.array([[0.0, 1.0], [-1.0, 0.0]]), atol=1e-12)


def test_wheel_margin_sign():
    arena = Arena()
    # head-on at the +x edge: wheels at x = x0, margin = 1 - x0
    assert abs(float(wheel_margin(jnp.array([0.95, 0.0, 0.0]), arena, TABLE)) - 0.05) < 1e-12
    assert float(wheel_margin(jnp.array([1.01, 0.0, 0.0]), arena, TABLE)) < 0
    # at 45 deg a wheel sticks out by 0.08 sin(45): the margin is 1 - x0 - 0.0566
    m45 = float(wheel_margin(jnp.array([0.95, 0.0, jnp.pi / 4]), arena, TABLE))
    assert abs(m45 - (0.05 - 0.08 * np.sin(np.pi / 4))) < 1e-9 and m45 < 0
    w = wheel_points(jnp.array([0.0, 0.0, 0.0]), TABLE)
    assert jnp.allclose(w, jnp.array([[0.0, 0.08], [0.0, -0.08]]), atol=1e-12)


def test_pose_sampler():
    arena, task = Arena(), LedgeTask()
    poses = sample_poses_ledge(jax.random.PRNGKey(3), 4000, arena, task)
    assert poses.shape == (4000, 3)
    d = jax.vmap(lambda p: arena.wall_distance(p[0], p[1]))(poses)
    assert float(d.min()) >= task.random_margin - 1e-9 and float(d.max()) <= 1.0
    # approach poses: 0.3-0.6 m from the nearest edge and within 45 deg of its outward normal
    normal = jax.vmap(lambda p: arena.outward_normal_angle(p[0], p[1]))(poses)
    rel = jnp.abs(jnp.arctan2(jnp.sin(poses[:, 2] - normal), jnp.cos(poses[:, 2] - normal)))
    approaching = (d <= 0.6 + 1e-9) & (rel <= task.approach_angle + 1e-9)
    assert 0.68 < float(approaching.mean()) < 0.82          # ~75 % approach poses
    assert jnp.array_equal(poses, sample_poses_ledge(jax.random.PRNGKey(3), 4000, arena, task))


def _synthetic(xs, v_cmd, omega_cmd, duration=12.0, n=241):
    """A trajectory dict from a 1-D path toward the +x edge: x(t) given, y = 0, heading from omega integral."""
    t = jnp.linspace(0.0, duration, n)
    robot = RobotParams()
    th = jnp.cumsum(jnp.asarray(omega_cmd)) * (t[1] - t[0])
    rs = jnp.stack([jnp.asarray(xs), jnp.zeros(n), th], axis=1)
    # motor commands realising (v, omega): v = 0.2 + 0.15 (mL + mR), omega = 1.875 (mR - mL)
    sum_m = (jnp.asarray(v_cmd) - 0.2) / 0.15
    diff_m = jnp.asarray(omega_cmd) / 1.875
    motor = jnp.stack([(sum_m - diff_m) / 2, (sum_m + diff_m) / 2], axis=1)
    sens = jax.vmap(lambda r: sensor_readings(r, Arena(), TABLE))(rs)
    return {"t": t, "robot": rs, "ctrl": jnp.zeros((n, 2)), "sensors": sens, "motor": motor}


def test_loss_ranks_behaviours_and_metrics_classify_them():
    task, arena = LedgeTask(), Arena()
    t = np.linspace(0, 12, 241); dt = t[1] - t[0]
    # timer: cruise to the edge (x = 0.95 at t ~ 2.5 s), reverse 1 s, turn 180 deg in place for 2.5 s, cruise away
    v = np.where(t < 2.5, 0.2, np.where(t < 3.5, -0.1, np.where(t < 6.0, 0.0, 0.2)))
    om = np.where((t >= 3.5) & (t < 6.0), 1.25, 0.0)
    x = np.full_like(t, 0.45); x[:] = 0.45 + np.cumsum(np.where(t < 2.5, 0.2, 0.0)) * dt
    x = np.where(t >= 2.5, 0.95 + np.cumsum(np.where((t >= 2.5) & (t < 3.5), -0.1, 0.0)) * dt, x)
    x_turned = x[np.argmax(t >= 6.0)]
    x = np.where(t >= 6.0, x_turned - (t - 6.0) * 0.2, x)
    timer = _synthetic(x, v, om)
    # park: cruise to the edge then stop forever
    v_p = np.where(t < 2.5, 0.2, 0.0); x_p = np.minimum(0.45 + t * 0.2, 0.95)
    park = _synthetic(x_p, v_p, np.zeros_like(t))
    # fall: cruise straight off the edge
    fall = _synthetic(0.45 + t * 0.2, np.full_like(t, 0.2), np.zeros_like(t))
    L = {k: float(ledge_loss(tr, arena, TABLE, task)) for k, tr in [("timer", timer), ("park", park), ("fall", fall)]}
    assert L["timer"] < L["park"] < L["fall"] and L["park"] > 1.5 * L["timer"]
    m_timer, m_park, m_fall = (ledge_metrics(tr, arena, TABLE, task) for tr in (timer, park, fall))
    for m in (m_timer, m_park, m_fall):
        assert set(m) == set(LEDGE_METRIC_NAMES)
    assert bool(m_timer["recovered"]) and not bool(m_timer["fell"]) and 150 < float(m_timer["heading_change_deg"]) < 210
    assert bool(m_park["stalled"]) and bool(m_park["stalled_rollout"]) and not bool(m_park["recovered"])
    assert bool(m_fall["fell"]) and bool(m_fall["fell_first"]) and float(m_fall["t_fall"]) < 4.0
    assert float(m_timer["quiet_speed"]) > 0.19 and float(m_timer["reverse_dist"]) > 0.09


def test_digital_baselines_run_and_timer_recovers():
    arena = Arena()
    start = jnp.array([0.45, 0.0, 0.0])         # 0.55 m from the +x edge, head-on
    d0 = make_policy_rollout(cliff_memoryless_policy(4.0, 1.0), arena, TABLE, SIM)(start)
    d1 = make_stateful_policy_rollout(cliff_timer_policy(), 2, arena, TABLE, SIM)(start)
    for tr in (d0, d1):
        assert jnp.all(jnp.isfinite(tr["robot"])) and tr["sensors"].shape == (241, 2)
    m0, m1 = ledge_metrics(d0, arena, TABLE), ledge_metrics(d1, arena, TABLE)
    assert not bool(m1["fell"]) and bool(m1["recovered"]), {k: float(v) for k, v in m1.items()}
    assert not bool(m0["recovered"]), {k: float(v) for k, v in m0.items()}        # the memoryless map parks or edge-follows
    assert d1["ctrl"].shape == (241, 2) and float(d1["ctrl"][:, 0].max()) > 0.5   # the latch was pumped
