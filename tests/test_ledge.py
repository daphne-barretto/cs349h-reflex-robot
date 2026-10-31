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
SIM = SimConfig(duration=12.0, dt=0.0125, n_save=241)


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
    assert bool(m_timer["recovered_90"]) and bool(m_timer["recovered_120"]) and float(m_timer["resume_heading_deg"]) > 150
    assert np.isnan(float(m_park["resume_heading_deg"])) and not bool(m_park["recovered_90"])
    assert bool(m_park["stalled"]) and bool(m_park["stalled_rollout"]) and not bool(m_park["recovered"])
    assert bool(m_fall["fell"]) and bool(m_fall["fell_first"]) and float(m_fall["t_fall"]) < 4.0
    assert float(m_timer["quiet_speed"]) > 0.19 and float(m_timer["reverse_dist"]) > 0.09


def test_fall_right_after_resume_is_not_a_recovery():
    """Resume at 100 deg with a thin margin, swing back without re-arming (margin stays < 0.15) and drive off the edge
    1.5 s later: the hysteresis re-onset rule alone would score this 'recovered' (case added Oct 24)."""
    task, arena = LedgeTask(), Arena()
    t = np.linspace(0, 12, 241); dt = t[1] - t[0]
    # cruise to the edge (onset 2.2 s), reverse, pivot 102 deg, cruise 0.6 s (resume ~4.7 s; the margin peaks at 0.135,
    # below onset_rearm), pivot back and drive off the edge at ~6.4 s, inside the 2 s re-onset window
    phases = [(2.5, 0.2, 0.0), (0.6, -0.1, 0.0), (1.0, 0.0, np.deg2rad(102)), (0.6, 0.2, 0.0),
              (1.0, 0.0, -np.deg2rad(102)), (12.0, 0.2, 0.0)]
    v, om = np.zeros_like(t), np.zeros_like(t)
    t0 = 0.0
    for dur, vv, oo in phases:
        m = (t >= t0) & (t < t0 + dur); v[m] = vv; om[m] = oo; t0 += dur
    th = np.cumsum(om) * dt
    x = 0.45 + np.cumsum(v * np.cos(th)) * dt
    tr = _synthetic(x, v, om)
    m = ledge_metrics(tr, arena, TABLE, task)
    assert bool(m["fell"]) and not bool(m["fell_first"])             # the fall comes after the resume
    assert not bool(m["recovered"]) and bool(m["wrong_heading"]), {k: float(v) for k, v in m.items()}
    assert 100.5 < float(m["resume_heading_deg"]) < 104 and float(m["t_fall"]) < float(m["recovery_time"]) + 2.2 + 2.0
    assert not bool(m["recovered_90"]) and not bool(m["recovered_120"])      # the fall rule, not the heading, decides
    # a resume too late for its 2 s re-onset window to fit in the rollout is cut, not scored
    phases = [(3.4, 0.2, 0.0), (0.6, -0.1, 0.0), (6.5, 0.0, np.pi / 6.5), (12.0, 0.2, 0.0)]
    v, om = np.zeros_like(t), np.zeros_like(t)
    t0 = 0.0
    for dur, vv, oo in phases:
        m = (t >= t0) & (t < t0 + dur); v[m] = vv; om[m] = oo; t0 += dur
    th = np.cumsum(om) * dt
    # start at 0.23 m: onset at 3.35 s by driving into the band (the 8 s episode window fits), resume at 10.95 s, so only
    # the re-onset window (ending at 12.95 s) does not fit; removing that clause from `valid` would score it recovered
    tr = _synthetic(0.23 + np.cumsum(v * np.cos(th)) * dt, v, om)
    m = ledge_metrics(tr, arena, TABLE, task)
    assert not bool(m["fell"]) and bool(m["has_encounter"]) and 7.0 < float(m["recovery_time"]) < 8.0
    assert not bool(m["encounter_valid"]) and not bool(m["recovered"]) and not bool(m["stalled"]), {k: float(v) for k, v in m.items()}
    short = LedgeTask(reonset_window=1.0)        # with a window that fits, the same encounter is valid and recovered
    m2 = ledge_metrics(tr, arena, TABLE, short)
    assert bool(m2["encounter_valid"]) and bool(m2["recovered"]), {k: float(v) for k, v in m2.items()}
    with pytest.raises(ValueError):
        RunConfig.from_dict({"ledge": {"no_such_field": 1}})
    assert RunConfig.from_dict({"ledge": {"reonset_margin": 0.1}}).ledge == LedgeTask()   # retired field still loads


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


# ---------------- stage 2: controller, config, evaluation sets, experiment ----------------

from reflexbot.config import RunConfig
from reflexbot.controller import ControllerConfig, build_controller
from reflexbot.evalset import load as load_eval_set, standard_sets
from reflexbot.experiment import run_experiment
from reflexbot.methods import arena_robot, build_analog, hand_params_ledge
from reflexbot.closed_loop import make_rollout

LEDGE_OVS = ["task_name=ledge", "robot.sensor_angles=", "robot.cliff_sensors=(0.04,0.08),(0.04,-0.08)",
             "eval.eval_set=ledge_v1", "ctrl.clip_params=true", "ctrl.w_range=-5,5", "sim.dt=0.0125", "sim.n_save=241"]
TINY = ["sim.duration=3", "sim.n_save=61", "train.steps=3", "train.batch=4", "eval.n_inst=2", "eval.n_pose=3",
        "eval.save_trajectories=2"]


def test_ledge_config_overrides_and_tuples(tmp_path):
    cfg = RunConfig().with_overrides(LEDGE_OVS + ["ctrl.n_hidden=1", "ctrl.init=hand", "hand.kind=a1", "ledge.approach_dist=0.3,0.6"])
    assert cfg.robot.sensor_angles == () and cfg.robot.cliff_sensors == ((0.04, 0.08), (0.04, -0.08))
    assert cfg.ctrl.w_range == (-5.0, 5.0) and cfg.ledge.approach_dist == (0.3, 0.6)
    cfg.save(tmp_path / "c.json")
    back = RunConfig.load(tmp_path / "c.json")
    assert back == cfg and hash(back) == hash(cfg)                  # JSON lists come back as tuples
    arena, robot = arena_robot(cfg)
    assert robot.n_sensors == 2 and robot.sensor_angles == () and len(robot.cliff_sensors) == 2
    assert cfg.config_hash != RunConfig().config_hash


def test_ledge_controller_hidden_cell_and_clipping():
    cfg = RunConfig().with_overrides(LEDGE_OVS + ["ctrl.n_hidden=1", "ctrl.init=hand", "hand.kind=a1"])
    from reflexbot.config import HardwareCfg
    ctrl = build_analog(cfg, HardwareCfg(0.05, 0.0))
    assert ctrl.n_state == 5 and len(ctrl.hidden_idx) == 1 and len(ctrl.sens_idx) == 2
    names = ctrl.param_names
    assert "g[cliffL->hidden0]" in names and "w[hidden0->hidden0]" in names and len(names) == 3 * 6
    p = hand_params_ledge(names, cfg.hand)
    assert p[names.index("w[hidden0->hidden0]")] == 0.85 and p[names.index("w[hidden0->motorR]")] == -5.0
    assert p[names.index("g[cliffL->motorL]")] == -10.0 and p[names.index("g[cliffR->motorR]")] == -10.0
    with pytest.raises(ValueError):
        hand_params_ledge(names, cfg.hand.__class__(kind="nope"))
    arena, robot = arena_robot(cfg)
    from reflexbot.controller import with_params
    from reflexbot.tasks import LedgeTask, ledge_loss
    rollout = make_rollout(ctrl, arena, robot, SimConfig(duration=6.0, dt=0.025, n_save=121))
    model = with_params(ctrl.model, p)
    tr = rollout(model, jnp.array([0.45, 0.0, 0.0]), 5_000_000)
    assert jnp.all(jnp.isfinite(tr["robot"])) and tr["ctrl"].shape == (121, 5)
    assert float(jnp.abs(tr["ctrl"][:, ctrl.hidden_idx[0]]).max()) > 0.1     # the latch was pumped
    import equinox as eqx
    g = eqx.filter_grad(lambda m: ledge_loss(rollout(m, jnp.array([0.45, 0.0, 0.0]), 5_000_000), arena, robot, LedgeTask()))(model)
    ga = g.a_trainable
    assert jnp.all(jnp.isfinite(ga)) and float(ga[names.index("w[hidden0->hidden0]")]) != 0.0
    # clip_params: a recurrent coupling of 7 behaves like 5 (the w_range bound) in the dynamics, with a
    # straight-through gradient; the direct couplings keep the +-10 range
    k = names.index("w[hidden0->hidden0]")
    big = with_params(ctrl.model, np.where(np.arange(len(p)) == k, 7.0, p))
    at5 = with_params(ctrl.model, np.where(np.arange(len(p)) == k, 5.0, p))
    a, b = rollout(big, jnp.array([0.45, 0.0, 0.0]), 5_000_000), rollout(at5, jnp.array([0.45, 0.0, 0.0]), 5_000_000)
    assert jnp.allclose(a["robot"], b["robot"], atol=1e-9)
    assert float(ctrl.clip(jnp.full(len(p), 12.0))[k]) == 5.0 and float(ctrl.clip(jnp.full(len(p), 12.0))[0]) == 10.0
    gb = eqx.filter_grad(lambda m: ledge_loss(rollout(m, jnp.array([0.45, 0.0, 0.0]), 5_000_000), arena, robot, LedgeTask()))(big)
    assert float(gb.a_trainable[k]) != 0.0                      # straight-through: the clipped parameter still gets a gradient
    plain = build_controller(ControllerConfig(mismatch_rstd=0.05, seed=0))
    assert jnp.array_equal(plain.clip(jnp.full(10, 12.0)), jnp.full(10, 12.0))   # reflex 1: no clipping


def test_ledge_eval_sets_committed():
    for es in standard_sets():
        committed = load_eval_set(es.name)
        assert committed.sha256 == es.sha256 and committed.task == es.task
    big, val = load_eval_set("ledge_v1"), load_eval_set("ledge_val_v1")
    assert (big.n_inst, big.n_pose, val.n_inst, val.n_pose) == (32, 64, 16, 16) and big.task == "ledge"
    assert int(big.chip_seeds.min()) == 5_000_000 and int(val.chip_seeds.min()) == 7_000_000
    assert not set(big.chip_seeds) & set(load_eval_set("wall_avoid_v1").chip_seeds)
    assert load_eval_set("wall_avoid_v1").task == "wall_avoid"


@pytest.mark.slow
def test_ledge_experiment_end_to_end(tmp_path):
    base = RunConfig().with_overrides(LEDGE_OVS + TINY)
    out = {}
    for name, ovs in [("t1", ["ctrl.n_hidden=1", "name=t1"]),
                      ("a1", ["ctrl.n_hidden=1", "ctrl.init=hand", "hand.kind=a1", "train.steps=0", "name=a1"]),
                      ("d0", ["method=digital_cliff_memoryless", "name=d0"]),
                      ("d1", ["method=digital_cliff_timer", "name=d1"])]:
        m = run_experiment(base.with_overrides(ovs), tmp_path / name, log=lambda *a: None)
        out[name] = m
        assert (tmp_path / name / "DONE").exists() and m["results"]["trained"]["failure"] == "fell"
        assert "encounter_success" in m["results"]["trained"] and m["results"]["trained"]["n_rollouts"] == 6
    assert out["a1"]["params"]["trained"]["w[hidden0->hidden0]"] == 0.85
    assert out["d1"]["eval_set"]["n_distinct"] == 3 and out["t1"]["eval_set"]["n_distinct"] == 6
    ro = np.load(tmp_path / "t1" / "eval_rollouts.npz")
    assert "recovered" in ro and ro["fell"].shape == (2, 3)


def test_reflex1_regression_reference_losses():
    """The first three training losses of the Phase 2 primary run (B_random, seed 0) measured before reflex 2 existed."""
    cfg = RunConfig().with_overrides(["task.loss=barrier", "train.steps=3", "seed=0", "eval.n_inst=1", "eval.n_pose=2"])
    from reflexbot.experiment import run_experiment as run
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        run(cfg, d, log=lambda *a: None)
        h = np.loadtxt(f"{d}/history.csv", delimiter=",", skiprows=1)
    assert np.allclose(h[:, 1], [42.8573, 16.3215, 4.46336], rtol=2e-5), h[:, 1]
