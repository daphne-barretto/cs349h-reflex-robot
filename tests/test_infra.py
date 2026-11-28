"""Tests for the experiment infrastructure: config, seeds, evaluation sets, losses, metrics, runner, summary."""

import json
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from reflexbot.arena import Arena
from reflexbot.baselines import turn_away_policy
from reflexbot.closed_loop import SimConfig, make_policy_rollout, make_rollout
from reflexbot.config import HardwareCfg, RunConfig
from reflexbot.controller import PARAM_RANGE, quantize_params, with_params
from reflexbot.evalset import load, standard_sets
from reflexbot.experiment import run_experiment
from reflexbot.methods import build_analog, hand_params
from reflexbot.robot import RobotParams
from reflexbot.seeds import TRAIN_SEED_MAX, training_batch
from reflexbot.summary import aggregate, paired_collision_delta, summarize_run, wilson_ci
from reflexbot.sweep import expand
from reflexbot.tasks import METRIC_NAMES, WallAvoidTask, wall_avoid_loss, wall_avoid_loss_terms, wall_avoid_metrics

SIM = SimConfig(duration=6.0, n_save=61)


def test_config_roundtrip_overrides_and_hash(tmp_path):
    cfg = RunConfig()
    assert RunConfig.from_dict(json.loads(json.dumps(cfg.to_dict()))) == cfg
    c2 = cfg.with_overrides(["train.steps=7", "task.loss=legacy", "eval_hw.noise_std=0.05", "video=true", "eval.n_inst=3"])
    assert c2.train.steps == 7 and c2.task.loss == "legacy" and c2.eval_hw.noise_std == 0.05 and c2.video and c2.eval.n_inst == 3
    assert c2.config_hash != cfg.config_hash
    assert cfg.with_overrides(["name=x", "params_from=a/b.npz"]).config_hash == cfg.config_hash
    with pytest.raises(ValueError):
        cfg.with_overrides(["train.nope=1"])
    with pytest.raises(ValueError):
        RunConfig.from_dict({"train": {"steps": 1, "bogus": 2}})
    cfg.save(tmp_path / "c.json"); assert RunConfig.load(tmp_path / "c.json") == cfg


def test_training_batches_are_step_indexed_and_bounded():
    s0, c0, n0 = training_batch(0, 5, 8)
    s1, c1, n1 = training_batch(0, 5, 8)
    s2, _, _ = training_batch(0, 6, 8)
    assert jnp.array_equal(s0, s1) and jnp.array_equal(c0, c1) and not jnp.array_equal(s0, s2)
    assert int(c0.max()) < TRAIN_SEED_MAX and int(n0.max()) < TRAIN_SEED_MAX and s0.shape == (8, 3)


def test_eval_sets_committed_and_regenerable():
    for es in standard_sets():
        committed = load(es.name)
        assert committed.sha256 == es.sha256, f"{es.name} on disk differs from a regeneration"
        assert committed.noise_seeds.shape == (committed.n_inst, committed.n_pose)
        assert int(committed.chip_seeds.min()) >= 1_000_000          # disjoint from training seeds
        assert np.all(np.abs(committed.poses[:, :2]) <= 0.7 + 1e-9)
        starts, chips, noises = committed.subset(2, 3).flatten()
        assert starts.shape == (6, 3) and chips.tolist() == [committed.chip_seeds[0]] * 3 + [committed.chip_seeds[1]] * 3
    big, val = load("wall_avoid_v1"), load("wall_avoid_val_v1")
    assert (big.n_inst, big.n_pose, val.n_inst, val.n_pose) == (64, 32, 16, 16)
    assert big.n_distinct(0.0, 0.0) == 32 and big.n_distinct(0.0, 0.05) == 2048 and big.n_distinct(0.1, 0.0) == 2048
    assert not set(big.chip_seeds) & set(val.chip_seeds)


def _policy_traj(policy, start=(0.3, -0.2, 0.4)):
    return make_policy_rollout(policy, sim=SIM)(jnp.array(start))


def test_legacy_loss_matches_old_expression():
    tr = _policy_traj(turn_away_policy(2.0))
    task = WallAvoidTask(loss="legacy")
    arena, robot = Arena(), RobotParams()
    x, y = tr["robot"][:, 0], tr["robot"][:, 1]
    from reflexbot.robot import body_velocity
    clearance = arena.wall_distance(x, y) - robot.radius
    v, omega = jax.vmap(lambda m: body_velocity(m, robot))(tr["motor"])
    old = (100.0 * jnp.mean(jax.nn.relu(0.05 - clearance) ** 2) + 30.0 * jnp.mean(jax.nn.relu(0.15 - v) ** 2)
           + 0.1 * jnp.mean(omega ** 2))
    assert abs(float(wall_avoid_loss(tr, arena, robot, task)) - float(old)) < 1e-12


def test_barrier_loss_ranks_behaviours():
    task = WallAvoidTask(loss="barrier")
    L = lambda policy: float(wall_avoid_loss(_policy_traj(policy), task=task))
    gain4, gain2 = L(turn_away_policy(4.0)), L(turn_away_policy(2.0))
    circler = L(lambda s: jnp.array([0.5, -0.5]))        # spins in place-ish (turns with quiet sensors)
    slow = L(lambda s: jnp.array([-0.17, -0.17]))        # drives at 0.15 m/s straight into a wall eventually
    assert gain4 < gain2 < circler and gain2 < slow
    terms = wall_avoid_loss_terms(_policy_traj(turn_away_policy(2.0)), task=task)
    assert all(np.isfinite(float(v)) for v in terms.values())
    with pytest.raises(ValueError):
        wall_avoid_loss(_policy_traj(turn_away_policy(2.0)), task=WallAvoidTask(loss="nope"))


def test_metrics_masking_and_names():
    tr = _policy_traj(lambda s: jnp.array([0.0, 0.0]), start=(0.8, 0.0, 0.0))   # straight into the right wall
    m = wall_avoid_metrics(tr)
    assert set(m) == set(METRIC_NAMES)
    assert bool(m["collided"]) and float(m["t_first_collision"]) < SIM.duration
    assert 0 < float(m["path_length"]) < 0.2 * float(m["t_first_collision"]) + 0.05
    assert float(m["cruise_fraction"]) == 1.0 and float(m["quiet_turn_rate"]) == 0.0
    safe = wall_avoid_metrics(_policy_traj(turn_away_policy(2.0)))
    assert not bool(safe["collided"]) and float(safe["t_first_collision"]) == SIM.duration


def test_hand_params_and_injection_across_hardware():
    cfg = RunConfig()
    ideal = build_analog(cfg, HardwareCfg(0.0, 0.0))
    mism = build_analog(cfg, HardwareCfg(1e-12, 0.0))
    hand = build_analog(cfg.with_overrides(["ctrl.init=turn_away", "ctrl.turn_away_gain=3"]), HardwareCfg(0.0, 0.0))
    assert ideal.param_names == mism.param_names == hand.param_names
    assert np.allclose(hand_params(ideal, 3.0), np.asarray(hand.model.a_trainable))
    p = np.asarray(hand.model.a_trainable)
    a = make_rollout(ideal, sim=SIM)(with_params(ideal.model, p), jnp.array([0.5, 0.2, 0.0]), 123)
    b = make_rollout(mism, sim=SIM)(with_params(mism.model, p), jnp.array([0.5, 0.2, 0.0]), 123)
    assert jnp.allclose(a["robot"], b["robot"], atol=1e-8)


def test_summary_math():
    assert wilson_ci(0, 32)[0] == 0.0 and 0.1 < wilson_ci(0, 32)[1] < 0.11
    coll = np.zeros((4, 8)); coll[0, :] = 1; coll[:, 0] = 1
    metrics = {"collided": coll, "path_length": np.full((4, 8), 2.0), "mean_speed": np.full((4, 8), 0.2)}
    s = summarize_run(metrics, 32)
    assert s["n_collided"] == 11 and abs(s["collision_rate"] - 11 / 32) < 1e-12 and s["se_cluster"] > 0
    assert s["chips_with_zero_collisions"] == 0 and abs(s["mean_speed_mean"] - 0.2) < 1e-12
    delta, se = paired_collision_delta(coll, np.zeros_like(coll))
    assert abs(delta - 11 / 32) < 1e-12 and se > 0
    rows = [{"variant": "a", "seed": s, "x": v} for s, v in enumerate([1.0, 2.0, 3.0])]
    agg = aggregate(rows, ["variant"])
    assert agg[0]["n_runs"] == 3 and agg[0]["x_mean"] == 2.0 and abs(agg[0]["x_std"] - 1.0) < 1e-12


def test_sweep_expansion(tmp_path):
    sweep = {"out": str(tmp_path / "sw"), "seeds": [0, 1], "common": {"train.steps": 3},
             "variants": {"hand": {"set": {"ctrl.init": "turn_away", "train.steps": 0},
                                   "grid": {"eval_hw.mismatch_rstd": [0, 0.3], "eval_hw.noise_std": [0, 0.05]},
                                   "tie": {"train_hw.mismatch_rstd": "eval_hw.mismatch_rstd"}},
                          "d": {"params_from": "runs/x/trained__s{seed}/params.npz", "seeds": [5]},
                          "s2": {"params_from": "runs/x/T1__rstd{rstd}__noise0.0__s{seed}/params.npz", "seeds": [1],
                                 "set": {"train.finetune": True}, "grid": {"eval_hw.mismatch_rstd": [0.3], "eval_hw.noise_std": [0.05]}},
                          "s3": {"params_from": "runs/x/T1{grid}__s{seed}/params.npz", "seeds": [1],
                                 "grid": {"eval_hw.mismatch_rstd": [0.3]}}}}
    runs = expand(sweep)
    assert len(runs) == 4 * 2 + 1 + 1 + 1
    s2 = next(r for r in runs if r["variant"] == "s2")
    assert s2["name"] == "s2__rstd0.3__noise0.05__s1" and s2["config"].train.finetune
    assert s2["config"].params_from == "runs/x/T1__rstd0.3__noise0.0__s1/params.npz"
    s3 = next(r for r in runs if r["variant"] == "s3")
    assert s3["config"].params_from == "runs/x/T1__rstd0.3__s1/params.npz" and not s3["config"].train.finetune
    r = next(r for r in runs if r["name"] == "hand__rstd0.3__noise0.05__s1")
    assert r["config"].eval_hw.mismatch_rstd == 0.3 and r["config"].train_hw.mismatch_rstd == 0.3
    assert r["config"].train.steps == 0 and r["config"].seed == 1 and r["config"].ctrl.init == "turn_away"
    d = next(r for r in runs if r["variant"] == "d")
    assert d["config"].params_from == "runs/x/trained__s5/params.npz" and d["config"].train.steps == 3


TINY = ["sim.duration=3", "sim.n_save=31", "train.steps=3", "train.batch=4", "eval.n_inst=2", "eval.n_pose=3",
        "eval.save_trajectories=2"]


@pytest.mark.slow
def test_worker_group_continues_past_a_failing_job(tmp_path, capsys):
    """A worker runs every job of its group even when one raises, and exits non-zero so the sweep reports it."""
    import json
    from reflexbot.experiment import main
    good = RunConfig().with_overrides(TINY + ["name=good"])
    bad = good.with_overrides(["name=bad", "eval.eval_set=no_such_set"])
    group = [{"name": "bad", "config": bad.to_dict(), "out": str(tmp_path / "bad"), "variant": "x"},
             {"name": "good", "config": good.to_dict(), "out": str(tmp_path / "good"), "variant": "x"}]
    (tmp_path / "g.json").write_text(json.dumps(group))
    with pytest.raises(SystemExit) as e:
        main(["--group", str(tmp_path / "g.json")])
    assert e.value.code == 1 and (tmp_path / "good" / "DONE").exists() and not (tmp_path / "bad" / "DONE").exists()
    assert "FAILED" in capsys.readouterr().out


@pytest.mark.slow
def test_run_experiment_end_to_end_and_deterministic(tmp_path):
    cfg = RunConfig().with_overrides(TINY + ["name=t"])
    m1 = run_experiment(cfg, tmp_path / "a", log=lambda *a: None)
    m2 = run_experiment(cfg, tmp_path / "b", log=lambda *a: None)
    for f in ("config.json", "metrics.json", "params.npz", "history.csv", "eval_rollouts.npz", "trajectories.png",
              "loss.png", "DONE"):
        assert (tmp_path / "a" / f).exists(), f
    assert m1["results"]["trained"] == m2["results"]["trained"] and m1["params"] == m2["params"]
    assert m1["eval_set"]["n_distinct"] == 6 and len(m1["results"]["trained"]) > 10
    ro = np.load(tmp_path / "a" / "eval_rollouts.npz")
    assert ro["collided"].shape == (2, 3)
    # (d)-style run: load the trained parameters into an ideal-hardware evaluation.
    d = cfg.with_overrides([f"params_from={tmp_path / 'a' / 'params.npz'}", "eval_hw.mismatch_rstd=0"])
    md = run_experiment(d, tmp_path / "d", log=lambda *a: None)
    assert md["params"]["trained"] == m1["params"]["trained"] and md["eval_set"]["n_distinct"] == 3
    assert len(open(tmp_path / "d" / "history.csv").read().strip().splitlines()) <= 1      # no training steps ran
    # two-stage training: fine-tune from the loaded parameters ("initial" is the stage-1 result)
    ft = cfg.with_overrides([f"params_from={tmp_path / 'a' / 'params.npz'}", "train.finetune=true", "train.steps=2",
                             "train.batch_offset=3"])
    mf = run_experiment(ft, tmp_path / "f", log=lambda *a: None)
    assert mf["params"]["initial"] == m1["params"]["trained"] and mf["params"]["trained"] != m1["params"]["trained"]
    assert len(open(tmp_path / "f" / "history.csv").read().strip().splitlines()) == 3        # header + 2 steps
    # the batch offset changes the batches (and so the losses) but nothing else
    ft0 = ft.with_overrides(["train.batch_offset=0"])
    mf0 = run_experiment(ft0, tmp_path / "f0", log=lambda *a: None)
    assert open(tmp_path / "f0" / "history.csv").read() != open(tmp_path / "f" / "history.csv").read()
    assert mf0["params"]["initial"] == mf["params"]["initial"]
    # digital hand reflex through the same path
    dig = cfg.with_overrides(["method=digital_turn_away"])
    mg = run_experiment(dig, tmp_path / "g", log=lambda *a: None)
    assert mg["results"]["trained"]["n_rollouts"] == 6 and mg["eval_set"]["n_distinct"] == 3
    # hand reflex in the circuit: zero training steps, initial == trained
    hand = cfg.with_overrides(["ctrl.init=turn_away", "ctrl.turn_away_gain=3", "train.steps=0"])
    mh = run_experiment(hand, tmp_path / "h", log=lambda *a: None)
    assert mh["results"]["initial"] == mh["results"]["trained"] and mh["params"]["initial"] == mh["params"]["trained"]
    assert mh["params"]["trained"]["g[sensL->motorL]"] == 3.0 and (tmp_path / "h" / "DONE").exists()


@pytest.mark.slow
def test_restore_evaluates_a_run_again_from_its_saved_parameters(tmp_path):
    """restore=True: no training, the saved parameters are evaluated under the run's own config and give the same
    numbers (plain, two-stage and few-bit runs); the check against the checkpoint's stored numbers flags a change."""
    import shutil
    from pathlib import Path
    from reflexbot.experiment import _check_restored, main
    from reflexbot.sweep import mark_restorable
    quiet = lambda *a: None
    a = RunConfig().with_overrides(TINY + ["name=a"])
    ma = run_experiment(a, tmp_path / "a", log=quiet)
    stage2 = a.with_overrides([f"params_from={tmp_path / 'a' / 'params.npz'}", "train.finetune=true", "train.steps=2",
                               "train.batch_offset=3", "name=f"])
    bits = RunConfig().with_overrides(TINY + ["ctrl.train_bits=3", "name=q"])
    jobs = []
    for cfg, name, m in ((a, "a", ma), (stage2, "f", None), (bits, "q", None)):
        m = m or run_experiment(cfg, tmp_path / name, log=quiet)
        new = tmp_path / (name + "_restored")
        new.mkdir()
        for f in ("config.json", "params.npz"):
            shutil.copy(tmp_path / name / f, new / f)
        (new / "CHECKPOINT").write_text(json.dumps({"config": cfg.to_dict(), "metrics": {
            s: {"failure_rate": m["results"][s]["failure_rate"], "collision_rate": m["results"][s]["collision_rate"]}
            for s in ("initial", "trained")}}))
        if name == "f":
            (tmp_path / "a" / "params.npz").rename(tmp_path / "a" / "moved.npz")     # a restore does not read the source run
        r = run_experiment(cfg, new, log=quiet, restore=True)
        if name == "f":
            (tmp_path / "a" / "moved.npz").rename(tmp_path / "a" / "params.npz")
        assert r["results"] == m["results"] and r["params"] == m["params"], name
        assert len(open(new / "history.csv").read().strip().splitlines()) <= 1, name      # no training step ran
        assert _check_restored(new, r) == 0.0 and (new / "RESTORED").exists() and not (new / "MISMATCH").exists()
        jobs.append({"name": name, "variant": "x", "out": str(new), "config": cfg})
    # the sweep runner restores only runs with a checkpoint whose config is the one the sweep expands to
    todo = [dict(j) for j in jobs]
    for j in todo:
        (Path(j["out"]) / "DONE").unlink()
    assert mark_restorable(todo) == 3 and all(j["restore"] and j["check"] for j in todo)
    with pytest.raises(ValueError, match="differs from the sweep definition"):
        mark_restorable([{**jobs[0], "config": a.with_overrides(["train.steps=7"])}])
    # a run without parameters (digital baseline) is run as usual and still checked against its stored numbers
    dig = a.with_overrides(["method=digital_turn_away", "name=d"])
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "CHECKPOINT").write_text(json.dumps({"config": dig.to_dict(), "metrics": {}}))
    dj = [{"name": "d", "variant": "x", "out": str(tmp_path / "d"), "config": dig}]
    assert mark_restorable(dj) == 1 and dj[0]["check"] and not dj[0].get("restore")
    # the worker checks the restored numbers against the stored ones and reports a mismatch
    wrong = tmp_path / "a_restored"
    (wrong / "CHECKPOINT").write_text(json.dumps({"config": a.to_dict(), "metrics": {
        "trained": {"failure_rate": ma["results"]["trained"]["failure_rate"] + 0.25}}}))
    (tmp_path / "g.json").write_text(json.dumps([{"name": "a", "variant": "x", "out": str(wrong), "config": a.to_dict(),
                                                  "restore": True}]))
    with pytest.raises(SystemExit):
        main(["--group", str(tmp_path / "g.json")])
    assert (wrong / "MISMATCH").exists() and (wrong / "DONE").exists()


def test_quantize_params_grid():
    from reflexbot.controller import dac_grid
    p = jnp.array([-10.0, -3.0, 0.0, 0.4, 6.0, 9.99, 12.0])
    q3 = quantize_params(p, 3)
    grid = dac_grid(3)
    assert len(grid) == 8 and 0.0 in grid and grid[0] == -10.0 and grid[-1] == 7.5
    assert all(float(v) in grid for v in q3)
    assert float(q3[2]) == 0.0 and float(q3[3]) == 0.0 and float(q3[-1]) == 7.5
    assert jnp.allclose(quantize_params(p, 0), p)
    assert float(jnp.max(jnp.abs(quantize_params(p, 8)[:-2] - p[:-2]))) <= 20 / 256 / 2 + 1e-12   # inside the grid
    assert float(quantize_params(p, 8)[-1]) == dac_grid(8)[-1]                                  # clipped to the top level
    cfg = RunConfig().with_overrides(["ctrl.quant_bits=4"])
    assert cfg.ctrl.quant_bits == 4 and cfg.config_hash != RunConfig().config_hash


def test_few_bit_digital_training_path():
    from reflexbot.controller import ControllerConfig, build_controller, dac_grid, digital_levels, init_logits, with_logits
    from reflexbot.methods import gumbel_temperature, make_train_fns
    from reflexbot.seeds import training_batch
    import equinox as eqx
    cfg = RunConfig().with_overrides(["ctrl.train_bits=4", "train.steps=3", "train.batch=4", "sim.duration=3", "sim.n_save=31"])
    ctrl = build_controller(ControllerConfig(mismatch_rstd=0.05, train_bits=4, seed=0))
    assert len(ctrl.model.d_trainable) == 10 and all(l.shape == (16,) for l in ctrl.model.d_trainable)
    grid = dac_grid(4)
    assert all(float(v) in grid for v in digital_levels(ctrl.model, 4))
    assert float(grid[int(jnp.argmax(init_logits(3.4, grid)))]) == 3.75         # nearest level (step 1.25)
    assert float(grid[int(jnp.argmax(init_logits(-0.3, grid)))]) == 0.0
    rollout = make_rollout(ctrl, sim=SimConfig(duration=3.0, n_save=31))
    tr = rollout(ctrl.model, jnp.array([0.0, 0.0, 0.3]), 1, 0, 0.5)
    assert jnp.all(jnp.isfinite(tr["robot"]))
    opt, step, batch_loss = make_train_fns(ctrl, cfg, Arena(), RobotParams())
    model = ctrl.model
    state = opt.init(eqx.filter(model, eqx.is_array))
    starts, chips, noises = training_batch(0, 0, 4)
    model, state, loss = step(model, state, starts, chips, noises, gumbel_temperature(cfg, 0))
    assert np.isfinite(float(loss)) and not jnp.allclose(model.d_trainable[2], ctrl.model.d_trainable[2])
    assert abs(float(gumbel_temperature(cfg, 0)) - 1.0) < 1e-12 and abs(float(gumbel_temperature(cfg, 2)) - 0.1) < 1e-12
    assert isinstance(gumbel_temperature(cfg, 1), jax.Array)        # traced, not static: no recompile per step
    t0 = time.time(); step(model, state, starts, chips, noises, gumbel_temperature(cfg, 1)); t1 = time.time() - t0
    assert t1 < 2.0, f"second temperature recompiled ({t1:.1f} s)"
    assert RunConfig().with_overrides(["eval.n_inst=2"]).eval.n_inst == 2
    m2 = with_logits(ctrl.model, model.d_trainable)
    assert jnp.allclose(m2.d_trainable[0], model.d_trainable[0])


@pytest.mark.slow
def test_run_experiment_few_bit(tmp_path):
    from reflexbot.controller import dac_grid
    cfg = RunConfig().with_overrides(TINY + ["ctrl.train_bits=3", "name=q"])
    m = run_experiment(cfg, tmp_path / "q", log=lambda *a: None)
    grid = dac_grid(3)
    assert all(v in grid for v in m["params"]["trained"].values()) and all(v in grid for v in m["params"]["initial"].values())
    assert (tmp_path / "q" / "DONE").exists() and m["results"]["trained"]["n_rollouts"] == 6
    # warm start from an analog solution + straight-through hard sampling for the last third
    analog = RunConfig().with_overrides(TINY + ["name=a"])
    ma = run_experiment(analog, tmp_path / "a", log=lambda *a: None)
    warm = cfg.with_overrides([f"params_from={tmp_path / 'a' / 'params.npz'}", "train.hard_from=0.67"])
    mw = run_experiment(warm, tmp_path / "w", log=lambda *a: None)
    rounded = {k: float(quantize_params(jnp.array([v]), 3)[0]) for k, v in ma["params"]["trained"].items()}
    assert mw["params"]["initial"] == rounded                     # the warm start is the rounded analog solution
    assert all(v in grid for v in mw["params"]["trained"].values())


def test_trainable_tau_matches_default_at_rate_one():
    """With train_tau the parameter vector gains one rate per cell; at r = 1 the dynamics equal the default spec."""
    import jax.numpy as jnp
    from reflexbot.controller import ControllerConfig, build_controller, with_params
    from reflexbot.closed_loop import make_rollout, SimConfig
    base = build_controller(ControllerConfig(mismatch_rstd=0.0, seed=3, n_hidden=1))
    tau = build_controller(ControllerConfig(mismatch_rstd=0.0, seed=3, n_hidden=1, train_tau=True))
    assert len(tau.param_names) == len(base.param_names) + 3
    assert [n for n in tau.param_names if n.startswith("r[")] == ["r[motorL]", "r[motorR]", "r[hidden0]"]
    # inject the same couplings and r = 1 into the trainable-tau build
    vec = []
    base_vals = dict(zip(base.param_names, [float(v) for v in base.model.a_trainable]))
    for n in tau.param_names:
        vec.append(1.0 if n.startswith("r[") else base_vals[n])
    tau_model = with_params(tau.model, jnp.asarray(vec))
    r0 = jnp.array([0.3, 0.4, 0.7]); sim = SimConfig(duration=3.0, dt=0.05, n_save=31)
    a = make_rollout(base, sim=sim)(base.model, r0, 0)
    b = make_rollout(tau, sim=sim)(tau_model, r0, 0)
    assert jnp.allclose(a["robot"], b["robot"], atol=1e-9)
    # r = 2 on every cell changes the trajectory
    vec2 = [2.0 if n.startswith("r[") else base_vals[n] for n in tau.param_names]
    c = make_rollout(tau, sim=sim)(with_params(tau.model, jnp.asarray(vec2)), r0, 0)
    assert not jnp.allclose(a["robot"], c["robot"], atol=1e-6)


def test_build_cache_key_separates_every_structural_option():
    """Two runs in one worker process must not share a compiled controller unless they build the same circuit."""
    from reflexbot.config import RunConfig
    from reflexbot.experiment import _cache_key
    base = RunConfig()
    k0 = _cache_key(base, base.train_hw, "train")
    for ov in ("ctrl.train_tau=true", "ctrl.z_range=0,0", "ctrl.n_hidden=1", "ctrl.clip_params=true", "ctrl.w_range=-5,5", "task_name=ledge",
               "task_name=bump", "sim.dt=0.0125", "train.lr=0.01"):
        cfg = base.with_overrides([ov])
        assert _cache_key(cfg, cfg.train_hw, "train") != k0, ov
    bump = base.with_overrides(["task_name=bump"])
    assert _cache_key(bump, bump.train_hw, "train") != _cache_key(bump.with_overrides(["bump.crash_depth=0.02"]), bump.train_hw, "train")


def test_wheel_gain_default_is_identity_and_asymmetry_turns_the_robot():
    import jax.numpy as jnp
    from reflexbot.robot import RobotParams, body_velocity, wheel_speeds
    from reflexbot.config import RunConfig
    from reflexbot.methods import arena_robot
    m = jnp.array([0.3, -0.2])
    assert jnp.allclose(wheel_speeds(m, RobotParams()), 0.2 + 0.3 * m)
    v, w = body_velocity(jnp.zeros(2), RobotParams(wheel_gain=(0.95, 1.05)))
    assert jnp.isclose(v, 0.2) and jnp.isclose(w, 0.2 * 0.10 / 0.16)
    batch = jnp.zeros((2, 3, 5))                                  # wheel axis first, as the video code calls it
    vb, wb = body_velocity(batch, RobotParams(wheel_gain=(0.95, 1.05)))
    assert vb.shape == (3, 5) and jnp.allclose(wb, 0.2 * 0.10 / 0.16)
    cfg = RunConfig().with_overrides(["robot.wheel_gain=0.9,1.1"])
    assert arena_robot(cfg)[1].wheel_gain == (0.9, 1.1)


def test_bias_range_zero_gives_a_bias_free_circuit():
    """ctrl.z_range (0, 0) with clip_params holds every cell bias at 0 in the rollout; the default range is unchanged."""
    import jax.numpy as jnp
    from reflexbot.controller import ControllerConfig, build_controller
    c = build_controller(ControllerConfig(mismatch_rstd=0.0, seed=1, n_hidden=1, clip_params=True, z_range=(0.0, 0.0)))
    p = c.model.a_trainable + 0.3                      # biases start at 0; move every parameter off its start
    clipped = c.clip(p)
    zi = [i for i, n in enumerate(c.param_names) if n.startswith("z[")]
    gi = [i for i, n in enumerate(c.param_names) if n.startswith("g[")]
    assert len(zi) == 3 and jnp.allclose(clipped[jnp.array(zi)], 0.0)
    assert jnp.allclose(clipped[jnp.array(gi)], p[jnp.array(gi)])
    d = build_controller(ControllerConfig(mismatch_rstd=0.0, seed=1, n_hidden=1, clip_params=True))
    assert jnp.allclose(d.clip(p)[jnp.array(zi)], p[jnp.array(zi)])


def test_effective_params_clips_stored_raw_values(tmp_path):
    """effective_params returns what the rollout uses: raw values clipped to their ranges when clip_params is on."""
    import json
    from reflexbot.controller import effective_params
    names = np.array(["z[motorL]", "g[cliffL->motorL]", "w[motorL->motorL]", "r[motorL]"])
    np.savez(tmp_path / "params.npz", analog=np.array([0.3, -18.9, 7.0, -4.9]), initial=np.zeros(4), names=names)
    (tmp_path / "config.json").write_text(json.dumps({"ctrl": {"clip_params": True, "w_range": [-5, 5], "z_range": [0, 0]}}))
    eff = effective_params(tmp_path)
    assert eff == {"z[motorL]": 0.0, "g[cliffL->motorL]": -10.0, "w[motorL->motorL]": 5.0, "r[motorL]": 0.25}
    (tmp_path / "config.json").write_text(json.dumps({"ctrl": {"clip_params": False}}))
    assert effective_params(tmp_path)["g[cliffL->motorL]"] == -18.9


def test_mismatch_factors_read_back_from_the_compiled_circuit():
    """Three cells: 18 factors (3 gains, 6 sensor couplings, 9 recurrent couplings), none on the biases; N(1, rstd^2)."""
    from reflexbot.controller import ControllerConfig
    from reflexbot.mismatch import mismatch_factors
    cfg = ControllerConfig(n_hidden=1, mismatch_rstd=0.5, clip_params=True, w_range=(-5, 5))
    p = np.random.default_rng(1).normal(0, 2, 18)
    f, labels, nom = mismatch_factors(cfg, p, np.arange(3000), 2, ("cliffL", "cliffR"))
    varying = [l for k, l in enumerate(labels) if np.std(f[:, k]) > 1e-6]
    assert len(varying) == 18 and sum(l.startswith("gain[") for l in varying) == 3
    assert sum(l.startswith("g[") for l in varying) == 6 and sum(l.startswith("w[") for l in varying) == 9
    for k, l in enumerate(labels):                      # a bias has no factor of its own
        if l.startswith("z["):
            assert np.allclose(f[:, k], 1.0)
    fm = f[:, [k for k, l in enumerate(labels) if l in varying]]
    assert abs(fm.mean() - 1.0) < 0.01 and abs(fm.std() - 0.5) < 0.01
    assert abs((fm < 0).mean() - 0.02275) < 0.004      # P(N(1, 0.25) < 0)


def test_positive_mismatch_keeps_magnitudes_and_removes_sign_flips():
    from reflexbot.controller import ControllerConfig, build_controller, fold_args, instance_factors
    from reflexbot.mismatch import mismatch_factors
    base = ControllerConfig(n_hidden=1, mismatch_rstd=0.5, clip_params=True, w_range=(-5, 5))
    assert build_controller(base, 2, ("cliffL", "cliffR")).nominal_model is None            # default: nothing changes
    from dataclasses import replace
    pos = build_controller(replace(base, mismatch_positive=True), 2, ("cliffL", "cliffR"))
    assert pos.nominal_model is not None
    p = jnp.asarray(np.random.default_rng(2).normal(0, 2, 18))
    f, labels, _ = mismatch_factors(base, p, np.arange(40), 2, ("cliffL", "cliffR"))
    flipped = np.flatnonzero((f < 0).any(1)); clean = np.flatnonzero(~(f < 0).any(1))
    assert len(flipped) > 3 and len(clean) > 3
    model = with_params(pos.model, p); twin = with_params(pos.nominal_model, p)
    for seed in list(flipped[:3]) + list(clean[:3]):
        a = model.make_args(jnp.array([]), int(seed), 1.0, False)
        nom = twin.make_args(jnp.array([]), int(seed), 1.0, False)
        folded = fold_args(a, instance_factors(model, pos.nominal_model, int(seed)))
        assert np.allclose(np.abs(folded), np.abs(a))                                       # same magnitudes
        assert np.all(np.sign(folded) == np.sign(nom))                                      # nominal signs
        assert np.allclose(folded, a) == (seed in clean)                                    # only flipped instances change
    # the rollout uses the folded arguments: a clean instance is unchanged, a flipped one is not
    std = build_controller(base, 2, ("cliffL", "cliffR"))
    sim = SimConfig(duration=2.0, dt=0.0125, n_save=21)
    arena, robot = Arena(), RobotParams()
    r_std, r_pos = make_rollout(std, arena, robot, sim), make_rollout(pos, arena, robot, sim)
    s0 = jnp.array([0.6, 0.1, 0.3])
    same = r_std(with_params(std.model, p), s0, int(clean[0]))["ctrl"] - r_pos(model, s0, int(clean[0]))["ctrl"]
    diff = r_std(with_params(std.model, p), s0, int(flipped[0]))["ctrl"] - r_pos(model, s0, int(flipped[0]))["ctrl"]
    assert float(jnp.max(jnp.abs(same))) < 1e-9 and float(jnp.max(jnp.abs(diff))) > 1e-6
    g = jax.grad(lambda q: jnp.sum(r_pos(with_params(pos.model, q), s0, int(flipped[0]))["motor"] ** 2))(p)
    assert bool(jnp.all(jnp.isfinite(g)))
    # a parameter that sits at exactly 0 (every bias at the start of training) must still get its gradient:
    # on an instance without a flip the gradient is the standard one, bias entries included
    p0 = p.at[:3].set(0.0)                                                                  # z[motorL], z[motorR], z[hidden0]
    loss = lambda roll, ctrl_: (lambda q: jnp.sum(roll(with_params(ctrl_.model, q), s0, int(clean[0]))["motor"] ** 2))
    g_pos, g_std = jax.grad(loss(r_pos, pos))(p0), jax.grad(loss(r_std, std))(p0)
    assert np.allclose(g_pos, g_std) and float(jnp.max(jnp.abs(g_pos[:3]))) > 1e-8
    g_flip = jax.grad(loss(r_pos, pos))(p0.at[3].set(0.0))                                    # and for a coupling at 0
    assert float(jnp.abs(jax.grad(lambda q: jnp.sum(r_pos(with_params(pos.model, q), s0, int(flipped[0]))["motor"] ** 2))(p0)[:3]).max()) > 1e-8
    assert bool(jnp.all(jnp.isfinite(g_flip)))


def test_hardware_positive_flag_reaches_the_controller_and_the_cache_key():
    from reflexbot.experiment import _cache_key
    cfg = RunConfig().with_overrides(["task_name=ledge", "robot.sensor_angles=", "robot.cliff_sensors=(0.04,0.08),(0.04,-0.08)",
                                      "ctrl.n_hidden=1", "eval_hw.mismatch_rstd=0.5", "eval_hw.positive=true"])
    assert cfg.eval_hw.positive and not cfg.train_hw.positive
    assert build_analog(cfg, cfg.eval_hw).nominal_model is not None and build_analog(cfg, cfg.train_hw).nominal_model is None
    assert _cache_key(cfg, cfg.eval_hw, "eval") != _cache_key(cfg, HardwareCfg(mismatch_rstd=0.5), "eval")


def test_score_points_judges_on_a_common_time_grid():
    """A rollout saved four times more finely and judged on 61 points gives the metrics of the 61-point rollout."""
    from reflexbot.methods import metrics_fn
    cfg = RunConfig()
    ctrl = build_analog(cfg, cfg.eval_hw)
    arena, robot = Arena(), RobotParams()
    p = hand_params(ctrl, 2.0)
    s0 = jnp.array([0.5, 0.2, 0.3])
    coarse = make_rollout(ctrl, arena, robot, SimConfig(duration=6.0, n_save=61))(with_params(ctrl.model, p), s0, 7)
    fine = make_rollout(ctrl, arena, robot, SimConfig(duration=6.0, n_save=241))(with_params(ctrl.model, p), s0, 7)
    m_coarse = metrics_fn(cfg)(coarse, arena, robot, cfg.task)
    m_fine = metrics_fn(cfg.with_overrides(["eval.score_points=61"]))(fine, arena, robot, cfg.task)
    for k in m_coarse:
        assert np.allclose(np.asarray(m_coarse[k], dtype=float), np.asarray(m_fine[k], dtype=float), atol=1e-9, equal_nan=True), k
    with pytest.raises(ValueError):
        metrics_fn(cfg.with_overrides(["eval.score_points=50"]))(fine, arena, robot, cfg.task)
    from reflexbot.experiment import _cache_key
    assert _cache_key(cfg, cfg.eval_hw, "eval") != _cache_key(cfg.with_overrides(["eval.score_points=61"]), cfg.eval_hw, "eval")
