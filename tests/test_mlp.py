"""Tests for the trained memoryless map (method "mlp", baseline B3)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from reflexbot.arena import Arena
from reflexbot.closed_loop import SimConfig
from reflexbot.config import RunConfig
from reflexbot.experiment import run_experiment
from reflexbot.mlp import MLPPolicy, init_mlp, make_mlp_rollout, mlp_from_vector, mlp_param_names, mlp_to_vector
from reflexbot.robot import RobotParams
from reflexbot.tasks import LEDGE_METRIC_NAMES, LedgeTask, ledge_loss

TABLE = RobotParams(sensor_angles=(), cliff_sensors=((0.04, 0.08), (0.04, -0.08)))
LEDGE_OVS = ["task_name=ledge", "robot.sensor_angles=", "robot.cliff_sensors=(0.04,0.08),(0.04,-0.08)",
             "eval.eval_set=ledge_val_v1", "sim.dt=0.0125", "sim.n_save=61", "sim.duration=3", "method=mlp", "mlp.hidden=8"]
TINY = ["train.steps=3", "train.batch=4", "eval.n_inst=2", "eval.n_pose=3", "eval.save_trajectories=2"]


def test_mlp_vector_roundtrip_and_names():
    mlp = init_mlp(jax.random.PRNGKey(0), 2, 8)
    names = mlp_param_names(mlp)
    vec = mlp_to_vector(mlp)
    assert len(names) == vec.shape[0] == 8 * 2 + 8 + 2 * 8 + 2 and names[0] == "mlp.w1[0,0]" and names[-1] == "mlp.b2[1]"
    back = mlp_from_vector(mlp, vec)
    assert all(jnp.array_equal(getattr(back, f), getattr(mlp, f)) for f in ("w1", "b1", "w2", "b2"))
    with pytest.raises(ValueError):
        mlp_from_vector(mlp, vec[:-1])
    out = mlp(jnp.array([0.3, 0.0]))
    assert out.shape == (2,) and bool(jnp.all(jnp.abs(out) <= 1.0))


def test_mlp_rollout_is_memoryless_and_differentiable():
    arena, sim = Arena(), SimConfig(duration=2.0, dt=0.0125, n_save=41)
    mlp = init_mlp(jax.random.PRNGKey(1), 2, 8)
    rollout = make_mlp_rollout(arena, TABLE, sim)
    tr = rollout(mlp, jnp.array([0.6, 0.0, 0.0]))
    assert tr["robot"].shape == (41, 3) and tr["sensors"].shape == (41, 2) and tr["motor"].shape == (41, 2)
    # memoryless: the motor command is a function of the current reading only
    s = tr["sensors"]
    assert bool(jnp.allclose(tr["motor"], jax.vmap(mlp)(s)))
    # differentiable through the closed loop
    import equinox as eqx
    g = eqx.filter_grad(lambda m: ledge_loss(rollout(m, jnp.array([0.6, 0.0, 0.0])), arena, TABLE, LedgeTask()))(mlp)
    assert all(bool(jnp.all(jnp.isfinite(getattr(g, f)))) for f in ("w1", "b1", "w2", "b2"))
    assert float(jnp.abs(g.w1).sum()) > 0.0


@pytest.mark.slow
def test_mlp_experiment_end_to_end(tmp_path):
    cfg = RunConfig().with_overrides(LEDGE_OVS + TINY + ["name=m", "seed=3"])
    m = run_experiment(cfg, tmp_path / "a", log=lambda *a: None)
    assert m["eval_set"]["n_distinct"] == 3 and len(m["results"]["trained"]) > 10
    assert set(np.load(tmp_path / "a" / "eval_rollouts.npz").files) >= {"recovered", "fell"}
    assert len(open(tmp_path / "a" / "history.csv").read().strip().splitlines()) == 4         # header + 3 steps
    assert len(m["params"]["trained"]) == 8 * 2 + 8 + 2 * 8 + 2 and m["params"]["initial"] != m["params"]["trained"]
    # stage 2: fine-tune from the saved parameters with fresh batches
    ft = cfg.with_overrides([f"params_from={tmp_path / 'a' / 'params.npz'}", "train.finetune=true", "train.steps=2",
                             "train.batch_offset=3", "ledge.w_turn=20"])
    mf = run_experiment(ft, tmp_path / "f", log=lambda *a: None)
    assert mf["params"]["initial"] == m["params"]["trained"] and mf["params"]["trained"] != m["params"]["trained"]
    # a different width cannot load these parameters
    with pytest.raises(ValueError):
        run_experiment(ft.with_overrides(["mlp.hidden=4"]), tmp_path / "g", log=lambda *a: None)
