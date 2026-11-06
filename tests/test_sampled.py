"""Tests for the sampled digital recurrent controller (method "sampled", baseline B4)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from reflexbot.arena import Arena
from reflexbot.closed_loop import SimConfig
from reflexbot.config import RunConfig
from reflexbot.experiment import run_experiment
from reflexbot.robot import RobotParams
from reflexbot.sampled import (init_sampled, make_sampled_rollout, quant_sym, quant_unit, sampled_from_vector,
                               sampled_param_names, sampled_to_vector, ticks_per_save)
from reflexbot.tasks import LedgeTask, ledge_loss

TABLE = RobotParams(sensor_angles=(), cliff_sensors=((0.04, 0.08), (0.04, -0.08)))
SIM = SimConfig(duration=3.0, dt=0.0125, n_save=61)          # save interval 0.05 s
LEDGE_OVS = ["task_name=ledge", "robot.sensor_angles=", "robot.cliff_sensors=(0.04,0.08),(0.04,-0.08)",
             "eval.eval_set=ledge_val_v1", "sim.dt=0.0125", "sim.n_save=61", "sim.duration=3", "method=sampled",
             "sampled.hidden=3"]
TINY = ["train.steps=3", "train.batch=4", "eval.n_inst=2", "eval.n_pose=3", "eval.save_trajectories=2"]


def _ctrl(period=0.05, **kw):
    args = dict(hidden=3, period=period, tau=0.2, adc_bits=8, dac_bits=8, weight_bits=8, weight_range=4.0)
    args.update(kw)
    return init_sampled(jax.random.PRNGKey(0), 2, **args)


def test_quantizers_and_grid():
    x = jnp.linspace(0.0, 1.0, 1001)
    assert len(set(np.asarray(quant_unit(x, 2)).round(6).tolist())) == 4 and float(jnp.max(jnp.abs(quant_unit(x, 8) - x))) < 1 / 255
    y = jnp.linspace(-1.0, 1.0, 1001)
    q = quant_sym(y, 3)
    assert len(set(np.asarray(q).round(6).tolist())) == 8 and float(q.min()) == -1.0 and float(q.max()) == 0.75
    assert bool(jnp.array_equal(quant_sym(y, 0), y))
    g = jax.grad(lambda v: jnp.sum(quant_sym(v, 2) ** 2))(y)          # straight-through: the gradient of v**2
    assert bool(jnp.allclose(g, 2 * quant_sym(y, 2)))
    assert ticks_per_save(0.05, SIM) == 1 and ticks_per_save(0.2, SIM) == 4
    with pytest.raises(ValueError):
        ticks_per_save(0.07, SIM)
    with pytest.raises(ValueError):
        _ctrl(period=0.3)                     # longer than the cell time constant


def test_zero_order_hold_and_memory():
    arena = Arena()
    for period, n_sub in ((0.05, 1), (0.2, 4)):
        ctrl = _ctrl(period)
        tr = make_sampled_rollout(arena, TABLE, SIM)(ctrl, jnp.array([0.6, 0.0, 0.0]))
        assert tr["robot"].shape == (61, 3) and tr["motor"].shape == (61, 2) and tr["ctrl"].shape == (61, 3)
        assert bool(jnp.allclose(tr["t"], jnp.linspace(0, 3, 61)))
        m = tr["motor"][1:].reshape(-1, n_sub, 2)
        assert bool(jnp.all(m == m[:, :1]))                            # held constant within a tick
        assert bool(jnp.allclose(tr["motor"][0], tr["motor"][1]))      # the first command applies from t = 0
        assert bool(jnp.all(jnp.isfinite(tr["robot"])))
    # memory: a sensor pulse changes the hidden state, which persists after the pulse ends
    ctrl = _ctrl(0.05)
    h = jnp.zeros(3)
    _, h1 = ctrl.tick(jnp.array([1.0, 1.0]), h)
    _, h2 = ctrl.tick(jnp.array([0.0, 0.0]), h1)
    assert float(jnp.abs(h1).sum()) > 0 and float(jnp.abs(h2).sum()) > 0 and not bool(jnp.allclose(h2, 0.0))
    # differentiable through the sampled closed loop
    g = eqx.filter_grad(lambda c: ledge_loss(make_sampled_rollout(arena, TABLE, SIM)(c, jnp.array([0.6, 0.0, 0.0])),
                                             arena, TABLE, LedgeTask()))(ctrl)
    assert float(jnp.abs(g.w_in).sum()) > 0 and bool(jnp.all(jnp.isfinite(g.w_rec)))
    names, vec = sampled_param_names(ctrl), sampled_to_vector(ctrl)
    assert len(names) == vec.shape[0] == 3 * 2 + 9 + 3 + 6 + 2 and names[0] == "rnn.w_in[0,0]"
    back = sampled_from_vector(ctrl, vec)
    assert bool(jnp.array_equal(back.w_rec, ctrl.w_rec)) and back.period == ctrl.period


@pytest.mark.slow
def test_sampled_experiment_end_to_end(tmp_path):
    cfg = RunConfig().with_overrides(LEDGE_OVS + TINY + ["name=s", "seed=2", "sampled.period=0.1"])
    m = run_experiment(cfg, tmp_path / "a", log=lambda *a: None)
    assert m["eval_set"]["n_distinct"] == 3 and "recovered" in np.load(tmp_path / "a" / "eval_rollouts.npz").files
    assert len(m["params"]["trained"]) == 3 * 2 + 9 + 3 + 6 + 2 and m["params"]["initial"] != m["params"]["trained"]
    ft = cfg.with_overrides([f"params_from={tmp_path / 'a' / 'params.npz'}", "train.finetune=true", "train.steps=2",
                             "train.batch_offset=3"])
    mf = run_experiment(ft, tmp_path / "f", log=lambda *a: None)
    assert mf["params"]["initial"] == m["params"]["trained"] and mf["params"]["trained"] != m["params"]["trained"]
