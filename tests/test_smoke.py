"""Smoke tests: the pipeline compiles, rolls out, has usable gradients, and learns.

Run with:  pytest -q
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
import pytest

from reflexbot.arena import Arena
from reflexbot.closed_loop import SimConfig, make_policy_rollout, make_rollout
from reflexbot.baselines import braitenberg_policy, turn_away_policy
from reflexbot.controller import ControllerConfig, build_controller
from reflexbot.robot import RobotParams, sensor_readings
from reflexbot.tasks import WallAvoidTask, sample_start_poses, wall_avoid_loss

SIM = SimConfig(duration=6.0, n_save=61)


@pytest.fixture(scope="module")
def ctrl():
    return build_controller(ControllerConfig(mismatch_rstd=0.05, seed=0))


def test_sensors_rise_near_wall():
    arena, robot = Arena(), RobotParams()
    far = sensor_readings(jnp.array([0.0, 0.0, 0.0]), arena, robot)
    near = sensor_readings(jnp.array([0.85, 0.0, 0.0]), arena, robot)  # facing the right wall
    assert jnp.all(near > far)
    assert jnp.all((near > 0) & (near <= 1))


def test_rollout_shapes(ctrl):
    rollout = make_rollout(ctrl, sim=SIM)
    tr = rollout(ctrl.model, jnp.array([0.0, 0.0, 0.3]), 1)
    assert tr["robot"].shape == (SIM.n_save, 3)
    assert tr["motor"].shape == (SIM.n_save, 2)
    assert jnp.all(jnp.isfinite(tr["robot"]))


def test_gradients_finite(ctrl):
    rollout = make_rollout(ctrl, sim=SIM)

    def loss(model):
        return wall_avoid_loss(rollout(model, jnp.array([0.5, 0.2, 0.0]), 3))

    grads = eqx.filter_grad(loss)(ctrl.model)
    g = grads.a_trainable
    assert jnp.all(jnp.isfinite(g)) and jnp.any(g != 0)


def test_training_reduces_loss(ctrl):
    rollout = make_rollout(ctrl, sim=SIM)
    task = WallAvoidTask()
    starts = sample_start_poses(jax.random.PRNGKey(0), 16, task=task)
    seeds = jnp.arange(16)

    def batch_loss(model):
        return jnp.mean(jax.vmap(lambda r0, s: wall_avoid_loss(rollout(model, r0, s)))(starts, seeds))

    opt = optax.adam(0.05)
    model, state = ctrl.model, opt.init(eqx.filter(ctrl.model, eqx.is_array))

    @eqx.filter_jit
    def step(model, state):
        l, g = eqx.filter_value_and_grad(batch_loss)(model)
        u, state = opt.update(g, state, model)
        return eqx.apply_updates(model, u), state, l

    first = float(batch_loss(model))
    for _ in range(15):
        model, state, _ = step(model, state)
    assert float(batch_loss(model)) < 0.5 * first


def test_baselines_run():
    for policy in [turn_away_policy(), braitenberg_policy()]:
        tr = make_policy_rollout(policy, sim=SIM)(jnp.array([0.0, 0.0, 0.0]))
        assert jnp.all(jnp.isfinite(tr["robot"]))


def test_stochastic_rollout_runs():
    ctrl = build_controller(ControllerConfig(mismatch_rstd=0.05, noise_std=0.02, seed=0))
    rollout = make_rollout(ctrl, sim=SIM)
    a = rollout(ctrl.model, jnp.array([0.0, 0.0, 0.0]), 1, 1)
    b = rollout(ctrl.model, jnp.array([0.0, 0.0, 0.0]), 1, 2)
    assert jnp.all(jnp.isfinite(a["robot"]))
    assert not jnp.allclose(a["ctrl"], b["ctrl"])  # different noise draws differ
