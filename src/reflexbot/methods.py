"""Build the controllers of a RunConfig and the jitted train / eval functions."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from .arena import Arena
from .baselines import turn_away_policy
from .closed_loop import SimConfig, make_policy_rollout, make_rollout
from .config import HardwareCfg, RunConfig
from .controller import CompiledController, ControllerConfig, build_controller
from .robot import RobotParams
from .tasks import wall_avoid_loss, wall_avoid_metrics


def sim_config(cfg: RunConfig) -> SimConfig:
    return SimConfig(duration=cfg.sim.duration, dt=cfg.sim.dt, n_save=cfg.sim.n_save, tau=cfg.sim.tau)


def build_analog(cfg: RunConfig, hw: HardwareCfg, seed=None, train_bits: int = 0) -> CompiledController:
    """The circuit of `cfg` compiled for hardware `hw` (training or evaluation hardware).

    train_bits > 0 builds the few-bit variant whose couplings and biases are
    digital trainables (used for training only; evaluation always uses the
    analog build with the selected levels injected).
    """
    return build_controller(ControllerConfig(
        n_hidden=cfg.ctrl.n_hidden, mismatch_rstd=hw.mismatch_rstd, noise_std=hw.noise_std,
        init=cfg.ctrl.init, init_scale=cfg.ctrl.init_scale, turn_away_gain=cfg.ctrl.turn_away_gain,
        seed=cfg.seed if seed is None else seed, train_bits=train_bits))


def gumbel_temperature(cfg: RunConfig, step: int):
    """Geometric schedule from gumbel_temp_start to gumbel_temp_end over the training steps.

    Returned as a JAX scalar: a Python float would be a static argument of the
    jitted step and every new temperature would trigger a recompile.
    """
    n = max(cfg.train.steps - 1, 1)
    t0, t1 = cfg.train.gumbel_temp_start, cfg.train.gumbel_temp_end
    return jnp.asarray(t0 * (t1 / t0) ** (min(step, n) / n), dtype=float)


def hand_params(ctrl: CompiledController, gain: float) -> np.ndarray:
    """Parameter vector of the hand-designed turn-away reflex in this circuit (same as init='turn_away')."""
    p = np.zeros(len(ctrl.param_names))
    for i, n in enumerate(ctrl.param_names):
        if n.startswith("g[") and n.endswith("->motorL]"):
            p[i] = gain
        elif n.startswith("g[") and n.endswith("->motorR]"):
            p[i] = -gain
    return p


def make_train_fns(ctrl: CompiledController, cfg: RunConfig, arena: Arena, robot: RobotParams,
                   hard_gumbel: bool = False):
    """(optimizer, step, batch_loss). step(model, opt_state, starts, chips, noises, gumbel_temp) -> (model, opt_state, loss).

    hard_gumbel selects straight-through sampling of digital trainables
    (forward pass uses each parameter's argmax level), used for the last
    part of few-bit training so the circuit is optimised as it will be read out.
    """
    rollout = make_rollout(ctrl, arena, robot, sim_config(cfg), hard_gumbel=hard_gumbel)
    task = cfg.task

    def batch_loss(model, starts, chips, noises, gumbel_temp=1.0):
        def one(r0, s_a, s_n):
            return wall_avoid_loss(rollout(model, r0, s_a, s_n, gumbel_temp), arena, robot, task)
        return jnp.mean(jax.vmap(one)(starts, chips, noises))

    opt = optax.chain(optax.clip_by_global_norm(cfg.train.clip), optax.adam(cfg.train.lr))

    @eqx.filter_jit
    def step(model, opt_state, starts, chips, noises, gumbel_temp=1.0):
        loss, grads = eqx.filter_value_and_grad(batch_loss)(model, starts, chips, noises, gumbel_temp)
        updates, opt_state = opt.update(grads, opt_state, model)
        return eqx.apply_updates(model, updates), opt_state, loss

    return opt, step, eqx.filter_jit(batch_loss)


def make_eval_fn(ctrl: CompiledController, cfg: RunConfig, arena: Arena, robot: RobotParams):
    """eval_fn(model, starts, chips, noises) -> (metrics dict of (M,) arrays, trajectories dict of (M, T, ...))."""
    rollout = make_rollout(ctrl, arena, robot, sim_config(cfg))
    task = cfg.task

    @eqx.filter_jit
    def eval_fn(model, starts, chips, noises):
        trajs = jax.vmap(lambda r0, a, n: rollout(model, r0, a, n))(starts, chips, noises)
        metrics = jax.vmap(lambda tr: wall_avoid_metrics(tr, arena, robot, task))(trajs)
        return metrics, trajs

    return eval_fn


def make_digital_eval_fn(cfg: RunConfig, arena: Arena, robot: RobotParams):
    """eval_fn(starts) for the ideal digital turn-away policy (hardware seeds are irrelevant)."""
    rollout = make_policy_rollout(turn_away_policy(cfg.hand_gain), arena, robot, sim_config(cfg))
    task = cfg.task

    @jax.jit
    def eval_fn(starts):
        trajs = jax.vmap(rollout)(starts)
        metrics = jax.vmap(lambda tr: wall_avoid_metrics(tr, arena, robot, task))(trajs)
        return metrics, trajs

    return eval_fn
