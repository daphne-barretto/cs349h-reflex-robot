"""Build the controllers of a RunConfig and the jitted train / eval functions."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from .arena import Arena
from .baselines import cliff_memoryless_policy, cliff_timer_policy, turn_away_policy
from .closed_loop import SimConfig, make_policy_rollout, make_rollout, make_stateful_policy_rollout
from .config import HardwareCfg, RunConfig
from .controller import CompiledController, ControllerConfig, build_controller
from .robot import RobotParams
from .tasks import (LEDGE_METRIC_NAMES, METRIC_NAMES, ledge_loss, ledge_metrics, wall_avoid_loss,
                    wall_avoid_metrics)


def arena_robot(cfg: RunConfig):
    """The arena and robot of a config (the ledge task reads the square's boundary as a floor edge)."""
    r = cfg.robot
    return Arena(), RobotParams(sensor_angles=tuple(r.sensor_angles), cliff_sensors=tuple(r.cliff_sensors),
                                cliff_len=r.cliff_len, bump_sensors=tuple(r.bump_sensors), bump_len=r.bump_len,
                                wheel_gain=tuple(r.wheel_gain))


TIMED_TASKS = ("ledge", "bump")   # the reflex-2 machinery (loss, per-encounter metrics, hand designs) serves both


def task_of(cfg: RunConfig):
    return cfg.ledge if cfg.task_name == "ledge" else cfg.bump if cfg.task_name == "bump" else cfg.task


def loss_fn(cfg: RunConfig):
    return ledge_loss if cfg.task_name in TIMED_TASKS else wall_avoid_loss


def metrics_fn(cfg: RunConfig):
    base = ledge_metrics if cfg.task_name in TIMED_TASKS else wall_avoid_metrics
    n = cfg.eval.score_points
    if not n:
        return base

    def on_common_grid(traj, arena, robot, task):
        """Judge the rollout on n equally spaced points of its saved grid (the same instants for every save rate)."""
        T = traj["t"].shape[0]
        if (T - 1) % (n - 1) != 0:
            raise ValueError(f"eval.score_points={n} does not divide the {T} saved points of the rollout")
        stride = (T - 1) // (n - 1)
        return base({k: v[::stride] for k, v in traj.items()}, arena, robot, task)
    return on_common_grid


def metric_names(cfg: RunConfig):
    return LEDGE_METRIC_NAMES if cfg.task_name in TIMED_TASKS else METRIC_NAMES


def failure_key(cfg: RunConfig):
    return "fell" if cfg.task_name in TIMED_TASKS else "collided"


def sens_names(cfg: RunConfig):
    if len(cfg.robot.sensor_angles) != 0:
        return None
    return {"ledge": ("cliffL", "cliffR"), "bump": ("bumpL", "bumpR")}.get(cfg.task_name)


def sim_config(cfg: RunConfig) -> SimConfig:
    return SimConfig(duration=cfg.sim.duration, dt=cfg.sim.dt, n_save=cfg.sim.n_save, tau=cfg.sim.tau)


def build_analog(cfg: RunConfig, hw: HardwareCfg, seed=None, train_bits: int = 0) -> CompiledController:
    """The circuit of `cfg` compiled for hardware `hw` (training or evaluation hardware).

    train_bits > 0 builds the few-bit variant whose couplings and biases are
    digital trainables (used for training only; evaluation always uses the
    analog build with the selected levels injected).
    """
    _, robot = arena_robot(cfg)
    init = "random" if cfg.ctrl.init == "hand" else cfg.ctrl.init    # "hand" parameters are injected afterwards
    return build_controller(ControllerConfig(
        n_hidden=cfg.ctrl.n_hidden, mismatch_rstd=hw.mismatch_rstd, noise_std=hw.noise_std,
        init=init, init_scale=cfg.ctrl.init_scale, turn_away_gain=cfg.ctrl.turn_away_gain,
        seed=cfg.seed if seed is None else seed, train_bits=train_bits, clip_params=cfg.ctrl.clip_params,
        w_range=tuple(cfg.ctrl.w_range), train_tau=cfg.ctrl.train_tau, z_range=tuple(cfg.ctrl.z_range),
        mismatch_positive=hw.positive),
        n_sensors=robot.n_sensors, sens_names=sens_names(cfg))


def hand_params_ledge(names, hand, sens=("cliffL", "cliffR")) -> np.ndarray:
    """Parameter vector of a hand-designed analog ledge reflex (design 2.2), by parameter name.

    All kinds: fast stop g = [[-g0 + kt0, -g0 - kt0], [-g0 - kt0, -g0 + kt0]] (rows motorL/R, cols cliffL/R).
    a0w adds motor self-couplings w_LL, w_RR; a1 adds the hidden latch: cliff -> hidden G, hidden self w_hh,
    hidden -> motorL -B, hidden -> motorR -A (right wheel reversed longest: a fixed clockwise turn).
    """
    v = {n: 0.0 for n in names}
    def put(key, val):
        if key not in v:
            raise KeyError(f"hand design needs parameter {key!r}; the circuit has {names}")
        v[key] = float(val)
    sL, sR = sens
    put(f"g[{sL}->motorL]", -hand.g0 + hand.kt0); put(f"g[{sR}->motorL]", -hand.g0 - hand.kt0)
    put(f"g[{sL}->motorR]", -hand.g0 - hand.kt0); put(f"g[{sR}->motorR]", -hand.g0 + hand.kt0)
    if hand.kind == "a0w":
        put("w[motorL->motorL]", hand.w_LL); put("w[motorR->motorR]", hand.w_RR)
    elif hand.kind == "a1":
        put(f"g[{sL}->hidden0]", hand.G); put(f"g[{sR}->hidden0]", hand.G)
        put("w[hidden0->hidden0]", hand.w_hh); put("w[hidden0->motorL]", -hand.B); put("w[hidden0->motorR]", -hand.A)
        if hand.z_h:
            put("z[hidden0]", hand.z_h)
    elif hand.kind != "a0":
        raise ValueError(f"unknown hand kind {hand.kind!r}")
    return np.array([v[n] for n in names])


def hand_params_for(cfg: RunConfig, ctrl: CompiledController) -> np.ndarray:
    """Initial parameters for ctrl.init = "hand"."""
    if cfg.task_name in TIMED_TASKS:
        return hand_params_ledge(ctrl.param_names, cfg.hand, sens_names(cfg) or ("cliffL", "cliffR"))
    return hand_params(ctrl, cfg.ctrl.turn_away_gain)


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
    task, loss = task_of(cfg), loss_fn(cfg)

    def batch_loss(model, starts, chips, noises, gumbel_temp=1.0):
        def one(r0, s_a, s_n):
            return loss(rollout(model, r0, s_a, s_n, gumbel_temp), arena, robot, task)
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
    task, metrics_of = task_of(cfg), metrics_fn(cfg)

    @eqx.filter_jit
    def eval_fn(model, starts, chips, noises):
        trajs = jax.vmap(lambda r0, a, n: rollout(model, r0, a, n))(starts, chips, noises)
        metrics = jax.vmap(lambda tr: metrics_of(tr, arena, robot, task))(trajs)
        return metrics, trajs

    return eval_fn


def digital_title(cfg: RunConfig) -> str:
    """Caption of the digital method / the task's reference hand policy (plots, videos, logs)."""
    if cfg.task_name in TIMED_TASKS:
        if cfg.method == "digital_cliff_memoryless":
            return f"Memoryless cliff reflex, k_r {cfg.hand.k_r:g}, k_t {cfg.hand.k_t:g} (digital)"
        return f"Digital cliff timer, T_rev {cfg.hand.T_rev:g} s, T_turn {cfg.hand.T_turn:g} s"
    return f"Hand-tuned turn-away reflex, gain {cfg.hand_gain:g} (digital)"


def digital_policy(cfg: RunConfig):
    """(policy, n_state) of a digital method, or of the task's reference hand policy for an analog run."""
    method = cfg.method if cfg.method.startswith("digital") else (
        "digital_cliff_timer" if cfg.task_name in TIMED_TASKS else "digital_turn_away")
    if method == "digital_turn_away":
        return turn_away_policy(cfg.hand_gain), 0
    if method == "digital_cliff_memoryless":
        return cliff_memoryless_policy(cfg.hand.k_r, cfg.hand.k_t), 0
    if method == "digital_cliff_timer":
        return cliff_timer_policy(cfg.hand.T_rev, cfg.hand.T_turn), 2
    raise ValueError(f"unknown method {method!r}")


def make_digital_eval_fn(cfg: RunConfig, arena: Arena, robot: RobotParams):
    """eval_fn(starts) for a digital policy (hardware seeds are irrelevant)."""
    policy, n_state = digital_policy(cfg)
    sim = sim_config(cfg)
    rollout = (make_stateful_policy_rollout(policy, n_state, arena, robot, sim) if n_state > 0
               else make_policy_rollout(policy, arena, robot, sim))
    task, metrics_of = task_of(cfg), metrics_fn(cfg)

    @jax.jit
    def eval_fn(starts):
        trajs = jax.vmap(rollout)(starts)
        metrics = jax.vmap(lambda tr: metrics_of(tr, arena, robot, task))(trajs)
        return metrics, trajs

    return eval_fn
