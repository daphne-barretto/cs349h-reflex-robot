"""Re-score a finished run under other recovery criteria without retraining.

A run directory keeps the verdict of every evaluation rollout (eval_rollouts.npz), not the trajectories. To judge
the same rollouts under another criterion, the final circuit of the run is rebuilt from its config and params.npz,
its evaluation set is simulated once, and the per-rollout metrics are computed from those trajectories for every
criterion variant (the simulation does not depend on the criterion).

    trajs, ctx = trajectories(run_dir)
    out = score(trajs, ctx, {"default": {}, "turn90": {"heading_ok_deg": 90.0}})
    out["turn90"]["recovered"]      # (n_instances, n_poses)
"""

import json
from dataclasses import replace
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from .config import RunConfig
from .controller import load_params, with_params
from .evalset import load as load_eval_set
from .methods import arena_robot, build_analog, make_digital_eval_fn, make_eval_fn, metrics_fn, task_of

KEEP = ("fell", "has_encounter", "encounter_valid", "recovered", "fell_first", "stalled", "wrong_heading")


def trajectories(run_dir):
    """(trajectories of the run's final circuit on its evaluation set, context).

    Trajectories are a dict of arrays with a leading rollout axis: all instance x pose rollouts for an analog
    circuit, one per pose for a controller without a hardware model (context["tile"] is then the instance count).
    """
    run_dir = Path(run_dir)
    cfg = RunConfig.load(run_dir / "config.json")
    arena, robot = arena_robot(cfg)
    es = load_eval_set(cfg.eval.eval_set).subset(cfg.eval.n_inst, cfg.eval.n_pose)
    starts, chips, noises = (jnp.asarray(a) for a in es.flatten())
    ctx = {"cfg": cfg, "arena": arena, "robot": robot, "n_inst": es.n_inst, "n_pose": es.n_pose, "tile": 0}
    if cfg.method.startswith("digital"):
        _, trajs = make_digital_eval_fn(cfg, arena, robot)(jnp.asarray(es.poses))
        ctx["tile"] = es.n_inst
    elif cfg.method == "analog":
        ctrl = build_analog(cfg, cfg.eval_hw)
        params, names = load_params(run_dir / "params.npz")
        if names != ctrl.param_names:
            raise ValueError(f"{run_dir}: parameter names do not match the rebuilt circuit")
        _, trajs = make_eval_fn(ctrl, cfg, arena, robot)(with_params(ctrl.model, params), starts, chips, noises)
    elif cfg.method in ("mlp", "sampled"):
        from .experiment import _trainable_digital
        module, names, _, from_vec, rollout, _ = _trainable_digital(cfg, robot)
        params, loaded_names = load_params(run_dir / "params.npz")
        if loaded_names != names:
            raise ValueError(f"{run_dir}: parameter names do not match the rebuilt controller")
        module = from_vec(module, jnp.asarray(params))
        trajs = eqx.filter_jit(lambda m, p: jax.vmap(lambda r0: rollout(m, r0))(p))(module, jnp.asarray(es.poses))
        ctx["tile"] = es.n_inst
    else:
        raise ValueError(f"unknown method {cfg.method!r}")
    return trajs, ctx


def score(trajs, ctx, variants: dict, keep=KEEP) -> dict:
    """{variant name: {metric: (n_inst, n_pose) array}} for criterion variants given as task-field overrides."""
    cfg, arena, robot = ctx["cfg"], ctx["arena"], ctx["robot"]
    metrics_of, base = metrics_fn(cfg), task_of(cfg)
    out = {}
    for name, overrides in variants.items():
        task = replace(base, **overrides)
        m = jax.jit(jax.vmap(lambda tr: metrics_of(tr, arena, robot, task)))(trajs)
        res = {}
        for k in keep:
            a = np.asarray(m[k])
            a = np.tile(a[None, :], (ctx["tile"], 1)) if ctx["tile"] else a.reshape(ctx["n_inst"], ctx["n_pose"])
            res[k] = a
        out[name] = res
    return out


def stored(run_dir) -> dict:
    """The verdicts the run itself saved (same keys, for checking that the default variant reproduces them)."""
    d = np.load(Path(run_dir) / "eval_rollouts.npz")
    return {k: np.asarray(d[k]) for k in KEEP if k in d.files}
