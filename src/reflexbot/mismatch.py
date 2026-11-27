"""Mismatch factors of sampled hardware instances, read back from the compiled circuit.

Shem writes every mismatched value as nominal * (1 + rstd * xi). The factors are not
exposed, but a twin compiled with a vanishing mismatch (controller.nominal_twin) has the
same argument layout and the same xi for a given instance seed, so the ratio of the two
argument vectors is the factor of every argument (1 where there is no mismatch).

Which quantities carry a factor (analog circuit): the gain of every cell, every sensor
coupling g, every recurrent coupling w and, with trainable time constants, every rate r.
The biases z have no factor of their own; a bias is scaled by its cell's gain only.
"""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from .controller import CompiledController, ControllerConfig, build_controller, nominal_twin


def _args(ctrl: CompiledController, params, seed):
    model = eqx.tree_at(lambda m: m.a_trainable, ctrl.model, jnp.asarray(params, dtype=ctrl.model.a_trainable.dtype))
    return model.make_args(jnp.array([]), seed, 1.0, False)


def arg_labels(ctrl: CompiledController) -> list:
    """Name of every entry of the argument vector: a trainable ("g[cliffL->motorR]", "z[motorL]", ...),
    a cell gain ("gain[motorL]"), or "" for an entry that is neither."""
    n = len(ctrl.param_names)
    base = np.asarray(_args(ctrl, np.zeros(n), 0))
    labels = [""] * len(base)
    for i, name in enumerate(ctrl.param_names):
        e = np.zeros(n); e[i] = 1.0
        hit = np.flatnonzero(np.abs(np.asarray(_args(ctrl, e, 0)) - base) > 1e-12)
        if len(hit) != 1:
            raise RuntimeError(f"parameter {name} maps to {len(hit)} argument entries")
        labels[int(hit[0])] = name
    # cell gains: the remaining entries that scale one cell's inputs (found by which state derivative they move)
    cells = ["motorL", "motorR"] + [f"hidden{i}" for i in range(len(ctrl.hidden_idx))]
    state_of = {int(s): c for s, c in zip(list(np.asarray(ctrl.motor_idx)) + list(np.asarray(ctrl.hidden_idx)), cells)}
    rng = np.random.default_rng(0)
    p = rng.normal(0, 1, n)
    if any(nm.startswith("r[") for nm in ctrl.param_names):       # rates must stay positive for a meaningful probe
        p = np.where([nm.startswith("r[") for nm in ctrl.param_names], 1.0, p)
    a = np.asarray(_args(ctrl, p, 0))
    model = eqx.tree_at(lambda m: m.a_trainable, ctrl.model, jnp.asarray(p))
    y = jnp.asarray(rng.normal(0, 1, ctrl.n_state))
    f0 = np.asarray(model.ode_fn(0.0, y, jnp.asarray(a)))
    for k in range(len(a)):
        if labels[k]:
            continue
        a2 = a.copy(); a2[k] = a[k] + 0.5
        moved = np.flatnonzero(np.abs(np.asarray(model.ode_fn(0.0, y, jnp.asarray(a2))) - f0) > 1e-12)
        if len(moved) == 1 and int(moved[0]) in state_of:
            labels[k] = f"gain[{state_of[int(moved[0])]}]"
    return labels


def mismatch_factors(cfg: ControllerConfig, params, seeds, n_sensors: int = 2, sens_names=None):
    """(factors [n_instances, n_args], labels [n_args], nominal [n_args]) for a circuit and instance seeds.

    cfg is the ControllerConfig of the hardware (its mismatch_rstd); params the analog parameter vector the
    rollout uses (clip it first if the run clips). factors[i, k] = args / nominal for instance i (1 where the
    nominal value is 0 or the entry has no mismatch).
    """
    cfg = replace(cfg, mismatch_positive=False)
    ctrl = build_controller(cfg, n_sensors, sens_names)
    twin = nominal_twin(cfg, n_sensors, sens_names)
    labels = arg_labels(ctrl)
    params = ctrl.clip(jnp.asarray(params, dtype=float))
    a = np.asarray(jax.vmap(lambda s: _args(ctrl, params, s))(jnp.asarray(seeds)))
    nom = np.asarray(jax.vmap(lambda s: _args(twin, params, s))(jnp.asarray(seeds)))
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(np.abs(nom) > 1e-12, a / nom, 1.0)
    return f, labels, nom[0]
