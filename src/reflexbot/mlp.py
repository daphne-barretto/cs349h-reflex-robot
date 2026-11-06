"""A memoryless digital controller: a small MLP from the sensor readings to the wheel commands (baseline B3).

It sees only the current readings, so it cannot time anything: the comparison with the trained circuit
isolates what recurrence and dynamics buy. It is trained with the same loss and batches as the circuit and
evaluated on the same poses; hardware seeds do not apply (an ideal digital controller).
"""

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from .arena import Arena
from .closed_loop import SimConfig
from .robot import RobotParams, kinematics, sensor_readings


class MLPPolicy(eqx.Module):
    w1: jnp.ndarray
    b1: jnp.ndarray
    w2: jnp.ndarray
    b2: jnp.ndarray

    def __call__(self, s):
        """Wheel commands in [-1, 1] from the sensor vector s."""
        h = jnp.tanh(self.w1 @ s + self.b1)
        return jnp.tanh(self.w2 @ h + self.b2)


def init_mlp(key, n_in: int, hidden: int, scale: float = 0.5) -> MLPPolicy:
    k1, k2 = jax.random.split(key)
    return MLPPolicy(w1=scale * jax.random.normal(k1, (hidden, n_in)) / jnp.sqrt(n_in), b1=jnp.zeros(hidden),
                     w2=scale * jax.random.normal(k2, (2, hidden)) / jnp.sqrt(hidden), b2=jnp.zeros(2))


FIELDS = ("w1", "b1", "w2", "b2")


def param_names(module, fields, prefix: str):
    """Flat parameter names "<prefix>.<field>[i,j]" in the order of `to_vector`."""
    return [f"{prefix}.{f}[{','.join(map(str, idx))}]" for f in fields
            for idx in np.ndindex(np.asarray(getattr(module, f)).shape)]


def to_vector(module, fields):
    return jnp.concatenate([jnp.ravel(getattr(module, f)) for f in fields])


def from_vector(module, fields, vec):
    """A copy of `module` with the array fields taken from the flat vector (other fields unchanged)."""
    import equinox as eqx
    vec = jnp.asarray(vec)
    need = sum(int(np.prod(getattr(module, f).shape)) for f in fields)
    if vec.shape != (need,):
        raise ValueError(f"parameter vector has shape {vec.shape}, the module needs ({need},)")
    parts, i = [], 0
    for f in fields:
        shape = getattr(module, f).shape
        n = int(np.prod(shape))
        parts.append(vec[i:i + n].reshape(shape))
        i += n
    return eqx.tree_at(lambda m: [getattr(m, f) for f in fields], module, parts)


def mlp_param_names(mlp: MLPPolicy):
    return param_names(mlp, FIELDS, "mlp")


def mlp_to_vector(mlp: MLPPolicy):
    return to_vector(mlp, FIELDS)


def mlp_from_vector(mlp: MLPPolicy, vec) -> MLPPolicy:
    """An MLP of the same shape as `mlp` with its parameters taken from the flat vector."""
    return from_vector(mlp, FIELDS, vec)


def make_mlp_rollout(arena: Arena = Arena(), robot: RobotParams = RobotParams(), sim: SimConfig = SimConfig()):
    """rollout(mlp, robot_state0) -> trajectory dict, differentiable in the MLP's parameters."""
    ts = jnp.linspace(0.0, sim.duration, sim.n_save)

    def rollout(mlp, robot_state0):
        def f(t, r, args):
            return kinematics(r, mlp(sensor_readings(r, arena, robot)), robot)

        sol = diffrax.diffeqsolve(
            diffrax.ODETerm(f), diffrax.Heun(), 0.0, sim.duration, sim.dt,
            jnp.asarray(robot_state0, dtype=float), saveat=diffrax.SaveAt(ts=ts),
            max_steps=int(sim.duration / sim.dt) + 16,
        )
        r = sol.ys
        s = jax.vmap(lambda rr: sensor_readings(rr, arena, robot))(r)
        return {"t": ts, "robot": r, "sensors": s, "motor": jax.vmap(mlp)(s)}

    return rollout


def make_policy_train_fns(rollout, loss_of, metrics_of, task, arena: Arena, robot: RobotParams, lr: float, clip: float):
    """(optimizer, step, evaluate) for any module with rollout(module, start) differentiable in the module:
    one Adam step over a batch of start poses; metrics and trajectories per pose (no hardware seeds)."""
    opt = optax.chain(optax.clip_by_global_norm(clip), optax.adam(lr))

    def batch_loss(mlp, starts):
        return jnp.mean(jax.vmap(lambda r0: loss_of(rollout(mlp, r0), arena, robot, task))(starts))

    @eqx.filter_jit
    def step(mlp, opt_state, starts):
        loss, grads = eqx.filter_value_and_grad(batch_loss)(mlp, starts)
        updates, opt_state = opt.update(grads, opt_state, eqx.filter(mlp, eqx.is_array))
        return eqx.apply_updates(mlp, updates), opt_state, loss

    @eqx.filter_jit
    def evaluate(mlp, starts):
        trajs = jax.vmap(lambda r0: rollout(mlp, r0))(starts)
        metrics = jax.vmap(lambda tr: metrics_of(tr, arena, robot, task))(trajs)
        return metrics, trajs

    return opt, step, evaluate


def make_mlp_train_fns(loss_of, metrics_of, task, arena: Arena, robot: RobotParams, sim: SimConfig,
                       lr: float, clip: float):
    return make_policy_train_fns(make_mlp_rollout(arena, robot, sim), loss_of, metrics_of, task, arena, robot, lr, clip)
