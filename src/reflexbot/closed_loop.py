"""Closed loop: robot body + analog controller simulated as one ODE.

The full state is Y = [controller state, robot state (x, y, theta)].
At every instant:
  sensors s = proximity readings of the robot in the arena
  controller cells evolve under the Shem-compiled analog dynamics, with the
      sensor nodes held at s
  motor commands m = tanh(motor cell states) drive the wheels

Because the robot, the sensors and the controller are all written in JAX,
diffrax can backpropagate through the whole rollout, so Shem-style gradient
descent tunes the controller's physical parameters for a behaviour.
"""

from dataclasses import dataclass

import diffrax
import jax
import jax.numpy as jnp
import lineax

from .arena import Arena
from .controller import CompiledController
from .robot import RobotParams, kinematics, sensor_readings


@dataclass(frozen=True)
class SimConfig:
    duration: float = 12.0    # simulated seconds per rollout
    dt: float = 0.05          # solver step (s)
    n_save: int = 121         # saved time points
    tau: float = 0.2          # controller time constant (s); sets how fast the circuit reacts


def make_rollout(ctrl: CompiledController, arena: Arena = Arena(),
                 robot: RobotParams = RobotParams(), sim: SimConfig = SimConfig(), hard_gumbel: bool = False):
    """Return rollout(model, robot_state0, args_seed, noise_seed=0, gumbel_temp=1.0) -> dict of trajectories.

    `model` is a Shem module of class `ctrl.cls` (pass the trained one);
    `args_seed` picks one mismatched hardware instance (and the Gumbel noise
    of digital trainables), `noise_seed` one realization of the transient
    noise (ignored unless the model is stochastic). `gumbel_temp` is the
    Gumbel-softmax temperature of digital (few-bit) trainables; analog
    circuits ignore it. With `hard_gumbel` the forward pass uses each digital
    trainable's argmax level (straight-through gradients).
    """
    n_c = ctrl.n_state
    sens_idx, motor_idx = ctrl.sens_idx, ctrl.motor_idx

    def split(Y):
        return Y[:n_c], Y[n_c:]

    def motor_commands(yc):
        return jnp.tanh(yc[motor_idx])

    def drift(model):
        def f(t, Y, args):
            yc, r = split(Y)
            s = sensor_readings(r, arena, robot)
            yc = yc.at[sens_idx].set(s)
            dyc = model.ode_fn(t, yc, args).at[sens_idx].set(0.0) / sim.tau
            dr = kinematics(r, motor_commands(yc), robot)
            return jnp.concatenate([dyc, dr])
        return f

    def diffusion(model):
        def g(t, Y, args):
            yc, r = split(Y)
            sigma_c = model.noise_fn(t, yc, args).at[sens_idx].set(0.0)
            return lineax.DiagonalLinearOperator(jnp.concatenate([sigma_c, jnp.zeros_like(r)]))
        return g

    ts = jnp.linspace(0.0, sim.duration, sim.n_save)

    def rollout(model, robot_state0, args_seed, noise_seed=0, gumbel_temp=1.0):
        args = model.make_args(jnp.array([]), args_seed, gumbel_temp, hard_gumbel)
        Y0 = jnp.concatenate([jnp.zeros(n_c), jnp.asarray(robot_state0, dtype=float)])
        terms = diffrax.ODETerm(drift(model))
        if model.is_stochastic:
            bm = diffrax.VirtualBrownianTree(0.0, sim.duration, tol=sim.dt / 2,
                                             shape=Y0.shape, key=jax.random.PRNGKey(noise_seed))
            terms = diffrax.MultiTerm(terms, diffrax.ControlTerm(diffusion(model), bm))
        sol = diffrax.diffeqsolve(
            terms, diffrax.Heun(), 0.0, sim.duration, sim.dt, Y0, args=args,
            saveat=diffrax.SaveAt(ts=ts), max_steps=int(sim.duration / sim.dt) + 16,
        )
        yc, r = sol.ys[:, :n_c], sol.ys[:, n_c:]
        # Re-insert the sensor values that the controller actually saw.
        s = jax.vmap(lambda rr: sensor_readings(rr, arena, robot))(r)
        yc = yc.at[:, sens_idx].set(s)
        return {"t": ts, "robot": r, "ctrl": yc, "sensors": s,
                "motor": jax.vmap(motor_commands)(yc)}

    return rollout


def make_policy_rollout(policy, arena: Arena = Arena(), robot: RobotParams = RobotParams(),
                        sim: SimConfig = SimConfig()):
    """Rollout for a memoryless digital policy m = policy(s) (used for baselines)."""
    ts = jnp.linspace(0.0, sim.duration, sim.n_save)

    def f(t, r, args):
        return kinematics(r, policy(sensor_readings(r, arena, robot)), robot)

    def rollout(robot_state0):
        sol = diffrax.diffeqsolve(
            diffrax.ODETerm(f), diffrax.Heun(), 0.0, sim.duration, sim.dt,
            jnp.asarray(robot_state0, dtype=float), saveat=diffrax.SaveAt(ts=ts),
            max_steps=int(sim.duration / sim.dt) + 16,
        )
        r = sol.ys
        s = jax.vmap(lambda rr: sensor_readings(rr, arena, robot))(r)
        return {"t": ts, "robot": r, "sensors": s, "motor": jax.vmap(policy)(s)}

    return rollout
