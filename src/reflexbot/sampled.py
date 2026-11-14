"""A sampled digital recurrent controller (baseline B4).

A discrete-time leaky-integrator RNN runs at a fixed control period on a
modeled microcontroller: the sensor readings pass through an ADC of
`adc_bits`, the wheel commands through a DAC of `dac_bits`, and the weights
are stored with `weight_bits` (all fake-quantized with a straight-through
gradient; 0 bits = continuous). Between ticks the wheel commands are held
constant (zero-order hold) while the robot's ODE is integrated. It is a
digital counterpart of the analog circuit, not the circuit's equation
sampled: leaky cells h <- h + (T/tau)(-h + tanh(W_in s + W_rec h + b)) with
a separate readout m = tanh(W_out h + b_out) and weights clipped to
+-weight_range, where the circuit applies tanh to each state before the
couplings and reads its motor cells directly. It has no mismatch model, and
it needs converters and a clock where the circuit needs none. Trained with
the same loss and batches as the circuit.
"""

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp

from .arena import Arena
from .closed_loop import SimConfig
from .mlp import from_vector, param_names, to_vector
from .robot import RobotParams, kinematics, sensor_readings

FIELDS = ("w_in", "w_rec", "b", "w_out", "b_out")


def _ste(x, q):
    """Straight-through estimator: forward the quantized value, backward the identity."""
    return x + jax.lax.stop_gradient(q - x)


def quant_unit(x, bits: int):
    """Quantize a reading in [0, 1] to 2^bits levels (0 bits: unchanged)."""
    if bits <= 0:
        return x
    levels = 2 ** bits - 1
    return _ste(x, jnp.round(jnp.clip(x, 0.0, 1.0) * levels) / levels)


def quant_sym(x, bits: int, lim: float = 1.0):
    """Quantize a value in [-lim, lim] to a 2^bits-level two's-complement grid (0 bits: unchanged)."""
    if bits <= 0:
        return x
    n = 2 ** bits
    step = 2.0 * lim / n
    q = jnp.clip(jnp.round(x / step), -n // 2, n // 2 - 1) * step
    return _ste(x, q)


class SampledRNN(eqx.Module):
    w_in: jnp.ndarray
    w_rec: jnp.ndarray
    b: jnp.ndarray
    w_out: jnp.ndarray
    b_out: jnp.ndarray
    period: float = eqx.field(static=True)       # control period T_s (s)
    tau: float = eqx.field(static=True)          # leak time constant of the cells (s); period/tau <= 1 for stability
    adc_bits: int = eqx.field(static=True)
    dac_bits: int = eqx.field(static=True)
    weight_bits: int = eqx.field(static=True)
    weight_range: float = eqx.field(static=True)

    def weights(self):
        q = lambda w: quant_sym(jnp.clip(w, -self.weight_range, self.weight_range), self.weight_bits, self.weight_range)
        return q(self.w_in), q(self.w_rec), q(self.b), q(self.w_out), q(self.b_out)

    def tick(self, s, h):
        """One control tick: (wheel commands held until the next tick, next hidden state)."""
        w_in, w_rec, b, w_out, b_out = self.weights()
        s_q = quant_unit(s, self.adc_bits)
        h_new = h + (self.period / self.tau) * (-h + jnp.tanh(w_in @ s_q + w_rec @ h + b))
        m = jnp.tanh(w_out @ h_new + b_out)
        return quant_sym(m, self.dac_bits), h_new


def init_sampled(key, n_in: int, hidden: int, period: float, tau: float, adc_bits: int, dac_bits: int,
                 weight_bits: int, weight_range: float, scale: float = 0.5) -> SampledRNN:
    if period > tau + 1e-12:
        raise ValueError(f"period {period} s exceeds the cell time constant {tau} s (the Euler step would be unstable)")
    k1, k2, k3 = jax.random.split(key, 3)
    return SampledRNN(w_in=scale * jax.random.normal(k1, (hidden, n_in)) / jnp.sqrt(n_in),
                      w_rec=scale * jax.random.normal(k2, (hidden, hidden)) / jnp.sqrt(hidden), b=jnp.zeros(hidden),
                      w_out=scale * jax.random.normal(k3, (2, hidden)) / jnp.sqrt(hidden), b_out=jnp.zeros(2),
                      period=float(period), tau=float(tau), adc_bits=int(adc_bits), dac_bits=int(dac_bits),
                      weight_bits=int(weight_bits), weight_range=float(weight_range))


def sampled_param_names(ctrl: SampledRNN):
    return param_names(ctrl, FIELDS, "rnn")


def sampled_to_vector(ctrl: SampledRNN):
    return to_vector(ctrl, FIELDS)


def sampled_from_vector(ctrl: SampledRNN, vec) -> SampledRNN:
    return from_vector(ctrl, FIELDS, vec)


def ticks_per_save(period: float, sim: SimConfig) -> int:
    """Saved points per control period; the period must be a multiple of the save interval."""
    save_dt = sim.duration / (sim.n_save - 1)
    n_sub = int(round(period / save_dt))
    if n_sub < 1 or abs(n_sub * save_dt - period) > 1e-9 or (sim.n_save - 1) % n_sub != 0:
        raise ValueError(f"control period {period} s must be a multiple of the save interval {save_dt} s that divides the rollout")
    return n_sub


def make_sampled_rollout(arena: Arena = Arena(), robot: RobotParams = RobotParams(), sim: SimConfig = SimConfig()):
    """rollout(ctrl, robot_state0) -> trajectory dict on the same saved time grid as the analog rollouts,
    with the wheel commands held constant between control ticks; differentiable in the controller's parameters."""
    ts = jnp.linspace(0.0, sim.duration, sim.n_save)

    def rollout(ctrl: SampledRNN, robot_state0):
        n_sub = ticks_per_save(ctrl.period, sim)
        n_ticks = (sim.n_save - 1) // n_sub
        ts_local = jnp.linspace(0.0, ctrl.period, n_sub + 1)[1:]
        hidden = ctrl.b.shape[0]

        def tick(carry, _):
            r, h = carry
            m, h2 = ctrl.tick(sensor_readings(r, arena, robot), h)
            sol = diffrax.diffeqsolve(
                diffrax.ODETerm(lambda t, rr, args: kinematics(rr, m, robot)), diffrax.Heun(), 0.0, ctrl.period, sim.dt,
                r, saveat=diffrax.SaveAt(ts=ts_local), max_steps=int(ctrl.period / sim.dt) + 16,
            )
            ys = sol.ys
            return (ys[-1], h2), (ys, jnp.broadcast_to(m, (n_sub, 2)), jnp.broadcast_to(h2, (n_sub, hidden)))

        r0 = jnp.asarray(robot_state0, dtype=float)
        _, (ys, ms, hs) = jax.lax.scan(tick, (r0, jnp.zeros(hidden)), None, length=n_ticks)
        r = jnp.concatenate([r0[None], ys.reshape(-1, 3)])
        m = jnp.concatenate([ms[0, :1], ms.reshape(-1, 2)])          # the first command applies from t = 0
        h = jnp.concatenate([jnp.zeros((1, hidden)), hs.reshape(-1, hidden)])
        s = jax.vmap(lambda rr: sensor_readings(rr, arena, robot))(r)
        return {"t": ts, "robot": r, "ctrl": h, "sensors": s, "motor": m}

    return rollout
