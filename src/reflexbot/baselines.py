"""Hand-designed digital baselines (memoryless: motor = f(sensors)).

turn_away_policy: the classic bump-and-turn reflex. Any proximity signal
speeds up the left wheel and slows the right one, so the robot always turns
right, away from whatever it senses. A gain of 2.0 was the smallest gain with
zero collisions in the ideal arena (hand-tuned on 128 random starts,
Oct 20 2026), so it was the first baseline to beat.

braitenberg_policy: Braitenberg's vehicles (*Vehicles*, 1984). Each sensor
drives the motor on its own side (and optionally the opposite one). The
symmetric wiring turns away from walls seen at an angle but drives straight
into a wall approached head-on; it collided in most rollouts in the
same test, which is why it is kept only for reference.
"""

import jax
import jax.numpy as jnp


def turn_away_policy(gain=2.0):
    """Return policy(s) -> motor commands for sensors s = (left, right)."""

    def policy(s):
        total = jnp.sum(s)
        return jnp.tanh(jnp.array([gain * total, -gain * total]))

    return policy


def braitenberg_policy(same_side_gain=2.0, cross_gain=-1.0, slow_down=0.0):
    """Return policy(s) -> motor commands for sensors s = (left, right)."""
    W = jnp.array([[same_side_gain, cross_gain],
                   [cross_gain, same_side_gain]])

    def policy(s):
        return jnp.tanh(W @ s - slow_down * jnp.sum(s))

    return policy


# ---- reflex 2 (ledge avoidance): digital baselines on the two cliff readings s = (c_L, c_R) ----

def cliff_memoryless_policy(k_r=4.0, k_t=1.0):
    """D0: memoryless cliff reflex, m = tanh([-k_r a + k_t d, -k_r a - k_t d]) with a = c_L + c_R, d = c_L - c_R.

    Reverses on any cliff reading and turns away from the firing side; once
    the sensors are back over the floor the reading is zero and it drives on
    (it has no memory), so it parks at the edge head-on or edge-follows obliquely.
    """

    def policy(s):
        a, d = s[0] + s[1], s[0] - s[1]
        return jnp.tanh(jnp.array([-k_r * a + k_t * d, -k_r * a - k_t * d]))

    return policy


def cliff_timer_policy(T_rev=1.0, T_turn=1.6, T_h=3.0, kappa=100.0, slope=50.0):
    """D1: what a microcontroller would do; a two-state timer.

    States h (a decaying latch pumped by the cliff reading) and s (the turn
    direction, latched at pulse start from the sign of c_L - c_R; head-on
    turns clockwise). Reverse (-1, -1) while h > h_a, turn in place away
    from the firing side while h_b < h <= h_a, then resume (0, 0); the
    thresholds are the latch values reached T_rev and T_rev + T_turn after a
    full pulse: h_a = exp(-T_rev / T_h), h_b = exp(-(T_rev + T_turn) / T_h).
    Returns policy(s, h) -> (motor commands, dh/dt) for make_stateful_policy_rollout with n_state = 2.
    """
    h_a, h_b = jnp.exp(-T_rev / T_h), jnp.exp(-(T_rev + T_turn) / T_h)
    cw, ccw = jnp.array([-1.0 / 3.0, -1.0]), jnp.array([-1.0, -1.0 / 3.0])   # in-place turns, 1.25 rad/s

    def policy(s, h):
        a, d = s[0] + s[1], s[0] - s[1]
        latch, sign = h[0], h[1]
        pump = kappa * a * (1.0 - latch)
        dlatch = pump - latch / T_h
        dsign = pump * (jnp.tanh(20.0 * d) - sign)
        r = jax.nn.sigmoid(slope * (latch - h_a))           # reversing
        t = jax.nn.sigmoid(slope * (latch - h_b))           # reversing or turning
        turn = jnp.where(sign >= 0.0, cw, ccw)              # cliff seen on the left -> turn right (clockwise)
        m = -r * jnp.ones(2) + (t - r) * turn
        return m, jnp.array([dlatch, dsign])

    return policy
