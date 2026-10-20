"""Hand-designed digital baselines (memoryless: motor = f(sensors)).

turn_away_policy: the classic bump-and-turn reflex. Any proximity signal
speeds up the left wheel and slows the right one, so the robot always turns
right, away from whatever it senses. A gain of 2.0 was the smallest gain with
zero collisions in the ideal arena (hand-tuned on 128 random starts,
Oct 20 2026), so it is the baseline to beat.

braitenberg_policy: Braitenberg's vehicles (*Vehicles*, 1984). Each sensor
drives the motor on its own side (and optionally the opposite one). The
symmetric wiring turns away from walls seen at an angle but drives straight
into a wall approached head-on; it collided in most rollouts in the
same test, which is why it is kept only for reference.
"""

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
