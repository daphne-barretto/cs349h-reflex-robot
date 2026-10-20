"""Square arena geometry for the 2D robot.

The arena is the square [-L, L] x [-L, L] with walls on all four sides.
Everything here is written in JAX so gradients flow through the geometry
(it is differentiable almost everywhere; kinks only where the closest wall
changes).
"""

from dataclasses import dataclass

import jax.numpy as jnp


@dataclass(frozen=True)
class Arena:
    half_width: float = 1.0  # walls at x = +-L and y = +-L (metres)

    def ray_distance(self, x, y, angle):
        """Distance from (x, y) along direction `angle` to the first wall."""
        L = self.half_width
        c, s = jnp.cos(angle), jnp.sin(angle)
        eps, far = 1e-6, 1e3
        # Safe denominators so the unused branch of jnp.where never makes inf/NaN
        # (an inf in an unselected branch still poisons the gradient).
        c_safe = jnp.where(jnp.abs(c) > eps, c, eps)
        s_safe = jnp.where(jnp.abs(s) > eps, s, eps)
        tx = jnp.where(c > eps, (L - x) / c_safe,
                       jnp.where(c < -eps, (-L - x) / c_safe, far))
        ty = jnp.where(s > eps, (L - y) / s_safe,
                       jnp.where(s < -eps, (-L - y) / s_safe, far))
        return jnp.minimum(tx, ty)

    def wall_distance(self, x, y):
        """Distance from (x, y) to the nearest wall (negative = outside)."""
        L = self.half_width
        return jnp.minimum(L - jnp.abs(x), L - jnp.abs(y))
