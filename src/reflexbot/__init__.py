"""reflexbot: analog controllers that learn reflexes for a simulated 2D robot.

CS 349H (Stanford, Autumn 2026) project. The controller is described in Ark
and its physical parameters are optimized with Shem.
"""

import jax

# Ark/Shem examples run in float64; long rollouts are more stable this way.
jax.config.update("jax_enable_x64", True)

__version__ = "0.1.0"
