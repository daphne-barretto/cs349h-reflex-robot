"""Seed families. Training and evaluation never share a hardware instance or a
noise realization, and training batches are indexed by (seed, step) so a run
can be reproduced or resumed exactly.

  training hardware / noise seeds : [0, 900_000)           drawn per batch from fold_in(PRNGKey(seed), step)
  evaluation set wall_avoid_v1    : chips 1_000_000+i, noise 2_000_000+1000 i + j, poses from PRNGKey(20261113)
  validation set wall_avoid_val_v1: chips 3_000_000+i, noise 4_000_000+1000 i + j, poses from PRNGKey(20261030)
  ledge_v1 / ledge_val_v1         : chips 5M / 7M, noise 6M / 8M, poses from PRNGKey(20261210 / 20261120)
  bump_v1 / bump_val_v1           : chips 9M / 11M, noise 10M / 12M, poses from PRNGKey(20261207 / 20261125)
  ledge_power_v1                  : chips 13M, noise 14M, the held-out poses of ledge_v1 (256 new instances x 64 poses)

The pose keys are read only by evalset.make_eval_set; never use them in
pilots or scratch scripts (the evaluation set must stay untouched).
"""

import jax
import jax.numpy as jnp

from .arena import Arena
from .tasks import LedgeTask, WallAvoidTask, sample_poses_ledge, sample_start_poses

TRAIN_SEED_MAX = 900_000
EVAL_CHIP_BASE, EVAL_NOISE_BASE, EVAL_POSE_KEY = 1_000_000, 2_000_000, 20261113
VAL_CHIP_BASE, VAL_NOISE_BASE, VAL_POSE_KEY = 3_000_000, 4_000_000, 20261030
LEDGE_EVAL_CHIP_BASE, LEDGE_EVAL_NOISE_BASE, LEDGE_EVAL_POSE_KEY = 5_000_000, 6_000_000, 20261210
LEDGE_VAL_CHIP_BASE, LEDGE_VAL_NOISE_BASE, LEDGE_VAL_POSE_KEY = 7_000_000, 8_000_000, 20261120
BUMP_EVAL_CHIP_BASE, BUMP_EVAL_NOISE_BASE, BUMP_EVAL_POSE_KEY = 9_000_000, 10_000_000, 20261207
BUMP_VAL_CHIP_BASE, BUMP_VAL_NOISE_BASE, BUMP_VAL_POSE_KEY = 11_000_000, 12_000_000, 20261125
LEDGE_POWER_CHIP_BASE, LEDGE_POWER_NOISE_BASE = 13_000_000, 14_000_000   # more instances for a tighter interval; poses of ledge_v1


def train_key(seed: int):
    return jax.random.fold_in(jax.random.PRNGKey(seed), 1)


def sample_poses(key, n, arena: Arena, task):
    """Start poses for a task: WallAvoidTask -> uniform interior; LedgeTask -> approach/random mixture."""
    if isinstance(task, LedgeTask):
        return sample_poses_ledge(key, n, arena, task)
    return sample_start_poses(key, n, arena, task)


def training_batch(seed: int, step: int, batch: int, arena: Arena = Arena(), task=WallAvoidTask()):
    """Start poses, hardware-instance seeds and noise seeds for one training step."""
    k = jax.random.fold_in(train_key(seed), step)
    k_start, k_chip, k_noise = jax.random.split(k, 3)
    starts = sample_poses(k_start, batch, arena, task)
    chips = jax.random.randint(k_chip, (batch,), 0, TRAIN_SEED_MAX)
    noises = jax.random.randint(k_noise, (batch,), 0, TRAIN_SEED_MAX)
    return starts, chips, noises
