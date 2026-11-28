"""Fixed, held-out evaluation sets shared by every method.

An EvalSet is a factorial grid of hardware instances ("chips", one mismatch
draw each) x start poses, with one noise seed per (chip, pose) cell. The sets
are generated once with `python -m reflexbot.evalset make`, committed as JSON
under reflexbot/evalsets/, and only ever read back through `load`.
"""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import jax
import numpy as np

from .arena import Arena
from .tasks import BumpTask, LedgeTask, WallAvoidTask

EVALSET_DIR = Path(__file__).parent / "evalsets"


@dataclass(frozen=True)
class EvalSet:
    name: str
    poses: np.ndarray        # (n_pose, 3)
    chip_seeds: np.ndarray   # (n_inst,)
    noise_seeds: np.ndarray  # (n_inst, n_pose)
    task: str = "wall_avoid"

    @property
    def n_inst(self): return int(self.chip_seeds.shape[0])

    @property
    def n_pose(self): return int(self.poses.shape[0])

    @property
    def sha256(self) -> str:
        h = hashlib.sha256()
        for a in (self.poses, self.chip_seeds, self.noise_seeds):
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()[:16]

    def subset(self, n_inst=None, n_pose=None) -> "EvalSet":
        ni = self.n_inst if n_inst is None else min(n_inst, self.n_inst)
        npo = self.n_pose if n_pose is None else min(n_pose, self.n_pose)
        return EvalSet(self.name, self.poses[:npo], self.chip_seeds[:ni], self.noise_seeds[:ni, :npo], self.task)

    def flatten(self):
        """Arrays of length n_inst * n_pose (chip-major) for vmapped rollouts: starts, chips, noises."""
        starts = np.tile(self.poses, (self.n_inst, 1))
        chips = np.repeat(self.chip_seeds, self.n_pose)
        return starts, chips, self.noise_seeds.reshape(-1)

    def n_distinct(self, mismatch_rstd: float, noise_std: float) -> int:
        """Rollouts that can differ: with ideal hardware and no noise every chip is identical."""
        return self.n_pose if (mismatch_rstd == 0 and noise_std == 0) else self.n_inst * self.n_pose

    def to_dict(self):
        return {"name": self.name, "task": self.task, "poses": self.poses.tolist(),
                "chip_seeds": self.chip_seeds.tolist(), "noise_seeds": self.noise_seeds.tolist()}


def make_eval_set(name, n_inst, n_pose, pose_key, chip_base, noise_base,
                  arena: Arena = Arena(), task=WallAvoidTask()) -> EvalSet:
    from .seeds import sample_poses
    poses = np.asarray(sample_poses(jax.random.PRNGKey(pose_key), n_pose, arena, task), dtype=float)
    chips = chip_base + np.arange(n_inst)
    noises = noise_base + 1000 * np.arange(n_inst)[:, None] + np.arange(n_pose)[None, :]
    kind = "bump" if isinstance(task, BumpTask) else "ledge" if isinstance(task, LedgeTask) else "wall_avoid"
    return EvalSet(name, poses, chips, noises, kind)


def save(es: EvalSet, directory=EVALSET_DIR) -> Path:
    path = Path(directory) / f"{es.name}.json"
    path.write_text(json.dumps(es.to_dict(), indent=0))
    return path


def load(name: str, directory=EVALSET_DIR) -> EvalSet:
    d = json.loads((Path(directory) / f"{name}.json").read_text())
    return EvalSet(d["name"], np.asarray(d["poses"], dtype=float), np.asarray(d["chip_seeds"]),
                   np.asarray(d["noise_seeds"]), d.get("task", "wall_avoid"))


def standard_sets():
    from .seeds import (BUMP_EVAL_CHIP_BASE, BUMP_EVAL_NOISE_BASE, BUMP_EVAL_POSE_KEY, BUMP_VAL_CHIP_BASE,
                        BUMP_VAL_NOISE_BASE, BUMP_VAL_POSE_KEY, EVAL_CHIP_BASE, EVAL_NOISE_BASE, EVAL_POSE_KEY,
                        LEDGE_EVAL_CHIP_BASE, LEDGE_EVAL_NOISE_BASE, LEDGE_EVAL_POSE_KEY, LEDGE_POWER_CHIP_BASE,
                        LEDGE_POWER_NOISE_BASE, LEDGE_VAL_CHIP_BASE,
                        LEDGE_VAL_NOISE_BASE, LEDGE_VAL_POSE_KEY, VAL_CHIP_BASE, VAL_NOISE_BASE, VAL_POSE_KEY)
    return [make_eval_set("wall_avoid_v1", 64, 32, EVAL_POSE_KEY, EVAL_CHIP_BASE, EVAL_NOISE_BASE),
            make_eval_set("wall_avoid_val_v1", 16, 16, VAL_POSE_KEY, VAL_CHIP_BASE, VAL_NOISE_BASE),
            make_eval_set("ledge_v1", 32, 64, LEDGE_EVAL_POSE_KEY, LEDGE_EVAL_CHIP_BASE, LEDGE_EVAL_NOISE_BASE,
                          task=LedgeTask()),
            make_eval_set("ledge_val_v1", 16, 16, LEDGE_VAL_POSE_KEY, LEDGE_VAL_CHIP_BASE, LEDGE_VAL_NOISE_BASE,
                          task=LedgeTask()),
            make_eval_set("bump_v1", 32, 64, BUMP_EVAL_POSE_KEY, BUMP_EVAL_CHIP_BASE, BUMP_EVAL_NOISE_BASE,
                          task=BumpTask()),
            make_eval_set("bump_val_v1", 16, 16, BUMP_VAL_POSE_KEY, BUMP_VAL_CHIP_BASE, BUMP_VAL_NOISE_BASE,
                          task=BumpTask()),
            # eight times the instances of ledge_v1 on the same held-out poses, from an instance range used nowhere else
            make_eval_set("ledge_power_v1", 256, 64, LEDGE_EVAL_POSE_KEY, LEDGE_POWER_CHIP_BASE, LEDGE_POWER_NOISE_BASE,
                          task=LedgeTask())]


def main():
    p = argparse.ArgumentParser(description="Generate the committed evaluation sets.")
    p.add_argument("cmd", choices=["make", "show"])
    a = p.parse_args()
    for es in standard_sets():
        if a.cmd == "make":
            print("wrote", save(es), es.sha256)
        else:
            loaded = load(es.name)
            print(es.name, loaded.n_inst, "x", loaded.n_pose, "sha", loaded.sha256, "regenerated:", loaded.sha256 == es.sha256)


if __name__ == "__main__":
    main()
