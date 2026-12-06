"""The saved circuits in checkpoints/ cover the frozen pipeline of configs/paper.json.

Run directories are not kept in git, so a run that is in the pipeline but not in checkpoints/ could only be had by
training it again. This test fails when that is the case, or when a stored config no longer matches the sweep
definition it belongs to.
"""

import json
import sys
from pathlib import Path

import pytest

from reflexbot.config import RunConfig
from reflexbot.sweep import expand, trains

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import checkpoints  # noqa: E402

PIPELINE = json.loads((ROOT / "configs" / "paper.json").read_text())
SWEEPS = [s["sweep"] for s in PIPELINE["steps"] if "sweep" in s]


def test_pipeline_lists_sweeps():
    assert len(SWEEPS) > 50 and len(set(SWEEPS)) == len(SWEEPS)


@pytest.mark.parametrize("sweep_file", SWEEPS, ids=lambda f: Path(f).stem)
def test_every_run_of_the_pipeline_has_a_saved_circuit(sweep_file, monkeypatch):
    monkeypatch.chdir(ROOT)                       # sweep files and checkpoints/ are addressed relative to the repository root
    sweep = json.loads(Path(sweep_file).read_text())
    name = Path(sweep["out"]).name
    assert (checkpoints.ROOT / f"{name}.json.gz").exists(), f"no bundle for {name}"
    index = checkpoints.read_index(name)["runs"]
    for run in expand(sweep):
        entry = index.get(run["name"])
        assert entry is not None, f"{name}/{run['name']} is not in the bundle"
        assert RunConfig.from_dict(entry["config"]).to_dict() == run["config"].to_dict(), f"{name}/{run['name']}: stored config differs"
        if trains(run["config"]):
            assert "analog" in entry["arrays"], f"{name}/{run['name']}: no parameters stored"
