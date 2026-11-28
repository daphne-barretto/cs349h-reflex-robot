"""Pack the trained parameters of finished runs into small bundles under checkpoints/, and unpack them again.

    python scripts/checkpoints.py pack [runs/<sweep> ...]      # default: every directory under runs/
    python scripts/checkpoints.py unpack [<sweep> ...]         # default: every bundle
    python scripts/checkpoints.py list

The run directories under runs/ are large and are not kept in git. A bundle keeps what cannot be recomputed without
training: for every finished run its parameter arrays (params.npz), its config (config.json) and the headline numbers
of its metrics.json (for checking a later re-evaluation). `unpack` writes runs/<sweep>/<run>/params.npz and
config.json plus a CHECKPOINT marker; scripts/reproduce.py then re-evaluates each run from its own parameters, which
restores metrics.json, eval_rollouts.npz and the DONE marker without training.

Directories written by scripts/reeval.py (evaluation-only copies of other runs) are not packed: they are regenerated
from their sources.
"""

import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("checkpoints")
HEAD = ("encounter_success", "failure_rate", "collision_rate", "n_failed", "encounter_stalled", "quiet_speed_mean")


def is_reeval(sweep: Path) -> bool:
    return (sweep / "reeval.json").exists() or not (sweep / "sweep.json").exists()


def headline(metrics: dict) -> dict:
    out = {"variant": metrics.get("variant", "")}
    for stage in ("initial", "trained"):
        r = (metrics.get("results") or {}).get(stage)
        if isinstance(r, dict):
            out[stage] = {k: r[k] for k in HEAD if k in r}
    return out


def pack(sweeps):
    """Add the finished runs of each sweep directory to its bundle. Runs already in the bundle and not finished under
    runs/ at the moment are kept, so packing a partly regenerated sweep never drops a run; a run whose restore
    deviated from its stored numbers (MISMATCH marker) is not packed."""
    ROOT.mkdir(exist_ok=True)
    n_runs = 0
    for sweep in map(Path, sweeps):
        if not sweep.is_dir() or is_reeval(sweep):
            continue
        arrays, index = {}, {}
        if (ROOT / f"{sweep.name}.json.gz").exists():
            index = read_index(sweep.name)["runs"]
            if (ROOT / f"{sweep.name}.npz").exists():
                old = np.load(ROOT / f"{sweep.name}.npz", allow_pickle=False)
                arrays = {k: old[k] for k in old.files}
        for run in sorted(p for p in sweep.iterdir() if (p / "DONE").exists() and (p / "config.json").exists()):
            if (run / "MISMATCH").exists():
                print(f"not packed (restore deviated from its checkpoint): {run}")
                continue
            entry = {"config": json.loads((run / "config.json").read_text()),
                     "metrics": headline(json.loads((run / "metrics.json").read_text())), "arrays": []}
            for k in [k for k in arrays if k.startswith(f"{run.name}::")]:
                del arrays[k]
            if (run / "params.npz").exists():
                d = np.load(run / "params.npz", allow_pickle=True)
                for k in d.files:
                    a = d[k]
                    arrays[f"{run.name}::{k}"] = a.astype(str) if a.dtype == object else a
                    entry["arrays"].append(k)
            index[run.name] = entry
        if not index:
            continue
        np.savez_compressed(ROOT / f"{sweep.name}.npz", **{k: arrays[k] for k in sorted(arrays)})
        text = json.dumps({"sweep": json.loads((sweep / "sweep.json").read_text()), "runs": index}, sort_keys=True)
        with open(ROOT / f"{sweep.name}.json.gz", "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9, mtime=0, filename="") as fh:
            fh.write(text.encode())          # mtime 0: the same runs always give the same bytes
        n_runs += len(index)
        print(f"packed {sweep.name}: {len(index)} runs")
    print(f"{n_runs} runs in {ROOT}/")


def bundles():
    return sorted(p.name[:-len(".json.gz")] for p in ROOT.glob("*.json.gz"))


def read_index(name):
    with gzip.open(ROOT / f"{name}.json.gz", "rt") as fh:
        return json.load(fh)


def unpack(names):
    """Write params.npz, config.json and a CHECKPOINT marker (the stored config and headline numbers) for every run of
    the bundles that is not finished under runs/. A finished run is left untouched."""
    names = list(names) or bundles()
    for name in names:
        meta = read_index(name)
        arrays = np.load(ROOT / f"{name}.npz", allow_pickle=False) if (ROOT / f"{name}.npz").exists() else None
        sweep = Path("runs") / name
        sweep.mkdir(parents=True, exist_ok=True)
        if not (sweep / "sweep.json").exists():
            (sweep / "sweep.json").write_text(json.dumps(meta["sweep"], indent=2))
        n = 0
        for run, entry in meta["runs"].items():
            out = sweep / run
            if (out / "DONE").exists():
                continue
            out.mkdir(exist_ok=True)
            (out / "config.json").write_text(json.dumps(entry["config"], indent=2))
            if entry["arrays"]:
                np.savez(out / "params.npz", **{k: arrays[f"{run}::{k}"] for k in entry["arrays"]})
            (out / "CHECKPOINT").write_text(json.dumps({"config": entry["config"], "metrics": entry["metrics"]}))
            n += 1
        print(f"unpacked {name}: {n} of {len(meta['runs'])} runs (the others are finished under runs/)")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv.pop(0) if argv else "list"
    if cmd == "pack":
        pack(argv or sorted(str(p) for p in Path("runs").iterdir() if p.is_dir()))
    elif cmd == "unpack":
        unpack(argv)
    elif cmd == "list":
        for name in bundles():
            print(name, len(read_index(name)["runs"]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
