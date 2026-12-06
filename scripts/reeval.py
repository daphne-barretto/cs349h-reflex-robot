"""Re-evaluate finished runs under changed evaluation settings, without training.

    python scripts/reeval.py --out runs/ledge_val_T --set eval.eval_set=ledge_val_v1 runs/ledge_B2 runs/ledge_E6tau2
    python scripts/reeval.py --out runs/ledge_dt --set sim.dt=0.00625 --variants T1,A1 runs/ledge_B2 runs/ledge_C

Every finished run of the source sweep directories is evaluated again with its
own parameters (params.npz) and its own config plus the --set overrides; no
parameter is changed. The new runs are named <source sweep>__<run> under --out,
so they can be joined with the source runs, and the directory gets the usual
runs.csv / summary.csv. Finished re-evaluations are skipped. Runs trained with
few-bit parameters are left out unless --few-bit is given. Several calls can
write into one --out directory (runs.csv then covers all of them, while
reeval.json records only the last call). The exit code is 1 when a worker
failed.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from reflexbot.config import RunConfig
from reflexbot.sweep import summarize

WITH_PARAMS = ("analog", "mlp", "sampled")


def build_jobs(sources, out_dir, overrides, variants=None, where=None, few_bit=False, skipped=None):
    jobs = []
    for src in map(Path, sources):
        for run in sorted(p for p in src.iterdir() if (p / "DONE").exists() and (p / "config.json").exists()):
            meta = json.loads((run / "metrics.json").read_text())
            variant = meta.get("variant", "")
            if variants and variant not in variants:
                continue
            cfg = RunConfig.load(run / "config.json")
            flat = cfg.to_dict()
            if where and not all(_get(flat, k) == _parse(v) for k, v in where):
                continue
            name = f"{src.name}__{run.name}"
            ov = ["train.steps=0", "train.finetune=false", f"name={name}"] + list(overrides)
            if cfg.ctrl.train_bits > 0:
                if not few_bit:               # params_from would be read as a warm start for few-bit training
                    if skipped is not None:
                        skipped.append(str(run))
                    continue
                ov.append("ctrl.train_bits=0")    # the stored levels, evaluated in the plain circuit as the run itself did
            if cfg.method in WITH_PARAMS:
                ov.append(f"params_from={run / 'params.npz'}")
            new = cfg.with_overrides(ov)
            cell = json.dumps({k: v for k, v in new.to_dict().items() if k not in ("name", "seed", "params_from")}, sort_keys=True, default=str)
            jobs.append({"name": name, "variant": variant, "out": str(Path(out_dir) / name), "config": new.to_dict(), "cell": cell})
    return jobs


def _get(d, dotted):
    for part in dotted.split("."):
        d = d[part]
    return d


def _parse(v):
    try:
        return json.loads(v)
    except Exception:
        return v


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sources", nargs="+", help="finished sweep directories")
    p.add_argument("--out", required=True)
    p.add_argument("--set", action="append", default=[], help="override a.b=value applied to every run (repeatable)")
    p.add_argument("--variants", default=None, help="comma-separated variant names to keep")
    p.add_argument("--where", action="append", default=[], help="keep only runs whose config has a.b=value (repeatable)")
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--few-bit", action="store_true",
                   help="also re-evaluate runs trained with ctrl.train_bits > 0, from their stored parameter levels")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    where = [w.split("=", 1) for w in a.where]
    skipped = []
    jobs = build_jobs(a.sources, a.out, a.set, a.variants.split(",") if a.variants else None, where, a.few_bit, skipped)
    todo = [j for j in jobs if not (Path(j["out"]) / "DONE").exists()]
    print(f"{len(jobs)} re-evaluations ({len(todo)} to do) -> {a.out}")
    if skipped:
        print(f"{len(skipped)} few-bit run(s) not re-evaluated (pass --few-bit to include them), e.g. {skipped[0]}")
    if a.dry_run:
        for j in todo:
            print("  ", j["out"])
        return
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "reeval.json").write_text(json.dumps({"sources": a.sources, "set": a.set, "variants": a.variants, "where": a.where}, indent=2))
    cells = {}
    for j in todo:
        cells.setdefault(j["cell"], []).append(j)
    workers = [[] for _ in range(max(1, a.jobs))]
    for i, group in enumerate(sorted(cells.values(), key=len, reverse=True)):
        min(workers, key=len).extend(group)
    procs = []
    with tempfile.TemporaryDirectory() as td:
        for i, grp in enumerate(w for w in workers if w):
            gpath = Path(td) / f"group{i}.json"
            gpath.write_text(json.dumps([{k: v for k, v in j.items() if k != "cell"} for j in grp]))
            logf = open(out / f"worker{i}.log", "w")
            core = (i + int(os.environ.get("REFLEXBOT_CORE_OFFSET", 0))) % (os.cpu_count() or 1)
            pre = (lambda c=core: os.sched_setaffinity(0, {c})) if hasattr(os, "sched_setaffinity") else None
            procs.append((subprocess.Popen([sys.executable, "-m", "reflexbot.experiment", "--group", str(gpath)],
                                           stdout=logf, stderr=subprocess.STDOUT, preexec_fn=pre), logf))
        failed = 0
        for pr, logf in procs:
            failed += pr.wait() != 0
            logf.close()
    print(f"{failed} worker(s) failed" + (f" (see {out}/worker*.log)" if failed else ""))
    summarize(out)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
