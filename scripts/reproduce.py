"""Regenerate the tables and figures that can be rebuilt from the saved circuits in checkpoints/ -> docs/results/.

    python scripts/reproduce.py                    # from the checkpoints: no training
    python scripts/reproduce.py --retrain          # train every sweep again instead of restoring it
    python scripts/reproduce.py --only reports     # tables and figures from the runs already under runs/
                                                   # (stages: sweeps, reevals, reports; the hand-timer grid and its
                                                   #  selection, scripts/tune_hand.py grid / select, belong to sweeps)
    python scripts/reproduce.py --list             # print the pipeline and exit
    python scripts/reproduce.py --check            # compare the generated files with the committed versions

The pipeline is frozen in configs/paper.json: the package versions, every sweep definition in dependency order,
every re-evaluation (scripts/reeval.py) with its overrides, and every report script with the files it writes.
The older result documents listed in docs/results/manifest.md come from runs that were not kept and are not
regenerated.

Default mode. The trained parameters of every run are kept in checkpoints/ (scripts/checkpoints.py). They are
unpacked into runs/, each run is evaluated again from its own parameters under its own config (no training,
`scripts/sweep.py run --restore`), and its headline numbers are compared with the ones stored in the checkpoint
(tolerance 1e-6; a deviation writes a MISMATCH file in the run directory and makes the sweep step fail; this
includes the hand baselines, whose constants are stored like trained parameters, and the digital baselines, which
have no parameters and are simply run again). A sweep with a training run that has no checkpoint is refused as a
whole (none of its runs is evaluated) unless --train-missing is given. A failed step (a refused sweep, a sweep with
a deviating run, any failing worker) stops the pipeline at that step; --keep-going goes on to the next step. Then
the re-evaluations run, then the report scripts. Runs that deviate are listed by --check.

--retrain trains every sweep from its definition instead (same seeds, same batches); nothing is unpacked.
Finished runs and re-evaluations are skipped in both modes, so an interrupted pipeline continues where it stopped.

--check lists the generated text files (tables, selected sweep definitions, hand-timer grids) that differ from the
committed versions (`git status`); figures are listed separately because their files carry a creation date.
"""

import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import checkpoints  # noqa: E402

from reflexbot.sweep import expand, trains  # noqa: E402

FROZEN = Path("configs/paper.json")
KINDS = ("sweep", "reeval", "run", "report")
STAGES = ("sweeps", "reevals", "reports")      # every step names its stage in configs/paper.json


def kind(step) -> str:
    return next(k for k in KINDS if k in step)


def describe(step) -> str:
    k = kind(step)
    if k == "sweep":
        return f"sweep   {step['sweep']}"
    if k == "reeval":
        r = step["reeval"]
        extra = ((f" variants {r['variants']}" if r.get("variants") else "") + (f" where {','.join(r['where'])}" if r.get("where") else "")
                 + (" (with few-bit runs)" if r.get("few_bit") else ""))
        return f"reeval  {r['out']} <- {' '.join(Path(s).name for s in r['sources'])} [{' '.join(r['set'])}]{extra}"
    return f"{k:7s} {' '.join(step[k][1:])}"


def check_environment(env, log=print) -> int:
    bad = 0
    if not sys.version.startswith(env["python"]):
        log(f"  python {sys.version.split()[0]} (frozen: {env['python']})"); bad += 1
    for pkg, want in env["packages"].items():
        try:
            have = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            have = "missing"
        if have != want:
            log(f"  {pkg} {have} (frozen: {want})"); bad += 1
    log("environment matches the frozen versions" if not bad else f"{bad} package version(s) differ from the frozen ones: numbers can differ in the last digits")
    return bad


def call(cmd, log=print) -> bool:
    log("$ " + " ".join(cmd))
    return subprocess.run(cmd).returncode == 0


def missing_checkpoints(sweep_file):
    """Unfinished runs of a sweep that would need training and have no unpacked checkpoint."""
    out = []
    for r in expand(json.loads(Path(sweep_file).read_text())):
        d = Path(r["out"])
        if not (d / "DONE").exists() and trains(r["config"]) and not ((d / "CHECKPOINT").exists() and (d / "params.npz").exists()):
            out.append(str(d))
    return out


def run_step(step, a, log=print) -> bool:
    k = kind(step)
    if k == "sweep":
        f = step["sweep"]
        if not Path(f).exists():
            log(f"missing sweep definition {f}"); return False
        if not a.retrain and not a.train_missing:
            miss = missing_checkpoints(f)
            if miss:
                log(f"{f}: {len(miss)} run(s) have no checkpoint and would be trained (pass --train-missing or --retrain): "
                    + ", ".join(miss[:4]) + (" ..." if len(miss) > 4 else ""))
                return False
        return call([sys.executable, "scripts/sweep.py", "run", f, "--jobs", str(a.jobs)] + ([] if a.retrain else ["--restore"]), log)
    if k == "reeval":
        r = step["reeval"]
        cmd = [sys.executable, "scripts/reeval.py", "--out", r["out"], "--jobs", str(a.jobs)]
        for s in r["set"]:
            cmd += ["--set", s]
        if r.get("variants"):
            cmd += ["--variants", r["variants"]]
        for w in r.get("where", []):
            cmd += ["--where", w]
        if r.get("few_bit"):
            cmd += ["--few-bit"]
        return call(cmd + r["sources"], log)
    return call([sys.executable] + step[k][1:], log)


def mismatches():
    return sorted(str(p.parent) for p in Path("runs").glob("*/*/MISMATCH"))


def check(cfg, log=print) -> int:
    """Generated files that differ from the committed versions."""
    writes = sorted({w for s in cfg["steps"] for w in s.get("writes", []) if not w.startswith("runs/")})
    absent = [w for w in writes if not Path(w).exists()]
    tracked = set(subprocess.run(["git", "ls-files", "--"] + writes, capture_output=True, text=True).stdout.split())
    untracked = [w for w in writes if Path(w).is_file() and w not in tracked]
    out = subprocess.run(["git", "status", "--porcelain", "--"] + writes, capture_output=True, text=True).stdout.splitlines()
    text = [l for l in out if l[3:].endswith((".md", ".tex", ".json", ".csv"))]
    figs = [l for l in out if l not in text]
    log(f"{len(writes)} generated paths checked against the committed versions")
    if absent:
        log(f"{len(absent)} path(s) have not been generated: " + ", ".join(absent))
    if untracked:
        log(f"{len(untracked)} generated file(s) have no committed version to compare with: " + ", ".join(untracked))
    log("tables, selected sweep definitions and hand-timer grids: " + ("identical" if not (text or absent) else f"{len(text)} differ, {len(absent)} missing"))
    for l in text:
        log("  " + l)
    if figs:
        log(f"figures: {len(figs)} files differ (their files carry a creation date; compare by eye)")
        for l in figs:
            log("  " + l)
    bad = mismatches()
    if bad:
        log(f"{len(bad)} restored run(s) deviate from the numbers stored with their checkpoints:")
        for b in bad:
            log("  " + b)
    return len(text) + len(bad) + len(absent)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--retrain", action="store_true", help="train every sweep from its definition instead of restoring checkpoints")
    p.add_argument("--train-missing", action="store_true", help="in the default mode, train runs that have no checkpoint")
    p.add_argument("--only", choices=STAGES, action="append", help="run only this stage of the pipeline (repeatable)")
    p.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--list", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--keep-going", action="store_true", help="continue past a failing step")
    a = p.parse_args(argv)
    cfg = json.loads(FROZEN.read_text())
    steps = [s for s in cfg["steps"] if not a.only or s["stage"] in a.only]
    if a.list:
        for i, s in enumerate(steps):
            print(f"{i + 1:3d}  {describe(s)}")
        return 0
    if a.check:
        return 1 if check(cfg) else 0
    check_environment(cfg["environment"])
    if not a.retrain and any(kind(s) == "sweep" for s in steps):
        checkpoints.unpack([])
    t0, failed = time.time(), []
    for i, s in enumerate(steps):
        print(f"[{i + 1}/{len(steps)}] {describe(s)}", flush=True)
        if not run_step(s, a):
            failed.append(describe(s))
            if not a.keep_going:
                break
    print(f"pipeline finished in {(time.time() - t0) / 3600:.2f} h; {len(failed)} step(s) failed")
    for f in failed:
        print("  FAILED " + f)
    return 1 if (failed or check(cfg)) else 0


if __name__ == "__main__":
    sys.exit(main())
