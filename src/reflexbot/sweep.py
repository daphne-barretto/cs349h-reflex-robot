"""Sweep runner: expand a sweep JSON into runs, execute them in parallel worker
processes (skipping finished ones), and summarize.

Sweep file:
{
  "base": "configs/wall_avoid_base.json",      # RunConfig to start from (optional: defaults)
  "out": "runs/phase2_tier1",
  "seeds": [0, 1, 2],                          # default seeds for every variant
  "common": {"train.steps": 300},              # overrides applied to every run
  "variants": {
    "B_random": {"set": {"task.loss": "barrier"}, "seeds": [0, 1, 2, 3, 4]},
    "hand":     {"set": {"ctrl.init": "turn_away", "train.steps": 0},
                 "grid": {"eval_hw.mismatch_rstd": [0, 0.1, 0.3], "eval_hw.noise_std": [0, 0.05]},
                 "tie":  {"train_hw.mismatch_rstd": "eval_hw.mismatch_rstd"}},
    "ideal_then": {"params_from": "runs/phase3_ideal/trained__s{seed}/params.npz", ...},
    "stage2":     {"params_from": "runs/x/T1{grid}__s{seed}/params.npz", "grid": {...},   # {grid} = this run's grid suffix,
                   "set": {"train.finetune": true}}                                       # {rstd}, {noise}, ... = grid values
  }
}
Run names: <variant>[__<gridkey><value>...]__s<seed> (grid keys shortened: mismatch_rstd -> rstd, noise_std -> noise).
"""

import argparse
import itertools
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .config import RunConfig
from .summary import CONFIG_COLUMNS, aggregate, collect_runs, write_csv, write_md

# Rough per-run cost model (seconds) for --dry-run, from the Oct 24 measurements on a 4-core CPU.
COST = {"compile": 10.0, "step_ode": 0.05, "step_sde": 0.4, "eval_ode": 4.0, "eval_sde": 15.0}


def _ov(k, v):
    return f"{k}={v}"


def expand(sweep: dict):
    """-> list of dict(name, variant, config: RunConfig, out, cell)."""
    base = RunConfig.load(sweep["base"]) if sweep.get("base") else RunConfig()
    common = [_ov(k, v) for k, v in sweep.get("common", {}).items()]
    runs = []
    for vname, spec in sweep["variants"].items():
        seeds = spec.get("seeds", sweep.get("seeds", [0]))
        grid = spec.get("grid", {})
        keys = list(grid)
        for combo in itertools.product(*[grid[k] for k in keys]) if keys else [()]:
            grid_ov = [_ov(k, v) for k, v in zip(keys, combo)]
            tie_ov = [_ov(dst, dict(zip(keys, combo))[src]) for dst, src in spec.get("tie", {}).items()]
            short = {k: k.split(".")[-1].replace("mismatch_rstd", "rstd").replace("noise_std", "noise") for k in keys}
            grid_suffix = "".join(f"__{short[k]}{v}" for k, v in zip(keys, combo))
            for seed in seeds:
                ovs = common + [_ov(k, v) for k, v in spec.get("set", {}).items()] + grid_ov + tie_ov + [f"seed={seed}"]
                name = vname + grid_suffix + f"__s{seed}"
                ovs.append(f"name={name}")
                if "params_from" in spec:   # placeholders: {seed}, {grid} (this run's grid suffix), each grid key's short name
                    ovs.append("params_from=" + spec["params_from"].format(seed=seed, grid=grid_suffix,
                                                                           **{short[k]: v for k, v in zip(keys, combo)}))
                cfg = base.with_overrides(ovs)
                cell = (cfg.task_name, cfg.method, cfg.robot, cfg.train_hw, cfg.eval_hw, cfg.task, cfg.ledge, cfg.bump, cfg.sim,
                        cfg.train.lr, cfg.train.clip, cfg.ctrl.n_hidden, cfg.ctrl.train_bits, cfg.ctrl.clip_params,
                        tuple(cfg.ctrl.w_range), cfg.ctrl.train_tau, tuple(cfg.ctrl.z_range), cfg.mlp, cfg.sampled, cfg.eval.score_points)
                runs.append({"name": name, "variant": vname, "config": cfg,
                             "out": str(Path(sweep["out"]) / name), "cell": cell})
    return runs


def estimate(run) -> float:
    cfg = run["config"]
    if cfg.method.startswith("digital"):
        return 3.0
    sde_train = cfg.train_hw.noise_std > 0
    sde_eval = cfg.eval_hw.noise_std > 0
    steps = 0 if (run.get("restore") or not trains(cfg)) else cfg.train.steps
    return (steps * (COST["step_sde"] if sde_train else COST["step_ode"])
            + (COST["eval_sde"] if sde_eval else COST["eval_ode"]) * (1 if steps == 0 else 2))


def plan_groups(runs, jobs):
    """Group runs by compile cell, then pack cells onto `jobs` workers, longest first."""
    cells = {}
    for r in runs:
        cells.setdefault(r["cell"], []).append(r)
    cell_lists = sorted(cells.values(), key=lambda rs: -sum(map(estimate, rs)))
    workers = [[] for _ in range(max(1, jobs))]
    loads = [0.0] * len(workers)
    for rs in cell_lists:
        i = loads.index(min(loads))
        workers[i].extend(rs)
        loads[i] += COST["compile"] * (1 + sum(1 for r in rs if r["config"].train.steps > 0 and not r["config"].params_from) * 0)
        loads[i] += sum(map(estimate, rs)) + COST["compile"] * 2
    return [w for w in workers if w], loads


def trains(cfg) -> bool:
    """Whether run_experiment takes gradient steps for this config (its own condition, experiment.py)."""
    if cfg.method.startswith("digital") or cfg.train.steps <= 0:
        return False
    if cfg.method == "analog" and cfg.ctrl.train_bits > 0:
        return True
    return not cfg.params_from or cfg.train.finetune


def mark_restorable(todo, log=print):
    """Flag the unfinished runs that were unpacked from a checkpoint bundle (CHECKPOINT marker, scripts/checkpoints.py):
    they are evaluated from their saved parameters instead of being trained (runs without parameters, the digital
    baselines, are simply run), and their headline numbers are checked against the stored ones. The config stored
    in the marker must be the one the sweep file expands to."""
    n = 0
    for r in todo:
        out = Path(r["out"])
        if not (out / "CHECKPOINT").exists():
            continue
        marker = json.loads((out / "CHECKPOINT").read_text())
        saved = RunConfig.from_dict(marker["config"]).to_dict()
        now = r["config"].to_dict()
        if saved != now:
            diff = sorted(k for k in saved if saved[k] != now.get(k))
            raise ValueError(f"{out}: the checkpoint config differs from the sweep definition in {diff}")
        if (out / "params.npz").exists():
            r["restore"] = True
        elif trains(r["config"]):
            raise ValueError(f"{out}: the checkpoint has no parameters for a run that trains")
        r["check"] = True
        n += 1
    return n


def run_sweep(sweep_path, jobs=None, dry_run=False, log=print, restore=False):
    sweep = json.loads(Path(sweep_path).read_text())
    runs = expand(sweep)
    todo = [r for r in runs if not (Path(r["out"]) / "DONE").exists()]
    if restore:
        n = mark_restorable(todo)
        log(f"{n} of {len(todo)} unfinished runs are restored from checkpoints (evaluation only)"
            + (f"; {sum(1 for r in todo if not r.get('check') and trains(r['config']))} are trained" if n < len(todo) else ""))
    jobs = jobs or min(4, os.cpu_count() or 1)
    groups, loads = plan_groups(todo, jobs)
    serial = sum(map(estimate, todo)) + COST["compile"] * 2 * len({r["cell"] for r in todo})
    log(f"{len(runs)} runs ({len(todo)} to do, {len(runs) - len(todo)} done) in {len({r['cell'] for r in todo})} "
        f"compile cells on {len(groups)} workers; estimate ~{serial / 60:.1f} min serial, "
        f"~{max(loads, default=0) / 60:.1f} min wall")
    if dry_run:
        for r in todo:
            log(f"  {r['out']}  (~{estimate(r):.0f} s)")
        return runs
    out_dir = Path(sweep["out"]); out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sweep.json").write_text(json.dumps(sweep, indent=2))
    procs = []
    t0 = time.time()
    with tempfile.TemporaryDirectory() as td:
        for i, grp in enumerate(groups):
            gpath = Path(td) / f"group{i}.json"
            gpath.write_text(json.dumps([{"name": r["name"], "variant": r["variant"], "out": r["out"],
                                          "config": r["config"].to_dict(), "restore": bool(r.get("restore")),
                                          "check": bool(r.get("check"))} for r in grp]))
            logf = open(out_dir / f"worker{i}.log", "w")
            pre = None
            if hasattr(os, "sched_setaffinity"):
                core = (i + int(os.environ.get("REFLEXBOT_CORE_OFFSET", 0))) % (os.cpu_count() or 1)   # offset: share a machine between sweeps
                pre = (lambda c=core: os.sched_setaffinity(0, {c}))
            procs.append((subprocess.Popen([sys.executable, "-m", "reflexbot.experiment", "--group", str(gpath)],
                                           stdout=logf, stderr=subprocess.STDOUT, preexec_fn=pre), logf))
        failed = 0
        for p, logf in procs:
            failed += p.wait() != 0
            logf.close()
    log(f"sweep finished in {(time.time() - t0) / 60:.1f} min; {failed} worker(s) failed"
        + (f" (see {out_dir}/worker*.log)" if failed else ""))
    summarize(out_dir, log=log)
    if failed:
        raise RuntimeError(f"{failed} worker(s) of {sweep_path} failed (see {out_dir}/worker*.log)")
    return runs


SUMMARY_COLUMNS = ["variant", "eval_hw.mismatch_rstd", "eval_hw.noise_std", "n_runs", "failure_rate_mean",
                   "failure_rate_std", "failure_rate_min", "failure_rate_max", "se_cluster_mean",
                   "encounter_success_mean", "encounter_success_std", "encounter_stalled_mean",
                   "encounter_wrong_heading_mean", "mean_speed_mean_mean", "mean_speed_mean_std",
                   "min_clearance_mean_mean", "min_wheel_clearance_mean_mean", "quiet_turn_rate_mean_mean",
                   "quiet_speed_mean_mean", "cruise_fraction_mean_mean", "near_wall_fraction_mean_mean"]


def group_keys(sweep_dir):
    """variant + eval hardware + every grid key used in the sweep (from its sweep.json, if present)."""
    keys = ["variant", "eval_hw.mismatch_rstd", "eval_hw.noise_std"]
    sj = Path(sweep_dir) / "sweep.json"
    if sj.exists():
        for spec in json.loads(sj.read_text()).get("variants", {}).values():
            for k in spec.get("grid", {}):
                if k not in keys and k in CONFIG_COLUMNS:
                    keys.append(k)
    return keys


def summarize(sweep_dir, log=print):
    rows = collect_runs(sweep_dir)
    write_csv(rows, Path(sweep_dir) / "runs.csv")
    keys = group_keys(sweep_dir)
    agg = aggregate(rows, keys)
    write_csv(agg, Path(sweep_dir) / "summary.csv")
    cols = keys + [c for c in SUMMARY_COLUMNS if c not in keys]
    write_md(agg, Path(sweep_dir) / "summary.md", cols, title=f"{Path(sweep_dir).name}: mean over seeds")
    log(f"wrote {sweep_dir}/runs.csv, summary.csv, summary.md ({len(rows)} runs, {len(agg)} groups)")
    return rows, agg


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("sweep"); r.add_argument("--jobs", type=int, default=None)
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--restore", action="store_true",
                   help="evaluate runs unpacked from checkpoints/ from their saved parameters instead of training them")
    s = sub.add_parser("summarize"); s.add_argument("dir")
    a = p.parse_args(argv)
    if a.cmd == "run":
        try:
            run_sweep(a.sweep, a.jobs, a.dry_run, restore=a.restore)
        except RuntimeError as e:          # failed workers: the summary is written, the exit code says so
            print(e)
            sys.exit(1)
    else:
        summarize(a.dir)


if __name__ == "__main__":
    main()
