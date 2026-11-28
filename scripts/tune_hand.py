"""Tune the hand analog timer per mismatch level on the validation sets -> docs/results/hand_tuning.md.

    python scripts/tune_hand.py grid [ledge|bump ...]     # evaluate the grid on the 16 x 16 validation set of each task
    python scripts/tune_hand.py select                    # pick one setting per task and level, write the held-out sweeps
    python scripts/tune_hand.py report                    # held-out results of the tuned timers with paired intervals

The fixed hand timer of the paper (B1) was chosen once from twelve settings on ideal hardware and 5 % mismatch. Here
its constants are searched separately at 5, 10, 20 and 30 % mismatch on the same validation sets the trained circuits
use for seed selection: latch self-coupling w_hh, latch input gain G, reversal gains A (right motor) and B (left
motor), stop gain g0 and a bias z_h on the latch cell: 8 x 2 x 3 x 6 x 2 x 3 = 1728 settings per level, against five
seeds for a trained circuit, so the selection budget favours the hand timer. (A first grid of 648 settings had its
optimum at the lowest w_hh and B, and a second of 1152 at the lowest B again; the grid was extended downward twice,
to w_hh 0.3 and to B 0, so that the selected setting is not cut off by the grid.)

Selection rule per level (the trained circuits' rule): highest validation success rounded to the nearest 0.005,
then the lower validation fall or crash rate, then the setting closest to the fixed design. The selected settings are
written as sweep files (configs/sweeps/<task>_Ht.json) and evaluated once on the held-out sets by scripts/sweep.py.
"""

import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

GRID = {"w_hh": (0.3, 0.45, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95), "G": (4.0, 8.0), "A": (3.0, 5.0, 7.0), "B": (0.0, 0.2, 0.4, 0.8, 1.3, 2.0),
        "g0": (6.0, 10.0), "z_h": (-0.5, 0.0, 0.5)}
LEVELS = (0.05, 0.1, 0.2, 0.3)
FIXED = {"ledge": {"w_hh": 0.8, "G": 8.0, "A": 5.0, "B": 1.3, "g0": 10.0, "z_h": 0.0},
         "bump": {"w_hh": 0.85, "G": 8.0, "A": 5.0, "B": 1.3, "g0": 10.0, "z_h": 0.0}}
TASK = {"ledge": {"sweep": "configs/sweeps/ledge_C.json", "val": "ledge_val_v1", "test": "ledge_v1", "bad": "falls"},
        "bump": {"sweep": "configs/sweeps/bump_H.json", "val": "bump_val_v1", "test": "bump_v1", "bad": "crashes"}}
OUT = Path("docs/results/hand_tuning.md")
GRID_DIR = Path("runs/_hand_grid")
tag = lambda m: f"m{int(round(100 * m))}"


def base_cfg(task, mismatch, eval_set):
    from reflexbot.config import RunConfig
    sw = json.loads(Path(TASK[task]["sweep"]).read_text())
    ov = [f"{k}={v}" for k, v in sw["common"].items()]
    ov += ["ctrl.init=hand", "hand.kind=a1", "ctrl.n_hidden=1", "train.steps=0", f"train_hw.mismatch_rstd={mismatch}",
           f"eval_hw.mismatch_rstd={mismatch}", "train_hw.noise_std=0.0", "eval_hw.noise_std=0.0", f"eval.eval_set={eval_set}"]
    return (RunConfig.load(sw["base"]) if sw.get("base") else RunConfig()).with_overrides(ov)


def grid(tasks):
    import jax.numpy as jnp
    from dataclasses import replace
    from reflexbot.controller import with_params
    from reflexbot.evalset import load as load_set
    from reflexbot.methods import arena_robot, build_analog, hand_params_ledge, make_eval_fn, sens_names
    from reflexbot.summary import summarize_run
    GRID_DIR.mkdir(parents=True, exist_ok=True)
    keys = list(GRID)
    for task in tasks:
        for m in LEVELS:
            out = GRID_DIR / f"{task}_{tag(m)}.csv"
            if out.exists():
                continue
            cfg = base_cfg(task, m, TASK[task]["val"])
            arena, robot = arena_robot(cfg)
            es = load_set(cfg.eval.eval_set)
            starts, chips, noises = (jnp.asarray(a) for a in es.flatten())
            ctrl = build_analog(cfg, cfg.eval_hw)
            ev = make_eval_fn(ctrl, cfg, arena, robot)
            rows = []
            for combo in itertools.product(*[GRID[k] for k in keys]):
                h = replace(cfg.hand, **dict(zip(keys, combo)))
                p = hand_params_ledge(ctrl.param_names, h, sens_names(cfg))
                metrics, _ = ev(with_params(ctrl.model, p), starts, chips, noises)
                metrics = {k: np.asarray(v).reshape(es.n_inst, es.n_pose) for k, v in metrics.items()}
                r = summarize_run(metrics, es.n_inst * es.n_pose, "fell")
                rows.append(dict(zip(keys, combo), success=r["encounter_success"], bad=r["failure_rate"], stalled=r["encounter_stalled"],
                                 wrong_heading=r["encounter_wrong_heading"], quiet_speed=r["quiet_speed_mean"]))
            with open(out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            print(f"{task} {m:.0%}: {len(rows)} settings -> {out}", flush=True)
    print("GRID DONE", flush=True)


def read_grid(task, m):
    p = GRID_DIR / f"{task}_{tag(m)}.csv"
    if not p.exists():
        return []
    rows = []
    for r in csv.DictReader(open(p)):
        rows.append({k: (float(v) if v not in ("", "nan") else float("nan")) for k, v in r.items()})
    return rows


def rank_key(task):
    fx = FIXED[task]
    def key(r):
        s = 0.0 if np.isnan(r["success"]) else r["success"]
        dist = sum(abs(r[k] - fx[k]) / (max(GRID[k]) - min(GRID[k])) for k in GRID)
        return (-round(s / 0.005), r["bad"], dist)
    return key


def select():
    for task in TASK:
        variants = {}
        for m in LEVELS:
            rows = read_grid(task, m)
            if not rows:
                continue
            best = sorted(rows, key=rank_key(task))[0]
            variants[f"A1t_{tag(m)}"] = {"set": {"ctrl.init": "hand", "hand.kind": "a1", "ctrl.n_hidden": 1, "train.steps": 0,
                                                 **{f"hand.{k}": best[k] for k in GRID},
                                                 "train_hw.mismatch_rstd": m, "eval_hw.mismatch_rstd": m,
                                                 "train_hw.noise_std": 0.0, "eval_hw.noise_std": 0.0}, "seeds": [0]}
        if not variants:
            continue
        sw = json.loads(Path(TASK[task]["sweep"]).read_text())
        new = {"base": sw.get("base"), "out": f"runs/{task}_Ht", "seeds": [0],
               "common": {**sw["common"], "eval.eval_set": TASK[task]["test"]}, "variants": variants}
        Path(f"configs/sweeps/{task}_Ht.json").write_text(json.dumps(new, indent=2))
        print(f"wrote configs/sweeps/{task}_Ht.json ({len(variants)} levels)")


def report():
    sys.path.insert(0, str(Path(__file__).parent))
    import final_items as fi
    md = ["# The hand analog timer tuned per mismatch level", "",
          "Generated by `scripts/tune_hand.py` (docstring: grid, selection rule, budget). Validation sets `ledge_val_v1` and `bump_val_v1` "
          "(16 instances × 16 poses) for the search; held-out sets (32 × 64) for every number in the result tables.", ""]
    for task in TASK:
        bad = TASK[task]["bad"]
        md += [f"## {task.capitalize()} escape", "", "### Selected settings", "",
               f"| mismatch | settings searched | w_hh | G | A | B | g0 | z_h | validation success | validation {bad} % | fixed design on validation: success / {bad} % |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        any_grid = False
        for m in LEVELS:
            rows = read_grid(task, m)
            if not rows:
                md.append(f"| {m:.0%} | not run | | | | | | | | | |")
                continue
            any_grid = True
            best = sorted(rows, key=rank_key(task))[0]
            fx = [r for r in rows if all(abs(r[k] - FIXED[task][k]) < 1e-9 for k in GRID)]
            fxt = f"{fx[0]['success']:.2f} / {100 * fx[0]['bad']:.1f}" if fx else "not in the grid"
            md.append(f"| {m:.0%} | {len(rows)} | " + " | ".join(f"{best[k]:g}" for k in GRID)
                      + f" | {best['success']:.2f} | {100 * best['bad']:.1f} | {fxt} |")
        md.append("")
        if not any_grid:
            continue
        # held-out
        hsw = "runs/ledge_C" if task == "ledge" else "runs/bump_H"
        md += ["### Held-out results", "",
               f"Δ columns: controller minus the *tuned* hand timer on identical (instance, pose) cells, 95 % paired cluster bootstrap interval "
               f"(pooled over the seeds of a trained arm).", "",
               f"| mismatch | controller | seeds | success per seed | {bad} % per seed | Δ {bad} vs tuned timer, points (95 % CI) | Δ recovery vs tuned timer (95 % CI) |",
               "|---|---|---|---|---|---|---|"]
        for m in LEVELS:
            w = {"eval_hw.mismatch_rstd": m}
            tuned = fi.first(fi.find(f"runs/{task}_Ht", f"A1t_{tag(m)}"))
            fixed = fi.first(fi.find(hsw, "A1", {**w, "eval_hw.noise_std": 0.0} if task == "ledge" else w))
            if tuned is None:
                md.append(f"| {m:.0%} | tuned hand timer | not run | | | | |")
                continue
            rt = fi.res(tuned)
            md.append(f"| {m:.0%} | tuned hand timer | 1 | {fi.val(rt['encounter_success']):.2f} | {100 * fi.val(rt['failure_rate']):.1f} | reference | reference |")
            arms = [("fixed hand timer (B1)", [(0, fixed)] if fixed else [])]
            if task == "ledge":
                t1 = fi.find("runs/ledge_B2", "T1") if abs(m - 0.05) < 1e-9 else fi.find("runs/ledge_C2", "T1", {**w, "eval_hw.noise_std": 0.0})
                arms += [("three cells, random start in cell (T1)", t1)]
                if m > 0.05:
                    arms += [("three cells, 5 % circuit adapted in cell (T1)", fi.find("runs/ledge_E6rc4", f"T1_w_{tag(m)}"))]
            else:
                t1 = fi.find("runs/bump_B2", "T1") if abs(m - 0.05) < 1e-9 else fi.find("runs/bump_C2", f"T1_{tag(m)}")
                arms += [("three cells, random start in cell (T1)", t1)]
                if m > 0.05:
                    arms += [("three cells, 5 % circuit adapted in cell (T1)", fi.find("runs/bump_Cw", f"T1_w_{tag(m)}"))]
            for lab, runs in arms:
                if not runs:
                    md.append(f"| {m:.0%} | {lab} | not run | | | | |")
                    continue
                R = [fi.res(r) for _, r in runs]
                (df, cf), (dr, cr), _, _ = fi.paired_pooled(runs, tuned)
                md.append(f"| {m:.0%} | {lab} | {len(runs)} | {fi.seeds_txt([r['encounter_success'] for r in R])} | "
                          f"{fi.seeds_txt([r['failure_rate'] for r in R], 1, 100)} | {df:+.1f} ({cf[0]:+.1f} to {cf[1]:+.1f}) | {dr:+.2f} ({cr[0]:+.2f} to {cr[1]:+.2f}) |")
        md.append("")
        md += ["### Ten best settings per level on the validation set", ""]
        for m in LEVELS:
            rows = read_grid(task, m)
            if not rows:
                continue
            md += [f"{m:.0%} mismatch:", "", "| w_hh | G | A | B | g0 | z_h | success | " + bad + " % | stalled |", "|---|---|---|---|---|---|---|---|---|"]
            for r in sorted(rows, key=rank_key(task))[:10]:
                md.append("| " + " | ".join(f"{r[k]:g}" for k in GRID) + f" | {r['success']:.2f} | {100 * r['bad']:.1f} | {r['stalled']:.2f} |")
            md.append("")
    OUT.write_text("\n".join(md) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "grid":
        grid(sys.argv[2:] or list(TASK))
    elif cmd == "select":
        select()
    else:
        report()
