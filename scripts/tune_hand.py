"""Tune the hand analog timer per mismatch level on the validation sets -> docs/results/hand_tuning.md.

    python scripts/tune_hand.py grid [ledge|bump ...]     # evaluate the grid on the 16 x 16 validation set of each task
                                                          # (docs/results/hand_grid/; a finished grid is not recomputed)
    python scripts/tune_hand.py select                    # pick one setting per task and level, write the held-out sweeps
    python scripts/tune_hand.py report                    # held-out results of the tuned timers with paired intervals

The fixed hand timer of the paper (B1) was chosen once from twelve settings on ideal hardware and 5 % mismatch. Here
its constants are searched separately at 5, 10, 20 and 30 % mismatch on the same validation sets the trained circuits
use for seed selection: latch self-coupling w_hh, latch input gain G, reversal gains A (right motor) and B (left
motor), stop gain g0 and a bias z_h on the latch cell: 8 x 2 x 2 x 6 x 2 x 3 = 1152 settings per level, against five
seeds for a trained circuit, so the selection budget favours the hand timer.

Bounds of the grid. A = 5 is the largest reversal gain the circuit can hold: recurrent couplings are clipped to
+-5 (ctrl.w_range), so a larger A is the same circuit (an earlier grid listed A = 7, whose rows were identical to
A = 5 and were removed). B = 0 is the lower bound of a reversal gain: the left wheel then only stops while the right
wheel reverses. The grid was extended downward twice before any held-out evaluation, to w_hh 0.3 and to B 0, because
the best setting sat on the lowest w_hh and then on the lowest B; the selected settings still have B = 0 at most
levels, which is that bound, and A = 3 (the lowest A) at 30 % on the bump task.

Selection rule per level (the trained circuits' rule): highest validation success rounded to the nearest 0.005,
then the lower validation fall or crash rate, then the setting closest to the fixed design. A second selection asks
whether one setting serves every level: the setting with the highest worst-level validation success (rounded to
0.005), then the lowest worst-level fall or crash rate, then the highest mean validation success, then the closest to
the fixed design. Both selections use the validation sets only. The selected settings are written as sweep files
(configs/sweeps/<task>_Ht.json: A1t_m<level> per level, A1u_m<level> the single setting) and evaluated once on the
held-out sets by scripts/sweep.py.
"""

import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

GRID = {"w_hh": (0.3, 0.45, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95), "G": (4.0, 8.0), "A": (3.0, 5.0), "B": (0.0, 0.2, 0.4, 0.8, 1.3, 2.0),
        "g0": (6.0, 10.0), "z_h": (-0.5, 0.0, 0.5)}
LEVELS = (0.05, 0.1, 0.2, 0.3)
FIXED = {"ledge": {"w_hh": 0.8, "G": 8.0, "A": 5.0, "B": 1.3, "g0": 10.0, "z_h": 0.0},
         "bump": {"w_hh": 0.85, "G": 8.0, "A": 5.0, "B": 1.3, "g0": 10.0, "z_h": 0.0}}
TASK = {"ledge": {"sweep": "configs/sweeps/ledge_C.json", "val": "ledge_val_v1", "test": "ledge_v1", "bad": "falls"},
        "bump": {"sweep": "configs/sweeps/bump_H.json", "val": "bump_val_v1", "test": "bump_v1", "bad": "crashes"}}
OUT = Path("docs/results/hand_tuning.md")
GRID_DIR = Path("docs/results/hand_grid")      # the validation grids are kept with the results (small, and the basis of the selection)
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
            cfg = base_cfg(task, m, TASK[task]["val"])
            if out.exists() and fingerprint_ok(out, cfg):
                continue
            arena, robot = arena_robot(cfg)
            es = load_set(cfg.eval.eval_set)
            starts, chips, noises = (jnp.asarray(a) for a in es.flatten())
            ctrl = build_analog(cfg, cfg.eval_hw)
            ev = make_eval_fn(ctrl, cfg, arena, robot)
            rows = []
            for combo in itertools.product(*[GRID[k] for k in keys]):
                h = replace(cfg.hand, **dict(zip(keys, combo)))
                p = hand_params_ledge(ctrl.param_names, h, sens_names(cfg))
                if not np.allclose(np.asarray(ctrl.clip(jnp.asarray(p, dtype=float))), p):
                    raise ValueError(f"setting {dict(zip(keys, combo))} is outside the circuit's parameter range (it would run clipped)")
                metrics, _ = ev(with_params(ctrl.model, p), starts, chips, noises)
                metrics = {k: np.asarray(v).reshape(es.n_inst, es.n_pose) for k, v in metrics.items()}
                r = summarize_run(metrics, es.n_inst * es.n_pose, "fell")
                rows.append(dict(zip(keys, combo), success=r["encounter_success"], bad=r["failure_rate"], stalled=r["encounter_stalled"],
                                 wrong_heading=r["encounter_wrong_heading"], quiet_speed=r["quiet_speed_mean"]))
            with open(out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            out.with_suffix(".json").write_text(json.dumps(fingerprint(cfg)))
            print(f"{task} {m:.0%}: {len(rows)} settings -> {out}", flush=True)
    print("GRID DONE", flush=True)


def fingerprint(cfg):
    """What a grid file depends on: the grid itself and the run config of its level (task, robot, hardware, set)."""
    return {"grid": {k: list(v) for k, v in GRID.items()}, "config_hash": cfg.config_hash}


def fingerprint_ok(csv_path, cfg):
    side = csv_path.with_suffix(".json")
    return side.exists() and json.loads(side.read_text()) == fingerprint(cfg)


_GRID_CACHE = {}


def read_grid(task, m):
    """Rows of a finished grid file; a file written for another grid or config is not used."""
    if (task, m) in _GRID_CACHE:
        return _GRID_CACHE[(task, m)]
    p = GRID_DIR / f"{task}_{tag(m)}.csv"
    if not p.exists() or not fingerprint_ok(p, base_cfg(task, m, TASK[task]["val"])):
        return []
    rows = []
    for r in csv.DictReader(open(p)):
        rows.append({k: (float(v) if v not in ("", "nan") else float("nan")) for k, v in r.items()})
    _GRID_CACHE[(task, m)] = rows
    return rows


def rank_key(task):
    fx = FIXED[task]
    def key(r):
        s = 0.0 if np.isnan(r["success"]) else r["success"]
        dist = sum(abs(r[k] - fx[k]) / (max(GRID[k]) - min(GRID[k])) for k in GRID)
        return (-round(s / 0.005), r["bad"], dist)
    return key


def single_setting(task):
    """One setting for every level: (setting, [validation row per level]) or (None, []) while a grid is missing."""
    grids = [read_grid(task, m) for m in LEVELS]
    if not all(grids):
        return None, []
    fx = FIXED[task]
    best = None
    for rows in zip(*grids):
        assert all(abs(r[k] - rows[0][k]) < 1e-9 for r in rows for k in GRID)
        succ = [0.0 if np.isnan(r["success"]) else r["success"] for r in rows]
        dist = sum(abs(rows[0][k] - fx[k]) / (max(GRID[k]) - min(GRID[k])) for k in GRID)
        key = (-round(min(succ) / 0.005), max(r["bad"] for r in rows), -float(np.mean(succ)), dist)
        if best is None or key < best[0]:
            best = (key, rows)
    return {k: best[1][0][k] for k in GRID}, list(best[1])


def select():
    for task in TASK:
        variants = {}
        hand_run = lambda setting, m: {"set": {"ctrl.init": "hand", "hand.kind": "a1", "ctrl.n_hidden": 1, "train.steps": 0,
                                               **{f"hand.{k}": setting[k] for k in GRID},
                                               "train_hw.mismatch_rstd": m, "eval_hw.mismatch_rstd": m,
                                               "train_hw.noise_std": 0.0, "eval_hw.noise_std": 0.0}, "seeds": [0]}
        for m in LEVELS:
            rows = read_grid(task, m)
            if not rows:
                continue
            variants[f"A1t_{tag(m)}"] = hand_run(sorted(rows, key=rank_key(task))[0], m)
        one, _ = single_setting(task)
        if one is not None:
            for m in LEVELS:
                variants[f"A1u_{tag(m)}"] = hand_run(one, m)
        if not variants:
            continue
        sw = json.loads(Path(TASK[task]["sweep"]).read_text())
        new = {"base": sw.get("base"), "out": f"runs/{task}_Ht", "seeds": [0],
               "common": {**sw["common"], "eval.eval_set": TASK[task]["test"]}, "variants": variants}
        Path(f"configs/sweeps/{task}_Ht.json").write_text(json.dumps(new, indent=2))
        print(f"wrote configs/sweeps/{task}_Ht.json ({len(variants)} variants)")


def verdict(cf, cr):
    """The trained circuit against the timer from the two paired intervals (falls or crashes cf, recovery cr)."""
    better = cr[0] > 0 or cf[1] < 0          # recovers more, or falls less, with an interval that excludes 0
    worse = cr[1] < 0 or cf[0] > 0
    return "mixed" if better and worse else "beats" if better else "loses" if worse else "matches"


METHOD = ("Δ = circuit minus timer on the same held-out (instance, pose) cells, with the 95 % interval of a two-way cluster bootstrap that "
          "resamples instances and poses together ({n} draws, one fixed generator per comparison). Fails are counted over all 2048 "
          "rollouts; recovery is the success of each controller over its own judged first encounters (the convention of `final_items.md`), "
          "not restricted to the cells judged for both.")


def summary_lines(summary, n_boot):
    """Top-of-file summary: the validation-selected three-cell circuit against the timer tuned for that level, and
    against the timer with one setting for every level."""
    head = ["| task | mismatch | trained circuit | success: circuit / timer | fails %: circuit / timer | Δ recovery (95 % CI) | Δ fails, points (95 % CI) | circuit vs timer |",
            "|---|---|---|---|---|---|---|---|"]
    out = ["## Summary: validation-selected trained circuit against the re-tuned timer", "",
           "Held-out sets, both controllers selected on the validation set: the three-cell circuit's seed by the rule of "
           "`scripts/val_select.py`, the timer's constants by the grid search below. " + METHOD.format(n=n_boot) + " *beats*: the circuit "
           "recovers more or fails less with an interval that excludes 0 "
           "and is worse on neither; *loses*: the reverse; *matches*: neither interval excludes 0; *mixed*: better on one, worse on the other. "
           "(Fails = falls on the ledge, crashes on the bump task.)", "",
           "The grid search gives two timers, both selected on the validation sets only: one tuned for each mismatch level, and one setting "
           "for every level (constants under \"Selected settings\"). The first table compares the circuit with the timer tuned for that "
           "level, the second with the one-setting timer.", ""]
    for which, title in ((0, "Against the timer tuned for that level:"), (1, "Against the timer with one setting for every level:")):
        out += [title, ""] + head
        tally = {}
        for task, m, lab, per_timer in summary:
            arm = "adapted from the 5 % circuit" if "adapted" in lab else "random start in the cell"
            seed = lab.rsplit("seed", 1)[1].strip() if lab.rstrip()[-1].isdigit() else ""
            v = per_timer[which] if per_timer is not None else None
            if v is None:
                out.append(f"| {task} | {m:.0%} | {arm} | not run | | | | not part of the reported results |")
                continue
            s, f, ts, tf, df, cf, dr, cr = v
            vd = verdict(cf, cr)
            tally.setdefault((task, vd), []).append(f"{m:.0%} ({'adapted' if 'adapted' in lab else 'random start'})")
            out.append(f"| {task} | {m:.0%} | {arm}, seed {seed} | {s:.2f} / {ts:.2f} | {f:.1f} / {tf:.1f} | {dr:+.2f} ({cr[0]:+.2f} to {cr[1]:+.2f}) | "
                       f"{df:+.2f} ({cf[0]:+.2f} to {cf[1]:+.2f}) | **{vd}** |")
        out.append("")
        for task in TASK:
            parts = [f"{vd} at " + ", ".join(v) for (t, vd), v in tally.items() if t == task]
            if parts:
                out.append(f"{task.capitalize()} escape: the validation-selected circuit " + "; ".join(parts) + ".")
        out.append("")
    return out


def held_out(task, variant, setting):
    """The held-out run of a selected setting, or None when it is missing or was run for other constants."""
    sys.path.insert(0, str(Path(__file__).parent))
    import final_items as fi
    run = fi.first(fi.find(f"runs/{task}_Ht", variant))
    if run is None or setting is None:
        return None
    hand = json.loads((Path(run) / "config.json").read_text())["hand"]
    if any(abs(float(hand[k]) - float(setting[k])) > 1e-9 for k in GRID):
        print(f"{run}: evaluated for other constants than the current selection; rerun `select` and the held-out sweep")
        return None
    return run


def report():
    sys.path.insert(0, str(Path(__file__).parent))
    import final_items as fi
    md = ["# The hand analog timer tuned per mismatch level", "",
          "Generated by `scripts/tune_hand.py` (docstring: grid, selection rule, budget). Validation sets `ledge_val_v1` and `bump_val_v1` "
          "(16 instances × 16 poses) for the search; held-out sets (32 × 64) for every number in the result tables.", ""]
    head = len(md)                  # the summary is inserted here once the held-out rows are known
    summary = []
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
        one, one_rows = single_setting(task)
        if one is not None:
            md += ["", "One setting for every level (highest worst-level validation success): " + ", ".join(f"{k} {one[k]:g}" for k in GRID)
                   + "; validation success / " + bad + " % at 5 / 10 / 20 / 30 %: "
                   + ", ".join(f"{r['success']:.2f} / {100 * r['bad']:.1f}" for r in one_rows) + "."]
        md.append("")
        if not any_grid:
            continue
        # held-out
        hsw = "runs/ledge_C" if task == "ledge" else "runs/bump_H"
        md += ["### Held-out results", "",
               f"Δ columns: controller minus the hand timer tuned for that level on the same (instance, pose) cells, 95 % two-way cluster "
               f"bootstrap interval over instances and poses, as in the summary (a trained arm: mean over its seeds, a lost seed counting "
               f"with its own success). *Validation-selected seed*: the one "
               f"circuit a designer would deploy, chosen on the validation set by the rule of `scripts/val_select.py`, which is the like-for-like "
               f"comparison with a timer that was itself selected on the validation set.", "",
               f"| mismatch | controller | seeds | success per seed | {bad} % per seed | Δ {bad} vs tuned timer, points (95 % CI) | Δ recovery vs tuned timer (95 % CI) |",
               "|---|---|---|---|---|---|---|"]
        for m in LEVELS:
            w = {"eval_hw.mismatch_rstd": m}
            tuned = held_out(task, f"A1t_{tag(m)}", sorted(read_grid(task, m), key=rank_key(task))[0] if read_grid(task, m) else None)
            fixed = fi.first(fi.find(hsw, "A1", {**w, "eval_hw.noise_std": 0.0} if task == "ledge" else w))
            if tuned is None:
                md.append(f"| {m:.0%} | tuned hand timer | not run | | | | |")
                continue
            rt = fi.res(tuned)
            md.append(f"| {m:.0%} | tuned hand timer | 1 | {fi.val(rt['encounter_success']):.2f} | {100 * fi.val(rt['failure_rate']):.1f} | reference | reference |")
            single = held_out(task, f"A1u_{tag(m)}", one)
            arms = [("hand timer, one tuned setting for every level", [(0, single)] if single else []),
                    ("fixed hand timer (B1)", [(0, fixed)] if fixed else [])]
            five = abs(m - 0.05) < 1e-9
            if task == "ledge":
                wn = {**w, "eval_hw.noise_std": 0.0}
                rnd = ("runs/ledge_val_5pct", "ledge_B2", "T1", None) if five else ("runs/ledge_val_cells", "ledge_C2", "T1", wn)
                ada = None if five else ("runs/ledge_val_cells", "ledge_E6rc4", f"T1_w_{tag(m)}", None)
            else:
                rnd = ("runs/bump_val_5pct", "bump_B2", "T1", None) if five else ("runs/bump_val_cells", "bump_C2", f"T1_{tag(m)}", None)
                ada = None if five else ("runs/bump_val_cells", "bump_Cw", f"T1_w_{tag(m)}", None)
            for name, sp in (("random start in cell", rnd), ("5 % circuit adapted in cell", ada)):
                if sp is None:
                    continue
                vdir, src, variant, where = sp
                held = fi.find(f"runs/{src}", variant, where)
                arms.append((f"three cells, {name} (T1), all seeds", held))
                seed, run = fi.pick_by_validation(vdir, src, variant, held, where)
                arms.append((f"three cells, {name} (T1), validation-selected seed" + (f" {seed}" if seed is not None else ""),
                             [(seed, run)] if run is not None else []))
            for lab, runs in arms:
                if not runs:
                    md.append(f"| {m:.0%} | {lab} | not run | | | | |")
                    if "validation-selected" in lab:
                        summary.append((task, m, lab, None))
                    continue
                R = [fi.res(r) for _, r in runs]
                (df, cf), (dr, cr), _, _ = fi.paired_pooled(runs, tuned)
                if "validation-selected" in lab:
                    own = (fi.val(R[0]["encounter_success"]), 100 * fi.val(R[0]["failure_rate"]))
                    per_timer = [own + (fi.val(rt["encounter_success"]), 100 * fi.val(rt["failure_rate"]), df, cf, dr, cr), None]
                    if single:
                        ru = fi.res(single)
                        (du, cu), (dv, cv), _, _ = fi.paired_pooled(runs, single)
                        per_timer[1] = own + (fi.val(ru["encounter_success"]), 100 * fi.val(ru["failure_rate"]), du, cu, dv, cv)
                    summary.append((task, m, lab, per_timer))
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
    md[head:head] = summary_lines(summary, fi.N_BOOT)
    OUT.write_text("\n".join(md) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "grid":
        grid(sys.argv[2:] or list(TASK))
    elif cmd == "select":
        select()
    elif cmd == "report":
        report()
    else:
        sys.exit(__doc__)
