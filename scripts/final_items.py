"""Results of the experiments that were left open in WR3 -> docs/results/final_items.md.

One section per experiment (the 50 % mismatch diagnosis has its own document, docs/results/mismatch50.md, written by
scripts/mismatch50.py). Every number is read from the run directories at generation time: summary values from each
run's metrics.json, paired differences from its eval_rollouts.npz (arrays instances x poses on the held-out set).

Paired intervals: controller minus hand analog timer on identical (instance, pose) cells, two-way cluster bootstrap
over instances and poses (10000 draws, one fixed generator per comparison). Falls (ledge) or crashes (bump) are over
all rollouts, averaged over the seeds of an arm per cell. Recovery of an arm is the mean over its seeds of the
per-seed per-encounter success, each run on its own valid first encounters and a seed with no valid encounter
counting as 0 (the convention of every table); the difference is that mean minus the hand timer's success.
A section whose runs are missing says so instead of printing numbers.
"""

import json
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import paired_stats as ps  # noqa: E402

OUT = Path("docs/results/final_items.md")
N_BOOT = 10000
SEED = 20261127


def rng_for(*label):
    """A generator of its own for every comparison, so that adding rows never changes another row's interval."""
    return np.random.default_rng([SEED, zlib.crc32("|".join(map(str, label)).encode())])


def find(sweep, variant, where=None, src=None):
    """[(seed, run dir)] of the finished runs of a variant; `src` selects the source sweep inside a re-evaluation directory."""
    out = []
    for run in sorted(Path(sweep).glob("*")):
        if not (run / "DONE").exists() or (src and not run.name.startswith(src + "__")):
            continue
        meta = json.loads((run / "metrics.json").read_text())
        cfg = meta["config"]
        if meta.get("variant") != variant:
            continue
        if where and not all(abs(float(ps._get(cfg, k)) - v) < 1e-9 for k, v in where.items()):
            continue
        out.append((cfg["seed"], run))
    return sorted(out)


def res(run):
    r = json.loads((Path(run) / "metrics.json").read_text())["results"]
    return r.get("trained") or r.get("initial")


def val(x):
    return float("nan") if x is None else float(x)


def seeds_txt(vals, nd=2, scale=1.0):
    return " / ".join("–" if np.isnan(val(v)) else f"{scale * val(v):.{nd}f}" for v in vals)


def rng_txt(vals, nd=2, scale=1.0):
    v = [scale * (0.0 if np.isnan(val(x)) else val(x)) for x in vals]
    return f"{min(v):.{nd}f}–{max(v):.{nd}f}" if len(v) > 1 else f"{v[0]:.{nd}f}"


def seed_success(rec, val):
    """Per-encounter success of each run of an arm; a run with no valid encounter counts as 0, as in every table.
    rec, val: recovered and valid counts per run, shape (..., seeds)."""
    return np.where(val > 0, rec / np.maximum(val, 1), 0.0)


def stack(loaded):
    """(recovered masked by valid, valid) stacked over the runs of an arm: (seeds, instances, poses)."""
    val = np.stack([(a["encounter_valid"] > 0.5).astype(float) for a in loaded])
    return np.stack([a["recovered"] for a in loaded]) * val, val


def boot_weights(rng, n_i, n_p, n_boot=None):
    """Two-way cluster bootstrap draws as multiplicity matrices: (draws x instances, draws x poses)."""
    n_boot = n_boot or N_BOOT
    C = np.stack([np.bincount(rng.integers(0, n_i, n_i), minlength=n_i) for _ in range(n_boot)]).astype(float)
    D = np.stack([np.bincount(rng.integers(0, n_p, n_p), minlength=n_p) for _ in range(n_boot)]).astype(float)
    return C, D


def arm_difference(A, B, rng=None, n_boot=None, weights=None):
    """Arm A against arm B (lists of loaded runs, each on the same instance x pose grid).

    Falls: mean over the seeds of each arm per cell, A minus B, in points. Recovery: mean over the seeds of A of the
    per-seed per-encounter success minus the same for B (a seed with no valid encounter counts as 0). Both with a
    95 % two-way cluster bootstrap interval that resamples instances and poses together for both arms (each draw is
    a pair of multiplicity vectors, one over instances and one over poses; `weights` reuses given draws).
    Returns (Δ falls, (lo, hi)), (Δ recovery, (lo, hi)), (success A, success B).
    """
    fall = 100 * (np.mean([a["fell"] for a in A], axis=0) - np.mean([b["fell"] for b in B], axis=0))
    ra, va = stack(A); rb, vb = stack(B)
    n_i, n_p = fall.shape
    C, D = weights if weights is not None else boot_weights(rng, n_i, n_p, n_boot)
    tot = lambda X: np.stack([((C @ x) * D).sum(axis=1) for x in X], axis=1)        # resampled sums per draw and seed
    bf = ((C @ fall) * D).sum(axis=1) / (n_i * n_p)
    br = seed_success(tot(ra), tot(va)).mean(axis=1) - seed_success(tot(rb), tot(vb)).mean(axis=1)
    ci = lambda x: tuple(np.percentile(x, [2.5, 97.5]))
    sa = seed_success(ra.sum(axis=(1, 2)), va.sum(axis=(1, 2))).mean(); sb = seed_success(rb.sum(axis=(1, 2)), vb.sum(axis=(1, 2))).mean()
    return (fall.mean(), ci(bf)), (sa - sb, ci(br)), (sa, sb)


def paired_pooled(runs, hand_run, rng=None):
    """The seeds of an arm against one hand run: (Δ falls points, CI), (Δ recovery, CI), per-seed ranges of both."""
    rng = rng_for(*[r for _, r in runs], hand_run)
    h = ps.load(hand_run)
    A = [ps.load(r) for _, r in runs]
    falls, rec, _ = arm_difference(A, [h], rng)
    one = lambda a: float(seed_success(*[x.sum() for x in stack([a])]))
    per_f = [100 * (a["fell"].mean() - h["fell"].mean()) for a in A]
    per_r = [one(a) - one(h) for a in A]
    return falls, rec, (min(per_f), max(per_f)), (min(per_r), max(per_r))


HEAD = ("| controller | seeds | success per seed | success range | {bad} % per seed | {bad} % range | Δ {bad} vs hand timer, points (95 % CI) "
        "| Δ recovery vs hand timer (95 % CI) |")
SEP = "|---|---|---|---|---|---|---|---|"


def arm_row(md, label, runs, hand_run, rng):
    if not runs:
        md.append(f"| {label} | not run | | | | | | |")
        return
    R = [res(r) for _, r in runs]
    s = [r["encounter_success"] for r in R]; f = [r["failure_rate"] for r in R]
    d = ""
    dr = ""
    if hand_run is not None:
        (df, cf), (dr_, cr), _, _ = paired_pooled(runs, hand_run, rng)
        d = f"{df:+.1f} ({cf[0]:+.1f} to {cf[1]:+.1f})"
        dr = f"{dr_:+.2f} ({cr[0]:+.2f} to {cr[1]:+.2f})"
    md.append(f"| {label} | {len(runs)} | {seeds_txt(s)} | {rng_txt(s)} | {seeds_txt(f, 1, 100)} | {rng_txt(f, 1, 100)} | {d} | {dr} |")


def hand_row(md, label, run):
    if run is None:
        md.append(f"| {label} | not run | | | | | | |")
        return
    r = res(run)
    md.append(f"| {label} | 1 | {val(r['encounter_success']):.2f} | | {100 * val(r['failure_rate']):.1f} | | reference | reference |")


def first(runs):
    return runs[0][1] if runs else None


def pick_by_validation(val_dir, src, variant, held, where=None):
    """Seed selected on the validation set (highest success rounded to 0.005, then fewer falls, then lower seed) and its held-out run."""
    V = find(val_dir, variant, where, src)
    if not V or not held:
        return None, None
    key = lambda sr: (-round((0.0 if np.isnan(val(res(sr[1])["encounter_success"])) else val(res(sr[1])["encounter_success"])) / 0.005),
                      val(res(sr[1])["failure_rate"]), sr[0])
    seed = sorted(V, key=key)[0][0]
    h = [r for s, r in held if s == seed]
    return seed, (h[0] if h else None)


def section_2cm(md, rng):
    md += ["## 2. Bump escape at a 2 cm crash tolerance (tolerance curriculum 4 → 3.5 → 3.0 → 2.5 → 2.0 cm)", "",
           "Held-out set `bump_v1`, 5 % mismatch, one fixed 2 cm criterion for every row (`runs/bump_test_2cm`). PASS = success ≥ 0.85, "
           "first-encounter crashes ≤ 2 %, crashes ≤ 5 % and not above the hand timer's, stalled ≤ 0.05, quiet speed ≥ 0.17 m/s and quiet turn "
           "≤ 0.13 rad/s.", ""]
    T = "runs/bump_test_2cm"
    hand = first(find(T, "A1", {"eval_hw.mismatch_rstd": 0.05}, "bump_H"))
    if hand is None and not find(T, "T0", None, "bump_F4s"):
        md += ["`runs/bump_test_2cm` has not been run.", ""]
        return
    hc = val(res(hand)["failure_rate"]) if hand else np.nan
    md += [HEAD.format(bad="crashes").replace("| Δ recovery", "| PASS | Δ recovery"), SEP + "---|"]
    def passes(r):
        return (val(r["encounter_success"]) >= 0.85 and val(r["encounter_fell_first"]) <= 0.02 and val(r["failure_rate"]) <= 0.05
                and (np.isnan(hc) or val(r["failure_rate"]) <= hc) and val(r["encounter_stalled"]) <= 0.05
                and val(r["quiet_speed_mean"]) >= 0.17 and val(r["quiet_turn_rate_mean"]) <= 0.13)
    for src, lab in (("bump_F4s", "curriculum"), ("bump_B2", "4 cm circuit, no curriculum")):
        for v, name in (("T0", "two cells"), ("T1", "three cells"), ("T1r", "three cells, trainable τ")):
            runs = find(T, v, None, src)
            if not runs:
                md.append(f"| {lab}, {name} ({v}) | not run | | | | | | | |")
                continue
            R = [res(r) for _, r in runs]
            s = [r["encounter_success"] for r in R]; f = [r["failure_rate"] for r in R]
            (df, cf), (dr, cr), _, _ = paired_pooled(runs, hand, rng) if hand else ((np.nan, (np.nan, np.nan)),) * 2 + (None, None)
            md.append(f"| {lab}, {name} ({v}) | {len(runs)} | {seeds_txt(s)} | {rng_txt(s)} | {seeds_txt(f, 1, 100)} | {rng_txt(f, 1, 100)} | "
                      f"{df:+.1f} ({cf[0]:+.1f} to {cf[1]:+.1f}) | {sum(passes(r) for r in R)} of {len(R)} | {dr:+.2f} ({cr[0]:+.2f} to {cr[1]:+.2f}) |")
    if hand:
        r = res(hand)
        md.append(f"| hand analog timer (A1) | 1 | {val(r['encounter_success']):.2f} | | {100 * val(r['failure_rate']):.1f} | | reference | 0 of 1 | reference |")
    md += ["", "Validation-selected circuit of each curriculum arm (selected on `runs/bump_val_2cm`, same criterion) on the held-out set, against the hand timer:", "",
           "| arm | selected seed | success | first-encounter crashes % | crashes % | Δ crashes, points (95 % CI) | Δ recovery (95 % CI) |", "|---|---|---|---|---|---|---|"]
    for v in ("T0", "T1", "T1r"):
        held = find(T, v, None, "bump_F4s")
        seed, run = pick_by_validation("runs/bump_val_2cm", "bump_F4s", v, held)
        if run is None or hand is None:
            md.append(f"| {v} | not run | | | | | |")
            continue
        r = res(run)
        (df, cf), (dr, cr), _, _ = paired_pooled([(seed, run)], hand, rng)
        md.append(f"| {v} | {seed} | {val(r['encounter_success']):.2f} | {100 * val(r['encounter_fell_first']):.1f} | {100 * val(r['failure_rate']):.1f} | "
                  f"{df:+.1f} ({cf[0]:+.1f} to {cf[1]:+.1f}) | {dr:+.2f} ({cr[0]:+.2f} to {cr[1]:+.2f}) |")
    md.append("")


def section_norec(md, rng):
    md += ["## 3. Two-cell circuits without recurrent couplings at 10, 20 and 30 % mismatch (ledge)", "",
           "Held-out set `ledge_v1`. *Random start*: two-stage training in the cell. *Adapted*: the 5 % circuit after 150 further steps in the cell.", ""]
    for m, tag in ((0.1, "m10"), (0.2, "m20"), (0.3, "m30")):
        w = {"eval_hw.mismatch_rstd": m, "eval_hw.noise_std": 0.0}
        hand = first(find("runs/ledge_C", "A1", w))
        md += [f"### {int(round(100 * m))} % mismatch", "", HEAD.format(bad="falls"), SEP]
        hand_row(md, "hand analog timer (A1)", hand)
        arm_row(md, "three cells, recurrent, random start (T1)", find("runs/ledge_C2", "T1", w), hand, rng)
        arm_row(md, "two cells, no recurrence, random start (T0nr)", find("runs/ledge_E6rc2", f"T0nr_{tag}"), hand, rng)
        arm_row(md, "two cells, no recurrence, trainable τ, random start (T0nr_r)", find("runs/ledge_E6rc2", f"T0nr_r_{tag}"), hand, rng)
        arm_row(md, "two cells, no recurrence, adapted (T0nr)", find("runs/ledge_E6rc3", f"T0nr_w_{tag}"), hand, rng)
        arm_row(md, "two cells, no recurrence, trainable τ, adapted (T0nr_r)", find("runs/ledge_E6rc3", f"T0nr_r_w_{tag}"), hand, rng)
        md.append("")
    md += ["Validation-selected circuit per arm (selected on `runs/ledge_val_cells`), held-out, against the hand timer:", "",
           "| arm | mismatch | selected seed | success | falls % | Δ falls, points (95 % CI) | Δ recovery (95 % CI) |", "|---|---|---|---|---|---|---|"]
    for m, tag in ((0.1, "m10"), (0.2, "m20"), (0.3, "m30")):
        w = {"eval_hw.mismatch_rstd": m, "eval_hw.noise_std": 0.0}
        hand = first(find("runs/ledge_C", "A1", w))
        for lab, sweep, v, wh in (("T1, random start", "ledge_C2", "T1", w), ("T0nr, random start", "ledge_E6rc2", f"T0nr_{tag}", None),
                                  ("T0nr_r, random start", "ledge_E6rc2", f"T0nr_r_{tag}", None), ("T0nr, adapted", "ledge_E6rc3", f"T0nr_w_{tag}", None),
                                  ("T0nr_r, adapted", "ledge_E6rc3", f"T0nr_r_w_{tag}", None)):
            held = find(f"runs/{sweep}", v, wh)
            seed, run = pick_by_validation("runs/ledge_val_cells", sweep, v, held, wh)
            if run is None or hand is None:
                md.append(f"| {lab} | {int(round(100 * m))} % | not run | | | | |")
                continue
            r = res(run)
            (df, cf), (dr, cr), _, _ = paired_pooled([(seed, run)], hand, rng)
            md.append(f"| {lab} | {int(round(100 * m))} % | {seed} | {val(r['encounter_success']):.2f} | {100 * val(r['failure_rate']):.1f} | "
                      f"{df:+.1f} ({cf[0]:+.1f} to {cf[1]:+.1f}) | {dr:+.2f} ({cr[0]:+.2f} to {cr[1]:+.2f}) |")
    md.append("")


def section_minimal(md, rng):
    md += ["## 4. Minimal two-cell circuits: no recurrent couplings and no biases (5 % mismatch)", "",
           "*Trained bias-free*: biases clamped to 0 throughout the two-stage training (four couplings; with trainable τ four couplings and two rates). "
           "*Biases removed*: the no-recurrence circuit trained with biases, evaluated with the biases set to 0.", ""]
    for task, hsw, lab_bad, rz, rr, rm in (("ledge", "runs/ledge_C", "falls", "runs/ledge_zeroz", "runs/ledge_E6r2", "runs/ledge_E6z2"),
                                           ("bump", "runs/bump_H", "crashes", "runs/bump_zeroz", "runs/bump_E6r2", "runs/bump_E6z2")):
        hand = first(find(hsw, "A1", {"eval_hw.mismatch_rstd": 0.05, "eval_hw.noise_std": 0.0}))
        md += [f"### {task.capitalize()} escape (`{task}_v1`)", "", HEAD.format(bad=lab_bad), SEP]
        hand_row(md, "hand analog timer (A1)", hand)
        arm_row(md, "no recurrence, with biases (T0nr)", find(rr, "T0nr"), hand, rng)
        arm_row(md, "no recurrence, with biases, trainable τ (T0nr_r)", find(rr, "T0nr_r"), hand, rng)
        arm_row(md, "trained bias-free (T0min)", find(rm, "T0min"), hand, rng)
        arm_row(md, "trained bias-free, trainable τ (T0min_r)", find(rm, "T0min_r"), hand, rng)
        src = Path(rr).name
        arm_row(md, "biases removed after training (T0nr)", find(rz, "T0nr", None, src), hand, rng)
        arm_row(md, "biases removed after training, trainable τ (T0nr_r)", find(rz, "T0nr_r", None, src), hand, rng)
        md.append("")


def section_bits_sampled(md, rng):
    md += ["## 5. Bits per parameter (E4) and the sampled digital controller (B4) on bump escape (4 cm, 5 % mismatch)", "",
           "Held-out set `bump_v1`. The three-cell circuit T1 of `bump_B2` is the starting point of every E4 row. *Rounded*: its parameters rounded to "
           "a b-bit grid over ±10 after training. *Trained at b bits*: 150 further steps with b-bit parameters (straight-through sampling in the last "
           "third). *Continuous control*: the same 150 steps without quantization. B4: sampled recurrent controller, 300 + 150 steps; it has no "
           "mismatch model, so its rollouts are the same on every instance (64 distinct rollouts).", ""]
    if not any((Path("runs") / d).is_dir() for d in ("bump_E4_cont", "bump_E4_round", "bump_E4_train", "bump_B4t2")):
        md += ["**Not run.** This experiment is not part of the reported results; it is left as future work. "
               "(The sweep definitions are `configs/sweeps/bump_E4_*.json` and `bump_B4t*.json`.)", ""]
        return
    hand = first(find("runs/bump_H", "A1", {"eval_hw.mismatch_rstd": 0.05}))
    md += [HEAD.format(bad="crashes"), SEP]
    hand_row(md, "hand analog timer (A1)", hand)
    arm_row(md, "analog three cells, continuous (T1)", find("runs/bump_B2", "T1"), hand, rng)
    arm_row(md, "continuous control, +150 steps (b0)", find("runs/bump_E4_cont", "b0"), hand, rng)
    for b in (6, 4, 3, 2, 1):
        arm_row(md, f"rounded to {b} bits", find("runs/bump_E4_round", f"b{b}"), hand, rng)
    for b in (4, 3, 2, 1):
        arm_row(md, f"trained at {b} bits", find("runs/bump_E4_train", f"b{b}"), hand, rng)
    for v, lab in (("p12q0", "sampled digital, 12.5 ms"), ("p50q0", "sampled digital, 50 ms"), ("p12q8", "sampled digital, 12.5 ms, 8-bit converters and weights")):
        arm_row(md, f"{lab} (B4 {v})", find("runs/bump_B4t2", v), hand, rng)
    md.append("")
    md += ["Stalled fraction and quiet speed per seed (why a row loses success):", "",
           "| controller | stalled per seed | wrong heading per seed | quiet speed per seed (m/s) |", "|---|---|---|---|"]
    rows = [("analog T1", find("runs/bump_B2", "T1")), ("continuous control", find("runs/bump_E4_cont", "b0"))]
    rows += [(f"rounded {b} bits", find("runs/bump_E4_round", f"b{b}")) for b in (6, 4, 3, 2, 1)]
    rows += [(f"trained {b} bits", find("runs/bump_E4_train", f"b{b}")) for b in (4, 3, 2, 1)]
    rows += [(f"B4 {v}", find("runs/bump_B4t2", v)) for v in ("p12q0", "p50q0", "p12q8")]
    for lab, runs in rows:
        if not runs:
            md.append(f"| {lab} | not run | | |")
            continue
        R = [res(r) for _, r in runs]
        md.append(f"| {lab} | {seeds_txt([r['encounter_stalled'] for r in R])} | {seeds_txt([r['encounter_wrong_heading'] for r in R])} | "
                  f"{seeds_txt([r['quiet_speed_mean'] for r in R])} |")
    md.append("")


def section_few_bit_check(md):
    """Few-bit parameters live on a b-bit grid over +-10, while the evaluated circuit clips recurrent couplings to
    ctrl.w_range (+-5). A run whose levels include a recurrent coupling outside that range was evaluated with a value
    that is not on its b-bit grid; such runs are listed here so their rows are not read as b-bit circuits."""
    md += ["## 6. Check: recurrent levels of the bits-per-parameter circuits against the coupling range (ledge, E4)", "",
           "The b-bit grid spans ±10; the circuit clips its recurrent couplings to ±5. `analog` (the stored levels: trained at b bits, or "
           "rounded to b bits after training, or the continuous control) is compared with `effective` (what the rollout used) in each "
           "run's `params.npz`, for the nine recurrent couplings. A run is listed when a level was moved by the clipping.", "",
           "| arm | sweep | runs | recurrent levels compared | largest stored recurrent level | runs with a level moved by clipping | which |",
           "|---|---|---|---|---|---|---|"]
    bits = lambda b: f"{b} bit" + ("s" if b > 1 else "")
    arms = [(f"trained at {bits(b)}", "ledge_E4_train", f"b{b}") for b in (4, 3, 2, 1)]
    arms += [(f"rounded to {bits(b)} after training", "ledge_E4_round", f"b{b}") for b in (6, 4, 3, 2, 1)]
    arms += [("continuous control (+150 steps, no quantization)", "ledge_E4_cont", "b0")]
    n_moved, n_missing = 0, 0
    other = {k: {"runs": 0, "params": 0, "moved_runs": 0, "moved": []} for k in ("few-bit", "continuous")}     # biases and sensor couplings
    for label, sweep, variant in arms:
        runs = find(f"runs/{sweep}", variant)
        if not runs:
            md.append(f"| {label} | `{sweep}` | not run | | | | |")
            n_missing += 1
            continue
        bad, n_levels, biggest = [], 0, 0.0
        for seed, r in runs:
            z = np.load(Path(r) / "params.npz", allow_pickle=True)
            names = [str(n) for n in z["names"]]
            every = [(n, float(a), float(e)) for n, a, e in zip(names, z["analog"], z["effective"])]
            w = [x for x in every if x[0].startswith("w[")]
            n_levels += len(w)
            biggest = max([biggest] + [abs(a) for _, a, _ in w])
            off = [f"{n} {a:+.2f} → {e:+.2f}" for n, a, e in w if abs(a - e) > 1e-9]
            if off:
                bad.append(f"seed {seed}: " + "; ".join(off))
            moved = [(n, a, e) for n, a, e in every if not n.startswith("w[") and abs(a - e) > 1e-9]
            kind = "few-bit" if variant != "b0" else "continuous"
            other[kind]["runs"] += 1
            other[kind]["params"] = len(every)
            other[kind]["moved_runs"] += bool(moved)
            other[kind]["moved"] += moved
        n_moved += len(bad)
        md.append(f"| {label} | `{sweep}` ({variant}) | {len(runs)} | {n_levels} | {biggest:.2f} | {len(bad)} | {' / '.join(bad) if bad else '–'} |")
    if n_missing:
        md += ["", f"{n_missing} arm(s) have no saved circuit here and are not checked; the statement below covers the others only."]
    md += ["", f"Runs with a recurrent level moved by clipping: {n_moved}." + (" Their rows in the bits table describe a circuit that is not on "
           "the stated grid for the couplings listed." if n_moved else " Every checked circuit was evaluated on the recurrent levels it stores.")]
    for kind, name in (("few-bit", "few-bit runs"), ("continuous", "runs of the continuous control")):
        o = other[kind]
        if not o["runs"]:
            continue
        txt = f"The other parameters (biases and sensor couplings, range ±10) of the {o['runs']} {name}: "
        if not o["moved"]:
            txt += f"none was moved, so these runs were evaluated exactly on all {o['params']} levels they store."
        else:
            kinds = sorted({"sensor couplings" if n.startswith("g[") else "biases" for n, _, _ in o["moved"]})
            txt += (f"{len(o['moved'])} stored values ({' and '.join(kinds)}) lie outside ±10 in {o['moved_runs']} of the {o['runs']} runs and "
                    f"were clipped to ±10 in the rollout (largest change {max(abs(a - e) for _, a, e in o['moved']):.2f}). "
                    + ("This is the ordinary parameter range of a circuit trained without a grid; it does not concern the b-bit rows."
                       if kind == "continuous" else "These rows describe a circuit that is not on the stated grid for those parameters."))
        md.append(txt)
    md.append("")


def main():
    rng = np.random.default_rng(SEED)
    md = ["# Results of the experiments left open in WR3", "",
          "Generated by `scripts/final_items.py` from the run directories (item 1, the 50 % mismatch diagnosis, is in `mismatch50.md`). "
          "Success is the per-encounter success under the paper's recovery criterion; falls and crashes are over all 2048 held-out rollouts. "
          "Δ is the controller minus the hand analog timer on identical (instance, pose) cells (falls: mean over the seeds of the arm per cell; "
          "recovery: mean over the seeds of the per-seed success, a seed with no valid encounter counting as 0), with a 95 % "
          f"two-way cluster bootstrap interval ({N_BOOT} draws over instances and poses, one fixed generator per comparison). An interval that excludes 0 separates the arm from the hand timer.", ""]
    section_2cm(md, rng)
    section_norec(md, rng)
    section_minimal(md, rng)
    section_bits_sampled(md, rng)
    section_few_bit_check(md)
    OUT.write_text("\n".join(md) + "\n")
    print("wrote", OUT, f"({len(md)} lines)")


if __name__ == "__main__":
    main()
