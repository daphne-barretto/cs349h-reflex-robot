"""Paired intervals for the re-scored comparisons -> docs/results/paired_all.md, and their sensitivity to the recovery
criterion -> docs/results/criterion_sensitivity.md (a partial, exploratory study: re-scoring every comparison is left as future work).

    python scripts/criterion_sweep.py score [--shard i/n]     # re-score every saved circuit once (cached under runs/_rescore/)
    python scripts/criterion_sweep.py report                  # tables from the cache

No retraining: each finished run's final circuit is rebuilt from its config and parameters, its held-out set is
simulated once, and the rollouts are judged under each criterion (reflexbot.rescore). The default criterion must
reproduce the verdicts the run saved: `score` checks this when it caches a run, re-scores a run whose saved verdicts
no longer match its cache entry, and exits non-zero if a run cannot be reproduced; `report` uses a cache entry only
while it still matches the run.

Criterion variants, one change at a time (default in brackets): resume heading at least 90 / [100] / 110 degrees away
from the edge; outcome judged within 6 / [8] / 10 s of the onset; a new onset within 1 / [2] / 3 s of resuming undoes
the recovery; resume = at least 0.10 / [0.15] / 0.18 / 0.20 m/s held for 0.5 s. 0.20 m/s is the cruise target itself:
a controller passes only if it cruises at or above the target, which the hand designs (just below it) never do;
0.18 m/s is added as an intermediate value. The window also decides which encounters count: an encounter is scored
only if its window fits in the 12 s rollout, so the 10 s window keeps about half of the encounters (the earliest).
Falls and crashes do not depend on any of these.

A comparison is "A against B": the success of an arm is the mean over its seeds of the per-seed per-encounter
success (a seed with no valid encounter counts as 0, as in every table); the difference has a 95 % two-way cluster
bootstrap interval over the shared instance x pose grid (10000 draws, one fixed generator per comparison, the same
draws for every variant of that comparison). A
comparison is reported only when every seed of both arms (as the sweep definitions list them) is finished and
scored. For each comparison the report says whether a variant flips the sign of the default difference or moves it
in or out of significance (interval excluding 0); a verdict whose interval bound is within 0.005 of 0 is marked
borderline (the bound moves by about that much with the bootstrap draws).
"""

import json
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import final_items as fi  # noqa: E402

OUT = Path("docs/results/criterion_sensitivity.md")
OUT_PAIRED = Path("docs/results/paired_all.md")
CACHE = Path("runs/_rescore")
N_BOOT = 10000
SEED = 20261128
BORDER = 0.005        # an interval bound closer to 0 than this is within the bootstrap's own noise

VARIANTS = {
    "default": {},
    "turn 90°": {"heading_ok_deg": 90.0}, "turn 110°": {"heading_ok_deg": 110.0},
    "window 6 s": {"episode_window": 6.0}, "window 10 s": {"episode_window": 10.0},
    "re-encounter 1 s": {"reonset_window": 1.0}, "re-encounter 3 s": {"reonset_window": 3.0},
    "cruise 0.10 m/s": {"reaction_speed": 0.10}, "cruise 0.18 m/s": {"reaction_speed": 0.18}, "cruise 0.20 m/s": {"reaction_speed": 0.20},
}

M = lambda r, n=0.0: {"eval_hw.mismatch_rstd": r, "eval_hw.noise_std": n}
tag = lambda m: f"m{int(round(100 * m))}"


def spec(sweep, variant, where=None, src=None):
    return {"dir": f"runs/{sweep}", "variant": variant, "where": where, "src": src}


def comparisons():
    """[(group, label, level text, arm A spec, arm B spec)] for every comparison of the timed reflexes."""
    C = []
    led_hand = lambda m: spec("ledge_C", "A1", M(m))
    t1 = lambda m: spec("ledge_C2", "T1", M(m))
    t1r = lambda m: spec("ledge_E6tau2", "T1r") if abs(m - 0.05) < 1e-9 else spec("ledge_E6c2", f"T1r_{tag(m)}")
    t0 = lambda m: spec("ledge_B2", "T0") if abs(m - 0.05) < 1e-9 else spec("ledge_C5b", "T0", M(m))
    for m in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5):
        C.append(("T2 robustness", "three cells trained in cell (T1) vs hand timer", f"{m:.0%}", t1(m), led_hand(m)))
    for m in (0.1, 0.2, 0.3, 0.5):
        C.append(("T2 robustness", "trained in cell (T1) vs trained ideally (T1d)", f"{m:.0%}", t1(m), spec("ledge_C4", "T1d", M(m))))
    for m in (0.05, 0.1, 0.2, 0.3):
        C.append(("T2 trainable τ", "trainable τ (T1r) vs fixed τ (T1)", f"{m:.0%}", t1r(m), t1(m)))
        C.append(("T2 trainable τ", "trainable τ (T1r) vs hand timer", f"{m:.0%}", t1r(m), led_hand(m)))
        C.append(("T2 size", "two cells (T0) vs hand timer", f"{m:.0%}", t0(m), led_hand(m)))
    C.append(("T2 size", "two cells (T0) vs three cells (T1)", "5%", spec("ledge_B2", "T0"), spec("ledge_B2", "T1")))
    C.append(("T2 size", "four cells (T2) vs three cells (T1)", "5%", spec("ledge_B2", "T2"), spec("ledge_B2", "T1")))
    C.append(("T2 size", "six cells (T3) vs three cells (T1)", "5%", spec("ledge_E2n6b", "T3"), spec("ledge_B2", "T1")))
    C.append(("T2 baselines", "three cells (T1) vs digital timer (D1)", "5%", spec("ledge_B2", "T1"), spec("ledge_C", "D1")))
    for v, lab in (("p12q0", "12.5 ms"), ("p50q0", "50 ms"), ("p12q8", "12.5 ms, 8 bit")):
        C.append(("T2 baselines", f"sampled digital B4 ({lab}) vs three cells (T1)", "5%", spec("ledge_B4t2", v), spec("ledge_B2", "T1")))
    for b in (6, 4, 3, 2):
        C.append(("T2 bits", f"rounded to {b} bits vs continuous (T1)", "5%", spec("ledge_E4_round", f"b{b}"), spec("ledge_B2", "T1")))
    for b in (4, 3, 2):
        C.append(("T2 bits", f"trained at {b} bits vs continuous control", "5%", spec("ledge_E4_train", f"b{b}"), spec("ledge_E4_cont", "b0")))
    for v in ("T0nr", "T0nr_r"):
        C.append(("T2 recurrence", f"no recurrence ({v}) vs two cells with recurrence (T0)", "5%", spec("ledge_E6r2", v), spec("ledge_B2", "T0")))
        C.append(("T2 recurrence", f"no recurrence ({v}) vs hand timer", "5%", spec("ledge_E6r2", v), led_hand(0.05)))
        for m in (0.1, 0.2, 0.3):
            C.append(("T2 recurrence", f"no recurrence, random start ({v}) vs hand timer", f"{m:.0%}", spec("ledge_E6rc2", f"{v}_{tag(m)}"), led_hand(m)))
            C.append(("T2 recurrence", f"no recurrence, adapted ({v}) vs hand timer", f"{m:.0%}", spec("ledge_E6rc3", f"{v}_w_{tag(m)}"), led_hand(m)))
    for v, rnd in (("T0", t0), ("T1", t1), ("T1r", t1r)):
        for m in (0.1, 0.2, 0.3):
            C.append(("T2 warm start", f"5 % circuit adapted in cell ({v}) vs hand timer", f"{m:.0%}", spec("ledge_E6rc4", f"{v}_w_{tag(m)}"), led_hand(m)))
            C.append(("T2 warm start", f"adapted ({v}) vs random start ({v})", f"{m:.0%}", spec("ledge_E6rc4", f"{v}_w_{tag(m)}"), rnd(m)))
    for v in ("T0min", "T0min_r"):
        C.append(("T2 minimal", f"trained bias-free ({v}) vs hand timer", "5%", spec("ledge_E6z2", v), led_hand(0.05)))
    for v in ("T0nr", "T0nr_r"):
        C.append(("T2 minimal", f"biases removed ({v}) vs hand timer", "5%", spec("ledge_zeroz", v, None, "ledge_E6r2"), led_hand(0.05)))
        C.append(("T2 minimal", f"biases removed ({v}) vs with biases ({v})", "5%", spec("ledge_zeroz", v, None, "ledge_E6r2"), spec("ledge_E6r2", v)))
    for m in (0.0, 0.05, 0.3):
        for n in (0.2, 0.5):
            C.append(("T2 noise", "trained in noise (T1n) vs hand timer", f"{m:.0%}, noise {n}", spec("ledge_C2", "T1n", M(m, n)), spec("ledge_C", "A1n", M(m, n))))
            C.append(("T2 noise", "trained in noise (T1n) vs trained without (T1dn)", f"{m:.0%}, noise {n}", spec("ledge_C2", "T1n", M(m, n)), spec("ledge_C4", "T1dn", M(m, n))))
    for m in (0.0, 0.05, 0.3):
        for n in (0.2, 0.5):
            C.append(("T2 noise", "two cells trained in noise (T0n) vs hand timer", f"{m:.0%}, noise {n}", spec("ledge_C5b", "T0n", M(m, n)), spec("ledge_C", "A1n", M(m, n))))
    for m in (0.05, 0.2):
        for n in (0.2, 0.5):
            t = f"{tag(m)}_n{int(round(10 * n))}"
            C.append(("T2 noise", "trainable τ (T1r) vs fixed τ (T1f), both stages in noise", f"{m:.0%}, noise {n}", spec("ledge_E6n2", f"T1r_{t}"), spec("ledge_E6nf2", f"T1f_{t}")))
            C.append(("T2 noise", "trainable τ (T1r) vs fixed τ (T1), noise-free circuit adapted in noise", f"{m:.0%}, noise {n}", spec("ledge_E6nw", f"T1r_w_{t}"), spec("ledge_E6nw", f"T1_w_{t}")))
    for n in (0.2, 0.5):
        C.append(("T2 noise", "noise-free circuit adapted in noise (T1) vs hand timer", f"5%, noise {n}", spec("ledge_E6nw", f"T1_w_m5_n{int(round(10 * n))}"), spec("ledge_C", "A1n", M(0.05, n))))
    for v in ("T0", "T1", "T1r"):
        C.append(("T2 at 50 %", f"curriculum 5 → 30 → 50 % ({v}) vs hand timer", "50%", spec("ledge_E6rc5", f"{v}_w_m50"), led_hand(0.5)))
    for k in (2, 3, 4):
        for v in ("T1", "T0"):
            C.append(("T2 speed (E5)", f"{v} vs sampled digital B4, time-scale warm start", f"k = {k}",
                      spec("ledge_E5w_test", f"{v}_k{k}", None, f"ledge_E5w{k}v"), spec("ledge_E5w_test", f"p12q0_k{k}", None, f"ledge_E5w{k}v")))
        C.append(("T2 speed (E5)", "T1 vs sampled digital B4, random start", f"k = {k}", spec("ledge_E5a2", f"T1_k{k}"), spec("ledge_E5d2", f"p12q0_k{k}")))
    # ---- bump escape, 4 cm
    b_hand = lambda m: spec("bump_H", "A1", {"eval_hw.mismatch_rstd": m})
    for v in ("T0", "T1", "T1r"):
        C.append(("T3 bump, 4 cm", f"trained ({v}) vs hand timer", "5%", spec("bump_B2", v), b_hand(0.05)))
        for m in (0.1, 0.2, 0.3):
            rnd = spec("bump_Cm2", f"T0_{tag(m)}") if v == "T0" else spec("bump_C2", f"{v}_{tag(m)}")
            C.append(("T3 bump, 4 cm", f"trained in cell ({v}) vs hand timer", f"{m:.0%}", rnd, b_hand(m)))
            C.append(("T3 bump, 4 cm", f"5 % circuit adapted in cell ({v}) vs hand timer", f"{m:.0%}", spec("bump_Cw", f"{v}_w_{tag(m)}"), b_hand(m)))
            C.append(("T3 bump, 4 cm", f"adapted ({v}) vs random start ({v})", f"{m:.0%}", spec("bump_Cw", f"{v}_w_{tag(m)}"), rnd))
    for v in ("T0nr", "T0nr_r"):
        C.append(("T3 bump, 4 cm", f"no recurrence ({v}) vs hand timer", "5%", spec("bump_E6r2", v), b_hand(0.05)))
    for v in ("T0min", "T0min_r"):
        C.append(("T3 bump, 4 cm", f"trained bias-free ({v}) vs hand timer", "5%", spec("bump_E6z2", v), b_hand(0.05)))
    for v in ("p12q0", "p50q0", "p12q8"):
        C.append(("T3 bump, 4 cm", f"sampled digital B4 ({v}) vs three cells (T1)", "5%", spec("bump_B4t2", v), spec("bump_B2", "T1")))
    for b in (6, 4, 3, 2):
        C.append(("T3 bump, 4 cm", f"rounded to {b} bits vs continuous (T1)", "5%", spec("bump_E4_round", f"b{b}"), spec("bump_B2", "T1")))
    # ---- bump escape, 2 cm (fixed 2 cm criterion as the default; variants on top of it)
    for v in ("T0", "T1", "T1r"):
        C.append(("T3 bump, 2 cm", f"curriculum ({v}) vs hand timer", "5%", spec("bump_test_2cm", v, None, "bump_F4s"),
                  spec("bump_test_2cm", "A1", {"eval_hw.mismatch_rstd": 0.05}, "bump_H")))
    return C


def find(s):
    out = []
    d = Path(s["dir"])
    if not d.is_dir():
        return out
    for run in sorted(d.glob("*")):
        if not (run / "DONE").exists() or (s["src"] and not run.name.startswith(s["src"] + "__")):
            continue
        meta = json.loads((run / "metrics.json").read_text())
        cfg = meta["config"]
        if meta.get("variant") != s["variant"]:
            continue
        if s["where"]:
            ok = True
            for k, v in s["where"].items():
                x = cfg
                for part in k.split("."):
                    x = x[part]
                ok &= abs(float(x) - v) < 1e-9
            if not ok:
                continue
        out.append((cfg["seed"], run))
    return sorted(out)


def cache_path(run):
    return CACHE / f"{Path(run).parent.name}__{Path(run).name}.npz"


def fresh(run):
    """True while the cache entry of a run still holds the verdicts the run directory has now."""
    from reflexbot.rescore import stored
    c = cache_path(run)
    if not c.exists():
        return False
    if run not in _FRESH:
        d, st = np.load(c), stored(run)
        _FRESH[run] = all(f"default/{k}" in d.files and np.array_equal(d[f"default/{k}"].astype(bool), st[k].astype(bool)) for k in st)
    return _FRESH[run]


_FRESH = {}


def score(shard=None):
    from reflexbot.rescore import score as rescore, stored, trajectories
    runs = sorted({str(r) for _, _, _, a, b in comparisons() for s in (a, b) for _, r in find(s)})
    todo = [r for r in runs if not fresh(r)]
    if shard:
        i, n = map(int, shard.split("/"))
        todo = [r for k, r in enumerate(todo) if k % n == i]
    CACHE.mkdir(parents=True, exist_ok=True)
    print(f"{len(runs)} circuits, {len(todo)} to score in this shard", flush=True)
    bad = 0
    for k, run in enumerate(todo):
        trajs, ctx = trajectories(run)
        out = rescore(trajs, ctx, VARIANTS)
        st = stored(run)
        if not all(np.array_equal(out["default"][key].astype(bool), st[key].astype(bool)) for key in st):
            print(f"MISMATCH with the saved verdicts, not cached: {run}", flush=True)
            cache_path(run).unlink(missing_ok=True)
            bad += 1
            continue
        np.savez_compressed(cache_path(run), **{f"{v}/{key}": a.astype(np.uint8) for v, res in out.items() for key, a in res.items()})
        _FRESH[run] = True
        print(f"[{k + 1}/{len(todo)}] {run}", flush=True)
    print("SCORE DONE" + (f" ({bad} run(s) could not be reproduced)" if bad else ""), flush=True)
    return bad


_EXPECTED = {}


def expected(s):
    """Number of runs the sweep definition lists for an arm (None when the definition is not found)."""
    from reflexbot.sweep import expand
    name = s["src"] or Path(s["dir"]).name
    f = Path("configs/sweeps") / f"{name}.json"
    if not f.exists():
        return None
    if name not in _EXPECTED:
        _EXPECTED[name] = [(r["variant"], r["config"].to_dict()) for r in expand(json.loads(f.read_text()))]
    n = 0
    for variant, cfg in _EXPECTED[name]:
        if variant != s["variant"]:
            continue
        ok = True
        for k, v in (s["where"] or {}).items():
            x = cfg
            for part in k.split("."):
                x = x[part]
            ok &= abs(float(x) - v) < 1e-9
        n += ok
    return n


def load(run, variant):
    d = np.load(cache_path(run))
    return {"recovered": d[f"{variant}/recovered"].astype(float), "encounter_valid": d[f"{variant}/encounter_valid"].astype(float),
            "fell": d["default/fell"].astype(float)}


def diff(a_runs, b_runs, variant, weights):
    """(success A, success B, Δ, lo, hi) and the same for falls in points, by final_items.arm_difference (success of an
    arm = mean over its seeds of the per-seed per-encounter success, a seed with no valid encounter counting as 0)."""
    falls, rec, (sa, sb) = fi.arm_difference([load(r, variant) for _, r in a_runs], [load(r, variant) for _, r in b_runs], weights=weights)
    fa = 100 * np.mean([load(r, variant)["fell"].mean() for _, r in a_runs]); fb = 100 * np.mean([load(r, variant)["fell"].mean() for _, r in b_runs])
    return (sa, sb, rec[0], rec[1][0], rec[1][1]), (fa, fb, falls[0], falls[1][0], falls[1][1])


def wall_avoidance(md):
    """E1 (wall avoidance, 64 instances x 32 poses): paired difference of the collision rate, from the runs' own rollouts."""
    def runs(variant, m):
        for sw in ("phase3_core", "phase3_ext"):
            r = find(spec(sw, variant, M(m)))
            if r:
                return r
        return []
    md += ["### T1 wall avoidance (E1), collisions over all rollouts", "",
           "| comparison (A vs B) | mismatch | seeds A / B | collisions % A / B | Δ collisions, points (95 % CI) | verdict |", "|---|---|---|---|---|---|"]
    for a, b, label in (("trained", "ideal_then", "trained under mismatch vs trained ideally"), ("trained", "hand_g6", "trained under mismatch vs hand circuit")):
        for m in (0.2, 0.3, 0.4, 0.5):
            A, B = runs(a, m), runs(b, m)
            if not A or not B:
                md.append(f"| {label} | {m:.0%} | not run | | | |")
                continue
            col = lambda R: np.mean([np.load(Path(r) / "eval_rollouts.npz")["collided"].astype(float) for _, r in R], axis=0)
            d = 100 * (col(A) - col(B))
            rng = np.random.default_rng([SEED, zlib.crc32(f"wall|{label}|{m}".encode())])
            n_i, n_p = d.shape
            boot = [d[np.ix_(rng.integers(0, n_i, n_i), rng.integers(0, n_p, n_p))].mean() for _ in range(N_BOOT)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            v = "A collides more" if lo > 0 else "A collides less" if hi < 0 else "not separated"
            md.append(f"| {label} | {m:.0%} | {len(A)} / {len(B)} | {100 * col(A).mean():.2f} / {100 * col(B).mean():.2f} | {d.mean():+.2f} ({lo:+.2f} to {hi:+.2f}) | {v} |")
    md.append("")


def verdict(d, lo, hi):
    if np.isnan(d):
        return "n/a"
    return ("A > B" if lo > 0 else "A < B" if hi < 0 else "not separated")


def report():
    md = ["# Sensitivity of the comparisons to the recovery criterion", "",
          "**Partial, exploratory study: not part of the reported results.** Only the comparisons whose circuits had been re-scored are "
          "tabulated; the comparisons listed at the end under \"Not scored\" were not scored, and re-scoring every comparison is left as "
          "future work.", "",
          "Generated by `scripts/criterion_sweep.py` (docstring: method and variants). Held-out sets, no retraining: every saved circuit "
          "re-simulated once and judged under each criterion. Δ = success of A minus success of B (mean over seeds of the per-seed per-encounter success), "
          "95 % paired cluster bootstrap interval. *Verdict* is A > B or A < B when the interval excludes 0. Falls and crashes are not "
          "affected by any of these settings.", ""]
    rows, missing = [], []
    for group, label, level, a, b in comparisons():
        A, B = find(a), find(b)
        A = [(s, r) for s, r in A if fresh(r)]; B = [(s, r) for s, r in B if fresh(r)]
        ea, eb = expected(a), expected(b)
        if not A or not B or (ea is not None and len(A) != ea) or (eb is not None and len(B) != eb):
            missing.append((group, label, level, f"{len(A)} of {ea if ea is not None else '?'} and {len(B)} of {eb if eb is not None else '?'} runs scored"))
            continue
        shape = load(A[0][1], "default")["fell"].shape
        weights = fi.boot_weights(np.random.default_rng([SEED, zlib.crc32(f"{group}|{label}|{level}".encode())]), *shape, N_BOOT)
        both = {v: diff(A, B, v, weights) for v in VARIANTS}       # the same draws for every variant of a comparison
        res = {v: both[v][0] for v in VARIANTS}
        res["falls"] = both["default"][1]
        rows.append((group, label, level, len(A), len(B), res))
    border = lambda r: (0 < r[3] < BORDER) or (-BORDER < r[4] < 0)
    flips, lost, gained = [], [], []
    per_variant = {v: [0, 0, 0] for v in VARIANTS if v != "default"}
    for group, label, level, na, nb, res in rows:
        d0 = verdict(*res["default"][2:])
        for v in per_variant:
            dv = verdict(*res[v][2:])
            item = (group, label, level, v, res["default"], res[v])
            if {d0, dv} == {"A > B", "A < B"}:
                flips.append(item); per_variant[v][0] += 1
            elif d0 != "not separated" and dv == "not separated":
                lost.append(item); per_variant[v][1] += 1
            elif d0 == "not separated" and dv not in ("not separated", "n/a"):
                gained.append(item); per_variant[v][2] += 1
    # valid encounters per variant over every circuit used, relative to the default
    used = sorted({r for _, _, _, a, b in comparisons() for sp in (a, b) for _, r in find(sp) if fresh(r)})
    valid = {v: sum(int(np.load(cache_path(r))[f"{v}/encounter_valid"].sum()) for r in used) for v in VARIANTS}
    f = lambda r: f"{r[2]:+.2f} ({r[3]:+.2f} to {r[4]:+.2f})" + (" *" if border(r) else "")
    n_border = sum(border(r0) or border(rv) for *_, r0, rv in flips + lost + gained)
    md += ["## Summary", "",
           f"{len(rows)} comparisons scored, {len(missing)} not scored; {len(used)} circuits. Over the nine variants:", "",
           f"* comparison-variant pairs whose verdict reverses (A > B becomes A < B or the reverse): **{len(flips)}**",
           f"* comparison-variant pairs that lose significance: **{len(lost)}**",
           f"* comparison-variant pairs that gain significance: **{len(gained)}**",
           f"* of these, pairs in which one of the two intervals has a bound within {BORDER} of 0 (marked *; such a verdict is inside the bootstrap's own noise): **{n_border}**", "",
           "| variant | reversals | lose significance | gain significance | valid encounters, % of default |", "|---|---|---|---|---|"]
    md += [f"| {v} | {c[0]} | {c[1]} | {c[2]} | {100 * valid[v] / max(valid['default'], 1):.0f} |" for v, c in per_variant.items()]
    md += ["", "At 0.20 m/s (the cruise target itself) the hand designs score 0.00 because they cruise just below the target, and a trained circuit "
               "passes only if it cruises at or above it, so that column measures the cruise speed more than the reflex. The 10 s window keeps "
               "only the encounters whose window fits in the 12 s rollout (the earliest ones).", ""]
    for title, items in (("Reversals", flips), ("Loses significance", lost), ("Gains significance", gained)):
        if not items:
            continue
        md += [f"### {title}", "", "| group | comparison (A vs B) | level | variant | Δ default (95 % CI) | Δ variant (95 % CI) |", "|---|---|---|---|---|---|"]
        md += [f"| {g} | {l} | {lv} | {v} | {f(r0)} | {f(rv)} |" for g, l, lv, v, r0, rv in items]
        md.append("")
    pa = ["# Paired intervals for the comparisons that were re-scored", "",
          "**Partial: not part of the reported results.** This table comes from the criterion study (`criterion_sensitivity.md`) and covers "
          "only the comparisons whose circuits had been re-scored; the comparisons listed at the end under \"Not scored\" are not covered. "
          "<wall> The paired intervals that the paper reports are in `paired_stats.md`, `hand_tuning.md`, `power30.md`, `mismatch50.md` and "
          "`final_items.md`.", "",
          "Generated by `scripts/criterion_sweep.py report`. Held-out sets, the paper's recovery criterion. A and B are compared on identical "
          "(instance, pose) cells: the success of an arm is the mean over its seeds of the per-seed per-encounter success (a seed with no valid "
          "encounter counts as 0, as in the tables), falls (crashes on the bump task) are "
          "over all rollouts, seed-averaged per cell, in points; 95 % two-way cluster bootstrap over instances and poses "
          f"({N_BOOT} draws, one fixed generator per comparison). An interval that excludes 0 separates the two arms. "
          "The same comparisons under other recovery criteria: `criterion_sensitivity.md`.", ""]
    for group in dict.fromkeys(r[0] for r in rows):
        pa += [f"### {group}", "", "| comparison (A vs B) | level | seeds A / B | success A / B | Δ success (95 % CI) | verdict | falls % A / B | Δ falls, points (95 % CI) | verdict |",
               "|---|---|---|---|---|---|---|---|---|"]
        for g, label, level, na, nb, res in rows:
            if g != group:
                continue
            r, q = res["default"], res["falls"]
            pa.append(f"| {label} | {level} | {na} / {nb} | {r[0]:.2f} / {r[1]:.2f} | {f(r)} | {verdict(*r[2:])} | {q[0]:.1f} / {q[1]:.1f} | "
                      f"{q[2]:+.1f} ({q[3]:+.1f} to {q[4]:+.1f}) | {verdict(*q[2:]).replace('A > B', 'A falls more').replace('A < B', 'A falls less')} |")
        pa.append("")
    wall_avoidance(pa)
    stale = any(line.endswith("| not run | | | |") for line in pa)          # wall-avoidance rows without their runs
    pa[2] = pa[2].replace("<wall> ", "The rows marked \"not run\" in the wall-avoidance table at the end were written before the wall-avoidance "
                          "sweeps were run again; they are not part of the reported results either, and the collision rates of these arms "
                          "are in `wr4_tables.md`. " if stale else "")
    if missing:
        pa += ["## Not scored (not part of the reported results)", ""] + [f"* {g}: {l}, {lv} ({why})" for g, l, lv, why in missing] + [""]
    OUT_PAIRED.write_text("\n".join(pa) + "\n")
    md += ["## Every comparison under every variant", "",
           "Cells: success of A / success of B, Δ (95 % CI).", ""]
    for group in dict.fromkeys(r[0] for r in rows):
        md += [f"### {group}", "", "| comparison (A vs B) | level | seeds A / B | " + " | ".join(VARIANTS) + " |", "|---|---|---|" + "---|" * len(VARIANTS)]
        for g, label, level, na, nb, res in rows:
            if g != group:
                continue
            cells = [f"{res[v][0]:.2f} / {res[v][1]:.2f}, {f(res[v])}" for v in VARIANTS]
            md.append(f"| {label} | {level} | {na} / {nb} | " + " | ".join(cells) + " |")
        md.append("")
    if missing:
        md += ["## Not scored (not part of the reported results)", ""] + [f"* {g}: {l}, {lv} ({why})" for g, l, lv, why in missing] + [""]
    OUT.write_text("\n".join(md) + "\n")
    print("wrote", OUT, f"({len(rows)} comparisons, {len(missing)} missing; {len(flips)} reversals, {len(lost)} lose, {len(gained)} gain)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "score":
        sys.exit(1 if score(sys.argv[sys.argv.index("--shard") + 1] if "--shard" in sys.argv else None) else 0)
    else:
        report()
