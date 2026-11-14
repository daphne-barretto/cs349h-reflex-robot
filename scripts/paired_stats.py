"""Paired comparisons and intervals on the held-out sets -> docs/results/paired_stats.md.

Every controller is evaluated on the same (instance, pose) grid, so two
controllers can be compared cell by cell. For each comparison this script
reports, per trained seed and pooled over seeds:

  * the fall (or crash) rate of each side with a Wilson 95 % interval,
  * the per-encounter success of each side (over rollouts with a valid first encounter),
  * the paired difference in fall rate and in recovery (recovered minus recovered on
    cells where both sides have a valid encounter), with a 95 % interval from a
    two-way cluster bootstrap that resamples instances and poses together
    (2000 draws, fixed seed), so the interval respects both sources of dependence.

Inputs are the eval_rollouts.npz files written by every run (arrays of shape
instances x poses; key "trained"-level metrics: fell, recovered, encounter_valid).
"""

import json
from pathlib import Path

import numpy as np

OUT = Path("docs/results/paired_stats.md")
RNG_SEED = 20261114
N_BOOT = 2000


def load(run):
    d = np.load(Path(run) / "eval_rollouts.npz")
    return {k: np.asarray(d[k], dtype=float) for k in ("fell", "recovered", "encounter_valid")}


def wilson(k, n, z=1.959964):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def rate(a):
    fell = a["fell"]; valid = a["encounter_valid"] > 0.5
    k, n = int(fell.sum()), fell.size
    succ = a["recovered"][valid].mean() if valid.any() else np.nan
    return k / n, wilson(k, n), succ, int(valid.sum())


def paired(a, b, rng):
    """(mean difference a - b in fall rate, CI), (mean difference in recovery on jointly valid cells, CI)."""
    d_fall = a["fell"] - b["fell"]
    both = (a["encounter_valid"] > 0.5) & (b["encounter_valid"] > 0.5)
    d_rec = np.where(both, a["recovered"] - b["recovered"], 0.0)
    n_i, n_p = d_fall.shape
    bf, br = [], []
    for _ in range(N_BOOT):
        ii = rng.integers(0, n_i, n_i); pp = rng.integers(0, n_p, n_p)
        sub = np.ix_(ii, pp)
        bf.append(d_fall[sub].mean())
        w = both[sub].sum()
        br.append(d_rec[sub].sum() / w if w else np.nan)
    ci = lambda x: (np.nanpercentile(x, 2.5), np.nanpercentile(x, 97.5))
    w = both.sum()
    return d_fall.mean(), ci(bf), (d_rec.sum() / w if w else np.nan), ci(br), int(w)


def runs_of(sweep, variant, where=None, seeds=range(5)):
    """Finished run directories of one variant (optionally filtered on config values), sorted by seed."""
    out = []
    for run in sorted(Path(sweep).glob(f"{variant}__*")):
        if not (run / "DONE").exists():
            continue
        cfg = json.loads((run / "config.json").read_text())
        meta = json.loads((run / "metrics.json").read_text())
        if meta.get("variant") != variant or cfg["seed"] not in seeds:
            continue
        if where and not all(abs(float(_get(cfg, k)) - v) < 1e-9 for k, v in where.items()):
            continue
        out.append((cfg["seed"], run))
    return sorted(out)


def _get(d, dotted):
    for part in dotted.split("."):
        d = d[part]
    return d


def pct(x):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.2f}"


def compare(md, title, a_spec, b_spec, note=""):
    """a_spec / b_spec = (label, sweep, variant, where). A side with one run (a hand design) is compared with every seed
    of the other side; two trained sides are compared seed by seed."""
    rng = np.random.default_rng(RNG_SEED)
    A = runs_of(a_spec[1], a_spec[2], a_spec[3]); B = runs_of(b_spec[1], b_spec[2], b_spec[3])
    if not A or not B:
        md += [f"### {title}", "", f"(missing runs: {a_spec[1]}/{a_spec[2]} has {len(A)}, {b_spec[1]}/{b_spec[2]} has {len(B)})", ""]
        return
    pairs = ([(sa, ra, sb, rb) for (sa, ra) in A for (sb, rb) in B] if (len(A) == 1 or len(B) == 1)
             else [(sa, ra, sb, rb) for (sa, ra) in A for (sb, rb) in B if sa == sb])
    md += [f"### {title}", "", note, "",
           f"| seed | {a_spec[0]}: falls % (Wilson 95 %) | success | {b_spec[0]}: falls % (Wilson 95 %) | success | Δ falls, points (95 % CI) | Δ recovery on shared encounters (95 % CI) | n shared |",
           "|---|---|---|---|---|---|---|---|"]
    pooled_a, pooled_b = [], []
    for sa, ra, sb, rb in pairs:
        a, b = load(ra), load(rb)
        fa, cia, sua, _ = rate(a); fb, cib, sub, _ = rate(b)
        df, cdf, dr, cdr, n = paired(a, b, rng)
        seed = sa if len(A) > 1 else sb
        md.append(f"| {seed} | {pct(fa)} ({pct(cia[0])}–{pct(cia[1])}) | {sua:.2f} | {pct(fb)} ({pct(cib[0])}–{pct(cib[1])}) | {sub:.2f} | "
                  f"{100 * df:+.2f} ({100 * cdf[0]:+.2f} to {100 * cdf[1]:+.2f}) | {dr:+.3f} ({cdr[0]:+.3f} to {cdr[1]:+.3f}) | {n} |")
        pooled_a.append(a); pooled_b.append(b)
    if len(pairs) > 1:
        # pooled over seeds: average the per-seed arrays cell by cell (the mean circuit of the arm), then bootstrap the grid
        mean = lambda xs, k: np.mean([x[k] for x in xs], axis=0)
        a = {k: mean(pooled_a, k) for k in pooled_a[0]}; b = {k: mean(pooled_b, k) for k in pooled_b[0]}
        d_fall = a["fell"] - b["fell"]
        n_i, n_p = d_fall.shape
        boots = [d_fall[np.ix_(rng.integers(0, n_i, n_i), rng.integers(0, n_p, n_p))].mean() for _ in range(N_BOOT)]
        seeds_d = [load(ra)["fell"].mean() - load(rb)["fell"].mean() for _, ra, _, rb in pairs]
        md.append(f"| all | {pct(a['fell'].mean())} | | {pct(b['fell'].mean())} | | {100 * d_fall.mean():+.2f} "
                  f"({100 * np.percentile(boots, 2.5):+.2f} to {100 * np.percentile(boots, 97.5):+.2f}); per-seed range "
                  f"{100 * min(seeds_d):+.2f} to {100 * max(seeds_d):+.2f} | | |")
    md.append("")


def main():
    md = ["# Paired comparisons on the held-out sets", "",
          "Generated by `scripts/paired_stats.py` from the `eval_rollouts.npz` of the runs named in each heading. "
          "Falls are over all rollouts of the set; success is the per-encounter success; Δ is the first controller minus "
          "the second on identical (instance, pose) cells, with a two-way cluster bootstrap interval "
          f"({N_BOOT} draws over instances and poses, seed {RNG_SEED}). The bootstrap covers the evaluation grid; the "
          "spread over training seeds is shown by the per-seed rows and the per-seed range.", ""]
    m = lambda r, n=0.0: {"eval_hw.mismatch_rstd": r, "eval_hw.noise_std": n}
    md += ["## Ledge escape (`ledge_v1`, 32 instances × 64 poses)", ""]
    for r in (0.05, 0.1, 0.2, 0.3):
        compare(md, f"Trained in cell (T1, `ledge_C2`) vs hand analog timer (A1, `ledge_C`), {int(100 * r)} % mismatch",
                ("trained T1", "runs/ledge_C2", "T1", m(r)), ("hand A1", "runs/ledge_C", "A1", m(r)))
    for r in (0.1, 0.2, 0.3):
        compare(md, f"Trained in cell (T1, `ledge_C2`) vs trained ideally (T1d, `ledge_C4`), {int(100 * r)} % mismatch",
                ("trained in cell", "runs/ledge_C2", "T1", m(r)), ("trained ideally", "runs/ledge_C4", "T1d", m(r)))
    compare(md, "Trainable τ (T1r, `ledge_E6tau2`) vs fixed τ (T1, `ledge_B2`), 5 % mismatch",
            ("trainable τ", "runs/ledge_E6tau2", "T1r", None), ("fixed τ", "runs/ledge_B2", "T1", None))
    compare(md, "No recurrence, trainable τ (T0nr_r, `ledge_E6r2`) vs recurrent two cells (T0, `ledge_B2`), 5 % mismatch",
            ("no recurrence", "runs/ledge_E6r2", "T0nr_r", None), ("recurrent T0", "runs/ledge_B2", "T0", None))
    md += ["## Bump escape (`bump_v1`, 32 instances × 64 poses; falls = crashes)", ""]
    compare(md, "Trained (T1, `bump_B2`) vs hand analog timer (A1, `bump_H`), 5 % mismatch",
            ("trained T1", "runs/bump_B2", "T1", None), ("hand A1", "runs/bump_H", "A1", {"eval_hw.mismatch_rstd": 0.05}))
    for r, tag in ((0.1, "m10"), (0.2, "m20"), (0.3, "m30")):
        compare(md, f"Trained in cell (T1, `bump_C2`) vs hand analog timer (A1, `bump_H`), {int(100 * r)} % mismatch",
                ("trained T1", "runs/bump_C2", f"T1_{tag}", None), ("hand A1", "runs/bump_H", "A1", {"eval_hw.mismatch_rstd": r}))
    OUT.write_text("\n".join(md) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
