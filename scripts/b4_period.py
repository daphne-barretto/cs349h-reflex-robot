"""Solver-step convergence and the sampling period of the sampled digital controller B4 -> docs/results/b4_period.md.

Part 1, convergence. Every finished ledge circuit, the hand analog timer, the digital timer and B4 are re-evaluated
with the Heun step halved and quartered (12.5 -> 6.25 -> 3.125 ms; runs/ledge_conv_dt6, runs/ledge_conv_dt3, written
by scripts/reeval.py --set sim.dt=...). The table lists the largest change of any success value and any fall rate.

Part 2, period sweep. B4 is trained (two stages, as in the paper) with the solver at 3.125 ms and its control period
at 3.125, 6.25, 12.5, 25, 50 and 100 ms, with continuous values and with 8-bit converters and weights
(configs/sweeps/ledge_P1.json -> ledge_P2.json). Every rollout is judged on the same 241 instants
(eval.score_points), whatever the save rate. Each arm is compared with the three-cell analog circuit evaluated at
the same solver step (runs/ledge_conv_dt3): paired difference in falls and in recovery on identical (instance, pose)
cells, pooled over seeds, two-way cluster bootstrap. B4 "matches" the circuit when both intervals include 0.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import final_items as fi  # noqa: E402

OUT = Path("docs/results/b4_period.md")
PERIODS = (("p3", 3.125), ("p6", 6.25), ("p12", 12.5), ("p25", 25.0), ("p50", 50.0), ("p100", 100.0))


def convergence(md):
    md += ["## Solver-step convergence (ledge, held-out set)", "",
           "Each row compares the same circuits at the finer step with their values at 12.5 ms.", "",
           "| controllers | step (ms) | circuits | largest change of success | largest change of falls (points) | circuits whose success moves by more than 0.01 |",
           "|---|---|---|---|---|---|"]
    groups = {"trained analog circuits (T0, T1, T1r at 5 %; T1 in the six mismatch cells)": lambda n: "__T0__" in n or "__T1" in n,
              "hand analog timer (six mismatch levels) and digital timer": lambda n: "__A1__" in n or "__D1__" in n,
              "sampled digital controller B4 (12.5 ms, 12.5 ms with 8 bits, 50 ms)": lambda n: "__p12" in n or "__p50" in n}
    worst = 0.0
    for lab, pred in groups.items():
        for step, d in ((6.25, "runs/ledge_conv_dt6"), (3.125, "runs/ledge_conv_dt3")):
            rows = []
            for run in sorted(Path(d).glob("*")) if Path(d).is_dir() else []:
                if not (run / "DONE").exists() or not pred(run.name):
                    continue
                src, orig = run.name.split("__", 1)
                base = Path("runs") / src / orig
                if not (base / "DONE").exists():
                    continue
                a, b = fi.res(base), fi.res(run)
                z = lambda x: 0.0 if np.isnan(fi.val(x)) else fi.val(x)
                rows.append((abs(z(b["encounter_success"]) - z(a["encounter_success"])), 100 * abs(z(b["failure_rate"]) - z(a["failure_rate"])), run.name))
            if not rows:
                md.append(f"| {lab} | {step:g} | not run | | | |")
                continue
            worst = max(worst, max(r[0] for r in rows))
            moved = [r[2] for r in rows if r[0] > 0.01]
            md.append(f"| {lab} | {step:g} | {len(rows)} | {max(r[0] for r in rows):.4f} | {max(r[1] for r in rows):.2f} | "
                      f"{len(moved)}" + (": " + ", ".join(moved[:6]) if moved else "") + " |")
    md.append("")
    return worst


def period(md):
    md += ["## B4 against its control period, solver step 3.125 ms (ledge, 5 % mismatch for the circuit, held-out set)", "",
           "Two stages (300 + 150 steps), five seeds. B4 has no mismatch model: its rollouts are the same on every instance (64 distinct rollouts). "
           "Δ = B4 minus the three-cell circuit T1 at the same solver step, 95 % paired cluster bootstrap interval; *matches* = both intervals include 0.", "",
           "| period (ms) | converters and weights | seeds | success per seed | falls % per seed | stalled per seed | Δ falls, points (95 % CI) | Δ recovery (95 % CI) | matches the circuit | validation-selected seed: success (falls %) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    ref = fi.find("runs/ledge_conv_dt3", "T1", None, "ledge_B2")
    if not ref:
        md += ["| not run | | | | | | | | | |", ""]
        return
    best = {}
    for q, qlab in (("q0", "continuous"), ("q8", "8 bit")):
        for tagp, ms in PERIODS:
            runs = fi.find("runs/ledge_P2", f"{tagp}{q}")
            if not runs:
                md.append(f"| {ms:g} | {qlab} | not run | | | | | | | |")
                continue
            R = [fi.res(r) for _, r in runs]
            # pooled paired difference against the mean circuit: B4 seeds vs the five circuit seeds
            rng = fi.rng_for("b4", tagp, q)
            A = [fi.ps.load(r) for _, r in runs]; B = [fi.ps.load(r) for _, r in ref]
            mean = lambda xs, k: np.mean([x[k] for x in xs], axis=0)
            d_fall = mean(A, "fell") - mean(B, "fell")
            ra = np.sum([a["recovered"] * (a["encounter_valid"] > 0.5) for a in A], 0); va = np.sum([a["encounter_valid"] > 0.5 for a in A], 0)
            rb = np.sum([b["recovered"] * (b["encounter_valid"] > 0.5) for b in B], 0); vb = np.sum([b["encounter_valid"] > 0.5 for b in B], 0)
            s = lambda r, v: r.sum() / v.sum() if v.sum() else np.nan
            n_i, n_p = d_fall.shape
            bf, br = [], []
            for _ in range(fi.N_BOOT):
                sub = np.ix_(rng.integers(0, n_i, n_i), rng.integers(0, n_p, n_p))
                bf.append(100 * d_fall[sub].mean()); br.append(s(ra[sub], va[sub]) - s(rb[sub], vb[sub]))
            cf, cr = np.nanpercentile(bf, [2.5, 97.5]), np.nanpercentile(br, [2.5, 97.5])
            dr = s(ra, va) - s(rb, vb)
            match = cf[0] <= 0 <= cf[1] and cr[0] <= 0 <= cr[1]
            if match:
                best[q] = ms
            seed, run = fi.pick_by_validation("runs/ledge_P_val", "ledge_P2", f"{tagp}{q}", runs)
            sel = "–"
            if run is not None:
                rr = fi.res(run); sel = f"seed {seed}: {fi.val(rr['encounter_success']):.2f} ({100 * fi.val(rr['failure_rate']):.1f})"
            md.append(f"| {ms:g} | {qlab} | {len(runs)} | {fi.seeds_txt([r['encounter_success'] for r in R])} | {fi.seeds_txt([r['failure_rate'] for r in R], 1, 100)} | "
                      f"{fi.seeds_txt([r['encounter_stalled'] for r in R])} | {100 * d_fall.mean():+.1f} ({cf[0]:+.1f} to {cf[1]:+.1f}) | "
                      f"{dr:+.2f} ({cr[0]:+.2f} to {cr[1]:+.2f}) | {'yes' if match else 'no'} | {sel} |")
    R = [fi.res(r) for _, r in ref]
    md += ["", f"Reference, three-cell circuit T1 at a 3.125 ms solver step: success {fi.seeds_txt([r['encounter_success'] for r in R])}, "
               f"falls {fi.seeds_txt([r['failure_rate'] for r in R], 1, 100)} %.", "",
           "Slowest period that matches the circuit (both paired intervals include 0): "
           + "; ".join(f"{'continuous' if q == 'q0' else '8 bit'}: {best[q]:g} ms" if q in best else f"{'continuous' if q == 'q0' else '8 bit'}: none" for q in ("q0", "q8")) + ".", ""]


def main():
    md = ["# Solver step and the sampling period of the sampled digital controller (B4)", "",
          "Generated by `scripts/b4_period.py` (docstring: runs and method).", ""]
    worst = convergence(md)
    md += [f"Largest change of any success value at a finer step: {worst:.4f}.", ""]
    period(md)
    OUT.write_text("\n".join(md) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
