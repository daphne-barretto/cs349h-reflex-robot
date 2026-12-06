"""Solver-step convergence and the sampling period of the sampled digital controller B4 -> docs/results/b4_period.md.

Part 1, convergence. Every finished ledge circuit, the hand analog timer, the digital timer and B4 are re-evaluated
with the Heun step halved and quartered (12.5 -> 6.25 -> 3.125 ms; runs/ledge_conv_dt6, runs/ledge_conv_dt3, written
by scripts/reeval.py --set sim.dt=...). The table lists the largest change of any success value and any fall rate.

Part 2, period sweep. B4 is trained (two stages, as in the paper) with the solver at 3.125 ms and its control period
at 3.125, 6.25, 12.5, 25, 50 and 100 ms, with continuous values and with 8-bit converters and weights
(configs/sweeps/ledge_P1.json -> ledge_P2.json). Every rollout is judged on the same 241 instants
(eval.score_points), whatever the save rate. Each arm is compared with the three-cell analog circuit evaluated at
the same solver step (runs/ledge_conv_dt3): paired difference in falls and in recovery on identical (instance, pose)
cells (success of an arm = mean over its seeds of the per-seed per-encounter success, a seed with no valid encounter
counting as 0), two-way cluster bootstrap; once for all five seeds of both, once for the validation-selected seed of
each (B4 selected on runs/ledge_P_val, the circuit on runs/ledge_val_5pct). B4 is "below" the circuit when it falls
more or recovers less with an interval that excludes 0, "above" when it recovers more with an interval that excludes
0, and "matches" otherwise; the slowest period at which it is not below is reported for both comparisons.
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
    stage1 = lambda n: n.startswith("ledge_C__T1__")          # first-stage circuits of the mismatch cells: sources of ledge_C2, not reported
    groups = {"final trained analog circuits (T0, T1, T1r at 5 %; T1 in the six mismatch cells)": lambda n: ("__T0__" in n or "__T1" in n) and not stage1(n),
              "first-stage circuits of the six mismatch cells (intermediates, not reported anywhere)": stage1,
              "hand analog timer (six mismatch levels) and digital timer": lambda n: "__A1__" in n or "__D1__" in n,
              "sampled digital controller B4 (12.5 ms, 12.5 ms with 8 bits, 50 ms)": lambda n: "__p12" in n or "__p50" in n}
    worst = 0.0                                                # over the reported controllers (the intermediates have their own row)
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
            if pred is not stage1:
                worst = max(worst, max(r[0] for r in rows))
            moved = [r[2] for r in rows if r[0] > 0.01]
            md.append(f"| {lab} | {step:g} | {len(rows)} | {max(r[0] for r in rows):.4f} | {max(r[1] for r in rows):.2f} | "
                      f"{len(moved)}" + (": " + ", ".join(moved[:6]) if moved else "") + " |")
    md.append("")
    return worst


def period(md):
    md += ["## B4 against its control period, solver step 3.125 ms (ledge, 5 % mismatch for the circuit, held-out set)", "",
           "Two stages (300 + 150 steps), five seeds. B4 has no mismatch model: its rollouts are the same on every instance (64 distinct rollouts). "
           "Two comparisons with the three-cell circuit T1 evaluated at the same solver step, both paired on identical (instance, pose) cells "
           "with a 95 % two-way cluster bootstrap interval. *All seeds*: the mean over the five B4 seeds against the mean over the five circuit "
           "seeds (a seed that lost the reflex counts with its own success). *Selected seed*: the B4 seed chosen on the validation set against "
           "the circuit seed chosen on the validation set (rule of `scripts/val_select.py`), i.e. the controllers one would deploy. "
           "Verdict per comparison: *below* when B4 falls more or recovers less with an interval that excludes 0, *above* when it recovers "
           "more with an interval that excludes 0 (and does not fall more), *matches* otherwise.", "",
           "| period (ms) | converters and weights | seeds | success per seed | falls % per seed | stalled per seed | all seeds: Δ falls, points (95 % CI) | "
           "all seeds: Δ recovery (95 % CI) | verdict | selected seed: success (falls %) | selected: Δ recovery (95 % CI) | verdict |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    ref = fi.find("runs/ledge_conv_dt3", "T1", None, "ledge_B2")
    if not ref:
        md += ["| not run | | | | | | | | | | | |", ""]
        return
    # the circuit's validation-selected seed (selected at the paper's settings), evaluated at the 3.125 ms step
    rseed, _ = fi.pick_by_validation("runs/ledge_val_5pct", "ledge_B2", "T1", fi.find("runs/ledge_B2", "T1"))
    ref_sel = [r for s_, r in ref if s_ == rseed]
    best = {"all": {}, "sel": {}}
    ran = set()
    verdict = lambda cf, cr: "below" if (cf[0] > 0 or cr[1] < 0) else "above" if cr[0] > 0 else "matches"
    for q, qlab in (("q0", "continuous"), ("q8", "8 bit")):
        for tagp, ms in PERIODS:
            runs = fi.find("runs/ledge_P2", f"{tagp}{q}")
            if not runs:
                md.append(f"| {ms:g} | {qlab} | not run | | | | | | | | | |")
                continue
            R = [fi.res(r) for _, r in runs]
            row = (f"| {ms:g} | {qlab} | {len(runs)} | {fi.seeds_txt([r['encounter_success'] for r in R])} | "
                   f"{fi.seeds_txt([r['failure_rate'] for r in R], 1, 100)} | {fi.seeds_txt([r['encounter_stalled'] for r in R])} | ")
            if len(runs) < len(ref):
                md.append(row + f"only {len(runs)} of {len(ref)} seeds run: not compared | | | | | |")
                continue
            ran.add(q)
            (df, cf), (dr, cr), _ = fi.arm_difference([fi.ps.load(r) for _, r in runs], [fi.ps.load(r) for _, r in ref], fi.rng_for("b4", tagp, q))
            v_all = verdict(cf, cr)
            if v_all != "below":
                best["all"][q] = ms
            row += f"{df:+.1f} ({cf[0]:+.1f} to {cf[1]:+.1f}) | {dr:+.2f} ({cr[0]:+.2f} to {cr[1]:+.2f}) | {v_all} | "
            seed, run = fi.pick_by_validation("runs/ledge_P_val", "ledge_P2", f"{tagp}{q}", runs)
            if run is None or not ref_sel:
                md.append(row + "validation runs missing | | |")
                continue
            rr = fi.res(run)
            (df2, cf2), (dr2, cr2), _ = fi.arm_difference([fi.ps.load(run)], [fi.ps.load(ref_sel[0])], fi.rng_for("b4sel", tagp, q))
            v_sel = verdict(cf2, cr2)
            if v_sel != "below":
                best["sel"][q] = ms
            md.append(row + f"seed {seed}: {fi.val(rr['encounter_success']):.2f} ({100 * fi.val(rr['failure_rate']):.1f}) | "
                            f"{dr2:+.2f} ({cr2[0]:+.2f} to {cr2[1]:+.2f}) | {v_sel} |")
    R = [fi.res(r) for _, r in ref]
    line = (f"Reference, three-cell circuit T1 at a 3.125 ms solver step: success {fi.seeds_txt([r['encounter_success'] for r in R])}, "
            f"falls {fi.seeds_txt([r['failure_rate'] for r in R], 1, 100)} %")
    if ref_sel:
        rs = fi.res(ref_sel[0]); line += f"; validation-selected seed {rseed}: {fi.val(rs['encounter_success']):.2f} ({100 * fi.val(rs['failure_rate']):.1f} % falls)"
    md += ["", line + ".", ""]
    name = {"q0": "continuous", "q8": "8 bit"}
    n_done = sum(len(fi.find("runs/ledge_P2", f"{t}{q}")) >= len(ref) for q in name for t, _ in PERIODS)
    if n_done < 2 * len(PERIODS):
        md += [f"The sweep is incomplete: {n_done} of {2 * len(PERIODS)} arms have all their seeds; the other arms were not run (left as future work), so no slowest period is reported.", ""]
        return
    for key, lab in (("all", "all seeds"), ("sel", "selected seed")):
        md.append(f"Slowest period at which B4 is not below the circuit, {lab}: "
                  + "; ".join(f"{name[q]}: " + (f"{best[key][q]:g} ms" if q in best[key] else "none" if q in ran else "not run") for q in ("q0", "q8")) + ".")
    md.append("")


def main():
    md = ["# Solver step and the sampling period of the sampled digital controller (B4)", "",
          "Generated by `scripts/b4_period.py` (docstring: runs and method).", ""]
    worst = convergence(md)
    md += [f"Largest change of a success value of a reported controller at a finer step: {worst:.4f}. On ideal hardware (0 % mismatch) all "
           "32 instances are identical, so a cell has 49 distinct first encounters and one changed verdict moves its success by 0.0204.", ""]
    period(md)
    OUT.write_text("\n".join(md) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
