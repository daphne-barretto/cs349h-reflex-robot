"""Phase 3 analysis: robustness of four controllers to device mismatch and transient noise.

Controllers: (a) hand reflex, digital, ideal; (b) hand reflex built into the
analog circuit (gain 6, selected in Phase 2; gain 2 as the historical row);
(c) circuit trained with Shem under the cell's mismatch and noise; (d) circuit
trained ideally, then evaluated under mismatch and noise.

Reads runs/phase3_ideal, runs/phase3_core, runs/phase3_ext; writes
docs/results/phase3_robustness.md and figures.
"""

import csv
from pathlib import Path

import numpy as np

from reflexbot.plotting import plot_sweep
from reflexbot.summary import aggregate

OUT = Path("docs/results")
SERIES = {"digital_g6": "(a) hand reflex, digital, gain 6", "hand_g6": "(b) hand reflex in circuit, gain 6",
          "hand_g2": "(b') hand reflex in circuit, gain 2", "trained": "(c) trained under mismatch + noise",
          "ideal_then": "(d) trained ideally, evaluated mismatched",
          "trained_margin10": "(c) trained, margin 0.10 m", "trained_margin15": "(c) trained, margin 0.15 m"}
STYLES = {SERIES["digital_g6"]: {"color": "k", "ls": "--", "marker": None},
          SERIES["hand_g6"]: {"color": "0.4", "marker": "o"}, SERIES["hand_g2"]: {"color": "0.7", "marker": "^"},
          SERIES["trained"]: {"color": "tab:blue", "marker": "s"}, SERIES["ideal_then"]: {"color": "tab:orange", "marker": "D"},
          SERIES["trained_margin10"]: {"color": "tab:blue", "marker": "s", "ls": ":", "ms": 3},
          SERIES["trained_margin15"]: {"color": "tab:cyan", "marker": "s", "ls": ":", "ms": 3}}


def load_rows(sweep_dir):
    p = Path(sweep_dir) / "runs.csv"
    if not p.exists() or p.stat().st_size == 0:
        return []
    rows = list(csv.DictReader(open(p)))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ideal, core, ext = load_rows("runs/phase3_ideal"), load_rows("runs/phase3_core"), load_rows("runs/phase3_ext")
    matched = [r for r in load_rows("runs/phase3_matched") if r["variant"] in ("trained_margin10", "trained_margin15")]
    rows = core + ext + matched
    for r in rows:
        r["variant"] = r["variant"].replace("_noise", "")
    # The digital row does not depend on hardware: replicate it across the grid for plotting.
    dig = [r for r in ideal if r["variant"] == "digital_g6"]
    cells = sorted({(r["eval_hw.mismatch_rstd"], r["eval_hw.noise_std"]) for r in rows})
    for (m, n) in cells:
        for d in dig:
            rows.append({**d, "eval_hw.mismatch_rstd": m, "eval_hw.noise_std": n})
    for r in rows:
        r["series"] = SERIES.get(r["variant"], r["variant"])
        r["collision_pct"] = 100 * r["collision_rate"]
        r["se_cluster_pct"] = 100 * r["se_cluster"]
    agg = aggregate(rows, ["series", "eval_hw.mismatch_rstd", "eval_hw.noise_std"])
    # Error bar: std over seeds where there are several seeds, else the cluster SE of the single run.
    for g in agg:
        g["err_pct"] = g["collision_pct_std"] if g["n_runs"] > 1 else 1.96 * g["se_cluster_pct_mean"]
        g["err_speed"] = g["mean_speed_mean_std"] if g["n_runs"] > 1 else 0.0
        g["err_quiet"] = g["quiet_turn_rate_mean_std"] if g["n_runs"] > 1 else 0.0
        g["err_clear"] = g["min_clearance_mean_std"] if g["n_runs"] > 1 else 0.0
    main_rows = [g for g in agg if g["eval_hw.noise_std"] in (0.0, 0.05)]
    noise_rows = [g for g in agg if g["eval_hw.mismatch_rstd"] in (0.0, 0.3)]
    order = list(SERIES.values())
    main_rows.sort(key=lambda g: order.index(g["series"]) if g["series"] in order else 99)
    noise_rows.sort(key=lambda g: order.index(g["series"]) if g["series"] in order else 99)
    figs = []
    for y, err, label, name in [("collision_pct_mean", "err_pct", "collision rate (%)", "collisions"),
                                ("mean_speed_mean_mean", "err_speed", "mean speed (m/s)", "speed"),
                                ("quiet_turn_rate_mean_mean", "err_quiet", "quiet-time |turn rate| (rad/s)", "quiet_turn"),
                                ("min_clearance_mean_mean", "err_clear", "min clearance (m)", "clearance")]:
        f = plot_sweep(main_rows, "eval_hw.mismatch_rstd", y, "series", OUT / f"phase3_{name}_vs_mismatch.png",
                       panel="eval_hw.noise_std", yerr=err, ylabel=label, xlabel="mismatch rstd", styles=STYLES,
                       title=f"{label} vs mismatch (panels: noise std); error bars: std over 3 seeds, or 95 % cluster CI")
        figs.append(f)
        if noise_rows:
            f = plot_sweep(noise_rows, "eval_hw.noise_std", y, "series", OUT / f"phase3_{name}_vs_noise.png",
                           panel="eval_hw.mismatch_rstd", yerr=err, ylabel=label, xlabel="noise std", styles=STYLES,
                           title=f"{label} vs noise (panels: mismatch rstd)")
            figs.append(f)
    md = ["# Phase 3: robustness to mismatch and noise (Oct 24, 2026)", "",
          "Evaluation set `wall_avoid_v1`: 64 mismatched hardware instances × 32 start poses (2048 rollouts) per run; "
          "rows with ideal hardware and no noise have 32 distinct rollouts. (c) and (d) use 5 training seeds (the margin follow-up rows use 3); "
          "error bars are the std over seeds, or the 95 % cluster interval for the single hand runs. "
          "The dotted (c) rows are the clearance-matched follow-up (loss margin raised from 0.05 m), noise 0 only.", "",
          "| controller | mismatch | noise | n runs | collision rate (%) mean ± std | speed (m/s) | min clearance (m) | quiet \\|ω\\| (rad/s) |",
          "|---|---|---|---|---|---|---|---|"]
    for g in sorted(agg, key=lambda g: (order.index(g["series"]) if g["series"] in order else 99, g["eval_hw.noise_std"], g["eval_hw.mismatch_rstd"])):
        md.append(f"| {g['series']} | {g['eval_hw.mismatch_rstd']:g} | {g['eval_hw.noise_std']:g} | {g['n_runs']} | "
                  f"{g['collision_pct_mean']:.2f} ± {g['collision_pct_std']:.2f} | {g['mean_speed_mean_mean']:.3f} | "
                  f"{g['min_clearance_mean_mean']:.3f} | {g['quiet_turn_rate_mean_mean']:.3f} |")
    md += [""] + [f"![{f.stem}]({f.name})" for f in figs] + [""]
    (OUT / "phase3_robustness.md").write_text("\n".join(md))
    print(f"wrote {OUT / 'phase3_robustness.md'} and {len(figs)} figures")


if __name__ == "__main__":
    main()
