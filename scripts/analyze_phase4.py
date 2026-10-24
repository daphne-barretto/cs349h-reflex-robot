"""Phase 4 analysis: few-bit programming of the circuit's parameters.

Two ways to get a b-bit circuit:
  * post-hoc rounding: train analog parameters, round them to the b-bit DAC
    grid (runs/phase4_quant, variant trained_q); the hand circuits rounded
    the same way (hand_g6_q, hand_g2_q)
  * Shem training with b-bit digital trainables (Gumbel-softmax relaxation,
    annealed temperature, levels read out at the end): runs/phase4_quant_train
    (soft sampling, random init) and runs/phase4_quant_train2 (straight-through
    hard sampling for the last third; with and without a warm start from the
    analog solution's rounded levels)

Writes docs/results/phase4_fewbit.md and a figure.
"""

import csv
from pathlib import Path

import numpy as np

OUT = Path("docs/results")
SERIES = {("hand_g6_q", 0): "hand reflex in circuit, gain 6, rounded",
          ("hand_g2_q", 0): "hand reflex in circuit, gain 2, rounded",
          ("trained_q", 0): "trained analog, rounded post hoc",
          ("shem_bits", 1): "Shem b-bit, soft Gumbel, random init",
          ("shem_hard", 1): "Shem b-bit, straight-through last third, random init",
          ("shem_warm_hard", 1): "Shem b-bit, warm start from analog + straight-through"}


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


def bits_of(r):
    return int(r.get("ctrl.train_bits") or 0) or int(r.get("ctrl.quant_bits") or 0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ev = load_rows("runs/phase4_quant")
    tr = load_rows("runs/phase4_quant_train") + load_rows("runs/phase4_quant_train2")
    for r in ev:
        r["series"] = SERIES[(r["variant"], 0)]
    for r in tr:
        r["series"] = SERIES[(r["variant"], 1)]
    rows = ev + tr
    for r in rows:
        r["bits"] = bits_of(r)
    groups = {}
    for r in rows:
        groups.setdefault((r["series"], r["eval_hw.mismatch_rstd"], r["bits"]), []).append(r)
    md = ["# Phase 4: few-bit programming of the parameters (Oct 24, 2026)", "",
          "DAC model: a signed b-bit converter over the parameter range [−10, 10] (two's complement, step 20 / 2^b, "
          "includes 0). Evaluation on `wall_avoid_v1` (2048 rollouts). `bits = 0` is the unrounded analog circuit. "
          "Trained rows: mean over seeds with per-seed collision counts.", "",
          "| circuit | mismatch | bits | n | collisions per seed | collision rate (%) | speed (m/s) | min clearance (m) | quiet \\|ω\\| |",
          "|---|---|---|---|---|---|---|---|---|"]
    order = list(SERIES.values())
    for key in sorted(groups, key=lambda k: (order.index(k[0]), k[1], k[2])):
        sel = sorted(groups[key], key=lambda r: r["seed"])
        md.append(f"| {key[0]} | {key[1]:g} | {key[2]} | {len(sel)} | {', '.join(str(int(r['n_collided'])) for r in sel)} | "
                  f"{100 * np.mean([r['collision_rate'] for r in sel]):.2f} | {np.mean([r['mean_speed_mean'] for r in sel]):.3f} | "
                  f"{np.mean([r['min_clearance_mean'] for r in sel]):.3f} | {np.mean([r['quiet_turn_rate_mean'] for r in sel]):.3f} |")
    # Figure: collision rate vs bits, panels per mismatch; bits 0 drawn at x = 9 as "analog".
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mism = sorted({k[1] for k in groups})
    fig, axes = plt.subplots(1, len(mism), figsize=(5.4 * len(mism), 4.0), squeeze=False, sharey=True)
    styles = {order[0]: dict(color="0.4", marker="o"), order[1]: dict(color="0.7", marker="^"),
              order[2]: dict(color="tab:blue", marker="s"), order[3]: dict(color="tab:red", marker="D", ls=":"),
              order[4]: dict(color="tab:red", marker="D", ls="--"), order[5]: dict(color="tab:red", marker="D")}
    for ax, m in zip(axes[0], mism):
        for s_name in order:
            pts = sorted([(k[2] if k[2] > 0 else 9, groups[k]) for k in groups if k[0] == s_name and k[1] == m])
            if not pts:
                continue
            xs = [b for b, _ in pts]
            ys = [100 * np.mean([r["collision_rate"] for r in sel]) for _, sel in pts]
            es = [100 * (np.std([r["collision_rate"] for r in sel], ddof=1) if len(sel) > 1 else 0) for _, sel in pts]
            ax.errorbar(xs, ys, yerr=es, label=s_name, capsize=3, lw=1.4, ms=5, **styles[s_name])
        ax.set_xticks([2, 3, 4, 5, 6, 8, 9]); ax.set_xticklabels(["2", "3", "4", "5", "6", "8", "analog"])
        ax.set_xlabel("bits per parameter"); ax.set_title(f"mismatch rstd = {m:g}", fontsize=10)
        ax.set_yscale("symlog", linthresh=1.0); ax.set_ylim(bottom=0); ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("collision rate (%)"); axes[0, 0].legend(fontsize=8)
    fig.suptitle("Few-bit programming: collision rate vs bits (symlog); error bars: std over seeds")
    fig.tight_layout(); fig.savefig(OUT / "phase4_fewbit.png", dpi=130); plt.close(fig)
    md += ["", "![few-bit](phase4_fewbit.png)", ""]
    (OUT / "phase4_fewbit.md").write_text("\n".join(md))
    print(f"wrote {OUT / 'phase4_fewbit.md'}")


if __name__ == "__main__":
    main()
