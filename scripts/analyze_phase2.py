"""Phase 2 analysis: did the new objective remove the loopholes?

Reads the Phase 2 sweeps under runs/ (tier 1, tier 2, validation grid, noise
confirmation, hand-gain selection) and the hand-reflex reference runs, applies
the pre-registered acceptance test to every random-init seed of the primary
loss, and writes docs/results/phase2_objective.md plus figures.

Acceptance per seed (vs the hand reflex in the circuit, same 64 chips x 32 poses):
  1. paired collision-rate difference: upper 95 % bound (delta + 1.96 se_cluster) <= 1 percentage point
  2. |mean speed - 0.20 m/s| <= 0.01
  3. quiet-time turn rate <= 0.15 rad/s
Goal met if >= 4 of 5 seeds pass.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from reflexbot.summary import paired_collision_delta

OUT = Path("docs/results")
ARMS_T1 = ["B_random", "B_warm", "A_nobarrier", "A_nogate", "legacy300"]
ARMS_T2 = ["B_nogate", "B_wturn0", "B_w30", "B_gatedcruise", "A_hinge10", "C_spec_g2", "C_spec_g4"]
LABELS = {"B_random": "barrier (primary), random init", "B_warm": "barrier, warm start (gain 2)",
          "A_nobarrier": "no barrier", "A_nogate": "no barrier, no gate", "legacy300": "legacy loss, 300 steps",
          "B_nogate": "barrier, ungated turn", "B_wturn0": "barrier, no turn term", "B_w30": "barrier, w_cruise 30",
          "B_gatedcruise": "barrier, gated cruise", "A_hinge10": "no barrier, margin 0.10",
          "C_spec_g2": "spec clone, gain 2", "C_spec_g4": "spec clone, gain 4"}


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


def rollouts(run_dir):
    return np.load(Path(run_dir) / "eval_rollouts.npz")


def acceptance(trained_dirs, ref_dir, tol_pp=0.01, speed_tol=0.01, quiet_max=0.15):
    ref = rollouts(ref_dir)
    out = []
    for d in trained_dirs:
        ro = rollouts(d)
        delta, se = paired_collision_delta(ro["collided"], ref["collided"])
        speed = float(ro["mean_speed"].mean()); quiet = float(ro["quiet_turn_rate"].mean())
        t1, t2, t3 = delta + 1.96 * se <= tol_pp, abs(speed - 0.20) <= speed_tol, quiet <= quiet_max
        out.append({"run": Path(d).name, "collisions": int(ro["collided"].sum()), "delta_pp": 100 * delta,
                    "upper_pp": 100 * (delta + 1.96 * se), "speed": speed, "quiet_turn_rate": quiet,
                    "pass_collisions": t1, "pass_speed": t2, "pass_quiet": t3, "pass": t1 and t2 and t3})
    return out


def arm_table(rows, arms, ref_rows=()):
    lines = ["| arm | seeds | collisions / 2048 (per seed) | collision rate mean ± std | speed (m/s) | min clearance (m) | quiet \\|ω\\| (rad/s) | cruise fraction | near-wall fraction |",
             "|---|---|---|---|---|---|---|---|---|"]
    def fmt_arm(name, sel):
        sel = sorted(sel, key=lambda r: r["seed"])
        cr = np.array([r["collision_rate"] for r in sel])
        return (f"| {LABELS.get(name, name)} | {len(sel)} | {', '.join(str(int(r['n_collided'])) for r in sel)} | "
                f"{100 * cr.mean():.2f} ± {100 * cr.std(ddof=1) if len(cr) > 1 else 0:.2f} % | "
                f"{np.mean([r['mean_speed_mean'] for r in sel]):.3f} | {np.mean([r['min_clearance_mean'] for r in sel]):.3f} | "
                f"{np.mean([r['quiet_turn_rate_mean'] for r in sel]):.3f} | {np.mean([r['cruise_fraction_mean'] for r in sel]):.2f} | "
                f"{np.mean([r['near_wall_fraction_mean'] for r in sel]):.2f} |")
    for a in arms:
        sel = [r for r in rows if r["variant"] == a]
        if sel:
            lines.append(fmt_arm(a, sel))
    for name, sel in ref_rows:
        if sel:
            lines.append(fmt_arm(name, sel))
    return "\n".join(lines)


def strip_plot(rows, arms, out, refs=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    metrics = [("collision_rate", "collision rate (%)", 100), ("mean_speed_mean", "mean speed (m/s)", 1),
               ("quiet_turn_rate_mean", "quiet-time |turn rate| (rad/s)", 1)]
    for ax, (m, label, scale) in zip(axes, metrics):
        for i, a in enumerate(arms):
            sel = [r for r in rows if r["variant"] == a]
            ys = [scale * r[m] for r in sel]
            ax.scatter([i] * len(ys) + np.linspace(-0.12, 0.12, len(ys)), ys, s=22, zorder=3)
        for name, val, style in (refs or {}).get(m, []):
            ax.axhline(scale * val, ls=style, color="k", lw=1, label=name)
        ax.set_xticks(range(len(arms))); ax.set_xticklabels([LABELS.get(a, a).replace(", ", ",\n") for a in arms], fontsize=7, rotation=0)
        ax.set_ylabel(label); ax.grid(alpha=0.3, axis="y")
        if refs and m in refs:
            ax.legend(fontsize=7)
    if "mean_speed_mean" in [m for m, _, _ in metrics]:
        axes[1].axhline(0.20, color="k", lw=0.8, ls=":")
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", default="runs/phase3_core/hand_g6__rstd0.05__noise0.0__s0",
                   help="hand reflex in the circuit on the eval set at the Phase 2 hardware")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t1, t2 = load_rows("runs/phase2_tier1"), load_rows("runs/phase2_tier2")
    val, noise, hg = load_rows("runs/phase2_val"), load_rows("runs/phase2_noise_confirm"), load_rows("runs/phase2_hand_gain")
    core = load_rows("runs/phase3_core")
    hand6 = [r for r in core if r["variant"] == "hand_g6" and r["eval_hw.mismatch_rstd"] == 0.05 and r["eval_hw.noise_std"] == 0]
    hand2 = [r for r in t1 if r["variant"] == "hand_g2"]
    digital = [r for r in t1 if r["variant"] == "digital_g2"]
    md = ["# Phase 2: fixing the objective (Oct 24, 2026)", "",
          "All runs: 5 % mismatch, no noise, 300 Adam steps (batch 32, lr 0.05, clip 10), evaluated on the fixed set "
          "`wall_avoid_v1` (64 hardware instances × 32 start poses = 2048 rollouts). Seeds change the initial "
          "parameters, the training batches and the training hardware draws; the evaluation set is identical for every run.", ""]
    md += ["## Tier 1: primary loss and its main ablations", "", arm_table(t1, ARMS_T1, [("hand reflex in circuit, gain 6", hand6), ("hand reflex in circuit, gain 2", hand2), ("hand reflex, digital, gain 2", digital)]), ""]
    strip_plot(t1, ARMS_T1, OUT / "phase2_tier1.png",
               refs={"collision_rate": [("hand gain 2 (circuit)", hand2[0]["collision_rate"], "--")] if hand2 else [],
                     "quiet_turn_rate_mean": [("hand gain 2 (circuit)", hand2[0]["quiet_turn_rate_mean"], "--")] if hand2 else []})
    md += ["![tier 1](phase2_tier1.png)", ""]
    if t2:
        md += ["## Tier 2: further ablations", "", arm_table(t2, ARMS_T2), ""]
        strip_plot(t2, [x for x in ARMS_T2 if any(r["variant"] == x for r in t2)], OUT / "phase2_tier2.png")
        md += ["![tier 2](phase2_tier2.png)", ""]
    if Path(a.ref).exists():
        dirs = sorted(Path("runs/phase2_tier1").glob("B_random__s*"))
        acc = acceptance(dirs, a.ref)
        md += [f"## Acceptance test (reference: `{Path(a.ref).name}`)", "",
               "| seed run | collisions | paired Δ (pp) | upper 95 % (pp) | speed | quiet \\|ω\\| | pass |", "|---|---|---|---|---|---|---|"]
        for r in acc:
            md.append(f"| {r['run']} | {r['collisions']} | {r['delta_pp']:+.2f} | {r['upper_pp']:+.2f} | {r['speed']:.3f} | {r['quiet_turn_rate']:.3f} | {'yes' if r['pass'] else 'NO'} |")
        n_pass = sum(r["pass"] for r in acc)
        md += ["", f"**{n_pass} of {len(acc)} seeds pass** (goal: at least 4 of 5).", ""]
    if val:
        md += ["## Validation grid (val set 16 × 16, 150 steps, 2 seeds): sensitivity to the new constants", "",
               "| variant | collisions (per seed) | speed | min clearance | quiet \\|ω\\| |", "|---|---|---|---|---|"]
        for v in sorted({r["variant"] for r in val}):
            sel = sorted([r for r in val if r["variant"] == v], key=lambda r: r["seed"])
            md.append(f"| {v} | {', '.join(str(int(r['n_collided'])) for r in sel)} / {int(sel[0]['n_rollouts'])} | "
                      f"{np.mean([r['mean_speed_mean'] for r in sel]):.3f} | {np.mean([r['min_clearance_mean'] for r in sel]):.3f} | "
                      f"{np.mean([r['quiet_turn_rate_mean'] for r in sel]):.3f} |")
        md.append("")
    if noise:
        md += ["## Confirmation under transient noise (train and eval at mismatch 0.05, noise 0.05)", "",
               arm_table(noise, ["B_random_noise"]), ""]
    if hg:
        md += ["## Hand-reflex gain selection (validation set, eval only)", "",
               "| gain | mismatch | collisions / 256 | min clearance | quiet \\|ω\\| |", "|---|---|---|---|---|"]
        for r in sorted(hg, key=lambda r: (r["eval_hw.mismatch_rstd"], r["ctrl.turn_away_gain"])):
            md.append(f"| {r['ctrl.turn_away_gain']:g} | {r['eval_hw.mismatch_rstd']:g} | {int(r['n_collided'])} | "
                      f"{r['min_clearance_mean']:.3f} | {r['quiet_turn_rate_mean']:.3f} |")
        md += ["", "Rule (pre-registered): the smallest gain with the fewest collisions at mismatch 0.3 is the Phase 3 hand "
               "baseline; gain 2 (the Oct 20 baseline) is kept as the historical row.", ""]
    (OUT / "phase2_objective.md").write_text("\n".join(md))
    print(f"wrote {OUT / 'phase2_objective.md'}")


if __name__ == "__main__":
    main()
