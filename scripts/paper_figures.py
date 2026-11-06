"""Paper figures and tables (WR3/WR4) from the sweep results.

Writes docs/results/paper/: fig_e1.pdf (T1 collision rate vs mismatch), fig_e3.pdf (T2 falls and success vs mismatch
at three noise levels), tab_validity.tex (T2 needs memory), tab_e2.tex (T2 vs circuit size). Every number comes from
runs.csv files written by scripts/sweep.py; the manifest (docs/results/manifest.md) lists the sweeps.
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("docs/results/paper")


def rows(sweep_dir):
    p = Path(sweep_dir) / "runs.csv"
    if not p.exists():
        return []
    out = []
    for r in csv.DictReader(open(p)):
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
        out.append(r)
    return out


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def cells(R, variant, key="failure_rate", pct=True):
    """mean and error (std over seeds, or 1.96 x cluster SE for a single run) per (noise, rstd)."""
    by = defaultdict(list)
    for r in R:
        if r["variant"] == variant:
            by[(r["eval_hw.noise_std"], r["eval_hw.mismatch_rstd"])].append(r)
    out = {}
    for k, rr in by.items():
        v = np.array([_num(r.get(key)) for r in rr]) * (100 if pct else 1)
        if len(rr) > 1:
            err = np.nanstd(v, ddof=1)
        else:
            se = _num(rr[0].get("se_cluster" if key in ("failure_rate", "collision_rate") else f"{key}_se_cluster"))
            err = 1.96 * (0.0 if np.isnan(se) else se) * (100 if pct else 1)
        out[k] = (np.nanmean(v), err, len(rr))
    return out


def fig_e1():
    R = rows("runs/phase3_core") + rows("runs/phase3_ext")
    series = [("trained", "trained under mismatch", "tab:blue", "s", "-"), ("ideal_then", "trained ideally (B2)", "tab:orange", "D", "-"),
              ("hand_g6", "hand circuit, gain 6 (B1)", "0.35", "o", "-"), ("hand_g2", "hand circuit, gain 2 (B1)", "0.65", "^", "-")]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for var, label, color, marker, ls in series:
        c = cells(R, var, key="collision_rate")      # the wall task's rate column (older runs have no failure_rate)
        xs = sorted(k[1] for k in c if k[0] == 0.0)
        ys = [c[(0.0, x)][0] for x in xs]; es = [c[(0.0, x)][1] for x in xs]
        ax.errorbar(xs, ys, yerr=es, label=label, color=color, marker=marker, ms=4, lw=1.2, ls=ls, capsize=2)
    ax.axhline(0, color="k", lw=0.8, ls="--", label="digital reflex")
    ax.set_xlabel("mismatch $\\sigma_m$"); ax.set_ylabel("collision rate (%)"); ax.set_ylim(-0.5, 20)
    ax.legend(fontsize=6.5, frameon=False); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "fig_e1.pdf"); fig.savefig(OUT / "fig_e1.png", dpi=200)


def fig_e3():
    C, C2, C4 = rows("runs/ledge_C"), rows("runs/ledge_C2"), rows("runs/ledge_C4")
    hand = {**cells(C, "A1"), **cells(C, "A1n")}; hand_s = {**cells(C, "A1", "encounter_success", False), **cells(C, "A1n", "encounter_success", False)}
    tr = {**cells(C2, "T1"), **cells(C2, "T1n")}; tr_s = {**cells(C2, "T1", "encounter_success", False), **cells(C2, "T1n", "encounter_success", False)}
    idl = {**cells(C4, "T1d"), **cells(C4, "T1dn")}; idl_s = {**cells(C4, "T1d", "encounter_success", False), **cells(C4, "T1dn", "encounter_success", False)}
    d1 = cells(C, "D1", "encounter_success", False)
    d1_s = next(iter(d1.values()))[0] if d1 else None
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.6), sharex="col", sharey="row")
    for j, noise in enumerate((0.0, 0.2, 0.5)):
        for i, (data, ylabel) in enumerate([((hand, tr, idl), "fall rate (%)"), ((hand_s, tr_s, idl_s), "per-encounter success")]):
            ax = axes[i, j]
            for d, label, color, marker in zip(data, ("hand analog timer (B1)", "trained in cell", "trained ideally (B2)"), ("0.35", "tab:blue", "tab:orange"), ("o", "s", "D")):
                xs = sorted(k[1] for k in d if k[0] == noise)
                if not xs:
                    continue
                ax.errorbar(xs, [d[(noise, x)][0] for x in xs], yerr=[d[(noise, x)][1] for x in xs], label=label, color=color, marker=marker, ms=4, lw=1.2, capsize=2)
            if i == 1 and d1_s is not None:
                ax.axhline(d1_s, color="k", lw=0.8, ls="--", label="digital timer")
            if i == 0:
                ax.axhline(0, color="k", lw=0.8, ls="--", label="digital timer")
                ax.set_title(f"noise std {noise:g}", fontsize=9)
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=8)
            if i == 1:
                ax.set_xlabel("mismatch $\\sigma_m$", fontsize=8)
            ax.tick_params(labelsize=7); ax.grid(alpha=0.3)
    axes[0, 0].set_ylim(-1, 40); axes[1, 0].set_ylim(-0.02, 1.05)
    axes[0, 0].legend(fontsize=6, frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "fig_e3.pdf"); fig.savefig(OUT / "fig_e3.png", dpi=200)


def fmt_seeds(vals, nd=2):
    """Per-seed values; a dash marks a run with no valid encounter (the controller never reaches the edge)."""
    return ", ".join("--" if (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}" for v in vals)


def tab_validity():
    A = rows("runs/ledge_A")
    lines = ["\\begin{tabular}{llcc}", "\\toprule", "controller & memory & success & falls (\\%) \\\\", "\\midrule"]
    def best(fam, key="encounter_success"):
        sel = [r for r in A if r["variant"] == fam and r["eval_hw.mismatch_rstd"] == 0.0]
        return max(sel, key=lambda r: r[key]) if sel else None
    for fam, name, mem in (("D0", "hand-designed map, digital", "none"), ("A0", "hand-designed circuit, no self-coupling", "none"),
                           ("A0w", "hand-designed circuit, motor self-coupling", "motor cells"), ("A1", "hand analog timer (B1)", "latch cell"),
                           ("D1", "digital timer", "two states")):
        b = best(fam)
        if b:
            lines.append(f"{name} & {mem} & {b['encounter_success']:.2f} & {100 * b['failure_rate']:.1f} \\\\")
    B3 = rows("runs/ledge_B3b")
    if B3:
        for h in sorted({int(r["mlp.hidden"]) for r in B3}):
            sel = sorted([r for r in B3 if int(r["mlp.hidden"]) == h], key=lambda r: r["seed"])
            lines.append(f"trained map (B3), {h} hidden units & none & {fmt_seeds([_num(r['encounter_success']) for r in sel])} & {fmt_seeds([100 * _num(r['failure_rate']) for r in sel], 1)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tab_validity.tex").write_text("\n".join(lines) + "\n")


def tab_e2():
    B2 = rows("runs/ledge_B2"); N6 = rows("runs/ledge_E2n6b")
    lines = ["\\begin{tabular}{lccc}", "\\toprule", "circuit & cells & success per seed & falls per seed (\\%) \\\\", "\\midrule"]
    for var, name, n in (("T0", "trained, no hidden cell", 2), ("T1", "trained, one hidden cell", 3), ("T2", "trained, two hidden cells", 4), ("T1w", "trained from the hand design", 3)):
        sel = sorted([r for r in B2 if r["variant"] == var], key=lambda r: r["seed"])
        if sel:
            lines.append(f"{name} & {n} & {fmt_seeds([r['encounter_success'] for r in sel])} & {fmt_seeds([100 * r['failure_rate'] for r in sel], 1)} \\\\")
    sel = sorted([r for r in N6 if r["variant"] == "T3"], key=lambda r: r["seed"])
    if sel:
        lines.append(f"trained, four hidden cells & 6 & {fmt_seeds([r['encounter_success'] for r in sel])} & {fmt_seeds([100 * r['failure_rate'] for r in sel], 1)} \\\\")
    C = rows("runs/ledge_C")
    for var, name, n in (("A1", "hand analog timer (B1)", 3), ("D1", "digital timer", "--")):
        sel = [r for r in C if r["variant"] == var and r["eval_hw.mismatch_rstd"] in (0.05, 0.0) and r["eval_hw.noise_std"] == 0.0]
        sel = sorted(sel, key=lambda r: r["eval_hw.mismatch_rstd"])
        if sel:
            r = sel[-1] if var == "A1" else sel[0]
            lines.append(f"{name} & {n} & {r['encounter_success']:.2f} & {100 * r['failure_rate']:.1f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tab_e2.tex").write_text("\n".join(lines) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig_e1(); fig_e3(); tab_validity(); tab_e2()
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
