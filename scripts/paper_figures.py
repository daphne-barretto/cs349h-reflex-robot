"""Paper figures and tables (WR3/WR4) from the sweep results.

Writes docs/results/paper/: fig_e1 (T1 collision rate vs mismatch), fig_e3 (T2 falls and success vs mismatch at three noise levels), fig_selected (validation-selected circuits vs the hand timer), fig_warmstart (random start vs adapted 5 % circuit), fig_e5 (controller time scale), each as PDF and PNG; tab_validity.tex, tab_t2.tex, tab_t2_full.tex, tab_e2.tex, tab_e4.tex, tab_selected.tex. Every number comes from
runs.csv files written by scripts/sweep.py; the manifest (docs/results/manifest.md) lists the sweeps.

Error bars of fig_e1 and fig_e3. A trained series (five seeds per point): the sample standard deviation over the seeds
(n - 1 in the denominator), which is 1.118 times the population standard deviation that the "mean ± sd" columns of
wr4_tables.md print. A hand design (one run per point): 1.96 x the cluster standard error over the rollouts of that run.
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


ZERO_FOR_NO_ENCOUNTER = True      # a seed with no valid encounter counts as success 0 (the rule of every table)


def cells(R, variant, key="failure_rate", pct=True):
    """mean and error (std over seeds, or 1.96 x cluster SE for a single run) per (noise, rstd).

    The success of a seed that has no valid encounter (the robot never reaches the edge in time) is undefined in
    runs.csv; it counts as 0 here, as in the tables. ZERO_FOR_NO_ENCOUNTER = False gives the earlier behaviour
    (such seeds left out of the mean), which scripts/number_changes.py uses to list what the rule changed.
    """
    by = defaultdict(list)
    for r in R:
        if r["variant"] == variant:
            by[(r["eval_hw.noise_std"], r["eval_hw.mismatch_rstd"])].append(r)
    out = {}
    for k, rr in by.items():
        v = np.array([_num(r.get(key)) for r in rr]) * (100 if pct else 1)
        if key == "encounter_success" and ZERO_FOR_NO_ENCOUNTER:
            v = np.where(np.isnan(v), 0.0, v)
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
    """E3, paper layout: falls (top) and success (bottom) against mismatch at three noise levels, one legend below."""
    C, C2, C4 = rows("runs/ledge_C"), rows("runs/ledge_C2"), rows("runs/ledge_C4")
    hand = {**cells(C, "A1"), **cells(C, "A1n")}; hand_s = {**cells(C, "A1", "encounter_success", False), **cells(C, "A1n", "encounter_success", False)}
    tr = {**cells(C2, "T1"), **cells(C2, "T1n")}; tr_s = {**cells(C2, "T1", "encounter_success", False), **cells(C2, "T1n", "encounter_success", False)}
    idl = {**cells(C4, "T1d"), **cells(C4, "T1dn")}; idl_s = {**cells(C4, "T1d", "encounter_success", False), **cells(C4, "T1dn", "encounter_success", False)}
    d1 = cells(C, "D1", "encounter_success", False)
    d1_s = next(iter(d1.values()))[0] if d1 else None
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.6), sharex="col", sharey="row")
    for j, noise in enumerate((0.0, 0.2, 0.5)):
        for i, (data, ylabel) in enumerate([((hand, tr, idl), "falls (%)"), ((hand_s, tr_s, idl_s), "success")]):
            ax = axes[i, j]
            for d, label, color, marker in zip(data, ("hand analog timer (B1)", "trained at that setting", "trained ideally (B2)"), ("0.35", "tab:blue", "tab:orange"), ("o", "s", "D")):
                xs = sorted(k[1] for k in d if k[0] == noise)
                if not xs:
                    continue
                ax.errorbar(xs, [d[(noise, x)][0] for x in xs], yerr=[d[(noise, x)][1] for x in xs], label=label, color=color, marker=marker, ms=4.5, lw=1.4, capsize=2.5)
            if i == 1 and d1_s is not None:
                ax.axhline(d1_s, color="k", lw=0.9, ls="--", label="digital timer")
            if i == 0:
                ax.axhline(0, color="k", lw=0.9, ls="--", label="digital timer")
                ax.set_title(f"noise std {noise:g}", fontsize=10)
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=10)
            if i == 1:
                ax.set_xlabel("mismatch $\\sigma_m$", fontsize=10)
            ax.tick_params(labelsize=9); ax.grid(alpha=0.3)
    axes[0, 0].set_ylim(-2.5, 42); axes[1, 0].set_ylim(-0.06, 1.2)        # every error-bar end and marker inside the frame
    by_label = {}
    for ax in axes.ravel():                               # one entry per series, whichever panel has it
        for h, lab in zip(*ax.get_legend_handles_labels()):
            by_label.setdefault(lab, h)
    order = [k for k in ("hand analog timer (B1)", "trained at that setting", "trained ideally (B2)", "digital timer") if k in by_label]
    fig.legend([by_label[k] for k in order], order, fontsize=9, frameon=False, ncol=len(order), loc="lower center", bbox_to_anchor=(0.5, 0.0),
               handletextpad=0.5, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(OUT / "fig_e3.pdf"); fig.savefig(OUT / "fig_e3.png", dpi=200); plt.close(fig)


def fmt_seeds(vals, nd=2):
    """Per-seed values separated by slashes; identical values collapse to one with the seed count; a dash marks a run
    with no valid encounter (the controller never reaches the edge)."""
    txt = ["--" if (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}" for v in vals]
    if len(txt) > 1 and len(set(txt)) == 1:
        return f"{txt[0]} ($\\times${len(txt)})"
    return "/".join(txt)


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


def tab_t2():
    """One T2 table: the memoryless controllers (hand designs on the validation set, trained maps on the held-out set,
    ideal hardware) collapsed to one line, the timers on ideal hardware, then every controller at 5% mismatch on the
    held-out set, per seed."""
    A = rows("runs/ledge_A"); B3 = rows("runs/ledge_B3b"); B2 = rows("runs/ledge_B2"); N6 = rows("runs/ledge_E2n6b"); C = rows("runs/ledge_C")
    import math
    def best(fam, rstd=0.0):
        sel = [r for r in A if r["variant"] == fam and r["eval_hw.mismatch_rstd"] == rstd]
        return max(sel, key=lambda r: r["encounter_success"]) if sel else None
    lines = ["\\setlength{\\tabcolsep}{3pt}\\begin{tabular}{lcc}", "\\toprule", "controller & success per seed & falls (\\%) \\\\", "\\midrule",
             "\\multicolumn{3}{l}{\\textit{ideal hardware}} \\\\"]
    memless = [best("D0"), best("A0")]
    succ = [_num(r["encounter_success"]) for r in B3]; falls = [100 * _num(r["failure_rate"]) for r in B3]
    n_fall = sum(1 for f in falls if f > 50)
    hand_ok = all(b is not None and b["encounter_success"] == 0.0 for b in memless)
    assert hand_ok, "a hand memoryless map has non-zero success: the row text '0.00 on every run' would be wrong"
    lines.append(f"memoryless maps, hand and trained B3 ({2 + len(B3)} runs) & 0.00 on every run & 0.0 ({2 + len(B3) - n_fall}), 100.0 ({n_fall}) \\\\")
    for fam, name in (("A0w", "hand circuit, 2 cells, motor self-coupling"), ("A1", "hand analog timer B1, 3 cells, latch"), ("D1", "digital timer, two states")):
        b = best(fam)
        if b:
            lines.append(f"{name} & {b['encounter_success']:.2f} & {100 * b['failure_rate']:.1f} \\\\")
    lines += ["\\midrule", "\\multicolumn{3}{l}{\\textit{5\\% mismatch, held-out set}} \\\\"]
    for var, name in (("T0", "trained, 2 cells (no hidden cell)"), ("T1", "trained, 3 cells (one hidden cell)"),
                      ("T2", "trained, 4 cells"), ("T1w", "trained, 3 cells, from the hand design")):
        sel = sorted([r for r in B2 if r["variant"] == var], key=lambda r: r["seed"])
        if sel:
            lines.append(f"{name} & {fmt_seeds([r['encounter_success'] for r in sel])} & {fmt_seeds([100 * r['failure_rate'] for r in sel], 1)} \\\\")
    sel = sorted([r for r in N6 if r["variant"] == "T3"], key=lambda r: r["seed"])
    if sel:
        lines.append(f"trained, 6 cells & {fmt_seeds([r['encounter_success'] for r in sel])} & {fmt_seeds([100 * r['failure_rate'] for r in sel], 1)} \\\\")
    for var, name in (("A1", "hand analog timer B1"), ("D1", "digital timer")):
        sel = [r for r in C if r["variant"] == var and r["eval_hw.mismatch_rstd"] in (0.05, 0.0) and r["eval_hw.noise_std"] == 0.0]
        sel = sorted(sel, key=lambda r: r["eval_hw.mismatch_rstd"])
        if sel:
            r = sel[-1] if var == "A1" else sel[0]
            lines.append(f"{name} & {r['encounter_success']:.2f} & {100 * r['failure_rate']:.1f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tab_t2_full.tex").write_text("\n".join(lines) + "\n")
    # compact version (tab_t2.tex): the 5 % block only, without the warm-start arm
    i = next(k for k, ln in enumerate(lines) if "5\\% mismatch" in ln)
    compact = lines[:4] + [ln for ln in lines[i + 1:] if "from the hand design" not in ln]
    (OUT / "tab_t2.tex").write_text("\n".join(compact) + "\n")


def tab_e4():
    """E4: the stage-2 three-cell circuit (B2 T1) rounded to b bits after training, and trained with b-bit parameters
    from the same warm start; b0 is the same extra training without quantization (control)."""
    R = rows("runs/ledge_E4_round"); T = rows("runs/ledge_E4_train")
    import os
    C = rows("runs/ledge_E4_cont") if os.path.exists("runs/ledge_E4_cont/runs.csv") else []
    B2 = rows("runs/ledge_B2")
    lines = ["\\setlength{\\tabcolsep}{3pt}\\begin{tabular}{lcccc}", "\\toprule",
             "bits & \\multicolumn{2}{c}{rounded after training} & \\multicolumn{2}{c}{trained at $b$ bits} \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
             " & success per seed & falls (\\%) & success per seed & falls (\\%) \\\\", "\\midrule"]
    def cell(sel):
        if not sel:
            return "--", "--"
        return fmt_seeds([r["encounter_success"] for r in sel]), fmt_seeds([100 * r["failure_rate"] for r in sel], 1)
    sel = sorted([r for r in B2 if r["variant"] == "T1"], key=lambda r: r["seed"])
    a, b = cell(sel)
    c, d = cell(sorted([r for r in C if r["variant"] == "b0"], key=lambda r: r["seed"]))
    lines.append(f"continuous & {a} & {b} & {c} & {d} \\\\")
    for bits in (6, 4, 3, 2, 1):
        a, b = cell(sorted([r for r in R if r["variant"] == f"b{bits}"], key=lambda r: r["seed"]))
        c, d = cell(sorted([r for r in T if r["variant"] == f"b{bits}"], key=lambda r: r["seed"]))
        lines.append(f"{bits} & {a} & {b} & {c} & {d} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tab_e4.tex").write_text("\n".join(lines) + "\n")


def _selected(val_dir, src, variant, rstd=None):
    """Held-out rows of one cell and the seed selected on the validation set (rule of scripts/val_select.py)."""
    import csv as _csv
    vp = Path(val_dir) / "runs.csv"
    if not vp.exists():
        return [], None
    val = [r for r in _csv.DictReader(open(vp)) if r["run"].startswith(src + "__") and r["variant"] == variant
           and (rstd is None or abs(float(r["eval_hw.mismatch_rstd"]) - rstd) < 1e-9) and abs(float(r["eval_hw.noise_std"])) < 1e-9]
    test = {r["run"]: r for r in _csv.DictReader(open(Path("runs") / src / "runs.csv"))}
    cands = []
    for r in val:
        t = test.get(r["run"].split("__", 1)[1])
        if t is not None:
            vs = _num(r["encounter_success"]); vs = 0.0 if np.isnan(vs) else vs
            cands.append((-round(vs / 0.005), _num(r["failure_rate"]), int(r["seed"]), t))
    if not cands:
        return [], None
    return [c[3] for c in cands], sorted(cands, key=lambda c: c[:3])[0][3]


def fig_selected():
    """Validation-selected circuits against the hand analog timer over mismatch: ledge (left) and bump (right);
    success (top) and falls or crashes (bottom). Small markers are the individual seeds."""
    M = (0.05, 0.1, 0.2, 0.3)
    arms = {"ledge": [("trained, fixed $\\tau$ (selected)", "C0", lambda m: _selected("runs/ledge_val_cells", "ledge_C2", "T1", m)),
                      ("trained, trainable $\\tau$ (selected)", "C1",
                       lambda m: _selected("runs/ledge_val_5pct", "ledge_E6tau2", "T1r") if m == 0.05 else _selected("runs/ledge_val_cells", "ledge_E6c2", f"T1r_m{int(round(m * 100))}"))],
            "bump": [("trained, fixed $\\tau$ (selected)", "C0",
                      lambda m: _selected("runs/bump_val_5pct", "bump_B2", "T1") if m == 0.05 else _selected("runs/bump_val_cells", "bump_C2", f"T1_m{int(round(m * 100))}")),
                     ("trained, trainable $\\tau$ (selected)", "C1",
                      lambda m: _selected("runs/bump_val_5pct", "bump_B2", "T1r") if m == 0.05 else _selected("runs/bump_val_cells", "bump_C2", f"T1r_m{int(round(m * 100))}"))]}
    hand = {"ledge": [r for r in rows("runs/ledge_C") if r["variant"] == "A1" and r["eval_hw.noise_std"] == 0.0],
            "bump": [r for r in rows("runs/bump_H") if r["variant"] == "A1"]}
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 3.6), sharex=True)
    for j, task in enumerate(("ledge", "bump")):
        for i, (col, sc, ylabel) in enumerate((("encounter_success", 1.0, "per-encounter success"), ("failure_rate", 100.0, "falls (%)" if task == "ledge" else "crashes (%)"))):
            ax = axes[i, j]
            hx = [m for m in M if any(abs(r["eval_hw.mismatch_rstd"] - m) < 1e-9 for r in hand[task])]
            hy = [sc * next(r[col] for r in hand[task] if abs(r["eval_hw.mismatch_rstd"] - m) < 1e-9) for m in hx]
            ax.plot(hx, hy, "s--", color="0.25", label="hand analog timer", ms=4, lw=1.2)
            for label, color, get in arms[task]:
                xs, ys = [], []
                for m in M:
                    allr, pick = get(m)
                    if pick is None:
                        continue
                    for r in allr:
                        v = _num(r[col]); v = 0.0 if np.isnan(v) else v
                        ax.plot([m], [sc * v], ".", color=color, alpha=0.35, ms=5)
                    v = _num(pick[col]); xs.append(m); ys.append(sc * (0.0 if np.isnan(v) else v))
                ax.plot(xs, ys, "o-", color=color, label=label, ms=4, lw=1.4)
            ax.set_ylabel(ylabel, fontsize=8); ax.tick_params(labelsize=7); ax.grid(alpha=0.25)
            if i == 0:
                ax.set_title("ledge escape" if task == "ledge" else "bump escape (4 cm tolerance)", fontsize=9); ax.set_ylim(-0.03, 1.03)
            else:
                ax.set_xlabel("mismatch $\\sigma_m$", fontsize=8)
    axes[0, 0].legend(fontsize=6, frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(OUT / "fig_selected.pdf"); fig.savefig(OUT / "fig_selected.png", dpi=200); plt.close(fig)


def fig_warmstart():
    """Ledge escape in the 10 / 20 / 30 % mismatch cells: every seed's held-out success when the circuit is trained
    from a random start in the cell (circles) and when the 5 % circuit is adapted in the cell (squares), per circuit
    family. One marker per seed; the dashed segments are the hand analog timer."""
    M = (0.1, 0.2, 0.3)
    C, C2, C5b, E6c, E6rc2, E6rc3, E6rc4 = (rows(f"runs/{n}") for n in ("ledge_C", "ledge_C2", "ledge_C5b", "ledge_E6c2", "ledge_E6rc2",
                                                                         "ledge_E6rc3", "ledge_E6rc4"))
    def cell(R, variant, m=None):
        out = [r for r in R if r["variant"] == variant and (m is None or (abs(r["eval_hw.mismatch_rstd"] - m) < 1e-9 and r["eval_hw.noise_std"] == 0.0))]
        return sorted(out, key=lambda r: r["seed"])
    tag = lambda m: f"m{int(round(m * 100))}"
    fams = [("2 cells", lambda m: cell(C5b, "T0", m), lambda m: cell(E6rc4, f"T0_w_{tag(m)}")),
            ("3 cells", lambda m: cell(C2, "T1", m), lambda m: cell(E6rc4, f"T1_w_{tag(m)}")),
            ("3 cells, trainable $\\tau$", lambda m: cell(E6c, f"T1r_{tag(m)}"), lambda m: cell(E6rc4, f"T1r_w_{tag(m)}")),
            ("2 cells, no recurrence,\ntrainable $\\tau$", lambda m: cell(E6rc2, f"T0nr_r_{tag(m)}"), lambda m: cell(E6rc3, f"T0nr_r_w_{tag(m)}"))]
    scratch_c, warm_c, ink, muted = "#eb6834", "#2a78d6", "#0b0b0b", "#52514e"     # colours: random start (orange), warm start (blue), text, muted grey
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.25), sharey=True)
    for ax, (title, scratch, warm) in zip(axes, fams):
        for j, m in enumerate(M):
            h = cell(C, "A1", m)
            if h:
                ax.plot([j - 0.38, j + 0.38], [h[0]["encounter_success"]] * 2, color=muted, lw=1.0, ls=(0, (3, 2)), zorder=1,
                        label="hand analog timer" if j == 0 else None)
            for get, dx, color, marker, label in ((scratch, -0.19, scratch_c, "o", "random start in the cell"),
                                                  (warm, 0.19, warm_c, "s", "5 % circuit adapted in the cell")):
                S = get(m)
                v = [0.0 if np.isnan(_num(r["encounter_success"])) else _num(r["encounter_success"]) for r in S]
                if not v:
                    continue
                xs = [j + dx + 0.055 * (int(r["seed"]) - 2) for r in S]
                ax.plot(xs, v, marker, color=color, ms=4.2, mec="white", mew=0.6, ls="none", zorder=3, label=label if j == 0 else None)
        ax.set_title(title, fontsize=8, color=ink)
        ax.set_xticks(range(len(M))); ax.set_xticklabels([f"{int(round(100 * m))} %" for m in M], fontsize=7)
        ax.set_xlim(-0.55, len(M) - 0.45); ax.set_ylim(-0.04, 1.04)
        ax.tick_params(labelsize=7, colors=muted, length=2); ax.grid(axis="y", alpha=0.25, lw=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("0.6")
        ax.set_xlabel("mismatch $\\sigma_m$", fontsize=8, color=ink)
    axes[0].set_ylabel("per-encounter success", fontsize=8, color=ink)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(k) for k in ("random start in the cell", "5 % circuit adapted in the cell", "hand analog timer") if k in labels]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], fontsize=7, frameon=False, ncol=3, loc="upper center",
               bbox_to_anchor=(0.5, 1.02), handletextpad=0.4, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(OUT / "fig_warmstart.pdf"); fig.savefig(OUT / "fig_warmstart.png", dpi=200); plt.close(fig)


def fig_e5():
    """E5: every seed's held-out success when the controller's time scale is stretched by k (a robot k times faster):
    trained from a random start at that k (circles) and with the time-scale warm start k = 1 -> 2 -> 3 -> 4 (squares).
    A run without a judged encounter is drawn at 0 (the robot creeps and reaches the edge too late for the 8 s
    episode window to fit in the 12 s rollout)."""
    K = (2, 3, 4)
    A, D, W = rows("runs/ledge_E5a2"), rows("runs/ledge_E5d2"), rows("runs/ledge_E5w_test")
    def cell(R, variant):
        return sorted([r for r in R if r["variant"] == variant], key=lambda r: r["seed"])
    fams = [("analog, 2 cells", "T0", A), ("analog, 3 cells", "T1", A), ("sampled digital, period 12.5 k ms", "p12q0", D)]
    scratch_c, warm_c, ink, muted = "#eb6834", "#2a78d6", "#0b0b0b", "#52514e"
    fig, axes = plt.subplots(1, 3, figsize=(6.2, 2.25), sharey=True)
    for ax, (title, tag, scratch) in zip(axes, fams):
        for j, k in enumerate(K):
            for R, dx, color, marker, label in ((scratch, -0.19, scratch_c, "o", "random start at each k"),
                                                (W, 0.19, warm_c, "s", "warm start from the previous k")):
                S = cell(R, f"{tag}_k{k}")
                if not S:
                    continue
                v = [0.0 if np.isnan(_num(r["encounter_success"])) else _num(r["encounter_success"]) for r in S]
                xs = [j + dx + 0.055 * (int(r["seed"]) - 2) for r in S]
                ax.plot(xs, v, marker, color=color, ms=4.2, mec="white", mew=0.6, ls="none", zorder=3, label=label if j == 0 else None)
        ax.set_title(title, fontsize=8, color=ink)
        ax.set_xticks(range(len(K))); ax.set_xticklabels([f"{k}" for k in K], fontsize=7)
        ax.set_xlim(-0.55, len(K) - 0.45); ax.set_ylim(-0.04, 1.04)
        ax.tick_params(labelsize=7, colors=muted, length=2); ax.grid(axis="y", alpha=0.25, lw=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("0.6")
    axes[0].set_ylabel("per-encounter success", fontsize=8, color=ink)
    fig.supxlabel("time-scale factor $k$ (equivalent cruise speed $0.2\\,k$ m/s)", fontsize=8, color=ink, y=0.02)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.02), handletextpad=0.4, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93)); fig.savefig(OUT / "fig_e5.pdf"); fig.savefig(OUT / "fig_e5.png", dpi=200); plt.close(fig)


def tab_selected():
    """Validation-selected circuit per family and mismatch cell, held-out success (falls or crashes in %), for the
    two recipes (random start in the cell; 5 % circuit adapted in the cell), against the hand analog timer."""
    M = (0.1, 0.2, 0.3)
    tag = lambda m: f"m{int(round(m * 100))}"
    def cell(pick):
        if pick is None:
            return "--"
        v = _num(pick["encounter_success"]); v = 0.0 if np.isnan(v) else v
        return f"{v:.2f} ({100 * _num(pick['failure_rate']):.1f})"
    fams = [("two cells", "T0",
             lambda m: _selected("runs/ledge_val_cells", "ledge_C5b", "T0", m), lambda m: _selected("runs/ledge_val_cells", "ledge_E6rc4", f"T0_w_{tag(m)}"),
             lambda m: _selected("runs/bump_val_cells", "bump_Cm2", f"T0_{tag(m)}"), lambda m: _selected("runs/bump_val_cells", "bump_Cw", f"T0_w_{tag(m)}")),
            ("three cells", "T1",
             lambda m: _selected("runs/ledge_val_cells", "ledge_C2", "T1", m), lambda m: _selected("runs/ledge_val_cells", "ledge_E6rc4", f"T1_w_{tag(m)}"),
             lambda m: _selected("runs/bump_val_cells", "bump_C2", f"T1_{tag(m)}"), lambda m: _selected("runs/bump_val_cells", "bump_Cw", f"T1_w_{tag(m)}")),
            ("three cells, trainable $\\tau$", "T1r",
             lambda m: _selected("runs/ledge_val_cells", "ledge_E6c2", f"T1r_{tag(m)}"), lambda m: _selected("runs/ledge_val_cells", "ledge_E6rc4", f"T1r_w_{tag(m)}"),
             lambda m: _selected("runs/bump_val_cells", "bump_C2", f"T1r_{tag(m)}"), lambda m: _selected("runs/bump_val_cells", "bump_Cw", f"T1r_w_{tag(m)}"))]
    lines = ["\\begin{tabular}{llcccccc}", "\\toprule",
             " & & \\multicolumn{3}{c}{ledge escape} & \\multicolumn{3}{c}{bump escape (4 cm)} \\\\",
             "circuit & start of training in the cell & 10\\% & 20\\% & 30\\% & 10\\% & 20\\% & 30\\% \\\\", "\\midrule"]
    for name, _, ls, lw, bs, bw in fams:
        lines.append(f"{name} & random & " + " & ".join(cell(ls(m)[1]) for m in M) + " & " + " & ".join(cell(bs(m)[1]) for m in M) + " \\\\")
        lines.append(f" & 5\\% circuit & " + " & ".join(cell(lw(m)[1]) for m in M) + " & " + " & ".join(cell(bw(m)[1]) for m in M) + " \\\\")
    hl = [r for r in rows("runs/ledge_C") if r["variant"] == "A1" and r["eval_hw.noise_std"] == 0.0]
    hb = [r for r in rows("runs/bump_H") if r["variant"] == "A1"]
    at = lambda R, m: next((r for r in R if abs(r["eval_hw.mismatch_rstd"] - m) < 1e-9), None)
    lines.append("\\midrule")
    lines.append("hand analog timer & -- & " + " & ".join(cell(at(hl, m)) for m in M) + " & " + " & ".join(cell(at(hb, m)) for m in M) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "tab_selected.tex").write_text("\n".join(lines) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig_e1(); fig_e3(); tab_validity(); tab_e2(); tab_t2(); tab_e4(); fig_selected(); fig_warmstart(); fig_e5(); tab_selected()
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
