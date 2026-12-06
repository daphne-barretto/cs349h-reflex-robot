"""Reflex 2 analysis: Stage A (task validity, hand designs), Stage B (training) and Stage C (robustness).

Reads runs/ledge_A, runs/ledge_B, runs/ledge_B5 and runs/ledge_C when present; writes
docs/results/ledge_*.md and figures (F2: per-encounter outcome by approach angle; F3: robustness).
"""

import csv
import json
from pathlib import Path

import numpy as np

from reflexbot.plotting import plot_sweep
from reflexbot.summary import aggregate

OUT = Path("docs/results")
C_SERIES = {"D1": "(a) digital timer D1", "D0": "(a') digital memoryless D0",
            "A1": "(b) hand analog timer A1 in circuit", "A0w": "(b') hand motor self-coupling A0w",
            "A0": "(b'') hand motor-tau A0", "T1stage1": "(c1) trained in cell, stage 1 only (w_turn 5)",
            "T1": "(c) trained in cell, two-stage", "T1d": "(d) trained ideally (two-stage), evaluated in cell",
            "T0": "(c0) T0 (no hidden cell) trained in cell, two-stage", "T0d": "(d0) T0 trained ideally, evaluated in cell"}
C_STYLES = {C_SERIES["D1"]: {"color": "k", "ls": "--", "marker": None}, C_SERIES["D0"]: {"color": "0.6", "ls": ":", "marker": None},
            C_SERIES["A1"]: {"color": "0.35", "marker": "o"}, C_SERIES["A0w"]: {"color": "0.6", "marker": "^"},
            C_SERIES["A0"]: {"color": "0.8", "marker": "v", "ms": 3},
            C_SERIES["T1stage1"]: {"color": "tab:blue", "marker": "s", "ls": ":", "ms": 3},
            C_SERIES["T1"]: {"color": "tab:blue", "marker": "s"}, C_SERIES["T1d"]: {"color": "tab:orange", "marker": "D"},
            C_SERIES["T0"]: {"color": "tab:green", "marker": "p"}, C_SERIES["T0d"]: {"color": "tab:olive", "marker": "h", "ls": "--"}}
HAND_COLS = {"D0": ["hand.k_r", "hand.k_t"], "D1": ["hand.T_rev", "hand.T_turn"], "A0": ["hand.g0", "hand.kt0"],
             "A0w": ["hand.w_RR", "hand.w_LL"], "A1": ["hand.w_hh", "hand.G", "hand.B"]}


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


def fmt(v, nd=3):
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


def stage_a_table(rows):
    """One row per hand design (grid point), sorted by the selection rule: success, then falls, then heading band."""
    lines = ["| family | design | mismatch | encounters | success | fell | stalled | wrong heading | fall rate | heading change (deg) | min wheel margin (cm) | quiet speed | selected |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    selected = {}
    for fam, cols in HAND_COLS.items():
        sel = [r for r in rows if r["variant"] == fam]
        if not sel:
            continue
        def key(r):
            hc = abs(r.get("heading_change_deg_mean", 0.0))
            in_band = 145 <= hc <= 215
            return (-r["encounter_success"], r["failure_rate"], 0 if in_band else 1, r.get("hand.w_hh", 0.0))
        ideal = [r for r in sel if r["eval_hw.mismatch_rstd"] == 0.0] or sel
        best = min(ideal, key=key)
        selected[fam] = best
        for r in sorted(sel, key=lambda r: (r["eval_hw.mismatch_rstd"], key(r))):
            design = ", ".join(f"{c.split('.')[-1]} {r[c]:g}" for c in cols if c in r and r[c] is not None and r[c] != "")
            lines.append(f"| {fam} | {design} | {r['eval_hw.mismatch_rstd']:g} | {int(r['encounter_success_n'])} | {fmt(r['encounter_success'])} | "
                         f"{fmt(r['encounter_fell_first'])} | {fmt(r['encounter_stalled'])} | {fmt(r['encounter_wrong_heading'])} | "
                         f"{fmt(r['failure_rate'])} | {fmt(r['heading_change_deg_mean'], 0)} | {fmt(100 * r['min_wheel_clearance_mean'], 1)} | "
                         f"{fmt(r['quiet_speed_mean'])} | {'**yes**' if r is best else ''} |")
    return "\n".join(lines), selected


def angle_bins(run_dir, bins=((0, 15), (15, 30), (30, 45))):
    """Per-encounter success and fall rate by |approach angle| bin from a run's eval_rollouts.npz."""
    p = Path(run_dir) / "eval_rollouts.npz"
    if not p.exists():
        return None
    ro = np.load(p)
    ang = np.abs(ro["approach_angle_deg"]); valid = ro["encounter_valid"] > 0
    out = []
    for lo, hi in bins:
        m = valid & (ang >= lo) & (ang < hi + 1e-9)
        n = m.sum()
        out.append((f"{lo}-{hi}", int(n), float(ro["recovered"][m].mean()) if n else np.nan,
                    float(ro["fell_first"][m].mean()) if n else np.nan))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    A = load_rows("runs/ledge_A")
    md = ["# Reflex 2 (ledge avoidance): results", ""]
    selected = {}
    if A:
        table, selected = stage_a_table(A)
        md += ["## Stage A: task validity and hand designs (validation set `ledge_val_v1`, evaluation only)", "",
               "Per-encounter outcome of the first encounter of each approach pose (success = resumed cruising within 8 s "
               "heading >= 100 deg from the edge, no fall, no re-onset); fall rate over all rollouts. Selection rule: max "
               "success, then fewest falls, then heading change in 145-215 deg, then smallest w_hh.", "", table, ""]
        best_d0 = max((r for r in A if r["variant"] == "D0"), key=lambda r: r["encounter_success"], default=None)
        best_d1 = max((r for r in A if r["variant"] == "D1"), key=lambda r: r["encounter_success"], default=None)
        if best_d0 and best_d1:
            h1 = (best_d0["encounter_success"] <= 0.5 or best_d0["failure_rate"] >= 0.2) and best_d1["encounter_success"] >= 0.9 and best_d1["failure_rate"] <= 0.02
            md += [f"**H1 (task validity):** best memoryless D0 success {best_d0['encounter_success']:.2f}, fall rate {best_d0['failure_rate']:.3f}; "
                   f"best digital timer D1 success {best_d1['encounter_success']:.2f}, fall rate {best_d1['failure_rate']:.3f} -> "
                   f"**{'supported' if h1 else 'NOT supported'}**.", ""]
        md += ["### Per-encounter success by |approach angle| (selected design per family)", "",
               "| family | 0-15 deg (n) | 15-30 deg (n) | 30-45 deg (n) |", "|---|---|---|---|"]
        for fam, r in selected.items():
            ab = angle_bins(Path("runs/ledge_A") / r["run"])
            if ab:
                md.append(f"| {fam} | " + " | ".join(f"{s:.2f} / fell {f:.2f} ({n})" for _, n, s, f in ab) + " |")
        md.append("")
    for sweep_dir, title in [("runs/ledge_B", "Stage B, stage 1: 300 steps at w_turn 5 (5 % mismatch, evaluation set `ledge_v1`)"),
                             ("runs/ledge_B2", "Stage B, stage 2: + 150 steps at w_turn 20 from the stage-1 parameters (`train.finetune`)")]:
        B = load_rows(sweep_dir)
        if not B:
            continue
        md += [f"## {title}", "",
               "| arm | seeds | success per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) | heading change (deg) |",
               "|---|---|---|---|---|---|---|---|"]
        for v in sorted({r["variant"] for r in B}):
            sel = sorted([r for r in B if r["variant"] == v], key=lambda r: r["seed"])
            md.append(f"| {v} | {len(sel)} | {', '.join(fmt(r['encounter_success'], 2) for r in sel)} | "
                      f"{', '.join(fmt(r['failure_rate'], 3) for r in sel)} | {fmt(np.mean([r['quiet_speed_mean'] for r in sel]))} | "
                      f"{fmt(np.mean([r['quiet_turn_rate_mean'] for r in sel]))} | {fmt(100 * np.mean([r['min_wheel_clearance_mean'] for r in sel]), 1)} | "
                      f"{fmt(np.mean([r['heading_change_deg_mean'] for r in sel]), 0)} |")
        md.append("")
        md += ["### Trained parameters: where the memory sits", "", "| run | w[hidden0->hidden0] | w[motorL->motorL] | w[motorR->motorR] | max |g| | max |w| |", "|---|---|---|---|---|---|"]
        for r in sorted(B, key=lambda r: (r["variant"], r["seed"])):
            mp = Path(sweep_dir) / r["run"] / "metrics.json"
            if mp.exists():
                prm = json.loads(mp.read_text())["params"]["trained"]
                g = max(abs(v) for k, v in prm.items() if k.startswith("g[")); w = max(abs(v) for k, v in prm.items() if k.startswith("w["))
                md.append(f"| {r['run']} | {fmt(prm.get('w[hidden0->hidden0]', float('nan')), 2)} | {fmt(prm.get('w[motorL->motorL]'), 2)} | "
                          f"{fmt(prm.get('w[motorR->motorR]'), 2)} | {g:.2f} | {w:.2f} |")
        md.append("")
    for sweep_dir, title in [("runs/ledge_B5", "Loss tier 1 (validation set, 150 steps, w_turn 5 unless varied)"),
                             ("runs/ledge_B5b", "Loss tier 2: turn weight alone (validation set, 300 steps)"),
                             ("runs/ledge_B5c", "Loss tier 3: two-stage, 150 steps at w_turn 5 then 150 steps at the stated weight (validation set)"),
                             ("runs/ledge_B5d1", "Loss tier 4, stage 1: barrier / latch variants, 150 steps at w_turn 5 (validation set)"),
                             ("runs/ledge_B5d", "Loss tier 4, stage 2: + 150 steps at w_turn 20 (validation set); does a stronger barrier buy margin?")]:
        T = load_rows(sweep_dir)
        if not T:
            continue
        md += [f"## {title}", "", "| variant | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) |", "|---|---|---|---|---|---|---|"]
        for v in sorted({r["variant"] for r in T}):
            sel = sorted([r for r in T if r["variant"] == v], key=lambda r: r["seed"])
            md.append(f"| {v} | {', '.join(fmt(r['encounter_success'], 2) for r in sel)} | {', '.join(fmt(r['encounter_stalled'], 2) for r in sel)} | "
                      f"{', '.join(fmt(r['failure_rate'], 3) for r in sel)} | {fmt(np.mean([r['quiet_speed_mean'] for r in sel]))} | "
                      f"{fmt(np.mean([r['quiet_turn_rate_mean'] for r in sel]))} | {', '.join(fmt(100 * r['min_wheel_clearance_mean'], 1) for r in sel)} |")
        md.append("")
    figs = stage_c(md)
    failure_breakdown(md)
    digital_baselines(md)
    bits_tables(md)
    (OUT / "ledge_results.md").write_text("\n".join(md))
    print(f"wrote {OUT / 'ledge_results.md'}" + (f" and {len(figs)} figures" if figs else ""))



def failure_breakdown(md):
    """Why encounters that resumed are not 'recovered': re-onset or fall within 2 s, heading in [90, 100), heading < 90,
    thin margin. Offline from eval_rollouts.npz (resume heading and margin per rollout), selected arms and cells."""
    picks = [("A1 hand", "runs/ledge_C/A1__rstd{m}__noise0.0__s0"), ("T1 (c) seed 0", "runs/ledge_C2/T1__rstd{m}__noise0.0__s0"),
             ("T1 (c) seed 1", "runs/ledge_C2/T1__rstd{m}__noise0.0__s1"), ("T0 (c0) seed 0", "runs/ledge_C5b/T0__rstd{m}__noise0.0__s0")]
    lines = ["### Residual failures of resumed encounters: why not 'recovered'", "",
             "Share of `wrong_heading` encounters by cause, one cause per encounter, tested in this order: margin <= 2 cm at resume "
             "(edge-following; most of these also turned less than 100 deg), then by resume heading: >= 100 deg (so the failure is a "
             "re-onset or fall within 2 s of resuming), in [90, 100) deg, below 90 deg.", "",
             "| controller | mismatch | resumed-but-failed | re-onset / fall after resume | heading 90-100 | heading < 90 | margin <= 2 cm |",
             "|---|---|---|---|---|---|---|"]
    any_row = False
    for label, tmpl in picks:
        for m in ("0.05", "0.2", "0.3"):
            p = Path(tmpl.format(m=m)) / "eval_rollouts.npz"
            if not p.exists():
                continue
            ro = np.load(p)
            valid = ro["encounter_valid"] > 0
            wrong = (ro["wrong_heading"] > 0) & valid
            n = int(wrong.sum())
            if n == 0:
                lines.append(f"| {label} | {m} | 0 | - | - | - | - |"); any_row = True; continue
            h, mg = ro["resume_heading_deg"][wrong], ro["resume_margin"][wrong]
            margin_bad = mg <= 0.02
            head_lo = (h < 90) & ~margin_bad
            head_mid = (h >= 90) & (h < 100) & ~margin_bad
            reonset = (h >= 100) & ~margin_bad
            lines.append(f"| {label} | {m} | {n} ({n / valid.sum():.2f} of valid) | {reonset.mean():.2f} | {head_mid.mean():.2f} | {head_lo.mean():.2f} | {margin_bad.mean():.2f} |")
            any_row = True
    if any_row:
        md += lines + [""]


def _arm_table(md, title, sweep_dir, intro, extra_cols=()):
    """Per-variant rows with per-seed success / stalled / falls and mean cruise statistics."""
    T = load_rows(sweep_dir)
    if not T:
        return False
    head = "| variant | seeds | success per seed | stalled per seed | fall rate per seed | quiet speed | quiet |omega| | min wheel margin (cm) |"
    md += [f"## {title}", "", intro, "", head + "".join(f" {c} |" for c in extra_cols), "|---|---|---|---|---|---|---|---|" + "---|" * len(extra_cols)]
    for v in sorted({r["variant"] for r in T}, key=lambda v: (len(v), v)):
        sel = sorted([r for r in T if r["variant"] == v], key=lambda r: r["seed"])
        md.append(f"| {v} | {len(sel)} | {', '.join(fmt(r['encounter_success'], 2) for r in sel)} | "
                  f"{', '.join(fmt(r['encounter_stalled'], 2) for r in sel)} | {', '.join(fmt(r['failure_rate'], 3) for r in sel)} | "
                  f"{fmt(np.mean([r['quiet_speed_mean'] for r in sel]))} | {fmt(np.mean([r['quiet_turn_rate_mean'] for r in sel]))} | "
                  f"{', '.join(fmt(100 * r['min_wheel_clearance_mean'], 1) for r in sel)} |"
                  + "".join(f" {fmt(np.mean([r[c] for r in sel]))} |" for c in extra_cols))
    md.append("")
    return True


def digital_baselines(md):
    """B3 (trained memoryless map) and B4 (sampled digital RNN): two-stage training like the circuit."""
    _arm_table(md, "B3, trained memoryless map, stage 1 (evaluation set `ledge_v1`, 300 steps at w_turn 5)", "runs/ledge_B3",
               "A two-layer MLP from the two cliff readings to the wheel commands (h = hidden units), the same loss and batches as the circuit, no hardware model (ideal digital).")
    _arm_table(md, "B3, trained memoryless map, stage 2 (+ 150 steps at w_turn 20)", "runs/ledge_B3b",
               "The gate for H1: the best memoryless controller should fail the timed reflex. Validation-set runs (`runs/ledge_B3v1`, `ledge_B3v2`, 3 seeds, widths 8 / 32 / 128) gave success 0 everywhere.")
    _arm_table(md, "B4, sampled digital RNN, stage 1 (validation set, 150 steps at w_turn 5)", "runs/ledge_B4v1",
               "Three discrete-time leaky-integrator cells on a modeled microcontroller: 8-bit ADC and DAC, 8-bit weights, control period p (ms), wheel commands held between ticks.")
    _arm_table(md, "B4, sampled digital RNN, stage 2 (validation set, + 150 steps at w_turn 20)", "runs/ledge_B4v2",
               "Same runs after the second stage; the control period is the digital controller's latency knob.")
    _arm_table(md, "B4 diagnosis, stage 1 (validation set, 300 steps at w_turn 5, 50 ms; h = cells, q = bits, 0 = continuous)", "runs/ledge_B4d1",
               "The circuit's full stage-1 length: the 150-step runs above stopped where the analog circuit's loss was still at 1.9.")
    _arm_table(md, "B4 diagnosis, stage 2 (+ 150 steps at w_turn 20)", "runs/ledge_B4d2",
               "Seeds that had the reflex after stage 1 cruise at 0.150 m/s after stage 2, on the resume threshold, and are scored stalled.")
    _arm_table(md, "B4 control period, stage 1 (validation set, 300 steps; p = period in ms, q = bits)", "runs/ledge_B4p1",
               "12.5 ms samples at the simulator step (`sim.n_save 961`); 50 ms holds each command for 1 cm of travel, the width of the sensor ramp.")
    _arm_table(md, "B4 control period, stage 2 (+ 150 steps at w_turn 20)", "runs/ledge_B4p2",
               "At 12.5 ms the continuous controller succeeds on all three seeds; at 100 ms and above it falls or stalls.")
    _arm_table(md, "B4 quantization ablation, stage 1 (validation set, 50 ms, one 8-bit quantizer at a time)", "runs/ledge_B4q1",
               "No single quantizer explains the 8-bit arm's lower reliability (continuous: 2 of 3 seeds; all three quantizers: 0 of 3).")
    _arm_table(md, "B4 on the evaluation set `ledge_v1`, stage 1 (300 steps at w_turn 5, 5 seeds)", "runs/ledge_B4t1",
               "The sampled digital controller's arms in the 5 % table (B4): continuous at 12.5 and 50 ms, 8-bit at 12.5 ms.")
    _arm_table(md, "B4 on the evaluation set `ledge_v1`, stage 2 (+ 150 steps at w_turn 20)", "runs/ledge_B4t2",
               "Continuous at 12.5 ms matches the analog circuit (0.84-0.94, 0 falls); at 50 ms two seeds cruise at or under 0.15 m/s after stage 2 and are scored stalled.")


def bits_tables(md):
    """E4: the two-stage circuit programmed through b-bit DACs (post-hoc rounding) and trained with few-bit couplings."""
    _arm_table(md, "E4a, DAC bits: the two-stage circuit rounded to b-bit levels (evaluation set `ledge_v1`, 5 % mismatch)", "runs/ledge_E4_round",
               "Stage-2 parameters of `ledge_B2/T1` rounded to a signed b-bit grid over the parameter range; evaluation only.")
    _arm_table(md, "E4b, DAC bits: few-bit training with Shem's digital trainables (warm start from the stage-2 circuit, 150 steps)", "runs/ledge_E4_train",
               "Couplings and biases as b-bit choices (Gumbel-softmax, straight-through for the last third), warm-started from the rounded stage-2 circuit.")
    _arm_table(md, "E4c, control: the same 150 extra steps without quantization (warm start from the stage-2 circuit)", "runs/ledge_E4_cont",
               "Separates the effect of few-bit training from the effect of 150 more steps at w_turn 20.")
    _arm_table(md, "E6, trainable time constant, stage 1 (evaluation set `ledge_v1`, 5 % mismatch, 300 steps at w_turn 5)", "runs/ledge_E6tau1",
               "Each cell's rate r = tau0 / tau is a trainable, mismatched attribute in [0.25, 4] (`ctrl.train_tau`); three cells.")
    _arm_table(md, "E6, trainable time constant, stage 2 (+ 150 steps at w_turn 20)", "runs/ledge_E6tau2",
               "All five seeds recover 0.93-0.99 with 0 falls, against 0.86-0.90 for the fixed-tau three-cell circuit; the motor cells learn unequal time constants.")
    _arm_table(md, "E6, trainable time constant trained in the 10 / 20 / 30 % mismatch cells, stage 1", "runs/ledge_E6c1",
               "m = training and evaluation mismatch in percent.")
    _arm_table(md, "E6, trainable time constant trained in the 10 / 20 / 30 % mismatch cells, stage 2", "runs/ledge_E6c2",
               "Compare with the fixed-tau circuit trained in the same cells (`ledge_C2`, T1).")
    _arm_table(md, "E6, trainable time constant trained in the noise cells (mismatch 5 / 20 %, noise 0.2 / 0.5), stage 1", "runs/ledge_E6n1",
               "Variant names: m = mismatch in percent, n = noise std x 10.")
    _arm_table(md, "E6, recurrence ablation, stage 1 (two cells, recurrent couplings clamped to 0; `ledge_v1`, 5 % mismatch)", "runs/ledge_E6r1",
               "T0nr = fixed time constant, T0nr_r = trainable time constants; no recurrent coupling of any kind.")
    _arm_table(md, "E6, recurrence ablation, stage 2", "runs/ledge_E6r2",
               "Compare with the recurrent two-cell circuit T0 in the Stage B tables (0.86-0.97).",
               extra_cols=("heading_change_deg_mean", "reverse_dist_mean"))
    _arm_table(md, "E6, recurrence ablation in the 10 / 20 / 30 % mismatch cells, stage 2", "runs/ledge_E6rc2",
               "The no-recurrence circuits trained and evaluated at the mismatch in the variant name.")
    _arm_table(md, "E6, trainable time constant trained in the noise cells, stage 2", "runs/ledge_E6n2",
               "Compare with `ledge_C2` T1n at 5 % mismatch (five seeds): 0.84 at noise 0.2 and 0.55 at noise 0.5.")


def stage_c(md):
    """Stage C: robustness of every controller over mismatch x noise cells; table and figures F3."""
    C, C2, C4 = load_rows("runs/ledge_C"), load_rows("runs/ledge_C2"), load_rows("runs/ledge_C4")
    C5, C5b, C5d = load_rows("runs/ledge_C5"), load_rows("runs/ledge_C5b"), load_rows("runs/ledge_C5d")
    if not C:
        return []
    rows = []
    for r in C5b:
        rows.append({**r, "series": C_SERIES["T0"]})
    for r in C5d:
        rows.append({**r, "series": C_SERIES["T0d"]})
    for r in C:
        v = r["variant"]
        if v in ("D0", "D1"):
            continue
        base = v[:-1] if v.endswith("n") and v[:-1] in C_SERIES else v
        rows.append({**r, "series": C_SERIES["T1stage1"] if base == "T1" else C_SERIES[base]})
    for r in C2:
        rows.append({**r, "series": C_SERIES["T1"]})
    for r in C4:
        rows.append({**r, "series": C_SERIES["T1d"]})
    cells = sorted({(r["eval_hw.mismatch_rstd"], r["eval_hw.noise_std"]) for r in rows})
    for r in C:                     # the digital references do not depend on hardware: replicate across the grid
        if r["variant"] in ("D0", "D1"):
            for m, n in cells:
                rows.append({**r, "series": C_SERIES[r["variant"]], "eval_hw.mismatch_rstd": m, "eval_hw.noise_std": n})
    for r in rows:
        r["fall_pct"] = 100 * r["failure_rate"]
        r["fall_se_pct"] = 100 * (r.get("se_cluster", 0.0) or 0.0)
        r["min_wheel_cm"] = 100 * r["min_wheel_clearance_mean"]
    agg = aggregate(rows, ["series", "eval_hw.mismatch_rstd", "eval_hw.noise_std"])
    for g in agg:
        multi = g["n_runs"] > 1
        g["err_fall"] = g["fall_pct_std"] if multi else 1.96 * g.get("fall_se_pct_mean", 0.0)
        g["err_succ"] = g["encounter_success_std"] if multi else 1.96 * g.get("encounter_success_se_cluster_mean", 0.0)
        g["err_clear"] = g["min_wheel_cm_std"] if multi else 0.0
        g["err_quiet"] = g["quiet_turn_rate_mean_std"] if multi else 0.0
    order = list(C_SERIES.values())
    agg.sort(key=lambda g: (order.index(g["series"]) if g["series"] in order else 99, g["eval_hw.noise_std"], g["eval_hw.mismatch_rstd"]))
    figs = []
    for y, err, label, name in [("fall_pct_mean", "err_fall", "fall rate (%)", "falls"),
                                ("encounter_success_mean", "err_succ", "per-encounter success", "success"),
                                ("min_wheel_cm_mean", "err_clear", "min wheel margin (cm)", "margin"),
                                ("quiet_turn_rate_mean_mean", "err_quiet", "quiet-time |turn rate| (rad/s)", "quiet_turn")]:
        figs.append(plot_sweep(agg, "eval_hw.mismatch_rstd", y, "series", OUT / f"ledge_C_{name}_vs_mismatch.png",
                               panel="eval_hw.noise_std", yerr=err, ylabel=label, xlabel="mismatch rstd", styles=C_STYLES,
                               title=f"{label} vs mismatch (panels: noise std); error bars: std over seeds (3; 5 for the T1 (c) and (d) series at noise 0), or 95 % CI of one run"))
    md += ["## Stage C: robustness over mismatch x noise (evaluation set `ledge_v1`, 2048 rollouts per run)", "",
           "(c) = stage 1 in the noise-free cell of the same mismatch (300 steps, w_turn 5) + stage 2 in the cell itself "
           "(150 steps, w_turn 20); (d) = the two-stage circuit of the ideal cell evaluated everywhere; T1 (c) and (d): 5 seeds in every cell; T0 (c0) and (d0): the seeds in the \"n runs\" column. "
           "Hand designs as selected in Stage A; the digital references are hardware independent.", "",
           "| controller | mismatch | noise | n runs | fall rate (%) mean ± err | success mean ± err | min wheel margin (cm) | quiet \\|ω\\| (rad/s) | quiet speed |",
           "|---|---|---|---|---|---|---|---|---|"]
    for g in agg:
        md.append(f"| {g['series']} | {g['eval_hw.mismatch_rstd']:g} | {g['eval_hw.noise_std']:g} | {g['n_runs']} | "
                  f"{g['fall_pct_mean']:.2f} ± {g['err_fall']:.2f} | {g['encounter_success_mean']:.3f} ± {g['err_succ']:.3f} | "
                  f"{g['min_wheel_cm_mean']:.1f} | {g['quiet_turn_rate_mean_mean']:.3f} | {g['quiet_speed_mean_mean']:.3f} |")
    md += [""] + [f"![{f.stem}]({f.name})" for f in figs] + [""]
    # criterion sensitivity: per-encounter success at resume-heading thresholds 90 / 100 / 120 deg (same other conditions)
    if "encounter_success_90" in (rows[0] if rows else {}):
        md += ["### Criterion sensitivity: success at a 90 / 100 / 120 deg resume-heading threshold", "",
               "Same encounters, same other conditions; mean over seeds. Shows how much of the trained circuits' `wrong_heading` sits between 90 and 100 deg.", "",
               "| controller | mismatch | noise | success @90 | @100 (headline) | @120 |", "|---|---|---|---|---|---|"]
        agg2 = aggregate(rows, ["series", "eval_hw.mismatch_rstd", "eval_hw.noise_std"])
        agg2.sort(key=lambda g: (order.index(g["series"]) if g["series"] in order else 99, g["eval_hw.noise_std"], g["eval_hw.mismatch_rstd"]))
        for g in agg2:
            if g["eval_hw.mismatch_rstd"] in (0.0, 0.05, 0.3) and g["eval_hw.noise_std"] in (0.0, 0.2) and "stage 1" not in g["series"]:
                md.append(f"| {g['series']} | {g['eval_hw.mismatch_rstd']:g} | {g['eval_hw.noise_std']:g} | {fmt(g.get('encounter_success_90_mean', float('nan')))} | "
                          f"{fmt(g['encounter_success_mean'])} | {fmt(g.get('encounter_success_120_mean', float('nan')))} |")
        md.append("")
    return figs


if __name__ == "__main__":
    main()
