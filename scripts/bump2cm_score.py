"""Bump escape under a 2 cm crash tolerance: score every circuit under one fixed criterion -> docs/results/bump_2cm.md.

    python scripts/bump2cm_score.py [runs/bump_val_2cm] [--heldout runs/bump_test_2cm]

Input: a directory written by scripts/reeval.py with the fixed 2 cm settings
(crash line at 2 cm of penetration, every other threshold at the same
physical distance as in the 4 cm task): eval.eval_set, bump.crash_depth=0.02,
bump.fall_margin=0.0, bump.gate_onset=0.08, bump.onset_margin=0.08,
bump.onset_rearm=0.13, bump.resume_margin=0.0, bump.quiet_margin=0.23,
bump.edge_follow_margin=0.0. Runs are named <source sweep>__<run>.

PASS (fixed before the final-stage pilots and the held-out run), per circuit at 5 % mismatch:
  (a) encounter success >= 0.85, (b) first-encounter crash rate <= 0.02,
  (c) whole-rollout crash rate <= 0.05 and not above the re-selected hand analog timer's on the same set,
  (d) stalled <= 0.05, (e) quiet speed >= 0.17 m/s and quiet turn rate <= 0.13 rad/s.
The hand analog timer is re-selected on these rows by the Stage A rule (highest
success on ideal hardware, then fewest crashes, heading change within 145-215
degrees; ties by the 5 % cell).
"""

import csv
import sys
from pathlib import Path

import numpy as np

OUT = Path("docs/results/bump_2cm.md")
STAGES = [("bump_B2", "4 cm circuits (start)"), ("bump_F1", "stage 1, line 3.5 cm"), ("bump_F2", "stage 2, 3.0 cm"),
          ("bump_F3", "stage 3, 2.5 cm"), ("bump_F4", "stage 4, 2.0 cm"), ("bump_F4l", "stage 4 long (300 steps, lr 0.01)"),
          ("bump_F4s", "stage 4 sharp latch (1.5 mm)"), ("bump_F5", "stage 4 + 150 steps"), ("bump_F6", "stage 4 + 300 steps"),
          ("bump_Fz4", "bias-free curriculum, stage 4"), ("bump_Fz3", "bias-free curriculum, stage 3"), ("bump_G2", "random init, two-stage")]


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def load(d):
    rows = list(csv.DictReader(open(Path(d) / "runs.csv")))
    for r in rows:
        r["src"], r["orig"] = r["run"].split("__", 1)
    return rows


def select_hand(rows):
    """Stage A rule on the A1 grid: -> (constants key, ideal row, 5 % row)."""
    a1 = [r for r in rows if r["src"] == "bump_A2cm" and r["variant"] == "A1"]
    key = lambda r: (r["hand.w_hh"], r["hand.G"], r["hand.A"], r["hand.B"])
    by = {}
    for r in a1:
        by.setdefault(key(r), {})[round(num(r["eval_hw.mismatch_rstd"]), 3)] = r
    def rank(k):
        i, m = by[k].get(0.0), by[k].get(0.05)
        head_ok = 145 <= abs(num(i["heading_change_deg_mean"])) <= 215
        return (-num(i["encounter_success"]), num(i["failure_rate"]), not head_ok, -num(m["encounter_success"]), num(m["failure_rate"]))
    cands = [k for k in by if 0.0 in by[k] and 0.05 in by[k]]
    if not cands:
        return None
    best = sorted(cands, key=rank)[0]
    return best, by[best][0.0], by[best][0.05]


def passes(r, hand_crash):
    a = num(r["encounter_success"]) >= 0.85
    b = num(r["encounter_fell_first"]) <= 0.02
    c = num(r["failure_rate"]) <= min(0.05, hand_crash if not np.isnan(hand_crash) else 0.05)
    d = num(r["encounter_stalled"]) <= 0.05
    e = num(r["quiet_speed_mean"]) >= 0.17 and num(r["quiet_turn_rate_mean"]) <= 0.13
    return all((a, b, c, d, e)), "".join(ch if ok else "-" for ch, ok in zip("abcde", (a, b, c, d, e)))


def table(md, rows, hand_crash, title):
    md += [f"## {title}", "",
           "| stage | arm | seed | success | first-encounter crashes % | crashes % | stalled | quiet speed | quiet turn | mean max penetration (cm) | criteria met | PASS |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    counts = {}
    for src, label in STAGES:
        sel = [r for r in rows if r["src"] == src and abs(num(r["eval_hw.mismatch_rstd"]) - 0.05) < 1e-9]
        for r in sorted(sel, key=lambda r: (r["variant"], int(r["seed"]))):
            ok, flags = passes(r, hand_crash)
            counts.setdefault((label, r["variant"]), []).append(ok)
            md.append(f"| {label} | {r['variant']} | {r['seed']} | {num(r['encounter_success']):.2f} | {100 * num(r['encounter_fell_first']):.1f} | "
                      f"{100 * num(r['failure_rate']):.1f} | {num(r['encounter_stalled']):.2f} | {num(r['quiet_speed_mean']):.3f} | "
                      f"{num(r['quiet_turn_rate_mean']):.2f} | {100 * (0.02 - num(r['min_wheel_clearance_mean'])):.2f} | {flags} | {'PASS' if ok else ''} |")
    md += ["", "PASS counts (circuits passing / circuits):", ""]
    stage_tot = {}
    for (label, arm), oks in counts.items():
        stage_tot.setdefault(label, []).extend(oks)
        md.append(f"* {label}, {arm}: {sum(oks)} of {len(oks)}")
    md += ["", "Per stage, all arms: " + "; ".join(f"{label}: {sum(v)} of {len(v)}" for label, v in stage_tot.items()), ""]
    return counts


def main(argv=None):
    args = list(argv or sys.argv[1:])
    held = None
    if "--heldout" in args:
        i = args.index("--heldout"); held = args[i + 1]; del args[i:i + 2]
    d = args[0] if args else "runs/bump_val_2cm"
    rows = load(d)
    md = ["# Bump escape under a 2 cm crash tolerance", "",
          "Generated by `scripts/bump2cm_score.py`. Every circuit and hand design is scored under one fixed criterion "
          "(crash = more than 2 cm of penetration; onset, re-arm, resume, quiet and edge-follow thresholds at the same physical "
          "distances as in the 4 cm task), by evaluation only (`scripts/reeval.py`). PASS criteria (a)-(e) are in the script's "
          "docstring; they were fixed before the final-stage pilots and before any held-out evaluation.", ""]
    hand = select_hand(rows)
    hand_crash = float("nan")
    if hand:
        k, ideal, m5 = hand
        hand_crash = num(m5["failure_rate"])
        md += ["## Hand designs under the 2 cm criterion (validation set)", "",
               f"Re-selected hand analog timer A1: w_hh {k[0]}, G {k[1]}, A {k[2]}, B {k[3]}: ideal success {num(ideal['encounter_success']):.2f}, "
               f"crashes {100 * num(ideal['failure_rate']):.1f} %; at 5 % mismatch success {num(m5['encounter_success']):.2f}, "
               f"first-encounter crashes {100 * num(m5['encounter_fell_first']):.1f} %, crashes {100 * hand_crash:.1f} %, stalled {num(m5['encounter_stalled']):.2f}.", ""]
        d1 = [r for r in rows if r["src"] == "bump_A2cm" and r["variant"] == "D1"]
        if d1:
            md += ["Digital timer grid (ideal hardware): " + "; ".join(
                f"T_rev {r['hand.T_rev']}, T_turn {r['hand.T_turn']}: {num(r['encounter_success']):.2f} / {100 * num(r['failure_rate']):.1f} %" for r in sorted(d1, key=lambda r: r["orig"])), ""]
    table(md, rows, hand_crash, f"Trained circuits, validation set (`{d}`), 5 % mismatch")
    if held:
        hrows = load(held)
        hh = [r for r in hrows if r["variant"] == "A1" and abs(num(r["eval_hw.mismatch_rstd"]) - 0.05) < 1e-9]
        hc = num(hh[0]["failure_rate"]) if hh else float("nan")
        global STAGES
        STAGES = sorted({(r["src"], r["src"]) for r in hrows})
        table(md, hrows, hc, f"Held-out set (`{held}`), 5 % mismatch")
        # validation-selected seed per arm (highest validation success after rounding to the nearest 0.005, ties to fewer crashes, then lower seed)
        md += ["## Validation-selected circuit per arm (final stage), held-out result", "",
               "| stage | arm | validation success per seed | selected seed | held-out success | held-out first-encounter crashes % | held-out crashes % | PASS on held-out |",
               "|---|---|---|---|---|---|---|---|"]
        vrows = [r for r in rows if abs(num(r["eval_hw.mismatch_rstd"]) - 0.05) < 1e-9]
        for src in sorted({r["src"] for r in hrows if r["src"].startswith("bump_F")}):
            for arm in sorted({r["variant"] for r in hrows if r["src"] == src}):
                v = sorted([r for r in vrows if r["src"] == src and r["variant"] == arm], key=lambda r: int(r["seed"]))
                if not v:
                    continue
                pick = sorted(v, key=lambda r: (-round(num(r["encounter_success"]) / 0.005), num(r["failure_rate"]), int(r["seed"])))[0]
                h = [r for r in hrows if r["src"] == src and r["variant"] == arm and r["seed"] == pick["seed"]
                     and abs(num(r["eval_hw.mismatch_rstd"]) - 0.05) < 1e-9]
                if not h:
                    continue
                h = h[0]; ok, _ = passes(h, hc)
                md.append(f"| {src} | {arm} | {' / '.join(f'{num(r['encounter_success']):.2f}' for r in v)} | {pick['seed']} | {num(h['encounter_success']):.2f} | "
                          f"{100 * num(h['encounter_fell_first']):.1f} | {100 * num(h['failure_rate']):.1f} | {'PASS' if ok else ''} |")
        md += ["", "Hand designs on the held-out set under the same criterion:", "",
               "| design | mismatch | success | first-encounter crashes % | crashes % | stalled |", "|---|---|---|---|---|---|"]
        for r in sorted([r for r in hrows if r["src"] == "bump_H"], key=lambda r: (r["variant"], num(r["eval_hw.mismatch_rstd"]))):
            md.append(f"| {r['variant']} | {r['eval_hw.mismatch_rstd']} | {num(r['encounter_success']):.2f} | {100 * num(r['encounter_fell_first']):.1f} | "
                      f"{100 * num(r['failure_rate']):.1f} | {num(r['encounter_stalled']):.2f} |")
        md.append("")
    OUT.write_text("\n".join(md) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
