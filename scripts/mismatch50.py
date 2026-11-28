"""Why training collapses at 50 % mismatch: sign flips of the mismatch factors -> docs/results/mismatch50.md.

Shem draws every mismatched value as nominal * f with f ~ N(1, sigma^2), so at sigma = 0.5 a factor is negative
with probability 2.3 %. This script tests whether those sign flips explain the falls at 50 % in two ways:

  (a) split: the held-out rollouts of each circuit evaluated at 50 % are split by whether the instance has at
      least one negative factor on a non-zero quantity, and the fall rates of the two groups are compared
      (two-way cluster bootstrap over instances and poses);
  (b) 2 x 2: circuits trained with the standard mismatch or with every factor folded to |f| (same magnitudes, no
      sign flips; `train_hw.positive`, `eval_hw.positive`), each evaluated on the standard and on the folded
      instances of the same held-out set, against the hand analog timer on the same instances.

Inputs (all on the held-out set ledge_v1, 32 instances x 64 poses):
  runs/ledge_C2    T1 at 50 % (trained in the cell, standard mismatch), runs/ledge_C  A1 at 50 % (hand timer)
  runs/ledge_S2    T1p, T0p (trained with positive factors), runs/ledge_S1  A1p (hand timer, positive factors)
  runs/ledge_S_std_on_pos, runs/ledge_S_pos_on_std   the two cross evaluations (scripts/reeval.py)
  runs/ledge_E6rc5 the 5 % -> 30 % -> 50 % curriculum circuits; runs/ledge_S3 the same last stage with positive factors;
  runs/ledge_S_cur_on_pos, runs/ledge_S_curpos_on_std their cross evaluations
The mismatch factors are read back from the compiled circuit (reflexbot.mismatch).
"""

import csv
import json
import sys
import zlib
from dataclasses import replace
from math import erf, sqrt
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import paired_stats as ps  # noqa: E402

from reflexbot.config import RunConfig  # noqa: E402
from reflexbot.controller import ControllerConfig, effective_params  # noqa: E402
from reflexbot.evalset import load as load_set  # noqa: E402
from reflexbot.methods import arena_robot, sens_names  # noqa: E402
from reflexbot.mismatch import mismatch_factors  # noqa: E402

OUT = Path("docs/results/mismatch50.md")
N_BOOT = 10000
SEED = 20261127


def rng_for(label):
    """A generator of its own for every row, so that adding or reordering rows never changes another row's interval."""
    return np.random.default_rng([SEED, zlib.crc32(str(label).encode())])
STRONG = 1.0     # a coupling counts as "strong" when its nominal magnitude is at least this


def phi(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def run_cfg(run):
    return RunConfig.from_dict(json.loads((Path(run) / "metrics.json").read_text())["config"])


def factors_of(run, rstd=None):
    """(factors [n_inst, n_args], labels, nominal) of a run's circuit on its evaluation set's instances."""
    cfg = run_cfg(run)
    _, robot = arena_robot(cfg)
    cc = ControllerConfig(n_hidden=cfg.ctrl.n_hidden, mismatch_rstd=cfg.eval_hw.mismatch_rstd if rstd is None else rstd,
                          clip_params=cfg.ctrl.clip_params, w_range=tuple(cfg.ctrl.w_range), train_tau=cfg.ctrl.train_tau,
                          z_range=tuple(cfg.ctrl.z_range))
    eff = effective_params(run)
    names = [str(n) for n in np.load(Path(run) / "params.npz", allow_pickle=True)["names"]]
    seeds = load_set(cfg.eval.eval_set).chip_seeds
    return mismatch_factors(cc, np.array([eff[n] for n in names]), seeds, robot.n_sensors, sens_names(cfg))


def flip_flags(f, labels, nom):
    """Per instance: any negative factor on a non-zero quantity; a negative gain; a negative strong coupling."""
    lab = np.array(labels)
    live = (lab != "") & (np.abs(nom) > 1e-9)
    neg = (f < 0) & live[None, :]
    gain = np.array([l.startswith("gain[") for l in labels])
    strong = np.array([(l.startswith("g[") or l.startswith("w[") or l.startswith("r[")) for l in labels]) & (np.abs(nom) >= STRONG)
    return neg.any(1), (neg & gain[None, :]).any(1), (neg & strong[None, :]).any(1), neg


def group_rates(a, flag, rng):
    """Fall rate (%) with and without the flag and their difference with a 95 % two-way cluster bootstrap interval."""
    fell = a["fell"]
    n_i, n_p = fell.shape
    yes, no = np.flatnonzero(flag), np.flatnonzero(~flag)
    r = lambda idx: 100 * fell[idx].mean() if len(idx) else np.nan
    boot = []
    if len(yes) and len(no):
        for _ in range(N_BOOT):
            pp = rng.integers(0, n_p, n_p)
            y = yes[rng.integers(0, len(yes), len(yes))]; n = no[rng.integers(0, len(no), len(no))]
            boot.append(100 * (fell[np.ix_(y, pp)].mean() - fell[np.ix_(n, pp)].mean()))
    ci = (np.percentile(boot, 2.5), np.percentile(boot, 97.5)) if boot else (np.nan, np.nan)
    share = fell[yes].sum() / fell.sum() if fell.sum() else np.nan
    succ = lambda idx: (a["recovered"][idx][a["encounter_valid"][idx] > 0.5].mean()
                        if len(idx) and (a["encounter_valid"][idx] > 0.5).any() else np.nan)
    return r(yes), r(no), r(yes) - r(no), ci, share, succ(yes), succ(no), 100 * fell.mean()


def find(sweep, variant, where=None):
    """[(seed, run dir)] of the finished runs of a variant, also inside a re-evaluation directory."""
    out = []
    for run in sorted(Path(sweep).glob("*")):
        if not (run / "DONE").exists():
            continue
        meta = json.loads((run / "metrics.json").read_text())
        cfg = meta["config"]
        if meta.get("variant") != variant:
            continue
        if where and not all(abs(float(ps._get(cfg, k)) - v) < 1e-9 for k, v in where.items()):
            continue
        out.append((cfg["seed"], run))
    return sorted(out)


def fmt(x, nd=1, signed=False):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else (f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}")


def per_seed(vals, nd=2):
    return " / ".join(fmt(v, nd) for v in vals) if len(vals) else "not run"


def main():
    md = ["# Sign flips of the mismatch factors at 50 % mismatch", "",
          "Generated by `scripts/mismatch50.py`. Ledge escape, held-out set `ledge_v1` (32 instances × 64 poses). "
          "A *flip* is a mismatch factor below zero on a quantity whose nominal value is not zero.", ""]

    # ------------------------------------------------------------------ the model
    md += ["## Which quantities carry a factor", ""]
    ref = find("runs/ledge_C2", "T1", {"eval_hw.mismatch_rstd": 0.5})
    hand = find("runs/ledge_C", "A1", {"eval_hw.mismatch_rstd": 0.5})
    if not ref:
        md += ["`runs/ledge_C2` (T1 at 50 %) has not been run.", ""]
        OUT.write_text("\n".join(md) + "\n"); print("wrote", OUT, "(inputs missing)"); return
    f, labels, nom = factors_of(ref[0][1])
    varying = [l for k, l in enumerate(labels) if np.std(f[:, k]) > 1e-9]
    kinds = {"cell gains": sum(l.startswith("gain[") for l in varying), "sensor couplings g": sum(l.startswith("g[") for l in varying),
             "recurrent couplings w": sum(l.startswith("w[") for l in varying), "biases z": sum(l.startswith("z[") for l in varying)}
    n = len(varying)
    md += [f"Three-cell circuit: {n} quantities have a mismatch factor (" + ", ".join(f"{v} {k}" for k, v in kinds.items()) + "). "
           "A bias has no factor of its own: the circuit's equation is τ ẋ_i = −x_i + f_i (z_i + Σ_k f_ik g_ik s_k + Σ_j f_ji w_ji tanh x_j), "
           "so the bias is scaled by its cell's gain factor only.", "",
           "| mismatch σ | P(one factor < 0) | P(at least one of 18 < 0) | P(at least one of 21 < 0), for reference | held-out instances with a flip, trained T1 | hand timer A1 |",
           "|---|---|---|---|---|---|"]
    for sig in (0.3, 0.5):
        p1 = phi(-1 / sig)
        cnt_t = cnt_h = "–"
        rt = find("runs/ledge_C2", "T1", {"eval_hw.mismatch_rstd": sig}); rh = find("runs/ledge_C", "A1", {"eval_hw.mismatch_rstd": sig})
        if rt:
            ft, lt, nt = factors_of(rt[0][1]); cnt_t = f"{int(flip_flags(ft, lt, nt)[0].sum())} of {ft.shape[0]}"
        if rh:
            fh, lh, nh = factors_of(rh[0][1]); cnt_h = f"{int(flip_flags(fh, lh, nh)[0].sum())} of {fh.shape[0]}"
        md.append(f"| {sig:g} | {100 * p1:.2f} % | {100 * (1 - (1 - p1) ** 18):.1f} % | {100 * (1 - (1 - p1) ** 21):.1f} % | {cnt_t} | {cnt_h} |")
    rt = find("runs/ledge_C2", "T1", {"eval_hw.mismatch_rstd": 0.5}); rh = find("runs/ledge_C", "A1", {"eval_hw.mismatch_rstd": 0.5})
    if rt and rh:
        def live(run):
            _, lab, nom_ = factors_of(run)
            coup = [abs(v) > 1e-9 for l, v in zip(lab, nom_) if l.startswith(("g[", "w["))]
            n_gain = sum(l.startswith("gain[") for l in lab)
            return sum(coup), len(coup), sum(coup) + n_gain
        ht, tt = live(rh[0][1]), live(rt[0][1])
        md += ["", f"A factor on a zero coupling cannot change anything, and a flip is counted only on a non-zero quantity. The hand timer has "
                   f"{ht[0]} non-zero couplings of {ht[1]} ({ht[2]} quantities that can flip with its cell gains), the trained circuit "
                   f"{tt[0]} of {tt[1]} ({tt[2]}); this is why fewer instances have a flip for the hand timer.", ""]

    # which entries flipped on the held-out instances (trained circuit, seed of the first run)
    anyf, gainf, strongf, neg = flip_flags(f, labels, nom)
    md += ["Flipped quantities on the held-out instances at 50 % (three-cell circuit; the same factors apply to every trained seed):", "",
           "| instance | flipped quantities |", "|---|---|"]
    for i in np.flatnonzero(anyf):
        md.append(f"| {i} | " + ", ".join(labels[k] for k in np.flatnonzero(neg[i])) + " |")
    md.append("")

    # ------------------------------------------------------------------ (a) split
    md += ["## (a) Falls on instances with and without a flip, 50 % mismatch (standard factors)", "",
           "Falls are over all rollouts of the group. Δ = falls with a flip minus falls without, 95 % interval from a two-way cluster "
           "bootstrap (instances within each group, and poses; 10000 draws, one fixed generator per row).", "",
           "| circuit | seed | falls %, all | instances with a flip | falls %, with a flip | falls %, without | Δ points (95 % CI) | share of all falls on flipped instances | success with / without a flip |",
           "|---|---|---|---|---|---|---|---|---|"]
    rows_a = [("trained in the 50 % cell (T1, `ledge_C2`)", ref), ("hand analog timer (A1, `ledge_C`)", hand),
              ("trained with positive factors, evaluated on standard instances (T1p, `ledge_S_pos_on_std`)", find("runs/ledge_S_pos_on_std", "T1p")),
              ("curriculum 5 → 30 → 50 % (T1, `ledge_E6rc5`)", find("runs/ledge_E6rc5", "T1_w_m50")),
              ("curriculum 5 → 30 → 50 % (T0, `ledge_E6rc5`)", find("runs/ledge_E6rc5", "T0_w_m50"))]
    order_dose = [rows_a[0], rows_a[1], rows_a[3], rows_a[4]]
    pooled = {}
    for label, runs in rows_a:
        if not runs:
            md.append(f"| {label} | not run | | | | | | | |")
            continue
        acc = []
        for seed, run in runs:
            ff, ll, nn = factors_of(run)
            flag = flip_flags(ff, ll, nn)[0]
            a = ps.load(run)
            y, no, d, ci, share, sy, sn, allr = group_rates(a, flag, rng_for(f"split|{label}|{seed}"))
            acc.append((y, no, d, share, allr))
            md.append(f"| {label} | {seed} | {fmt(allr)} | {int(flag.sum())} of {len(flag)} | {fmt(y)} | {fmt(no)} | {fmt(d, 1, True)} "
                      f"({fmt(ci[0], 1, True)} to {fmt(ci[1], 1, True)}) | {fmt(share, 2)} | {fmt(sy, 2)} / {fmt(sn, 2)} |")
        if len(acc) > 1:
            m = np.nanmean(np.array(acc, dtype=float), axis=0)
            md.append(f"| {label} | mean | {fmt(m[4])} | | {fmt(m[0])} | {fmt(m[1])} | {fmt(m[2], 1, True)} | {fmt(m[3], 2)} | |")
        pooled[label] = acc
    md.append("")

    # by kind of flip (trained in the cell, pooled over seeds)
    md += ["Falls by the kind of flip, trained in the 50 % cell (T1), pooled over the five seeds (a coupling is *strong* when its nominal "
           f"magnitude is at least {STRONG:g}; an instance can be in more than one of the first three rows):", "",
           "| instances | instance-seed pairs | falls % |", "|---|---|---|"]
    cats = {"no flip": [], "a cell gain flipped": [], "a strong coupling flipped": [], "only weak couplings flipped": []}
    for seed, run in ref:
        ff, ll, nn = factors_of(run)
        anyf_, gainf_, strongf_, _ = flip_flags(ff, ll, nn)
        fell = ps.load(run)["fell"].mean(1)
        cats["no flip"] += list(fell[~anyf_]); cats["a cell gain flipped"] += list(fell[gainf_])
        cats["a strong coupling flipped"] += list(fell[strongf_]); cats["only weak couplings flipped"] += list(fell[anyf_ & ~gainf_ & ~strongf_])
    for k, v in cats.items():
        md.append(f"| {k} | {len(v)} | {fmt(100 * np.mean(v)) if v else '–'} |")
    md.append("")

    # dose-response: falls against the smallest factor on a gain or a strong coupling
    md += ["Falls against the smallest factor on a cell gain or a strong coupling of the instance (pooled over seeds for the trained circuits). "
           "A sign flip is the first row; the next rows are instances where a critical quantity is only weakened.", "",
           "| circuit | smallest critical factor | instance-seed pairs | falls % | success |", "|---|---|---|---|---|"]
    bins = [(-np.inf, 0.0, "below 0 (flip)"), (0.0, 0.25, "0 to 0.25"), (0.25, 0.5, "0.25 to 0.5"), (0.5, np.inf, "0.5 or more")]
    for label, runs in order_dose:
        if not runs:
            continue
        acc = {b[2]: ([], [], []) for b in bins}
        for seed, run in runs:
            ff, ll, nn = factors_of(run)
            crit = np.array([l.startswith("gain[") or ((l.startswith("g[") or l.startswith("w[")) and abs(nn[k]) >= STRONG) for k, l in enumerate(ll)])
            fmin = ff[:, crit].min(1)
            a = ps.load(run)
            for lo, hi, name in bins:
                idx = np.flatnonzero((fmin >= lo) & (fmin < hi))
                acc[name][0].extend(a["fell"][idx].mean(1))
                acc[name][1].append(a["recovered"][idx][a["encounter_valid"][idx] > 0.5].sum())
                acc[name][2].append((a["encounter_valid"][idx] > 0.5).sum())
        for _, _, name in bins:
            fl, rec, nv = acc[name]
            md.append(f"| {label} | {name} | {len(fl)} | {fmt(100 * float(np.mean(fl))) if fl else '–'} | "
                      f"{fmt(float(np.sum(rec) / np.sum(nv)), 2) if np.sum(nv) else '–'} |")
    md.append("")

    # ------------------------------------------------------------------ (b) 2 x 2
    md += ["## (b) Training and evaluating with positive factors (|f|), 50 % mismatch", "",
           "Success is the per-encounter success, falls are over all 2048 rollouts; per seed in seed order. Δ falls against the hand timer on the "
           "same instances (paired: mean over the seeds per (instance, pose) cell, two-way cluster bootstrap over the 32 instances and 64 poses, as in `paired_stats.py`).", "",
           "| circuit | trained with | evaluated on | seeds | success per seed | falls % per seed | mean falls % | hand timer falls % | Δ falls vs hand timer, points (95 % CI) |",
           "|---|---|---|---|---|---|---|---|---|"]
    hand_std = hand[0][1] if hand else None
    hp = find("runs/ledge_S1", "A1p"); hand_pos = hp[0][1] if hp else None
    table = [("three cells (T1)", "standard factors", "standard", ref, hand_std),
             ("three cells (T1)", "standard factors", "positive", find("runs/ledge_S_std_on_pos", "T1"), hand_pos),
             ("three cells (T1p)", "positive factors", "positive", find("runs/ledge_S2", "T1p"), hand_pos),
             ("three cells (T1p)", "positive factors", "standard", find("runs/ledge_S_pos_on_std", "T1p"), hand_std),
             ("two cells (T0p)", "positive factors", "positive", find("runs/ledge_S2", "T0p"), hand_pos),
             ("two cells (T0p)", "positive factors", "standard", find("runs/ledge_S_pos_on_std", "T0p"), hand_std)]
    for cells, v in (("three cells", "T1"), ("two cells", "T0"), ("three cells, trainable τ", "T1r")):
        table += [(f"{cells}, curriculum 5 → 30 → 50 % ({v})", "standard factors", "standard", find("runs/ledge_E6rc5", f"{v}_w_m50"), hand_std),
                  (f"{cells}, curriculum 5 → 30 → 50 % ({v})", "standard factors", "positive", find("runs/ledge_S_cur_on_pos", f"{v}_w_m50"), hand_pos),
                  (f"{cells}, curriculum ({v}cp)", "positive factors at 50 %", "positive", find("runs/ledge_S3", f"{v}cp"), hand_pos),
                  (f"{cells}, curriculum ({v}cp)", "positive factors at 50 %", "standard", find("runs/ledge_S_curpos_on_std", f"{v}cp"), hand_std)]
    for name, tr, ev, runs, hrun in table:
        if not runs:
            md.append(f"| {name} | {tr} | {ev} | not run | | | | | |")
            continue
        A = [ps.load(r) for _, r in runs]
        succ = [ps.rate(a)[2] for a in A]; falls = [100 * a["fell"].mean() for a in A]
        hf, dtxt = "–", "–"
        if hrun is not None:
            h = ps.load(hrun); hf = fmt(100 * h["fell"].mean())
            # the arm's mean over seeds per (instance, pose) cell minus the hand timer, two-way bootstrap of the 32 x 64 grid
            d = np.mean([a["fell"] for a in A], axis=0) - h["fell"]
            n_i, n_p = d.shape
            rr = rng_for(f"pair|{name}|{tr}|{ev}")
            boot = [d[np.ix_(rr.integers(0, n_i, n_i), rr.integers(0, n_p, n_p))].mean() for _ in range(N_BOOT)]
            dtxt = f"{100 * d.mean():+.1f} ({100 * np.percentile(boot, 2.5):+.1f} to {100 * np.percentile(boot, 97.5):+.1f})"
        md.append(f"| {name} | {tr} | {ev} | {len(runs)} | {per_seed(succ)} | {per_seed(falls, 1)} | {fmt(float(np.mean(falls)))} | {hf} | {dtxt} |")
    # what the two training conditions learned
    md += ["", "What training produced in the 50 % cell (three cells, per seed): the strongest sensor coupling into a motor cell, the motor biases, "
           "and the behaviour on the instances it was trained for.", "",
           "| trained with | seed | strongest sensor → motor coupling | motor biases (L / R) | quiet speed (m/s) | reverse distance (cm) | first-encounter falls | stalled | success |",
           "|---|---|---|---|---|---|---|---|---|"]
    for lab, runs in (("standard factors", ref), ("positive factors", find("runs/ledge_S2", "T1p"))):
        for seed, run in runs:
            eff = effective_params(run)
            gm = {k: v for k, v in eff.items() if k.startswith("g[") and "->motor" in k}
            k = max(gm, key=lambda k: abs(gm[k]))
            r = json.loads((Path(run) / "metrics.json").read_text())["results"]["trained"]
            md.append(f"| {lab} | {seed} | {gm[k]:+.1f} ({k[2:-1]}) | {eff['z[motorL]']:+.2f} / {eff['z[motorR]']:+.2f} | {r['quiet_speed_mean']:.2f} | "
                      f"{100 * r['reverse_dist_mean']:.1f} | {r['encounter_fell_first']:.2f} | {r['encounter_stalled']:.2f} | {r['encounter_success']:.2f} |")
    if hand_std is not None:
        hs = ps.load(hand_std); line = f"Hand analog timer: standard instances {ps.rate(hs)[2]:.2f} success, {100 * hs['fell'].mean():.1f} % falls"
        if hand_pos is not None:
            hq = ps.load(hand_pos); line += f"; positive instances {ps.rate(hq)[2]:.2f} success, {100 * hq['fell'].mean():.1f} % falls"
        md += ["", line + "."]
    md.append("")
    OUT.write_text("\n".join(md) + "\n")
    print("wrote", OUT, f"({len(md)} lines)")


if __name__ == "__main__":
    main()
