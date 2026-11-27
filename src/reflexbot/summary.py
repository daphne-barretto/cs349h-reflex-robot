"""Aggregate per-rollout metrics into run summaries and sweep tables."""

import csv
import json
import math
from pathlib import Path

import numpy as np

CONFIG_COLUMNS = ["method", "task_name", "seed", "ctrl.init", "ctrl.n_hidden", "ctrl.turn_away_gain", "ctrl.quant_bits",
                  "ctrl.train_bits", "ctrl.train_tau", "ctrl.z_range", "ctrl.w_range", "hand_gain", "hand.kind", "hand.w_hh", "hand.G", "hand.A", "hand.B", "hand.g0", "hand.kt0",
                  "hand.w_LL", "hand.w_RR", "hand.k_r", "hand.k_t", "hand.T_rev", "hand.T_turn", "train_hw.mismatch_rstd",
                  "train_hw.noise_std", "eval_hw.mismatch_rstd", "eval_hw.noise_std", "train_hw.positive", "eval_hw.positive", "task.loss", "task.w_cruise",
                  "task.turn_gate", "task.cruise_gated", "task.margin", "ledge.w_turn", "ledge.w_latch", "ledge.gate_T",
                  "ledge.w_barrier", "ctrl.clip_params", "sim.dt", "mlp.hidden", "sampled.hidden", "sampled.period",
                  "sampled.adc_bits", "sampled.dac_bits", "sampled.weight_bits", "train.steps", "train.finetune", "train.batch_offset",
                  "params_from"]


def wilson_ci(k: int, n: int, z: float = 1.96):
    """Wilson score interval for k successes in n trials."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _ratio_summary(num, den, prefix):
    """Ratio estimator with per-chip and per-pose cluster SEs (e.g. recovered encounters / valid encounters)."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    n_inst, n_pose = num.shape
    tot = den.sum()
    r = num.sum() / tot if tot > 0 else float("nan")
    if tot <= 0 or not np.isfinite(r):
        return {f"{prefix}": r, f"{prefix}_n": int(tot), f"{prefix}_se_cluster": float("nan")}
    def cluster_se(axis):
        n = num.sum(axis=axis); d = den.sum(axis=axis); k = len(n)
        resid = n - r * d
        return math.sqrt(k / (k - 1) * np.sum(resid ** 2)) / tot if k > 1 else 0.0
    return {f"{prefix}": float(r), f"{prefix}_n": int(tot),
            f"{prefix}_se_cluster": float(max(cluster_se(1), cluster_se(0)))}


def summarize_run(metrics: dict, n_distinct: int, failure: str = "collided") -> dict:
    """Summary of per-rollout metrics given as a dict of (n_inst, n_pose) arrays.

    `failure` names the binary failure metric: "collided" (wall avoidance) or
    "fell" (ledge). Its rate is reported as failure_rate and, for the wall task,
    also under the historical collision_* names. For the ledge task the
    per-encounter success (recovered / valid encounters) is added.
    """
    coll = np.asarray(metrics[failure], dtype=float)
    n_inst, n_pose = coll.shape
    k, n = int(coll.sum()), coll.size
    per_chip, per_pose = coll.mean(axis=1), coll.mean(axis=0)
    se_chips = per_chip.std(ddof=1) / math.sqrt(n_inst) if n_inst > 1 else 0.0
    se_poses = per_pose.std(ddof=1) / math.sqrt(n_pose) if n_pose > 1 else 0.0
    lo, hi = wilson_ci(round(k * n_distinct / n), n_distinct)
    out = {"n_rollouts": n, "n_distinct": int(n_distinct), "failure": failure, "n_failed": k, "failure_rate": k / n,
           "failure_ci95_lo": lo, "failure_ci95_hi": hi,
           "se_chips": float(se_chips), "se_poses": float(se_poses), "se_cluster": float(max(se_chips, se_poses)),
           "chips_with_zero_failures": int((per_chip == 0).sum())}
    if failure == "collided":
        out.update({"n_collided": k, "collision_rate": k / n, "collision_ci95_lo": lo, "collision_ci95_hi": hi,
                    "chips_with_zero_collisions": out["chips_with_zero_failures"],
                    "collisions_per_metre": k / max(float(np.asarray(metrics["path_length"]).sum()), 1e-9)})
    if "recovered" in metrics:
        valid = np.asarray(metrics["encounter_valid"], dtype=float)
        out.update(_ratio_summary(metrics["recovered"], valid, "encounter_success"))
        for deg in (90, 120):            # criterion sensitivity: success at other resume-heading thresholds
            if f"recovered_{deg}" in metrics:
                out.update(_ratio_summary(metrics[f"recovered_{deg}"], valid, f"encounter_success_{deg}"))
        for name in ("fell_first", "stalled", "wrong_heading"):
            out.update(_ratio_summary(metrics[name], valid, f"encounter_{name}"))
        out["n_encounters_valid"] = int(valid.sum())
        out["cut_fraction"] = float(1 - valid.sum() / max(np.asarray(metrics["has_encounter"], dtype=float).sum(), 1))
    for name, arr in metrics.items():
        if name == failure:
            continue
        a = np.asarray(arr, dtype=float)
        a = a[np.isfinite(a)]
        out[f"{name}_mean"] = float(a.mean()) if a.size else float("nan")
        out[f"{name}_std"] = float(a.std(ddof=1)) if a.size > 1 else 0.0
    return out


def paired_collision_delta(coll_a, coll_b):
    """Paired difference of collision indicators on identical (chip, pose) cells: (delta, cluster SE)."""
    d = np.asarray(coll_a, dtype=float) - np.asarray(coll_b, dtype=float)
    n_inst, n_pose = d.shape
    se_chips = d.mean(axis=1).std(ddof=1) / math.sqrt(n_inst) if n_inst > 1 else 0.0
    se_poses = d.mean(axis=0).std(ddof=1) / math.sqrt(n_pose) if n_pose > 1 else 0.0
    return float(d.mean()), float(max(se_chips, se_poses))


def _get(d, dotted):
    for part in dotted.split("."):
        if not isinstance(d, dict) or part not in d:
            return None
        d = d[part]
    return d


def collect_runs(sweep_dir, which="trained") -> list:
    """One flat row per finished run under sweep_dir (config columns + summary of results[which])."""
    rows = []
    for mpath in sorted(Path(sweep_dir).glob("*/metrics.json")):
        m = json.loads(mpath.read_text())
        if not (mpath.parent / "DONE").exists():
            continue
        row = {"run": mpath.parent.name, "variant": m.get("variant", ""), "config_hash": m["config_hash"],
               "eval_set": m["eval_set"]["name"], "eval_sha": m["eval_set"]["sha256"]}
        for c in CONFIG_COLUMNS:
            row[c] = _get(m["config"], c)
        row.update(m["results"][which])
        row["train_time_s"] = m["timing_s"].get("train", 0.0)
        rows.append(row)
    return rows


def aggregate(rows, keys, metrics=None) -> list:
    """Mean / std / sem / min / max of numeric columns over rows sharing the same `keys` (e.g. over seeds)."""
    if not rows:
        return []
    if metrics is None:
        skip = set(keys) | {"run", "variant", "config_hash", "eval_set", "eval_sha", "seed"} | set(CONFIG_COLUMNS)
        metrics = [c for c in rows[0] if c not in skip and isinstance(rows[0][c], (int, float)) and not isinstance(rows[0][c], bool)]
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r.get(k) for k in keys), []).append(r)
    out = []
    for key, grp in groups.items():
        row = dict(zip(keys, key)); row["n_runs"] = len(grp)
        for mname in metrics:
            vals = np.array([g[mname] for g in grp if g.get(mname) is not None], dtype=float)
            if vals.size == 0:
                continue
            row[f"{mname}_mean"] = float(vals.mean())
            row[f"{mname}_std"] = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
            row[f"{mname}_sem"] = row[f"{mname}_std"] / math.sqrt(vals.size)
            row[f"{mname}_min"], row[f"{mname}_max"] = float(vals.min()), float(vals.max())
        out.append(row)
    return out


def write_csv(rows, path):
    if not rows:
        Path(path).write_text("")
        return
    cols = list(dict.fromkeys(c for r in rows for c in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in rows:
            w.writerow({c: _fmt(r.get(c)) for c in cols})


def write_md(rows, path, columns, title=None):
    lines = [f"## {title}", ""] if title else []
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("|" + "---|" * len(columns))
    for r in rows:
        lines.append("| " + " | ".join(_fmt(r.get(c)) for c in columns) + " |")
    Path(path).write_text("\n".join(lines) + "\n")


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)
