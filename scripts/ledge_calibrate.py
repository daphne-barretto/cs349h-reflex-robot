"""Day-1 calibration of the ledge task in the JAX simulator (docs/PLAN.md, "Reflex 2: ledge avoidance (design, Oct 24)", section 7; carried out Oct 24).

Measures, on the real simulator rather than the design's numpy toy:
  1. the hand analog timer A1 (default (w_hh, G, A, B) = (0.85, 4, 5, 1.3)) and the digital timer D1 on
     head-on and +-45 deg approaches: reverse / turn / resume timings, heading change, min wheel margin;
  2. the loss of the hand manoeuvres against the degenerate behaviours the design prices (park, straight
     back-and-forth, edge-follow, fall) and the pre-registered 1.5x gate;
  3. solver step: A1 robot paths at dt 0.025 vs 0.0125 and 0.0125 vs 0.00625, and the D1 head-on outcome at each
     (the design asked for 0.025; it is not converged, so every ledge config uses 0.0125);
  4. per-step training cost with one hidden cell at dt 0.0125, batch 32.
Writes docs/results/ledge_calibration.md.
"""

import time
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from reflexbot.baselines import cliff_memoryless_policy, cliff_timer_policy
from reflexbot.closed_loop import SimConfig, make_policy_rollout, make_rollout, make_stateful_policy_rollout
from reflexbot.config import HardwareCfg, RunConfig
from reflexbot.controller import with_params
from reflexbot.methods import arena_robot, build_analog, hand_params_ledge, make_train_fns
from reflexbot.seeds import training_batch
from reflexbot.tasks import LedgeTask, ledge_loss, ledge_loss_terms, ledge_metrics, ledge_signals

OUT = Path("docs/results/ledge_calibration.md")
LEDGE = ["task_name=ledge", "robot.sensor_angles=", "robot.cliff_sensors=(0.04,0.08),(0.04,-0.08)",
         "eval.eval_set=ledge_v1", "ctrl.clip_params=true", "ctrl.w_range=-5,5", "sim.dt=0.0125", "sim.n_save=241"]


def phases(tr, task, robot, arena):
    mu, v, om, c, q = ledge_signals(tr, arena, robot, task)
    t = np.asarray(tr["t"]); mu, v, om, c = map(np.asarray, (mu, v, om, c))
    m = {k: float(x) for k, x in ledge_metrics(tr, arena, robot, task).items()}
    on = np.argmax(mu < task.onset_margin) if (mu < task.onset_margin).any() else None
    rev = (v < -0.01); turn = (np.abs(om) > 0.5)
    t_rev = float(rev.sum() * (t[1] - t[0])); t_turn = float(turn.sum() * (t[1] - t[0]))
    return {"onset_s": None if on is None else round(float(t[on]), 2), "reverse_s": round(t_rev, 2),
            "turn_s": round(t_turn, 2), "max_abs_omega": round(float(np.abs(om).max()), 2),
            "heading_change_deg": round(m["heading_change_deg"], 0), "recovery_time_s": round(m["recovery_time"], 2),
            "min_wheel_margin_cm": round(100 * m["min_wheel_clearance"], 1), "fell": bool(m["fell"]),
            "recovered": bool(m["recovered"]), "stalled": bool(m["stalled"]), "wrong_heading": bool(m["wrong_heading"]),
            "loss": round(float(ledge_loss(tr, arena, robot, task)), 2)}


def main():
    cfg = RunConfig().with_overrides(LEDGE + ["ctrl.n_hidden=1", "ctrl.init=hand", "hand.kind=a1"])
    arena, robot = arena_robot(cfg)
    task = LedgeTask()
    sim = SimConfig(duration=12.0, dt=0.0125, n_save=241)
    starts = {"head-on": jnp.array([0.45, 0.0, 0.0]), "+45 deg": jnp.array([0.45, 0.0, np.pi / 4]),
              "-45 deg": jnp.array([0.45, 0.0, -np.pi / 4])}
    lines = ["# Ledge task: day-1 calibration in the JAX simulator (Oct 24)", "",
             "Start 0.55 m from the +x edge; ideal hardware; A1 = hand analog timer (w_hh 0.85, G 4, A 5, B 1.3, g0 10); "
             "D1 = digital timer (T_rev 1.0, T_turn 1.6); D0 = memoryless (k_r 4, k_t 1 and k_t 0).", ""]
    ctrl = build_analog(cfg, HardwareCfg(0.0, 0.0))
    rollout = make_rollout(ctrl, arena, robot, sim)
    a1 = with_params(ctrl.model, hand_params_ledge(ctrl.param_names, cfg.hand))
    d1 = make_stateful_policy_rollout(cliff_timer_policy(), 2, arena, robot, sim)
    d0 = make_policy_rollout(cliff_memoryless_policy(4.0, 1.0), arena, robot, sim)
    d0p = make_policy_rollout(cliff_memoryless_policy(4.0, 0.0), arena, robot, sim)
    rows = {}
    for name, fn in [("A1", lambda s: rollout(a1, s, 5_000_000)), ("D1", d1), ("D0 k_t 1", d0), ("D0 k_t 0", d0p)]:
        for sname, s in starts.items():
            rows[(name, sname)] = phases(fn(s), task, robot, arena)
    keys = list(next(iter(rows.values())).keys())
    lines += ["## 1. Manoeuvre timings and outcomes", "", "| controller | approach | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
    for (name, sname), r in rows.items():
        lines.append(f"| {name} | {sname} | " + " | ".join(str(r[k]) for k in keys) + " |")
    # 2. pricing: best hand manoeuvre vs degenerate rows (synthetic park / straight back-and-forth / fall / edge-follow)
    t = np.linspace(0, 12, 241); dt = t[1] - t[0]
    def synth(xs, v, om):
        th = np.cumsum(om) * dt
        rs = jnp.stack([jnp.asarray(xs), jnp.zeros(241), jnp.asarray(th)], axis=1)
        sum_m = (np.asarray(v) - 0.2) / 0.15; diff_m = np.asarray(om) / 1.875
        motor = jnp.stack([jnp.asarray((sum_m - diff_m) / 2), jnp.asarray((sum_m + diff_m) / 2)], axis=1)
        from reflexbot.robot import sensor_readings
        sens = jax.vmap(lambda r: sensor_readings(r, arena, robot))(rs)
        return {"t": jnp.asarray(t), "robot": rs, "ctrl": jnp.zeros((241, 2)), "sensors": sens, "motor": motor}
    x_cruise = np.minimum(0.45 + t * 0.2, 0.95)
    park = synth(x_cruise, np.where(t < 2.5, 0.2, 0.0), np.zeros(241))
    fall = synth(0.45 + t * 0.2, np.full(241, 0.2), np.zeros(241))
    # straight back-and-forth: reverse 1 s, drive forward again, repeat
    v_bf = np.where(t < 2.5, 0.2, np.where(((t - 2.5) % 2.0) < 1.0, -0.1, 0.2))
    x_bf = 0.45 + np.cumsum(v_bf) * dt
    x_bf = np.minimum(x_bf, 0.95 + 0.0)
    backforth = synth(x_bf, v_bf, np.zeros(241))
    # edge-follow at 5 mm wheel margin: drive along the edge after reaching it (heading 90 deg at x = 0.995 - 0.08)
    v_ef = np.full(241, 0.15); om_ef = np.where((t >= 2.5) & (t < 2.5 + (np.pi / 2) / 1.25), 1.25, 0.0)
    x_ef = np.minimum(0.45 + t * 0.2, 0.915)
    edge = synth(x_ef, np.where(t < 2.5, 0.2, 0.15), om_ef)
    prices = {"park at the edge": float(ledge_loss(park, arena, robot, task)),
              "fall at ~2.7 s, drive on": float(ledge_loss(fall, arena, robot, task)),
              "straight back-and-forth": float(ledge_loss(backforth, arena, robot, task)),
              "edge-follow (synthetic)": float(ledge_loss(edge, arena, robot, task))}
    best_hand = min(rows[("A1", s)]["loss"] for s in starts) if all(rows[("A1", s)]["recovered"] for s in starts) else min(rows[("D1", s)]["loss"] for s in starts)
    worst_hand = max(max(rows[("A1", s)]["loss"], rows[("D1", s)]["loss"]) for s in starts)
    lines += ["", "## 2. Pricing (loss per 12 s rollout)", "", "| behaviour | loss |", "|---|---|"]
    for k, v in prices.items():
        lines.append(f"| {k} | {v:.2f} |")
    for name in ("A1", "D1"):
        lines.append(f"| {name} hand manoeuvre, head-on / +45 / -45 | " + " / ".join(f"{rows[(name, s)]['loss']:.2f}" for s in starts) + " |")
    gate = min(prices.values()) / worst_hand if worst_hand > 0 else float("nan")
    lines += ["", f"Gate (cheapest degenerate / most expensive hand manoeuvre) = **{gate:.2f}×** (pre-registered threshold 1.5×).", ""]
    terms = {k: float(v) for k, v in ledge_loss_terms(rollout(a1, starts["head-on"], 5_000_000), arena, robot, task).items()}
    lines += ["A1 head-on loss terms (unweighted): " + ", ".join(f"{k} {v:.4f}" for k, v in terms.items()), ""]
    # 3. dt check: A1 paths at the design's dt 0.025, the adopted 0.0125 and a 0.00625 reference; D1 head-on outcome at each
    paths, d1_outcome = {}, {}
    for dt_ in (0.025, 0.0125, 0.00625):
        sim_ = SimConfig(duration=12.0, dt=dt_, n_save=241)
        ctrl_ = build_analog(cfg, HardwareCfg(0.0, 0.0)); roll_ = make_rollout(ctrl_, arena, robot, sim_)
        a1_ = with_params(ctrl_.model, hand_params_ledge(ctrl_.param_names, cfg.hand))
        paths[dt_] = {k: roll_(a1_, s, 5_000_000)["robot"] for k, s in starts.items()}
        d1_ = make_stateful_policy_rollout(cliff_timer_policy(cfg.hand.T_rev, cfg.hand.T_turn), 2, arena, robot, sim_)
        m_ = ledge_metrics(d1_(starts["head-on"]), arena, robot, task)
        d1_outcome[dt_] = next(k for k in ("recovered", "fell_first", "stalled", "wrong_heading") if bool(m_[k]))
    def maxdiff(a, b):
        return ", ".join(f"{float(jnp.max(jnp.linalg.norm(paths[a][k][:, :2] - paths[b][k][:, :2], axis=1))) * 1000:.2f} mm" for k in starts)
    lines += ["## 3. Solver step", "",
              f"Max A1 position difference over the three approaches (head-on / +45 / -45): dt 0.025 vs 0.0125: {maxdiff(0.025, 0.0125)}; "
              f"dt 0.0125 vs 0.00625: {maxdiff(0.0125, 0.00625)} (design asked for < 1 mm).", "",
              "D1 head-on outcome: " + ", ".join(f"dt {dt_:g}: {o}" for dt_, o in d1_outcome.items()) + ".", ""]
    # 4. cost
    tcfg = cfg.with_overrides(["ctrl.init=random", "train.steps=3"])
    ctrl_t = build_analog(tcfg, HardwareCfg(0.05, 0.0))
    opt, step, _ = make_train_fns(ctrl_t, tcfg, arena, robot)
    model = ctrl_t.model; state = opt.init(eqx.filter(model, eqx.is_array))
    b = training_batch(0, 0, 32, arena, task)
    t0 = time.time(); model, state, loss = step(model, state, *b, jnp.asarray(1.0)); jax.block_until_ready(loss); t_compile = time.time() - t0
    t0 = time.time()
    for k in range(1, 4):
        b = training_batch(0, k, 32, arena, task)
        model, state, loss = step(model, state, *b, jnp.asarray(1.0)); jax.block_until_ready(loss)
    t_step = (time.time() - t0) / 3
    lines += ["## 4. Training cost (one hidden cell, dt 0.0125, batch 32, unpinned)", "",
              f"compile {t_compile:.1f} s, {t_step:.3f} s per step, first losses {float(loss):.3f}; "
              f"a 300-step run ≈ {t_compile + 300 * t_step:.0f} s.", ""]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
