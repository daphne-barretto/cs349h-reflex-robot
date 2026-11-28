"""Run one experiment from a RunConfig: train (or load) the circuit, evaluate it
on the fixed evaluation set with the evaluation hardware, write everything to
a run directory:

  config.json         the RunConfig
  metrics.json        summaries (results.initial / results.trained), config, env, timing
  params.npz          initial and trained analog parameters with names
  history.csv         training loss per step
  eval_rollouts.npz   every per-rollout metric as an (n_inst, n_pose) array
  trajectories.png    first start poses of hardware instance 0 (initial / trained / hand reflex)
  loss.png, video.mp4 (optional), DONE (written last)

`python -m reflexbot.experiment --group g.json` runs a list of configs in one
process; compiled train/eval functions are cached per (hardware, sim, task,
train) so seeds of the same variant compile once.
"""

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .config import HardwareCfg, RunConfig
from .controller import dac_grid, digital_levels, init_logits, load_params, quantize_params, with_logits, with_params
from .evalset import load as load_eval_set
from .methods import (arena_robot, build_analog, digital_title, failure_key, gumbel_temperature, hand_params_for,
                      loss_fn, make_digital_eval_fn, make_eval_fn, make_train_fns, metric_names, metrics_fn, sim_config,
                      task_of)
from .plotting import plot_loss, plot_trajectories
from .seeds import training_batch
from .summary import summarize_run

_CACHE = {}   # (cache key) -> dict(ctrl=..., step=..., eval=...): compiled once per process


def _cache_key(cfg: RunConfig, hw: HardwareCfg, kind: str):
    bits = cfg.ctrl.train_bits if kind == "train" else 0
    return (kind, cfg.task_name, cfg.robot, cfg.ctrl.n_hidden, bits, cfg.ctrl.clip_params, tuple(cfg.ctrl.w_range),
            cfg.ctrl.train_tau, tuple(cfg.ctrl.z_range), hw, cfg.sim, task_of(cfg), cfg.train.lr, cfg.train.clip,
            cfg.eval.score_points)


def _analog_fns(cfg: RunConfig, hw: HardwareCfg, arena, robot, kind: str):
    """Compiled controller template + jitted functions for hardware `hw`, cached across runs."""
    key = _cache_key(cfg, hw, kind)
    if key not in _CACHE:
        ctrl = build_analog(cfg, hw, train_bits=cfg.ctrl.train_bits if kind == "train" else 0)
        entry = {"ctrl": ctrl}
        if kind == "train":
            entry["opt"], entry["step"], entry["batch_loss"] = make_train_fns(ctrl, cfg, arena, robot)
            if cfg.ctrl.train_bits > 0 and cfg.train.hard_from < 1.0:
                _, entry["step_hard"], _ = make_train_fns(ctrl, cfg, arena, robot, hard_gumbel=True)
        else:
            entry["eval"] = make_eval_fn(ctrl, cfg, arena, robot)
        _CACHE[key] = entry
    return _CACHE[key]


def _env_info():
    def git(*args):
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, timeout=5,
                                  cwd=Path(__file__).parent).stdout.strip()
        except Exception:
            return ""
    return {"git_commit": git("rev-parse", "--short", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
            "python": platform.python_version(), "jax": jax.__version__, "platform": platform.platform(),
            "machine": platform.machine()}


def _reshape(metrics, n_inst, n_pose):
    return {k: np.asarray(v).reshape(n_inst, n_pose) for k, v in metrics.items()}


TRAINABLE_DIGITAL = ("mlp", "sampled")


def _trainable_digital(cfg: RunConfig, robot):
    """(module, parameter names, to_vector, from_vector, rollout, title) of a trainable digital controller."""
    key = jax.random.PRNGKey(cfg.seed)
    sim = sim_config(cfg)
    if cfg.method == "mlp":
        from .mlp import init_mlp, make_mlp_rollout, mlp_from_vector, mlp_param_names, mlp_to_vector
        module = init_mlp(key, robot.n_sensors, cfg.mlp.hidden, cfg.mlp.init_scale)
        return (module, mlp_param_names(module), mlp_to_vector, mlp_from_vector, make_mlp_rollout(arena_robot(cfg)[0], robot, sim),
                f"Trained memoryless map ({cfg.mlp.hidden} hidden units, digital)")
    from .sampled import init_sampled, make_sampled_rollout, sampled_from_vector, sampled_param_names, sampled_to_vector
    c = cfg.sampled
    module = init_sampled(key, robot.n_sensors, c.hidden, c.period, c.tau, c.adc_bits, c.dac_bits, c.weight_bits,
                          c.weight_range, c.init_scale)
    return (module, sampled_param_names(module), sampled_to_vector, sampled_from_vector,
            make_sampled_rollout(arena_robot(cfg)[0], robot, sim),
            f"Sampled digital RNN ({c.hidden} cells, {1000 * c.period:.0f} ms, {c.adc_bits}/{c.dac_bits}/{c.weight_bits} bit)")


def _saved_params(out, names):
    """(initial, trained) parameter vectors a finished run stored in its params.npz."""
    d = np.load(Path(out) / "params.npz", allow_pickle=True)
    if [str(n) for n in d["names"]] != [str(n) for n in names]:
        raise ValueError(f"{out}/params.npz: parameter names do not match this controller")
    return np.asarray(d["initial"]), np.asarray(d["analog"])


def run_experiment(cfg: RunConfig, out, variant: str = "", log=print, restore: bool = False) -> dict:
    """Train and evaluate one run. restore=True: no training; the run is evaluated again from the parameters it
    saved earlier (out/params.npz, e.g. unpacked from a checkpoint bundle) under its own config."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    for stale in ("DONE",):
        (out / stale).unlink(missing_ok=True)
    cfg.save(out / "config.json")
    t_start = time.time()
    timing = {}
    arena, robot = arena_robot(cfg)
    es = load_eval_set(cfg.eval.eval_set).subset(cfg.eval.n_inst, cfg.eval.n_pose)
    if es.task != cfg.task_name:
        raise ValueError(f"evaluation set {es.name} is for task {es.task!r}, the run is {cfg.task_name!r}")
    failure = failure_key(cfg)
    starts, chips, noises = (jnp.asarray(a) for a in es.flatten())
    n_distinct = (es.n_pose if cfg.method.startswith("digital") or cfg.method in TRAINABLE_DIGITAL   # hardware-independent
                  else es.n_distinct(cfg.eval_hw.mismatch_rstd, cfg.eval_hw.noise_std))
    k_save = min(cfg.eval.save_trajectories, es.n_pose)
    results, params, history, trajs_to_plot = {}, {}, [], []

    if cfg.method.startswith("digital"):
        t0 = time.time()
        metrics, trajs = make_digital_eval_fn(cfg, arena, robot)(jnp.asarray(es.poses))
        metrics = {k: np.tile(np.asarray(v)[None, :], (es.n_inst, 1)) for k, v in metrics.items()}
        timing["eval"] = time.time() - t0
        results["trained"] = results["initial"] = summarize_run(metrics, n_distinct, failure)
        trajs_to_plot.append((digital_title(cfg), np.asarray(trajs["robot"][:k_save])))
        rollouts = metrics
        saved_trajs = {k: np.asarray(v[:k_save]) for k, v in trajs.items()}
    elif cfg.method == "analog":
        t0 = time.time()
        train = _analog_fns(cfg, cfg.train_hw, arena, robot, "train")
        ev = _analog_fns(cfg, cfg.eval_hw, arena, robot, "eval")
        # Initial parameters for this seed/init (cheap rebuild; the compiled class comes from the cache).
        bits = cfg.ctrl.train_bits
        fresh = build_analog(cfg, cfg.train_hw, train_bits=bits).model
        names = train["ctrl"].param_names
        assert names == ev["ctrl"].param_names
        timing["build"] = time.time() - t0
        if bits > 0:
            model = with_logits(train["ctrl"].model, fresh.d_trainable)
            init_params = np.asarray(digital_levels(model, bits))     # nearest DAC level to the analog init
        else:
            init_params = (hand_params_for(cfg, train["ctrl"]) if cfg.ctrl.init == "hand"
                           else np.asarray(fresh.a_trainable))
            model = with_params(train["ctrl"].model, init_params)

        if cfg.params_from and not restore:
            loaded, loaded_names = load_params(cfg.params_from)
            if loaded_names != names:
                raise ValueError(f"params_from {cfg.params_from}: names {loaded_names} != {names}")
            if bits > 0:      # warm start: logits peaked at the level nearest each loaded analog parameter
                grid = jnp.asarray(dac_grid(bits))
                model = with_logits(model, [init_logits(float(v), grid, cfg.train.warm_sharpness) for v in loaded])
                init_params = np.asarray(digital_levels(model, bits))
                log(f"  few-bit warm start from {cfg.params_from}")
            else:
                model = with_params(model, loaded)
                if cfg.train.finetune:   # stage 2 of a two-stage run: "initial" is the stage-1 result
                    init_params = np.asarray(loaded)
                log(f"  loaded parameters from {cfg.params_from}" + (" (fine-tuning)" if cfg.train.finetune else ""))
        if cfg.train.steps > 0 and not restore and (bits > 0 or not cfg.params_from or cfg.train.finetune):
            import equinox as eqx
            opt_state = train["opt"].init(eqx.filter(model, eqx.is_array))
            t0 = time.time()
            for step in range(cfg.train.steps):
                b_starts, b_chips, b_noises = training_batch(cfg.seed, step + cfg.train.batch_offset, cfg.train.batch,
                                                             arena, task_of(cfg))
                step_fn = (train["step_hard"] if (bits > 0 and "step_hard" in train
                                                  and step >= cfg.train.hard_from * cfg.train.steps) else train["step"])
                model, opt_state, loss = step_fn(model, opt_state, b_starts, b_chips, b_noises,
                                                 gumbel_temperature(cfg, step) if bits > 0 else jnp.asarray(1.0))
                loss = float(loss)
                history.append((step, loss))
                if not np.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at step {step}")
                if step == 0:
                    timing["compile_train"] = time.time() - t0
                if step % 50 == 0 or step == cfg.train.steps - 1:
                    log(f"  [{time.time() - t_start:6.1f}s] step {step:4d}  loss {loss:.4f}")
            timing["train"] = time.time() - t0
        trained_params = np.asarray(digital_levels(model, bits) if bits > 0 else model.a_trainable)
        if cfg.ctrl.quant_bits > 0:      # programmed through b-bit converters: evaluate the rounded values
            init_params = np.asarray(quantize_params(init_params, cfg.ctrl.quant_bits))
            trained_params = np.asarray(quantize_params(trained_params, cfg.ctrl.quant_bits))
        if restore:
            init_params, trained_params = _saved_params(out, names)
            log(f"  restored parameters from {out / 'params.npz'} (evaluation only)")
        params = {"initial": init_params, "trained": trained_params, "names": names}

        t0 = time.time()
        rollouts = {}
        plots = {}
        eval_only = cfg.train.steps == 0 and not cfg.params_from      # the initial circuit is the result
        for label, p in (("trained", trained_params), ("initial", init_params)):
            if label == "initial" and eval_only:
                results["initial"], rollouts["initial"] = results["trained"], rollouts["trained"]
                continue
            metrics, trajs = ev["eval"](with_params(ev["ctrl"].model, p), starts, chips, noises)
            metrics = _reshape(metrics, es.n_inst, es.n_pose)
            results[label] = summarize_run(metrics, n_distinct, failure)
            rollouts[label] = metrics
            if label == "initial":
                plots["initial"] = ("Stage 1 (loaded parameters)" if cfg.params_from and cfg.train.finetune
                                    else f"Initial ({cfg.ctrl.init})", np.asarray(trajs["robot"][:k_save]))
            else:
                plots["trained"] = ((f"Hand design {cfg.hand.kind} in the circuit" if cfg.ctrl.init == "hand" else
                                     f"Hand reflex in the circuit, gain {cfg.ctrl.turn_away_gain:g}") if eval_only
                                    else "Trained (Shem)", np.asarray(trajs["robot"][:k_save]))
                saved_trajs = {k: np.asarray(v[:k_save]) for k, v in trajs.items()}
        trajs_to_plot += [plots[k] for k in ("initial", "trained") if k in plots]
        timing["eval"] = time.time() - t0
        rollouts = rollouts["trained"]
        # The task's digital reference policy on the same poses, for the trajectory plot.
        _, trajs_d = make_digital_eval_fn(cfg, arena, robot)(jnp.asarray(es.poses[:k_save]))
        trajs_to_plot.append((digital_title(cfg), np.asarray(trajs_d["robot"])))
        # "analog" is the optimiser's raw vector (what a later stage resumes from); with clip_params the rollout uses
        # the clipped values, stored as "effective": quote those, not the raw ones.
        effective = np.asarray(ev["ctrl"].clip(jnp.asarray(trained_params, dtype=float)))
        np.savez(out / "params.npz", analog=trained_params, initial=init_params, names=np.array(names), effective=effective)
        np.savez(out / "trajectories.npz", **saved_trajs)
    elif cfg.method in TRAINABLE_DIGITAL:
        import equinox as eqx
        from .mlp import make_policy_train_fns
        t0 = time.time()
        mlp, names, to_vec, from_vec, rollout, trained_title = _trainable_digital(cfg, robot)
        mlp_to_vector, mlp_from_vector = to_vec, from_vec
        init_params = np.asarray(mlp_to_vector(mlp))
        if cfg.params_from and not restore:
            loaded, loaded_names = load_params(cfg.params_from)
            if loaded_names != names:
                raise ValueError(f"params_from {cfg.params_from}: parameter names do not match this controller")
            mlp = mlp_from_vector(mlp, jnp.asarray(loaded))
            if cfg.train.finetune:
                init_params = np.asarray(loaded)
            log(f"  loaded parameters from {cfg.params_from}" + (" (fine-tuning)" if cfg.train.finetune else ""))
        opt, step_fn, evaluate = make_policy_train_fns(rollout, loss_fn(cfg), metrics_fn(cfg), task_of(cfg), arena, robot,
                                                       cfg.train.lr, cfg.train.clip)
        timing["build"] = time.time() - t0
        if cfg.train.steps > 0 and not restore and (not cfg.params_from or cfg.train.finetune):
            opt_state = opt.init(eqx.filter(mlp, eqx.is_array))
            t0 = time.time()
            for step in range(cfg.train.steps):
                b_starts, _, _ = training_batch(cfg.seed, step + cfg.train.batch_offset, cfg.train.batch,
                                                arena, task_of(cfg))
                mlp, opt_state, loss = step_fn(mlp, opt_state, b_starts)
                loss = float(loss)
                history.append((step, loss))
                if not np.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at step {step}")
                if step == 0:
                    timing["compile_train"] = time.time() - t0
                if step % 50 == 0 or step == cfg.train.steps - 1:
                    log(f"  [{time.time() - t_start:6.1f}s] step {step:4d}  loss {loss:.4f}")
            timing["train"] = time.time() - t0
        trained_params = np.asarray(mlp_to_vector(mlp))
        if restore:
            init_params, trained_params = _saved_params(out, names)
            log(f"  restored parameters from {out / 'params.npz'} (evaluation only)")
        params = {"initial": init_params, "trained": trained_params, "names": names}
        t0 = time.time()
        rollouts, plots = {}, {}
        eval_only = cfg.train.steps == 0 and not cfg.params_from
        for label, p in (("trained", trained_params), ("initial", init_params)):
            if label == "initial" and eval_only:
                results["initial"], rollouts["initial"] = results["trained"], rollouts["trained"]
                continue
            metrics, trajs = evaluate(mlp_from_vector(mlp, jnp.asarray(p)), jnp.asarray(es.poses))
            metrics = {k: np.tile(np.asarray(v)[None, :], (es.n_inst, 1)) for k, v in metrics.items()}
            results[label] = summarize_run(metrics, n_distinct, failure)
            rollouts[label] = metrics
            if label == "initial":
                plots["initial"] = ("Stage 1 (loaded parameters)" if cfg.params_from and cfg.train.finetune
                                    else "Initial (random)", np.asarray(trajs["robot"][:k_save]))
            else:
                plots["trained"] = (trained_title, np.asarray(trajs["robot"][:k_save]))
                saved_trajs = {k: np.asarray(v[:k_save]) for k, v in trajs.items()}
        trajs_to_plot += [plots[k] for k in ("initial", "trained") if k in plots]
        timing["eval"] = time.time() - t0
        rollouts = rollouts["trained"]
        _, trajs_d = make_digital_eval_fn(cfg, arena, robot)(jnp.asarray(es.poses[:k_save]))
        trajs_to_plot.append((digital_title(cfg), np.asarray(trajs_d["robot"])))
        np.savez(out / "params.npz", analog=trained_params, initial=init_params, names=np.array(names))
        np.savez(out / "trajectories.npz", **saved_trajs)
    else:
        raise ValueError(f"unknown method {cfg.method!r}")

    timing["total"] = time.time() - t_start
    np.savez(out / "eval_rollouts.npz", **{k: rollouts[k] for k in metric_names(cfg) if k in rollouts})
    with open(out / "history.csv", "w") as f:
        f.write("step,loss\n" + "".join(f"{s},{l:.6g}\n" for s, l in history))
    plot_trajectories(trajs_to_plot, out / "trajectories.png", arena.half_width, n=k_save)
    plot_loss(history, out / "loss.png")
    m = {"schema": 1, "config_hash": cfg.config_hash, "variant": variant, "config": cfg.to_dict(), "env": _env_info(),
         "eval_set": {"name": es.name, "n_inst": es.n_inst, "n_pose": es.n_pose, "n_distinct": n_distinct,
                      "sha256": es.sha256},
         "timing_s": {k: round(v, 3) for k, v in timing.items()}, "results": results,
         "params": {k: dict(zip(params["names"], map(float, params[k]))) for k in ("initial", "trained")} if params else {}}
    (out / "metrics.json").write_text(json.dumps(m, indent=2))
    if cfg.video and cfg.method == "analog":
        from .video import render_run
        render_run(out, log=log)
    (out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    r = results["trained"]
    extra = (f", encounter success {r.get('encounter_success', float('nan')):.3f}, min wheel clearance "
             f"{r.get('min_wheel_clearance_mean', float('nan')):.3f} m" if cfg.task_name in ("ledge", "bump") else
             f", min clearance {r.get('min_clearance_mean', float('nan')):.3f} m, quiet |omega| "
             f"{r.get('quiet_turn_rate_mean', float('nan')):.3f} rad/s")
    log(f"  [{timing['total']:6.1f}s] {out.name}: {failure} {r['n_failed']}/{r['n_rollouts']} "
        f"({100 * r['failure_rate']:.1f} %), speed {r['mean_speed_mean']:.3f} m/s{extra}")
    return m


RESTORE_TOL = 1e-6


def _check_restored(out, metrics) -> float:
    """Largest deviation of the restored run's headline numbers from those stored with its checkpoint (CHECKPOINT
    marker written by scripts/checkpoints.py unpack); writes RESTORED (and MISMATCH when above RESTORE_TOL)."""
    out = Path(out)
    marker = out / "CHECKPOINT"
    stored = json.loads(marker.read_text()) if marker.exists() else {}
    stored = stored.get("metrics", stored)          # the marker holds {"config": ..., "metrics": ...}
    worst, lines = 0.0, []
    for stage in ("initial", "trained"):
        for k, v in (stored.get(stage) or {}).items():
            new = (metrics.get("results", {}).get(stage) or {}).get(k)
            if v is None or new is None or (isinstance(v, float) and np.isnan(v) and np.isnan(new)):
                continue
            dev = abs(float(new) - float(v))
            lines.append(f"{stage}.{k}: stored {v!r}, restored {new!r}")
            worst = max(worst, dev if np.isfinite(dev) else np.inf)
    (out / "RESTORED").write_text(f"largest deviation {worst:.3g}\n" + "\n".join(lines) + "\n")
    (out / "MISMATCH").unlink(missing_ok=True)
    if worst > RESTORE_TOL:
        (out / "MISMATCH").write_text("\n".join(lines) + "\n")
    return worst


def main(argv=None):
    p = argparse.ArgumentParser(description="Run one experiment or a group of experiments in this process.")
    p.add_argument("config", nargs="?", help="config.json (RunConfig)")
    p.add_argument("--set", action="append", default=[], help="override a.b=value (repeatable)")
    p.add_argument("--out", default=None, help="run directory (default runs/<name or timestamp>)")
    p.add_argument("--group", default=None, help="JSON list of {name, config, out, variant} to run in sequence")
    p.add_argument("--video", action="store_true")
    a = p.parse_args(argv)
    if a.group:
        import traceback
        jobs = json.loads(Path(a.group).read_text())
        failed = []
        for j in jobs:
            cfg = RunConfig.from_dict(j["config"])
            if (Path(j["out"]) / "DONE").exists():
                print(f"skip {j['out']} (DONE)"); continue
            print(f"run  {j['out']}")
            try:
                m = run_experiment(cfg, j["out"], variant=j.get("variant", ""), restore=bool(j.get("restore")))
                if j.get("restore") or j.get("check"):
                    worst = _check_restored(j["out"], m)
                    if worst > RESTORE_TOL:
                        failed.append(j["out"]); print(f"MISMATCH {j['out']}: largest deviation {worst:.3g}", flush=True)
            except Exception:              # one failing run must not take the rest of the worker's jobs with it
                failed.append(j["out"]); traceback.print_exc()
                print(f"FAILED {j['out']}", flush=True)
        if failed:
            print(f"{len(failed)} job(s) failed: {failed}")
            sys.exit(1)
        return
    cfg = RunConfig.load(a.config) if a.config else RunConfig()
    cfg = cfg.with_overrides(a.set + (["video=true"] if a.video else []))
    out = a.out or f"runs/{cfg.name or time.strftime('%Y%m%d-%H%M%S')}"
    run_experiment(cfg, out)


if __name__ == "__main__":
    main()
