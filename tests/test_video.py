"""Tests for parameter injection, the shared evaluation set, and video rendering."""

import jax.numpy as jnp
import numpy as np
import pytest

from reflexbot.baselines import turn_away_policy
from reflexbot.closed_loop import SimConfig, make_policy_rollout, make_rollout
from reflexbot.controller import ControllerConfig, build_controller, load_params, with_params
from reflexbot.tasks import EVAL_ARGS_SEED_BASE, EVAL_NOISE_SEED_BASE, eval_set
from reflexbot.video import (Panel, choose_format, ffmpeg_available, render_video, simulate_panels,
                             summarize_panels, video_sim)

SIM = SimConfig(duration=2.0, n_save=21)


def test_with_params_reproduces_another_build():
    rand = build_controller(ControllerConfig(mismatch_rstd=0.05, init="random", seed=0))
    hand = build_controller(ControllerConfig(mismatch_rstd=0.05, init="turn_away", seed=0))
    injected = with_params(rand.model, hand.model.a_trainable)
    a = make_rollout(rand, sim=SIM)(injected, jnp.array([0.5, 0.2, 0.0]), EVAL_ARGS_SEED_BASE)
    b = make_rollout(hand, sim=SIM)(hand.model, jnp.array([0.5, 0.2, 0.0]), EVAL_ARGS_SEED_BASE)
    assert jnp.allclose(a["robot"], b["robot"], atol=1e-12)
    with pytest.raises(ValueError):
        with_params(rand.model, jnp.zeros(3))


def test_load_params_roundtrip(tmp_path):
    ctrl = build_controller(ControllerConfig(seed=1))
    np.savez(tmp_path / "params.npz", analog=np.asarray(ctrl.model.a_trainable), names=np.array(ctrl.param_names))
    analog, names = load_params(tmp_path / "params.npz")
    assert names == ctrl.param_names
    assert jnp.allclose(with_params(ctrl.model, analog).a_trainable, ctrl.model.a_trainable)


def test_eval_set_is_fixed_and_disjoint_from_training_seeds():
    starts, args_seeds, noise_seeds = eval_set(0, 16)
    starts2, _, _ = eval_set(0, 16)
    assert starts.shape == (16, 3) and jnp.array_equal(starts, starts2)
    assert int(args_seeds.min()) == EVAL_ARGS_SEED_BASE and int(noise_seeds.min()) == EVAL_NOISE_SEED_BASE
    assert int(args_seeds.min()) >= 900_000 and int(noise_seeds.min()) >= 900_000  # training draws < 900_000
    assert len(set(map(int, args_seeds)) & set(map(int, noise_seeds))) == 0


def test_video_sim_frame_count():
    assert video_sim(SimConfig(duration=12.0), fps=20).n_save == 241
    assert video_sim(SimConfig(duration=12.0), fps=20, speed=0.5).n_save == 481


def _tiny_panels():
    ctrl = build_controller(ControllerConfig(mismatch_rstd=0.05, init="turn_away", seed=0))
    sim = video_sim(SimConfig(duration=1.5), fps=8)
    rollout = make_rollout(ctrl, sim=sim)
    base = make_policy_rollout(turn_away_policy(), sim=sim)
    starts, args_seeds, noise_seeds = eval_set(0, 2)
    return simulate_panels([("circuit", lambda r0, s_a, s_n: rollout(ctrl.model, r0, s_a, s_n)),
                            ("digital", lambda r0, s_a, s_n: base(r0))], starts, args_seeds, noise_seeds)


def test_render_gif(tmp_path):
    panels = _tiny_panels()
    assert all(isinstance(p, Panel) and p.traj["robot"].shape == (2, 13, 3) for p in panels)
    rows = summarize_panels(panels)
    assert set(rows) == {"circuit", "digital"} and all(r["n"] == 2 for r in rows.values())
    out = render_video(panels, tmp_path / "v.gif", fps=8, title="test")
    assert out.exists() and out.stat().st_size > 10_000
    with pytest.raises(ValueError):
        render_video(panels, tmp_path / "v.avi")


@pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg not installed")
def test_render_mp4(tmp_path):
    out = render_video(_tiny_panels(), tmp_path / "v.mp4", fps=8, traces=False)
    assert out.exists() and out.stat().st_size > 5_000
    assert choose_format("auto") == "mp4"
