"""Tests for parameter injection, the shared evaluation set, and video rendering."""

import jax.numpy as jnp
import numpy as np
import pytest

from reflexbot.arena import Arena
from reflexbot.robot import RobotParams

from reflexbot.baselines import turn_away_policy
from reflexbot.closed_loop import SimConfig, make_policy_rollout, make_rollout
from reflexbot.controller import ControllerConfig, build_controller, load_params, with_params
from reflexbot.tasks import EVAL_ARGS_SEED_BASE, EVAL_NOISE_SEED_BASE, eval_set
import reflexbot.video as video
from reflexbot.video import (Panel, check_panels, choose_format, default_fps, ffmpeg_available, render_video,
                             simulate_panels, summarize_panels, video_sim)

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


def test_video_sim_frame_count_and_validation():
    assert video_sim(SimConfig(duration=12.0), fps=20).n_save == 241
    assert video_sim(SimConfig(duration=12.0), fps=20, speed=0.5).n_save == 481
    for bad in ({"fps": 0}, {"fps": -5}, {"fps": 10, "speed": 0.0}):
        with pytest.raises(ValueError):
            video_sim(SimConfig(duration=12.0), **bad)
    assert default_fps("x.gif") == 10 and default_fps("x.mp4") == 20
    assert check_panels(["trained", "hand"]) == ["trained", "hand"]
    for bad in ([], ["Trained"], ["hand", "foo"]):
        with pytest.raises(ValueError):
            check_panels(bad)


def test_gif_fallback_without_ffmpeg(monkeypatch, tmp_path):
    monkeypatch.setattr(video, "ffmpeg_available", lambda: False)
    assert choose_format("auto") == "gif"
    with pytest.raises(RuntimeError, match="ffmpeg"):
        choose_format("mp4")
    with pytest.raises(RuntimeError, match="ffmpeg"):
        video._FrameSink(tmp_path / "v.mp4", 8, 8, 8)
    with pytest.raises(ValueError):
        choose_format("avi")


def test_ray_geometry_is_clamped():
    from reflexbot.video import MAX_RAY_DRAWN, _ray_geometry
    arena, robot = Arena(), RobotParams()
    states = np.array([[[0.0, 0.0, 0.0]], [[1.5, 0.0, 0.0]], [[0.95, 0.0, 0.0]], [[2.5, 0.3, 0.01]]])  # (4 robots, 1 step)
    r0, r1 = _ray_geometry(states, arena, robot)
    length = np.linalg.norm(r1 - r0, axis=-1)
    assert np.all(length >= -1e-12) and np.all(length <= MAX_RAY_DRAWN + 1e-12)
    assert np.all(length[1:] < 1e-9)                       # outside or overlapping a wall: zero-length rays
    assert abs(length[0, 0, 0] - MAX_RAY_DRAWN) < 1e-9      # in the middle: full stub


@pytest.fixture(scope="module")
def tiny_panels():
    ctrl = build_controller(ControllerConfig(mismatch_rstd=0.05, init="turn_away", seed=0))
    sim = video_sim(SimConfig(duration=1.5), fps=8)
    rollout = make_rollout(ctrl, sim=sim)
    base = make_policy_rollout(turn_away_policy(), sim=sim)
    starts, args_seeds, noise_seeds = eval_set(0, 2)
    return simulate_panels([("circuit", lambda r0, s_a, s_n: rollout(ctrl.model, r0, s_a, s_n)),
                            ("digital", lambda r0, s_a, s_n: base(r0))], starts, args_seeds, noise_seeds)


def test_render_gif(tiny_panels, tmp_path):
    panels = tiny_panels
    assert all(isinstance(p, Panel) and p.traj["robot"].shape == (2, 13, 3) for p in panels)
    rows = summarize_panels(panels)
    assert set(rows) == {"circuit", "digital"} and all(r["n"] == 2 for r in rows.values())
    out = render_video(panels, tmp_path / "v.gif", fps=8, title="test", trace_robot=1)
    assert out.exists() and out.stat().st_size > 5_000
    with pytest.raises(ValueError):
        render_video(panels, tmp_path / "v.avi")
    with pytest.raises(ValueError):
        render_video(panels, tmp_path / "v.gif", trace_robot=5)
    shifted = [panels[0], Panel("shifted", {**panels[1].traj, "t": panels[1].traj["t"] + 0.5})]
    with pytest.raises(ValueError, match="time axis"):
        render_video(shifted, tmp_path / "w.gif")


@pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg not installed")
def test_render_mp4(tiny_panels, tmp_path):
    out = render_video(tiny_panels, tmp_path / "v.mp4", fps=8, traces=False)
    assert out.exists() and out.stat().st_size > 5_000
    assert choose_format("auto") == "mp4"
