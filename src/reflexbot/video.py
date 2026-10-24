"""Render closed-loop rollouts as videos.

Each panel shows one controller driving the same set of robots from the same
start poses in the arena: the body (a circle with a heading tick), the two
proximity-sensor rays (thicker and darker as the reading rises), the path so
far, and a collision marker (the body turns red and stays red). Under each
panel a trace strip plots the sensor readings and motor commands of the first
robot with a moving cursor, so the sensor -> motor reflex can be read off
directly. Panels are synchronized in time, so "initial / trained / hand
reflex" can be compared frame by frame.

Output is MP4 when ffmpeg is on the PATH, otherwise an animated GIF written
with Pillow (already a matplotlib dependency), so nothing new is required.
"""

import shutil
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .arena import Arena
from .closed_loop import SimConfig
from .robot import RobotParams, body_velocity

DPI = 100                 # fixed so the pixel size stays even (libx264 needs that)
PANEL_W_IN = 4.2          # inches per panel
ARENA_H_IN = 4.4
TRACE_H_IN = 1.6
MAX_RAY_DRAWN = 0.3       # metres of sensor ray drawn beyond the body (a reading at 0.3 m gap is 0.05)
STATUS_BAND = 0.32        # metres of space above the arena for the status text


@dataclass
class Panel:
    """One controller's rollouts: numpy arrays t (T,), robot (N,T,3), sensors (N,T,S), motor (N,T,2)."""
    title: str
    traj: dict


def video_sim(sim: SimConfig, fps: int, speed: float = 1.0) -> SimConfig:
    """A SimConfig that saves one state per video frame (speed 1.0 = real time)."""
    return replace(sim, n_save=int(round(sim.duration * fps / speed)) + 1)


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def choose_format(fmt: str = "auto") -> str:
    """'auto' -> 'mp4' if ffmpeg is installed, else 'gif'."""
    if fmt == "auto":
        return "mp4" if ffmpeg_available() else "gif"
    if fmt not in ("mp4", "gif"):
        raise ValueError(f"unknown video format {fmt!r}")
    return fmt


def simulate_panels(controllers, starts, args_seeds, noise_seeds):
    """Roll out every controller on the same starts and hardware instances.

    `controllers` is a list of (title, rollout_fn) with
    rollout_fn(robot_state0, args_seed, noise_seed) -> trajectory dict; the
    functions are vmapped over the robots. Returns a list of Panel.
    """
    panels = []
    for title, fn in controllers:
        tr = {k: np.asarray(v) for k, v in jax.vmap(fn)(starts, args_seeds, noise_seeds).items()}
        if tr["t"].ndim == 2:          # vmap stacks the (identical) time axis once per robot
            tr["t"] = tr["t"][0]
        panels.append(Panel(title, tr))
    return panels


def _ray_geometry(robot_states, arena: Arena, p: RobotParams):
    """Start and end points of each drawn sensor ray: two arrays (N, T, S, 2)."""
    x, y, th = robot_states[..., 0], robot_states[..., 1], robot_states[..., 2]
    ang = th[..., None] + np.asarray(p.sensor_angles)
    dist = np.asarray(arena.ray_distance(jnp.asarray(x)[..., None], jnp.asarray(y)[..., None], jnp.asarray(ang)))
    c, s = np.cos(ang), np.sin(ang)
    r0, r1 = p.radius, np.minimum(dist, p.radius + MAX_RAY_DRAWN)
    start = np.stack([x[..., None] + r0 * c, y[..., None] + r0 * s], axis=-1)
    end = np.stack([x[..., None] + r1 * c, y[..., None] + r1 * s], axis=-1)
    return start, end


class _FrameSink:
    """Where rendered RGBA frames go: an ffmpeg process (mp4) or a list of Pillow images (gif)."""

    def __init__(self, out: Path, width: int, height: int, fps: int):
        self.out, self.fps, self.frames, self.proc = out, fps, [], None
        if out.suffix.lower() == ".mp4":
            if not ffmpeg_available():
                raise RuntimeError("ffmpeg is not on the PATH: install it (macOS: brew install ffmpeg) or write a .gif")
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                   "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an",
                   "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",      # libx264 needs even dimensions
                   "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", str(out)]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        elif out.suffix.lower() != ".gif":
            raise ValueError(f"output must end in .mp4 or .gif, got {out.name!r}")

    def add(self, rgba: memoryview):
        if self.proc is not None:
            self.proc.stdin.write(rgba)
        else:
            from PIL import Image
            im = Image.frombuffer("RGBA", (rgba.shape[1], rgba.shape[0]), rgba, "raw", "RGBA", 0, 1)
            self.frames.append(im.convert("RGB").quantize(colors=128))   # palette frames keep memory ~1 MB each

    def close(self):
        if self.proc is not None:
            self.proc.stdin.close()
            err = self.proc.stderr.read().decode(errors="replace")
            if self.proc.wait() != 0:
                raise RuntimeError(f"ffmpeg failed: {err.strip()}")
        else:
            self.frames[0].save(self.out, save_all=True, append_images=self.frames[1:],
                                duration=int(round(1000 / self.fps)), loop=0, optimize=False)


def render_video(panels, out, arena: Arena = Arena(), robot: RobotParams = RobotParams(),
                 fps: int = 20, traces: bool = True, title: str | None = None):
    """Write the animation of `panels` (list of Panel) to `out` (.mp4 or .gif). Returns the path.

    The static parts (arena, trace curves, titles) are rasterized once; each
    frame restores that background and redraws only the moving artists, then
    the pixels go straight to ffmpeg or Pillow. That is ~10x faster than
    matplotlib's FuncAnimation.save, which re-renders the whole figure per frame.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle, Rectangle
    import matplotlib.pyplot as plt

    out = Path(out)
    P = len(panels)
    T = min(len(pn.traj["t"]) for pn in panels)
    N = min(pn.traj["robot"].shape[0] for pn in panels)
    L = arena.half_width
    cmap = plt.get_cmap("tab10" if N <= 10 else "tab20")
    colors = [cmap(k % cmap.N) for k in range(N)]

    rows = 2 if traces else 1
    fig_h = ARENA_H_IN + (TRACE_H_IN if traces else 0.0) + (0.3 if title else 0.0)
    fig = Figure(figsize=(PANEL_W_IN * P, fig_h), dpi=DPI)
    canvas = FigureCanvasAgg(fig)
    axes = fig.subplots(rows, P, squeeze=False,
                        gridspec_kw={"height_ratios": [ARENA_H_IN, TRACE_H_IN] if traces else [1]})
    if title:
        fig.suptitle(title, fontsize=12)

    def animated(artist):
        artist.set_animated(True)       # excluded from the background draw; redrawn per frame
        return artist

    # Precompute per-panel geometry and build the artists.
    art = []
    for j, pn in enumerate(panels):
        tr = pn.traj
        rs = tr["robot"][:N, :T]
        clearance = np.minimum(L - np.abs(rs[..., 0]), L - np.abs(rs[..., 1])) - robot.radius
        collided_by = np.minimum.accumulate(clearance, axis=1) < 0.0        # (N, T): collided at or before t
        ray0, ray1 = _ray_geometry(rs, arena, robot)
        ax = axes[0, j]
        ax.add_patch(Rectangle((-L, -L), 2 * L, 2 * L, fill=False, lw=2, color="k"))
        ax.set_xlim(-L - 0.1, L + 0.1); ax.set_ylim(-L - 0.1, L + STATUS_BAND)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(pn.title, fontsize=11)
        status = animated(ax.text(-L, L + STATUS_BAND - 0.04, "", va="top", ha="left",
                                  fontsize=9, family="monospace"))
        robots = []
        for k in range(N):
            col = colors[k]
            trail = animated(ax.plot([], [], lw=1.0, color=col, alpha=0.6)[0])
            body = animated(ax.add_patch(Circle((0, 0), robot.radius, fc=col, ec="k" if k == 0 else col,
                                                alpha=0.5, lw=1.8 if k == 0 else 1.0)))
            heading = animated(ax.plot([], [], lw=1.5, color="k")[0])
            rays = [animated(ax.plot([], [], lw=0.6, color="0.2", solid_capstyle="round")[0])
                    for _ in range(ray0.shape[2])]
            robots.append((trail, body, heading, rays))
        cursor = None
        if traces:
            axt = axes[1, j]
            t = tr["t"][:T]
            s = tr["sensors"][0, :T]
            m = tr["motor"][0, :T]
            axt.plot(t, s[:, 0], color="tab:blue", lw=1.2, label="sensor L")
            axt.plot(t, s[:, 1], color="tab:orange", lw=1.2, label="sensor R")
            axt.plot(t, m[:, 0], color="tab:green", lw=1.2, ls="--", label="motor L")
            axt.plot(t, m[:, 1], color="tab:red", lw=1.2, ls="--", label="motor R")
            axt.set_ylim(-1.05, 1.05); axt.set_xlim(t[0], t[-1])
            axt.set_xlabel("time (s)", fontsize=8); axt.tick_params(labelsize=7)
            axt.set_title("robot with the black edge: sensors (solid), motor commands (dashed)", fontsize=8)
            if j == 0:
                axt.legend(fontsize=6, loc="lower left", ncol=4, frameon=False)
            cursor = animated(axt.axvline(t[0], color="k", lw=0.8))
        art.append(dict(ax=ax, axt=axes[1, j] if traces else None, rs=rs, sens=tr["sensors"][:N, :T],
                        collided_by=collided_by, ray0=ray0, ray1=ray1, status=status, robots=robots,
                        cursor=cursor, t=tr["t"][:T]))
    fig.tight_layout(rect=(0, 0, 1, 0.96) if title else None)

    def update(i):
        for a in art:
            t = a["t"][i]
            for k, (trail, body, heading, rays) in enumerate(a["robots"]):
                x, y, th = a["rs"][k, i]
                trail.set_data(a["rs"][k, :i + 1, 0], a["rs"][k, :i + 1, 1])
                body.center = (x, y)
                if a["collided_by"][k, i]:
                    body.set_facecolor("red"); body.set_edgecolor("k" if k == 0 else "red")
                heading.set_data([x, x + robot.radius * np.cos(th)], [y, y + robot.radius * np.sin(th)])
                for q, ray in enumerate(rays):
                    reading = float(a["sens"][k, i, q])
                    ray.set_data([a["ray0"][k, i, q, 0], a["ray1"][k, i, q, 0]],
                                 [a["ray0"][k, i, q, 1], a["ray1"][k, i, q, 1]])
                    ray.set_linewidth(0.6 + 2.6 * reading)
                    ray.set_alpha(0.2 + 0.8 * reading)
            n_coll = int(a["collided_by"][:, i].sum())
            a["status"].set_text(f"t = {t:5.2f} s   collided {n_coll}/{len(a['robots'])}")
            if a["cursor"] is not None:
                a["cursor"].set_xdata([t, t])

    def draw_animated():
        for a in art:
            ax = a["ax"]
            for trail, body, heading, rays in a["robots"]:     # trails under bodies, rays and headings on top
                ax.draw_artist(trail)
            for trail, body, heading, rays in a["robots"]:
                ax.draw_artist(body)
                for ray in rays:
                    ax.draw_artist(ray)
                ax.draw_artist(heading)
            ax.draw_artist(a["status"])
            if a["cursor"] is not None:
                a["axt"].draw_artist(a["cursor"])

    canvas.draw()                                   # static background (animated artists are skipped)
    background = canvas.copy_from_bbox(fig.bbox)
    width, height = canvas.get_width_height()
    out.parent.mkdir(parents=True, exist_ok=True)
    sink = _FrameSink(out, width, height, fps)
    try:
        for i in range(T):
            canvas.restore_region(background)
            update(i)
            draw_animated()
            sink.add(canvas.buffer_rgba())
    finally:
        sink.close()
    return out


def render_controllers(controllers, starts, args_seeds, noise_seeds, out, arena: Arena = Arena(),
                       robot: RobotParams = RobotParams(), fps: int = 20, traces: bool = True,
                       title: str | None = None):
    """simulate_panels + render_video in one call. Returns the output path."""
    panels = simulate_panels(controllers, starts, args_seeds, noise_seeds)
    return render_video(panels, out, arena, robot, fps=fps, traces=traces, title=title)


def summarize_panels(panels, arena: Arena = Arena(), robot: RobotParams = RobotParams()):
    """Per-panel collision count and mean speed over the robots shown (for captions)."""
    L = arena.half_width
    rows = {}
    for pn in panels:
        rs = pn.traj["robot"]
        clearance = np.minimum(L - np.abs(rs[..., 0]), L - np.abs(rs[..., 1])) - robot.radius
        v = np.asarray(jax.vmap(jax.vmap(lambda m: body_velocity(m, robot)[0]))(jnp.asarray(pn.traj["motor"])))
        rows[pn.title] = {"collided": int((clearance.min(axis=1) < 0).sum()), "n": rs.shape[0],
                          "mean_speed_m_per_s": float(v.mean())}
    return rows


def render_run(run_dir, n: int = 6, fps: int = 20, speed: float = 1.0, fmt: str = "auto", traces: bool = True,
               which=("initial", "trained", "hand"), out=None, log=print):
    """Render a run directory written by reflexbot.experiment (config.json + params.npz).

    The circuit is rebuilt for the run's evaluation hardware, the saved
    parameters are injected, and the initial circuit, the trained circuit and
    the digital hand reflex drive the first `n` evaluation poses of hardware
    instance 0 side by side.
    """
    import time
    from .baselines import turn_away_policy
    from .closed_loop import make_policy_rollout, make_rollout
    from .config import RunConfig
    from .controller import load_params, with_params
    from .evalset import load as load_eval_set
    from .methods import build_analog, sim_config

    run_dir = Path(run_dir)
    cfg = RunConfig.load(run_dir / "config.json")
    d = np.load(run_dir / "params.npz")
    trained, names = load_params(run_dir / "params.npz")
    initial = d["initial"] if "initial" in d else trained
    arena, robot = Arena(), RobotParams()
    sim = video_sim(sim_config(cfg), fps, speed)
    ctrl = build_analog(cfg, cfg.eval_hw)
    if names != ctrl.param_names:
        raise ValueError(f"params.npz names {names} do not match the rebuilt controller {ctrl.param_names}")
    rollout = make_rollout(ctrl, arena, robot, sim)
    base = make_policy_rollout(turn_away_policy(cfg.hand_gain), arena, robot, sim)
    es = load_eval_set(cfg.eval.eval_set)
    n = min(n, es.n_pose)
    starts = jnp.asarray(es.poses[:n]); chips = jnp.full((n,), es.chip_seeds[0]); noises = jnp.asarray(es.noise_seeds[0, :n])
    trained_title = ("Trained (Shem)" if cfg.train.steps > 0 or cfg.params_from
                     else f"Hand reflex in the circuit, gain {cfg.ctrl.turn_away_gain:g}")
    available = {
        "initial": (f"Initial circuit ({cfg.ctrl.init})", lambda r0, a, nz: rollout(with_params(ctrl.model, initial), r0, a, nz)),
        "trained": (trained_title, lambda r0, a, nz: rollout(with_params(ctrl.model, trained), r0, a, nz)),
        "hand": (f"Hand-tuned turn-away reflex, gain {cfg.hand_gain:g} (digital)", lambda r0, a, nz: base(r0)),
    }
    controllers = [available[w] for w in which]
    t0 = time.time()
    panels = simulate_panels(controllers, starts, chips, noises)
    out = Path(out) if out else run_dir / f"video.{choose_format(fmt)}"
    title = (f"{run_dir.name}: loss {cfg.task.loss}, eval mismatch {cfg.eval_hw.mismatch_rstd:g}, "
             f"noise {cfg.eval_hw.noise_std:g}, {speed:g}x speed")
    render_video(panels, out, arena, robot, fps=fps, traces=traces, title=title)
    log(f"  video {out} ({out.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f} s)")
    return out
