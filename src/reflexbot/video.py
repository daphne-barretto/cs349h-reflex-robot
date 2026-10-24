"""Render closed-loop rollouts as videos.

Each panel shows one controller driving the same set of robots from the same
start poses in the arena: the body (a circle with a heading tick), the
proximity-sensor rays (thicker and darker as the reading rises) and/or the
downward cliff-sensor spots (grey over the floor, red over the void), the path
so far, and a failure marker (the body turns red and stays red: a wall
collision in the wall-avoidance task, a wheel over the void in the ledge task,
where the void around the table is hatched). Under each panel a trace strip
plots the sensor readings, motor commands and, when given, the memory states
of one robot with a moving cursor, so the sensor -> motor reflex can be read
off directly. Panels are synchronized in time, so "initial / trained / hand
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
from .robot import RobotParams, body_points, body_velocity, wheel_margin

DPI = 100                 # fixed so the pixel size stays even (libx264 needs that)
PANEL_W_IN = 4.2          # inches per panel
ARENA_H_IN = 4.4
TRACE_H_IN = 1.9
MAX_RAY_DRAWN = 0.3       # metres of sensor ray drawn beyond the body (a reading at 0.3 m gap is 0.05)
STATUS_BAND = 0.32        # metres of space above the arena for the status text
PANELS = ("initial", "trained", "hand")
FAILURES = ("collision", "fall")   # how a rollout fails: body touches a wall / a wheel leaves the floor
VOID = 0.1                         # metres of void drawn around the table (ledge task)
MP4_FPS, GIF_FPS = 20, 10   # GIF frames are all held in RAM (~2 bytes per pixel per frame) and Pillow GIFs are large


@dataclass
class Panel:
    """One controller's rollouts: numpy arrays t (T,), robot (N,T,3), sensors (N,T,S), motor (N,T,2)."""
    title: str
    traj: dict


def video_sim(sim: SimConfig, fps: int, speed: float = 1.0) -> SimConfig:
    """A SimConfig that saves one state per video frame (speed 1.0 = real time)."""
    if fps <= 0 or speed <= 0:
        raise ValueError(f"fps and speed must be positive, got fps={fps}, speed={speed}")
    return replace(sim, n_save=int(round(sim.duration * fps / speed)) + 1)


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def choose_format(fmt: str = "auto") -> str:
    """'auto' -> 'mp4' if ffmpeg is installed, else 'gif'; 'mp4' requires ffmpeg."""
    if fmt == "auto":
        return "mp4" if ffmpeg_available() else "gif"
    if fmt not in ("mp4", "gif"):
        raise ValueError(f"unknown video format {fmt!r}")
    if fmt == "mp4" and not ffmpeg_available():
        raise RuntimeError("ffmpeg is not on the PATH: install it (macOS: brew install ffmpeg) or use gif")
    return fmt


def default_fps(out) -> int:
    """Frames per second by output type: 20 for mp4, 10 for gif."""
    return GIF_FPS if str(out).lower().endswith(".gif") else MP4_FPS


def check_panels(which):
    """Validate a list of panel names against PANELS."""
    which = list(which)
    bad = [w for w in which if w not in PANELS]
    if bad or not which:
        raise ValueError(f"panels must be one or more of {PANELS}, got {which}")
    return which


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
    """Start and end points of each drawn sensor ray: two arrays (N, T, S, 2).

    The drawn length is clamped to [0, MAX_RAY_DRAWN]: a body outside the
    arena (collided robots drive through walls) or overlapping a wall gets a
    zero-length ray at the sensor, consistent with its saturated reading.
    """
    x, y, th = robot_states[..., 0], robot_states[..., 1], robot_states[..., 2]
    if len(p.sensor_angles) == 0:
        empty = np.zeros(x.shape + (0, 2))
        return empty, empty
    ang = th[..., None] + np.asarray(p.sensor_angles)
    dist = np.asarray(arena.ray_distance(jnp.asarray(x)[..., None], jnp.asarray(y)[..., None], jnp.asarray(ang)))
    c, s = np.cos(ang), np.sin(ang)
    r0, r1 = p.radius, np.clip(dist, p.radius, p.radius + MAX_RAY_DRAWN)
    start = np.stack([x[..., None] + r0 * c, y[..., None] + r0 * s], axis=-1)
    end = np.stack([x[..., None] + r1 * c, y[..., None] + r1 * s], axis=-1)
    return start, end


def failure_by(robot_states, arena: Arena, p: RobotParams, failure: str = "collision"):
    """(N, T) bool: the robot has failed at or before each frame.

    "collision": the body touches a wall (wall-avoidance task); "fall": the
    nearer wheel is over the void (ledge task). The simulator has no contact
    and no gravity, so both are read off the trajectory afterwards.
    """
    rs = np.asarray(robot_states)
    if failure == "collision":
        L = arena.half_width
        clearance = np.minimum(L - np.abs(rs[..., 0]), L - np.abs(rs[..., 1])) - p.radius
    elif failure == "fall":
        clearance = np.asarray(jax.vmap(jax.vmap(lambda st: wheel_margin(st, arena, p)))(jnp.asarray(rs)))
    else:
        raise ValueError(f"failure must be one of {FAILURES}, got {failure!r}")
    return np.minimum.accumulate(clearance, axis=1) < 0.0


def _cliff_spots(robot_states, p: RobotParams):
    """Floor positions of the downward cliff sensors: (N, T, C, 2)."""
    rs = np.asarray(robot_states)
    if len(p.cliff_sensors) == 0:
        return np.zeros(rs.shape[:-1] + (0, 2))
    return np.asarray(jax.vmap(jax.vmap(lambda st: body_points(st, p.cliff_sensors)))(jnp.asarray(rs)))


def sensor_labels(p: RobotParams):
    """Trace labels in the order of the sensor vector: proximity sensors, then cliff sensors, by side."""
    side = lambda v: "L" if v > 0 else ("R" if v < 0 else "C")
    labels = [f"sensor {side(a)}" for a in p.sensor_angles] + [f"cliff {side(lat)}" for _, lat in p.cliff_sensors]
    return [lab if labels.count(lab) == 1 else f"{lab}{i}" for i, lab in enumerate(labels)]


class _FrameSink:
    """Where rendered RGBA frames go: an ffmpeg process (mp4) or a list of Pillow palette images (gif)."""

    def __init__(self, out: Path, width: int, height: int, fps: int):
        self.out, self.fps, self.frames, self.proc, self.palette = out, fps, [], None, None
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
            im = Image.frombuffer("RGBA", (rgba.shape[1], rgba.shape[0]), rgba, "raw", "RGBA", 0, 1).convert("RGB")
            if self.palette is None:                 # one palette from the first frame, no dither: small deltas
                self.palette = im.quantize(colors=128)
            self.frames.append(im.quantize(palette=self.palette, dither=Image.Dither.NONE))

    def close(self):
        if self.proc is not None:
            self.proc.stdin.close()
            err = self.proc.stderr.read().decode(errors="replace")
            rc = self.proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg exited with code {rc}: {err.strip() or '(no stderr output)'}")
        else:
            # GIF delays live on a 10 ms grid: cumulative rounding keeps the average rate exact.
            cs = [round(i * 100 / self.fps) for i in range(len(self.frames) + 1)]
            durations = [10 * (cs[i + 1] - cs[i]) for i in range(len(self.frames))]
            self.frames[0].save(self.out, save_all=True, append_images=self.frames[1:], duration=durations,
                                loop=0, optimize=True)


def render_video(panels, out, arena: Arena = Arena(), robot: RobotParams = RobotParams(),
                 fps: int | None = None, traces: bool = True, title: str | None = None,
                 trace_robot: int | None = None, freeze_collided: bool = True, failure: str = "collision"):
    """Write the animation of `panels` (list of Panel) to `out` (.mp4 or .gif). Returns the path.

    All panels must share the same time axis (use the same video_sim). The
    trace strip and the status readout follow `trace_robot` (default: the
    robot whose sensors read most across the panels), drawn with a black
    edge; a panel's traj may carry "hidden" (N, T, H) memory states, which
    are plotted dotted. `failure` is "collision" (wall task) or "fall"
    (ledge task, with the void hatched around the table). With
    `freeze_collided` a robot stays where it first failed and turns solid red
    (the simulator itself has no contact or gravity and drives on).
    The static parts are rasterized once; each frame restores that
    background and redraws only the moving artists, then the pixels go to
    ffmpeg or Pillow (~10x faster than FuncAnimation.save).
    """
    import matplotlib as mpl
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle, Rectangle

    out = Path(out)
    fps = default_fps(out) if fps is None else fps
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    P = len(panels)
    T = min(len(pn.traj["t"]) for pn in panels)
    N = min(pn.traj["robot"].shape[0] for pn in panels)
    t_ref = np.asarray(panels[0].traj["t"])[:T]
    if any(not np.allclose(np.asarray(pn.traj["t"])[:T], t_ref) for pn in panels):
        raise ValueError("all panels must share the same time axis (simulate them with the same video_sim)")
    if failure not in FAILURES:
        raise ValueError(f"failure must be one of {FAILURES}, got {failure!r}")
    L = arena.half_width
    n_prox = len(robot.sensor_angles)
    labels = sensor_labels(robot)
    fail_word = "fell" if failure == "fall" else "collided"
    base = mpl.colormaps["tab10" if N <= 9 else "tab20"]
    palette = [base(k) for k in range(base.N) if k not in ({3} if N <= 9 else {6, 7})]   # red is reserved for collisions
    colors = [palette[k % len(palette)] for k in range(N)]
    if trace_robot is None:   # the robot that comes closest to a wall, summed over panels
        k0 = int(np.argmax(sum(pn.traj["sensors"][:N, :T].max(axis=(1, 2)) for pn in panels)))
    else:
        k0 = int(trace_robot)
        if not 0 <= k0 < N:
            raise ValueError(f"trace_robot must be in [0, {N}), got {k0}")

    legend_items = {}        # label -> handle, over every panel (a memory trace may exist in one panel only)
    rows = 2 if traces else 1
    fig_h = ARENA_H_IN + (TRACE_H_IN if traces else 0.0) + (0.3 if title else 0.0)
    fig = Figure(figsize=(PANEL_W_IN * P, fig_h), dpi=DPI)
    canvas = FigureCanvasAgg(fig)
    axes = fig.subplots(rows, P, squeeze=False,
                        gridspec_kw={"height_ratios": [ARENA_H_IN, TRACE_H_IN] if traces else [1]})
    if title:
        fig.suptitle(title, fontsize=12)

    def animated(artist, clip=None):
        artist.set_animated(True)       # excluded from the background draw; redrawn per frame
        if clip is not None:
            artist.set_clip_path(clip)
        return artist

    art = []
    for j, pn in enumerate(panels):
        tr = pn.traj
        rs = tr["robot"][:N, :T]
        collided_by = failure_by(rs, arena, robot, failure)                   # (N, T): failed at or before t
        first_coll = np.where(collided_by.any(axis=1), collided_by.argmax(axis=1), T - 1)
        ray0, ray1 = _ray_geometry(rs, arena, robot)
        spots = _cliff_spots(rs, robot)
        v, om = body_velocity(np.moveaxis(tr["motor"][:N, :T], -1, 0), robot)   # (N, T) each
        ax = axes[0, j]
        if failure == "fall":      # the table top, with the void hatched around it; robots may drive into the void
            ax.add_patch(Rectangle((-L - VOID, -L - VOID), 2 * (L + VOID), 2 * (L + VOID), fc="0.94", ec="0.65",
                                   lw=0, hatch="////", zorder=0))
            ax.add_patch(Rectangle((-L, -L), 2 * L, 2 * L, fc="white", ec="k", lw=2, zorder=0.1))
            rect = ax.add_patch(Rectangle((-L - VOID, -L - VOID), 2 * (L + VOID), 2 * (L + VOID), fill=False, lw=0))
        else:
            rect = ax.add_patch(Rectangle((-L, -L), 2 * L, 2 * L, fill=False, lw=2, color="k"))
        ax.set_xlim(-L - VOID, L + VOID); ax.set_ylim(-L - VOID, L + STATUS_BAND)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(pn.title, fontsize=11)
        status = animated(ax.text(-L, L + STATUS_BAND - 0.03, "", va="top", ha="left", fontsize=8,
                                  family="monospace", linespacing=1.3))
        robots = []
        for k in range(N):
            col = colors[k]
            trail = animated(ax.plot([], [], lw=1.0, color=col, alpha=0.6)[0], rect)
            body = animated(ax.add_patch(Circle((0, 0), robot.radius, fc=col, ec="k" if k == k0 else col,
                                                alpha=0.5, lw=2.0 if k == k0 else 1.0)), rect)
            heading = animated(ax.plot([], [], lw=1.5, color="k")[0], rect)
            rays = [animated(ax.plot([], [], lw=0.6, color="0.2", solid_capstyle="round")[0], rect)
                    for _ in range(ray0.shape[2])]
            dots = [animated(ax.add_patch(Circle((0, 0), 0.014, fc="0.85", ec="k", lw=0.5)), rect)
                    for _ in range(spots.shape[2])]
            robots.append((trail, body, heading, rays, dots))
        cursor = None
        if traces:
            axt = axes[1, j]
            t = tr["t"][:T]
            s_ = tr["sensors"][k0, :T]
            m_ = tr["motor"][k0, :T]
            h_ = tr["hidden"][k0, :T] if "hidden" in tr and tr["hidden"].shape[-1] > 0 else None
            axt.axhline(0.0, color="0.85", lw=0.6, zorder=0)
            sensor_colors = ["tab:blue", "tab:orange", "tab:cyan", "tab:brown"]
            for q in range(min(s_.shape[1], len(sensor_colors))):
                axt.plot(t, s_[:, q], color=sensor_colors[q], lw=1.2, label=labels[q] if q < len(labels) else f"sensor {q}")
            axt.plot(t, m_[:, 0], color="tab:green", lw=1.2, ls="--", label="motor L")
            axt.plot(t, m_[:, 1], color="tab:purple", lw=1.2, ls="--", label="motor R")
            if h_ is not None:
                for q in range(min(h_.shape[1], 2)):
                    axt.plot(t, np.clip(h_[:, q], -1.05, 1.05), color=["0.25", "0.55"][q], lw=1.0, ls=":", label=f"memory {q}")
            if collided_by[k0].any():
                axt.axvline(t[first_coll[k0]], color="red", lw=1.0, ls=":", label=failure)
            axt.set_ylim(-1.05, 1.05); axt.set_xlim(t[0], t[-1])
            axt.set_xlabel("time (s)", fontsize=8); axt.tick_params(labelsize=7)
            axt.set_title("black-edge robot: sensors (solid), motors (dashed)"
                          + (", memory (dotted)" if h_ is not None else ""), fontsize=7)
            legend_items.update({lab: h for h, lab in zip(*axt.get_legend_handles_labels()) if lab not in legend_items})
            cursor = animated(axt.axvline(t[0], color="k", lw=0.8))
        art.append(dict(ax=ax, axt=axes[1, j] if traces else None, rs=rs, sens=tr["sensors"][:N, :T],
                        collided_by=collided_by, first_coll=first_coll, ray0=ray0, ray1=ray1, spots=spots, v=v, om=om,
                        status=status, robots=robots, cursor=cursor, t=tr["t"][:T]))
    if traces and legend_items:
        axes[1, 0].legend(legend_items.values(), legend_items.keys(), fontsize=6, loc="upper center",
                          bbox_to_anchor=(0.5, -0.38), ncol=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.96) if title else None)

    def update(i):
        for a in art:
            t = a["t"][i]
            for k, (trail, body, heading, rays, dots) in enumerate(a["robots"]):
                hit = bool(a["collided_by"][k, i])
                jdx = min(i, int(a["first_coll"][k])) if (freeze_collided and hit) else i
                x, y, th = a["rs"][k, jdx]
                trail.set_data(a["rs"][k, :jdx + 1, 0], a["rs"][k, :jdx + 1, 1])
                body.center = (x, y)
                if hit:
                    body.set_facecolor("red"); body.set_edgecolor("k" if k == k0 else "red"); body.set_alpha(1.0)
                heading.set_data([x, x + robot.radius * np.cos(th)], [y, y + robot.radius * np.sin(th)])
                for q, ray in enumerate(rays):
                    reading = float(a["sens"][k, jdx, q])
                    ray.set_data([a["ray0"][k, jdx, q, 0], a["ray1"][k, jdx, q, 0]],
                                 [a["ray0"][k, jdx, q, 1], a["ray1"][k, jdx, q, 1]])
                    ray.set_linewidth(0.6 + 2.6 * reading)
                    ray.set_alpha(0.2 + 0.8 * reading)
                for q, dot in enumerate(dots):
                    reading = float(np.clip(a["sens"][k, jdx, n_prox + q], 0.0, 1.0))
                    dot.center = (a["spots"][k, jdx, q, 0], a["spots"][k, jdx, q, 1])
                    dot.set_facecolor((0.85, 0.85 * (1.0 - reading), 0.85 * (1.0 - reading)))   # grey floor -> red void
            n_coll = int(a["collided_by"][:, i].sum())
            j0 = min(i, int(a["first_coll"][k0])) if (freeze_collided and a["collided_by"][k0, i]) else i
            a["status"].set_text(f"t = {t:5.2f} s   {fail_word} {n_coll}/{len(a['robots'])}\n"
                                 f"black edge: v {a['v'][k0, j0]:.2f} m/s  w {a['om'][k0, j0]:+.2f} rad/s")
            if a["cursor"] is not None:
                a["cursor"].set_xdata([t, t])

    def draw_animated():
        for a in art:
            ax = a["ax"]
            for trail, body, heading, rays, dots in a["robots"]:     # trails under bodies, rays and headings on top
                ax.draw_artist(trail)
            for trail, body, heading, rays, dots in a["robots"]:
                ax.draw_artist(body)
                for ray in rays:
                    ax.draw_artist(ray)
                for dot in dots:
                    ax.draw_artist(dot)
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
                       robot: RobotParams = RobotParams(), fps: int | None = None, traces: bool = True,
                       title: str | None = None, failure: str = "collision"):
    """simulate_panels + render_video in one call. Returns the output path."""
    panels = simulate_panels(controllers, starts, args_seeds, noise_seeds)
    return render_video(panels, out, arena, robot, fps=fps, traces=traces, title=title, failure=failure)


def summarize_panels(panels, arena: Arena = Arena(), robot: RobotParams = RobotParams(), failure: str = "collision"):
    """Per-panel failure count ("failed": collisions or falls, see `failure`) and mean speed (for captions)."""
    rows = {}
    for pn in panels:
        rs = pn.traj["robot"]
        failed = failure_by(rs, arena, robot, failure)[:, -1]
        v = np.asarray(jax.vmap(jax.vmap(lambda m: body_velocity(m, robot)[0]))(jnp.asarray(pn.traj["motor"])))
        rows[pn.title] = {"failed": int(failed.sum()), "failure": failure, "n": rs.shape[0],
                          "mean_speed_m_per_s": float(v.mean())}
    return rows


def render_run(run_dir, n: int = 6, fps: int | None = None, speed: float = 1.0, fmt: str = "auto",
               traces: bool = True, which=PANELS, out=None, log=print):
    """Render a run directory written by reflexbot.experiment (config.json + params.npz).

    The circuit is rebuilt for the run's evaluation hardware, the saved
    parameters are injected, and the initial circuit, the trained circuit and
    the task's digital hand reflex (turn-away for wall avoidance, the cliff
    timer for the ledge task) drive the first `n` evaluation poses of hardware
    instance 0 side by side. Hidden cells (and the digital timer's states) are
    plotted as memory traces. fps defaults to 20 (mp4) or 10 (gif).
    """
    import time
    from .closed_loop import make_policy_rollout, make_rollout, make_stateful_policy_rollout
    from .config import RunConfig
    from .controller import load_params, with_params
    from .evalset import load as load_eval_set
    from .methods import arena_robot, build_analog, digital_policy, digital_title, sim_config

    which = check_panels(which)
    run_dir = Path(run_dir)
    out = Path(out) if out else run_dir / f"video.{choose_format(fmt)}"
    if out.suffix.lower() not in (".mp4", ".gif"):
        raise ValueError(f"output must end in .mp4 or .gif, got {out.name!r}")
    fps = default_fps(out) if fps is None else fps
    cfg = RunConfig.load(run_dir / "config.json")
    d = np.load(run_dir / "params.npz")
    trained, names = load_params(run_dir / "params.npz")
    initial = d["initial"] if "initial" in d else trained
    arena, robot = arena_robot(cfg)
    failure = "fall" if cfg.task_name == "ledge" else "collision"
    sim = video_sim(sim_config(cfg), fps, speed)
    ctrl = build_analog(cfg, cfg.eval_hw)
    if names != ctrl.param_names:
        raise ValueError(f"params.npz names {names} do not match the rebuilt controller {ctrl.param_names}")
    rollout = make_rollout(ctrl, arena, robot, sim)
    policy, n_state = digital_policy(cfg)
    base = (make_stateful_policy_rollout(policy, n_state, arena, robot, sim) if n_state > 0
            else make_policy_rollout(policy, arena, robot, sim))
    es = load_eval_set(cfg.eval.eval_set)
    n = min(n, es.n_pose)
    starts = jnp.asarray(es.poses[:n]); chips = jnp.full((n,), es.chip_seeds[0]); noises = jnp.asarray(es.noise_seeds[0, :n])
    if cfg.train.steps > 0 or cfg.params_from:
        trained_title = "Trained (Shem)"
    elif cfg.ctrl.init == "hand":
        trained_title = f"Hand design {cfg.hand.kind.upper()} in the circuit"
    elif cfg.ctrl.init == "turn_away":
        trained_title = f"Hand reflex in the circuit, gain {cfg.ctrl.turn_away_gain:g}"
    else:
        trained_title = f"Untrained circuit ({cfg.ctrl.init})"
    available = {
        "initial": ("Stage 1 circuit (loaded parameters)" if cfg.params_from and cfg.train.finetune else f"Initial circuit ({cfg.ctrl.init})",
                    lambda r0, a, nz: rollout(with_params(ctrl.model, initial), r0, a, nz)),
        "trained": (trained_title, lambda r0, a, nz: rollout(with_params(ctrl.model, trained), r0, a, nz)),
        "hand": (digital_title(cfg), lambda r0, a, nz: base(r0)),
    }
    controllers = [available[w] for w in which]
    t0 = time.time()
    panels = simulate_panels(controllers, starts, chips, noises)
    hidden_idx = np.asarray(ctrl.hidden_idx).astype(int)
    for w, pn in zip(which, panels):            # memory traces: tanh of the hidden cells / the digital policy's states
        if w in ("initial", "trained") and hidden_idx.size:
            pn.traj["hidden"] = np.tanh(pn.traj["ctrl"][..., hidden_idx])
        elif w == "hand" and "ctrl" in pn.traj:
            pn.traj["hidden"] = pn.traj["ctrl"]
    task_desc = "ledge task" if cfg.task_name == "ledge" else f"loss {cfg.task.loss}"
    surface = "table" if failure == "fall" else "arena"
    title = (f"{run_dir.name}: {task_desc}, eval mismatch {cfg.eval_hw.mismatch_rstd:g}, "
             f"noise {cfg.eval_hw.noise_std:g}, {speed:g}x speed, {surface} {2 * arena.half_width:g} m")
    render_video(panels, out, arena, robot, fps=fps, traces=traces, title=title, failure=failure)
    log(f"  video {out} ({out.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f} s)")
    return out
