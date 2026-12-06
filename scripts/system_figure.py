"""System figure for the paper: the robot on the table with its cliff sensors and bumpers (left) and the analog
circuit (right).

Writes docs/results/system_figure.pdf and .png. Geometry from reflexbot.robot.RobotParams: the two cliff sensors of
ledge escape and the two bumpers of bump escape (rim points at +-20 degrees from the heading). The circuit is the
three-cell controller (two motor cells, one hidden cell, two sensors).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

from reflexbot.robot import RobotParams

OUT = Path("docs/results")
FS_SMALL, FS, FS_TITLE = 10, 11, 12      # font sizes (points) at the figure's printed width of 7.2 in
BUMPER = "#7b3294"                       # purple


def draw_robot(ax, p: RobotParams):
    L = 0.42
    ax.add_patch(Rectangle((-L - 0.12, -L - 0.12), 2 * (L + 0.12), 2 * (L + 0.12), fc="0.93", ec="0.6", lw=0, hatch="////"))
    ax.add_patch(Rectangle((-L, -L), 2 * L, 2 * L, fc="white", ec="k", lw=1.5))
    x, y, th = 0.08, -0.05, 0.55
    c, s = np.cos(th), np.sin(th)
    rot = lambda fx, ly: (x + fx * c - ly * s, y + fx * s + ly * c)
    ax.plot(*zip(rot(-0.3, 0.0), rot(-0.08, 0.0)), color="0.5", lw=1.0, ls=":")
    ax.add_patch(Circle((x, y), p.radius, fc="#9ecae1", ec="k", lw=1.2))
    for ly in (p.wheel_base / 2, -p.wheel_base / 2):
        wx, wy = rot(0.0, ly)
        ax.add_patch(Rectangle((-0.025, -0.012), 0.05, 0.024, angle=np.degrees(th), fc="0.2", ec="none",
                               transform=matplotlib.transforms.Affine2D().translate(wx, wy) + ax.transData))
    hx, hy = rot(p.radius, 0.0)
    ax.annotate("", xy=(hx + 0.05 * c, hy + 0.05 * s), xytext=(x, y), arrowprops=dict(arrowstyle="->", lw=1.2, color="k"))
    for i, (fx, ly) in enumerate(p.cliff_sensors):
        sx, sy = rot(fx, ly)
        ax.add_patch(Circle((sx, sy), 0.02, fc="#e34a33" if i == 0 else "0.8", ec="k", lw=0.8))
        ax.annotate("$s_L$" if ly > 0 else "$s_R$", (sx, sy), xytext=(-20, 8) if ly > 0 else (2, -17), textcoords="offset points", fontsize=FS)
    for fx, ly in p.bump_sensors:                       # bumpers: a short arc of the rim around each contact point
        a0 = np.arctan2(ly, fx)
        arc = [rot(p.radius * np.cos(a), p.radius * np.sin(a)) for a in np.linspace(a0 - np.radians(6), a0 + np.radians(6), 10)]
        ax.plot(*zip(*arc), color=BUMPER, lw=3.5, solid_capstyle="butt", zorder=4)
        bx, by = rot(p.radius * np.cos(a0), p.radius * np.sin(a0))
        ax.annotate("$b_L$" if ly > 0 else "$b_R$", (bx, by), xytext=(7, 7) if ly > 0 else (9, -9), textcoords="offset points",
                    fontsize=FS, color=BUMPER)
    ax.annotate("edge of the table", (L, 0.17), xytext=(-88, 16), textcoords="offset points", fontsize=FS_SMALL,
                arrowprops=dict(arrowstyle="-", lw=0.6, color="0.3"))
    ax.text(L + 0.06, -0.2, "void", fontsize=FS_SMALL, color="0.3", rotation=90, ha="center", va="center",
            bbox=dict(fc="0.93", ec="none", pad=1.0))
    ax.annotate("$v_i = 0.2 + 0.3\\,m_i$ m/s", (-L + 0.02, L - 0.08), fontsize=FS_SMALL)
    ax.annotate("cliff sensors $s_L$, $s_R$", (-L + 0.02, -L + 0.11), fontsize=FS_SMALL)
    ax.annotate("bumpers $b_L$, $b_R$ at $\\pm 20^\\circ$", (-L + 0.02, -L + 0.03), fontsize=FS_SMALL, color=BUMPER)
    ax.set_xlim(-L - 0.12, L + 0.12); ax.set_ylim(-L - 0.12, L + 0.12)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("Robot, sensors, and table", fontsize=FS_TITLE)


def draw_circuit(ax):
    pos = {"sL": (0.0, 0.75), "sR": (0.0, 0.25), "xL": (1.0, 0.82), "xR": (1.0, 0.18), "xH": (1.0, 0.5), "mL": (1.9, 0.82), "mR": (1.9, 0.18)}
    for k, (x, y) in pos.items():
        if k.startswith("s"):
            ax.add_patch(Circle((x, y), 0.07, fc="#e34a33" if k == "sL" else "0.8", ec="k", lw=0.8))
            ax.text(x, y, "$s_L$" if k == "sL" else "$s_R$", ha="center", va="center", fontsize=FS)
        elif k.startswith("x"):
            ax.add_patch(Circle((x, y), 0.1, fc="#9ecae1", ec="k", lw=1.0))
            ax.text(x, y, {"xL": "$x_L$", "xR": "$x_R$", "xH": "$x_H$"}[k], ha="center", va="center", fontsize=FS)
        else:
            ax.add_patch(Rectangle((x - 0.1, y - 0.07), 0.2, 0.14, fc="0.3", ec="none"))
            ax.text(x, y, "$m_L$" if k == "mL" else "$m_R$", ha="center", va="center", fontsize=FS, color="white")

    def arrow(a, b, rad=0.0, color="0.25", lw=1.0, ls="-"):
        (x0, y0), (x1, y1) = pos[a], pos[b]
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>",
                                     mutation_scale=9, lw=lw, color=color, ls=ls, shrinkA=9, shrinkB=9))

    for s_ in ("sL", "sR"):
        for c_ in ("xL", "xR", "xH"):
            arrow(s_, c_, rad=0.0, color="#e34a33" if s_ == "sL" else "0.55")
    for a, b in (("xL", "xR"), ("xR", "xL"), ("xH", "xL"), ("xH", "xR"), ("xL", "xH"), ("xR", "xH")):
        arrow(a, b, rad=0.25, color="#2c7fb8")
    for c_ in ("xL", "xR", "xH"):
        x, y = pos[c_]
        ax.add_patch(FancyArrowPatch((x + 0.08, y + 0.08), (x + 0.08, y - 0.08), connectionstyle="arc3,rad=-1.6",
                                     arrowstyle="-|>", mutation_scale=8, lw=0.9, color="#2c7fb8"))
    arrow("xL", "mL", color="k", lw=1.2); arrow("xR", "mR", color="k", lw=1.2)
    ax.text(0.0, 1.0, "sensors", ha="center", fontsize=FS_SMALL); ax.text(1.0, 1.0, "cells", ha="center", fontsize=FS_SMALL)
    ax.text(1.9, 1.0, "wheels", ha="center", fontsize=FS_SMALL)
    ax.text(0.35, -0.1, "$g_{ik}$ sensor couplings", color="#e34a33", fontsize=FS_SMALL, ha="center")
    ax.text(1.0, -0.3, "$w_{ij}$ recurrent couplings", color="#2c7fb8", fontsize=FS_SMALL, ha="center")
    ax.text(1.85, -0.1, "$m_i = \\tanh(x_i)$", fontsize=FS_SMALL, ha="center")
    ax.text(1.0, 1.2, r"$\tau \dot{x}_i = -x_i + \mu_i\,(z_i + \sum_k g_{ik} s_k + \sum_j w_{ij}\tanh x_j) + \sigma\,\xi_i$", ha="center", fontsize=FS)
    ax.set_xlim(-0.35, 2.35); ax.set_ylim(-0.38, 1.32); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("Analog circuit (three cells, 18 trained parameters)", fontsize=FS_TITLE)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rim = lambda deg: (0.08 * np.cos(np.radians(deg)), 0.08 * np.sin(np.radians(deg)))
    p = RobotParams(sensor_angles=(), cliff_sensors=((0.04, 0.08), (0.04, -0.08)), bump_sensors=(rim(20.0), rim(-20.0)))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1.0, 1.4]})
    draw_robot(axes[0], p)
    draw_circuit(axes[1])
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"system_figure.{ext}", dpi=200)
    print("wrote", OUT / "system_figure.pdf", "and .png")


if __name__ == "__main__":
    main()
