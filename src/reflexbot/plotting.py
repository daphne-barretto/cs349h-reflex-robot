"""Plots: trajectories of one run, its loss curve, and sweep curves with error bars."""

from pathlib import Path

import numpy as np


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_trajectories(panels, out, half_width=1.0, n=8):
    """panels: list of (title, robot array (N, T, 3)). One subplot per panel, same start poses."""
    plt = _plt()
    L = half_width
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 4.6), squeeze=False)
    for ax, (title, rs) in zip(axes[0], panels):
        ax.add_patch(plt.Rectangle((-L, -L), 2 * L, 2 * L, fill=False, lw=2))
        for k in range(min(n, rs.shape[0])):
            xy = np.asarray(rs[k, :, :2])
            ax.plot(xy[:, 0], xy[:, 1], lw=1.2); ax.plot(*xy[0], "ko", ms=3)
        ax.set_xlim(-L - 0.1, L + 0.1); ax.set_ylim(-L - 0.1, L + 0.1)
        ax.set_aspect("equal"); ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)
    return Path(out)


def plot_loss(history, out):
    """history: list of (step, loss)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5, 3.2))
    if history:
        h = np.asarray(history)
        ax.plot(h[:, 0], h[:, 1]); ax.set_yscale("log")
    ax.set_xlabel("step"); ax.set_ylabel("training loss")
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)
    return Path(out)


def plot_sweep(rows, x, y, series, out, panel=None, yerr=None, ylabel=None, title=None, xlabel=None,
               styles=None, logy=False):
    """Lines of y vs x, one per `series` value, one subplot per `panel` value, error bars from column `yerr`.

    `rows` are aggregated rows (summary.aggregate). `styles` maps series value -> dict of plot kwargs.
    """
    plt = _plt()
    panels = sorted({r[panel] for r in rows}) if panel else [None]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.0), squeeze=False, sharey=True)
    series_vals = list(dict.fromkeys(r[series] for r in rows))
    for ax, pv in zip(axes[0], panels):
        for i, sv in enumerate(series_vals):
            sel = sorted([r for r in rows if r[series] == sv and (panel is None or r[panel] == pv)], key=lambda r: r[x])
            if not sel:
                continue
            xs = np.array([r[x] for r in sel], dtype=float) + (i - len(series_vals) / 2) * 0.004 * (max(r[x] for r in rows) or 1)
            ys = np.array([r[y] for r in sel], dtype=float)
            es = np.array([r.get(yerr, 0.0) or 0.0 for r in sel], dtype=float) if yerr else None
            kw = dict(marker="o", ms=4, lw=1.4, capsize=3, label=str(sv))
            kw.update((styles or {}).get(sv, {}))
            ax.errorbar(xs, ys, yerr=es, **kw)
        ax.set_xlabel(xlabel or x); ax.grid(alpha=0.3)
        if logy:
            ax.set_yscale("log")
        if panel is not None:
            ax.set_title(f"{panel} = {pv}", fontsize=10)
    axes[0, 0].set_ylabel(ylabel or y); axes[0, 0].legend(fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)
    return Path(out)
