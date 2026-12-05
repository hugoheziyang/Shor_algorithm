"""Matplotlib settings shared by the thesis figures."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402


COLUMN = 3.375
WIDE = 2 * COLUMN
INK = "#20252B"
GRAY = "#6C737B"
RULE = "#ADB3B8"
BLUE = "#0072B2"
ORANGE = "#D55E00"
PURPLE = "#76549D"
GREEN = "#00805E"

STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8.3,
    "mathtext.fontset": "dejavusans",
    "axes.labelsize": 9.1,
    "axes.labelcolor": INK,
    "axes.labelpad": 3,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.unicode_minus": True,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.pad": 3,
    "ytick.major.pad": 3,
    "legend.fontsize": 8.2,
    "legend.frameon": False,
    "legend.handlelength": 2.25,
    "legend.handletextpad": 0.45,
    "legend.columnspacing": 1.1,
    "lines.linewidth": 1.15,
    "lines.markersize": 3.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
    "figure.constrained_layout.h_pad": 0.055,
    "figure.constrained_layout.w_pad": 0.075,
    "figure.constrained_layout.hspace": 0.05,
    "figure.constrained_layout.wspace": 0.055,
}

ALGORITHMS = {
    "standard": dict(label="Standard", color=BLUE, marker="o", linestyle="-"),
    "kitaev": dict(label="Iterative", color=ORANGE, marker="^", linestyle="--"),
}
PAULIS = {
    "X": dict(label=r"Pauli $X$", color=PURPLE, marker="s", linestyle="-"),
    "Z": dict(label=r"Pauli $Z$", color=GREEN, marker="D", linestyle="--"),
}
METHODS = {
    "one_shot": dict(label="One-shot", color=PURPLE, marker="s", linestyle=":"),
    "ekera": dict(label="Ekerå", color=GREEN, marker="o", linestyle=":"),
}


def subplots(*args, size, **kwargs):
    return plt.subplots(*args, figsize=size, layout="constrained", **kwargs)


def panel_letters(axes, *, x=0):
    for letter, ax in zip("abcdefghijklmnopqrstuvwxyz", np.ravel(axes)):
        ax.text(
            x,
            1.035,
            f"({letter})",
            transform=ax.transAxes,
            fontweight="bold",
            ha="left",
            va="bottom",
        )


def shared_legend(fig, handles, columns):
    return fig.legend(handles=handles, loc="outside upper center", ncols=columns)


def keys(styles):
    return [Line2D([], [], **style) for style in styles]


def zero_line(ax):
    return ax.axhline(0, color=RULE, linestyle=":", linewidth=0.75, zorder=0)


def points(ax, x, y, low, high, *, every=1, **style):
    y, low, high = (np.asarray(values, dtype=float) for values in (y, low, high))
    # Retain a marker when a confidence interval is undefined.
    bounds = np.array([y - low, high - y]).clip(min=0)
    return ax.errorbar(
        x,
        y,
        yerr=bounds,
        errorevery=every,
        capsize=1.55,
        elinewidth=0.7,
        capthick=0.7,
        **style,
    )
