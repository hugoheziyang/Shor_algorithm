#!/usr/bin/env python3
"""Render any or all thesis figures from the bundled numerical data."""

import argparse
import csv
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from figure_style import (
    ALGORITHMS,
    BLUE,
    COLUMN,
    GRAY,
    GREEN,
    INK,
    METHODS,
    ORANGE,
    PAULIS,
    PURPLE,
    RULE,
    STYLE,
    WIDE,
    keys,
    matplotlib,
    panel_letters,
    plt,
    points,
    shared_legend,
    subplots,
    zero_line,
)


HERE = Path(__file__).resolve().parent
DATA = HERE / "source_data"
RECOVERY = r"Recovery probability $P$"
BIT_FLIP_POSITION = r"Bit-flip position $k$"
SINGLE_FLIP_RECOVERY = r"Recovery probability $P_k$"
SIZE = r"Work-register size $L$"
PHASE = r"Estimated phase $\phi$"
MARKED_PHASE_PROBABILITY = r"$\overline{p}_\chi(\phi)$ ($10^{-2}$)"
MARKER_DIFFERENCE = r"$\Delta\overline{p}_{\chi}(\phi)$ ($10^{-2}$)"
MARKER_COMPARISON_P = 0.05
MARKER_PHASE_START = -0.02
MARKER_LINEWIDTH = 1.6
IDEAL = dict(label="Ideal", color=GRAY, linestyle=":", linewidth=1.25)
UNMARKED = dict(label=r"Noisy, $\chi=0$", color=BLUE, linestyle=(0, (5, 2)))
ROTATION_MODES = {
    "gaussian": dict(label="Gaussian", color=INK, linestyle="-"),
    "discrete": dict(label="Discrete", color=INK, linestyle=(0, (2.3, 1.6))),
}
COUNT_STYLES = (
    dict(color=BLUE, marker="o", linestyle="-"),
    dict(color=ORANGE, marker="^", linestyle="--"),
    dict(color=PURPLE, marker="s", linestyle="-."),
)


def table(name):
    with (DATA / f"{name}.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def series(rows, x, **selection):
    return sorted(
        (
            row
            for row in rows
            if all(row[key] == str(value) for key, value in selection.items())
        ),
        key=lambda row: float(row[x]),
    )


def values(rows, column):
    return np.array([float(row[column]) if row[column] else np.nan for row in rows])


def estimate(ax, rows, x, *, x_factor=1, y_factor=1, every=1, **style):
    y, low, high = (values(rows, col) * y_factor for col in ("value", "low", "high"))
    return points(ax, x_factor * values(rows, x), y, low, high, every=every, **style)


def probability_ticks(ax):
    ax.set(ylim=(-0.02, 1.045), yticks=np.arange(6) / 5)


def phase_ticks(ax):
    ax.set(xlim=(-0.014, 1.014), xticks=[0, 0.25, 0.5, 0.75, 1])


def postprocessing(dataset="postprocessing"):
    fig, ax = subplots(size=(COLUMN, 2.45))
    rows = table(dataset)
    for mode, style in METHODS.items():
        subset = series(rows, "N", postprocess=mode)
        positions = np.arange(len(subset))
        ax.plot(positions, values(subset, "value"), **style)
    ax.set(
        xlabel=r"Modulus $N$",
        ylabel=RECOVERY,
        xlim=(-0.4, len(subset) - 0.6),
        xticks=positions,
        xticklabels=[row["N"] for row in subset],
    )
    probability_ticks(ax)
    return fig


def draw_readout_boundaries(
    ax, row, *, label_boundaries=True, include_one_shot_boundary=True
):
    t, m, L = int(row["t"]), float(row["m"]), int(row["L"])
    boundaries = [
        (t / 2 + m, r"$t/2 + m$", PURPLE, ":"),
        (2 * L + 1, r"$2L+1$", GRAY, "-."),
    ]
    if include_one_shot_boundary:
        boundaries.insert(1, (2 * m, r"$2m$", GREEN, "--"))
    for position, label, color, linestyle in boundaries:
        ax.axvline(
            position, color=color, linestyle=linestyle, linewidth=1.4, zorder=0.5
        )
        if label_boundaries:
            ax.annotate(
                label,
                xy=(position, 1),
                xycoords=ax.get_xaxis_transform(),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color=color,
            )


def draw_readout_positions(ax, data, mode, t, *, label_boundaries=True):
    rows = series(data, "j", postprocess=mode, t=t)
    for algorithm, style in ALGORITHMS.items():
        subset = [row for row in rows if row["algorithm"] == algorithm]
        if algorithm == "standard":
            style = style | dict(
                markersize=5.1, markerfacecolor="none", markeredgewidth=0.9
            )
        estimate(ax, subset, "j", **style)
    ax.set(
        xlim=(0.5, t + 0.5),
        xticks=[1, 4, 7, 10, 13] if t == 13 else [1, 5, 10, 15, 20, 25, 30],
    )
    probability_ticks(ax)
    ax.set_ylim(bottom=-0.03)
    draw_readout_boundaries(ax, rows[0], label_boundaries=label_boundaries)


def readout_positions(dataset="readout_positions"):
    fig, axes = subplots(2, 2, size=(WIDE, 4.45), sharex="col", sharey="row")
    rows = table(dataset)
    for index, (mode, row_axes) in enumerate(zip(METHODS, axes)):
        for t, ax in zip((13, 30), row_axes):
            draw_readout_positions(ax, rows, mode, t, label_boundaries=(index == 0))
    for ax in axes[-1]:
        ax.set_xlabel(BIT_FLIP_POSITION)
    for ax in axes[:, 0]:
        ax.set_ylabel(SINGLE_FLIP_RECOVERY)
    panel_letters(axes)
    return fig


def readout_positions_single(mode, t):
    fig, ax = subplots(size=(COLUMN, 2.55))
    draw_readout_positions(ax, table("readout_positions"), mode, t)
    ax.set(xlabel=BIT_FLIP_POSITION, ylabel=SINGLE_FLIP_RECOVERY)
    return fig


def readout_cumulative():
    fig, axes = subplots(1, 2, size=(WIDE, 2.65), sharey=True)
    rows = table("readout_cumulative")
    for t, ax in zip((13, 30), axes):
        zero_line(ax)
        subset = series(rows, "j", postprocess="ekera", t=t)
        draw_readout_boundaries(ax, subset[0], include_one_shot_boundary=False)
        subset.insert(0, dict(j="0", value="0", low="0", high="0"))
        estimate(ax, subset, "j", **METHODS["ekera"])
        ax.set(
            xlabel=r"Bit-position cutoff $n$",
            xlim=(-0.5, t + 0.5),
            xticks=np.arange(0, t + 1, 3 if t == 13 else 5),
        )
    axes[0].set_ylabel(r"Cumulative gap $\Delta C(n)$")
    panel_letters(axes)
    return fig


def mean_order():
    fig, ax = subplots(size=(COLUMN, 2.72))
    each = table("mean_order_by_number")
    rows = table("mean_order")
    work_bits = values(rows, "L")
    fitted = values(rows, "fit")
    slope = (fitted[-1] - fitted[0]) / (work_bits[-1] - work_bits[0])
    intercept = fitted[0] - slope * work_bits[0]
    (individual,) = ax.plot(
        values(each, "L"),
        values(each, "mean_m"),
        color="#858E99",
        marker=".",
        markersize=4,
        linestyle="none",
        label=r"Individual $N$",
    )
    (fit,) = ax.plot(
        work_bits,
        fitted,
        color=GRAY,
        linestyle="--",
        label=rf"$\overline{{m}} = {slope:.3f}L {intercept:+.3f}$",
    )
    mean = points(
        ax,
        work_bits,
        values(rows, "mean_m"),
        values(rows, "mean_m_ci95_low"),
        values(rows, "mean_m_ci95_high"),
        color=BLUE,
        marker="o",
        linestyle="none",
        label=r"Mean at each $L$",
    )
    ax.set(
        xlabel=SIZE,
        ylabel=r"Mean order exponent $\overline{m}$",
        xlim=(5, 31),
        xticks=[6, 12, 18, 24, 30],
        ylim=(0, 30),
        yticks=np.arange(0, 31, 5),
    )
    ax.legend(handles=[mean, individual, fit], loc="upper left")
    return fig


def readout_fixed_count():
    fig, axes = subplots(1, 2, size=(WIDE, 2.7))
    rows = table("readout_fixed_count")
    for ax in axes:
        zero_line(ax)
        ax.set(xlabel=SIZE, xlim=(5.5, 16.5), xticks=[6, 8, 10, 12, 14, 16])
    for k, style in enumerate(COUNT_STYLES, 1):
        subset = series(rows, "L", k=k)
        for ax, factor in zip(axes, (1, values(subset, "t"))):
            estimate(ax, subset, "L", y_factor=factor, **style)
    axes[0].set_ylabel(r"Recovery gap $\Delta P^{(k)}$")
    axes[1].set_ylabel(r"Scaled gap $t\,\Delta P^{(k)}$")
    panel_letters(axes)
    return fig


def control_phase():
    fig, axes = subplots(1, 3, size=(WIDE, 2.60), sharey=True)
    with np.load(DATA / "control_phase.npz") as data:
        ideal = data["ideal"]
        noisy = data["counts"] / int(data["trials"])
        algorithms = data["algorithms"]
    Q = ideal.shape[-1]
    phase = np.arange(Q) / Q
    for ax, reference, estimates in zip(axes, ideal, noisy, strict=True):
        phase_ticks(ax)
        ax.set(
            ylim=(0, 0.22),
            yticks=[0, 0.05, 0.10, 0.15, 0.20],
            xlabel=r"Estimated phase $y/Q$",
        )
        ax.step(phase, reference, where="mid", **(IDEAL | {"linewidth": 1.70}))
        for probability, algorithm in zip(estimates, algorithms, strict=True):
            style = ALGORITHMS[algorithm]
            ax.step(
                phase,
                probability,
                where="mid",
                color=style["color"],
                linestyle=":" if algorithm == "kitaev" else style["linestyle"],
                linewidth=1.60,
                zorder=3 if algorithm == "standard" else 2,
            )
    axes[0].set_ylabel(r"$p(y)$")
    panel_letters(axes)
    return fig


def control_recovery():
    sweep = table("control_recovery")
    slopes = table("control_first_order")
    fields = ("N", "t", "base_count", "order_filter")
    settings = {tuple(row.get(field) for field in fields) for row in [*sweep, *slopes]}
    if len(settings) != 1:
        raise ValueError(
            "Control recovery and first-order data must use the same N, t, and base population"
        )
    fig, axes = subplots(1, 2, size=(WIDE, 2.90), sharey=True)
    p_max = 0.20
    for ax, pauli in zip(axes, PAULIS, strict=True):
        for row in slopes:
            if row["pauli"] != pauli:
                continue
            algorithm = row["algorithm"]
            style = ALGORITHMS[algorithm]
            clean, cost = float(row["clean"]), float(row["cost"])
            baseline = dict(p="0", value=str(clean), low=str(clean), high=str(clean))
            rows = series(sweep, "p", pauli=pauli, algorithm=algorithm)
            estimate(ax, [baseline, *rows], "p", markersize=3.0, **style)
            p_end = min(p_max, clean / cost) if cost > 0 else p_max
            p = np.array([0, p_end])
            ax.plot(
                p,
                clean - cost * p,
                color=style["color"],
                linestyle=":",
                linewidth=1.45,
                zorder=4,
            )
        probability_ticks(ax)
        ax.set(
            xlabel=r"Fault probability $p$",
            xlim=(-0.004, p_max + 0.004),
            xticks=np.linspace(0, p_max, 5),
        )
    axes[0].set_ylabel(RECOVERY)
    panel_letters(axes)
    return fig


def control_scaling():
    fig, axes = subplots(2, 2, size=(WIDE, 4.75), sharex=True)
    rows = table("control_scaling")
    sizes = np.unique(values(rows, "L"))
    axes[0, 1].sharey(axes[0, 0])
    for ax, pauli in zip(axes[0], PAULIS):
        for algorithm, style in ALGORITHMS.items():
            subset = series(rows, "L", quantity="cost", pauli=pauli, series=algorithm)
            estimate(ax, subset, "L", **style)
        ax.set_ylabel(rf"Cost $C^A_{{{pauli}}}$")
    axes[0, 0].set_ylim(bottom=0)
    for ax, quantity, label in zip(
        axes[1],
        ("ratio", "normalized"),
        (r"Cost ratio $\mathcal{R}_\sigma$", r"Per-site ratio $\mathcal{Q}_\sigma$"),
    ):
        for pauli, style in PAULIS.items():
            estimate(
                ax, series(rows, "L", quantity=quantity, pauli=pauli), "L", **style
            )
        ax.set(
            xlabel=SIZE,
            ylabel=label,
            xlim=(sizes[0] - 0.4, sizes[-1] + 0.4),
            xticks=sizes,
        )
    axes[1, 1].axhline(1, color=RULE, linestyle=":", linewidth=0.75, zorder=0)
    panel_letters(axes)
    return fig


def rotation_equivalence():
    fig, axes = subplots(1, 2, size=(WIDE, 2.72))
    rows = table("rotation_recovery")
    absolute, difference = axes
    zero_line(difference)
    for algorithm, style in ALGORITHMS.items():
        for mode, mode_style in ROTATION_MODES.items():
            subset = series(rows, "sigma", algorithm=algorithm, representation=mode)
            absolute.plot(
                values(subset, "sigma"),
                values(subset, "value"),
                color=style["color"],
                linestyle=mode_style["linestyle"],
                linewidth=1.2 if mode == "discrete" else 1.7,
            )
        subset = series(rows, "sigma", algorithm=algorithm, representation="difference")
        estimate(
            difference,
            subset,
            "sigma",
            y_factor=1000,
            **(style | {"linestyle": "none"}),
        )
    for ax in axes:
        ax.set(
            xlabel=r"Rotation noise $\sigma_{\rm rot}$ (rad)",
            xlim=(-0.011, 0.512),
            xticks=np.arange(6) / 10,
        )
    absolute.set_ylabel(RECOVERY)
    difference.set_ylabel(r"$P_{\rm G}-P_{\rm D}$ ($10^{-3}$)")
    panel_letters(axes)
    shared_legend(
        fig, keys([*ALGORITHMS.values(), *ROTATION_MODES.values()]), columns=4
    )
    return fig


def rotation_scaling():
    fig, axes = subplots(1, 3, size=(WIDE, 2.55))
    rows = table("rotation_scaling")
    for algorithm, style in ALGORITHMS.items():
        estimate(
            axes[0], series(rows, "L", quantity="cost", series=algorithm), "L", **style
        )
    for ax, quantity in zip(axes[1:], ("ratio", "normalized")):
        estimate(
            ax, series(rows, "L", quantity=quantity), "L", color=PURPLE, marker="s"
        )
    for ax, label in zip(
        axes,
        (
            r"Cost $C^A_{\rm rot}$",
            r"Cost ratio $\mathcal{R}_{\rm rot}$",
            r"Per-gate ratio $\mathcal{Q}_{\rm rot}$",
        ),
    ):
        ax.set(xlabel=SIZE, ylabel=label, xlim=(5.5, 16.5), xticks=range(6, 17, 2))
    axes[0].set_ylim(bottom=0)
    axes[2].set_ylim(bottom=0, top=0.65)
    panel_letters(axes)
    return fig


def work_recovery():
    fig, axes = subplots(1, 3, size=(WIDE, 2.72), sharey=True)
    rows = table("work_recovery")
    panels = (
        (rows, "one_shot"),
        (rows, "ekera"),
        (table("work_recovery_residual"), "ekera"),
    )
    p_max = max(values(rows, "p"))
    for ax, (data, mode) in zip(axes, panels, strict=True):
        for pauli, style in PAULIS.items():
            subset = series(
                data, "p", postprocess=mode, algorithm="kitaev", pauli=pauli
            )
            estimate(ax, subset, "p", **style)
        ax.set(
            xlabel=r"Fault probability $p$",
            xlim=(-0.03 * p_max, 1.04 * p_max),
            xticks=np.linspace(0, p_max, 5),
        )
        probability_ticks(ax)
    original_x = series(rows, "p", postprocess="ekera", algorithm="kitaev", pauli="X")
    axes[2].plot(
        values(original_x, "p"),
        values(original_x, "value"),
        color=PAULIS["X"]["color"],
        linestyle=":",
        linewidth=1.35,
    )
    axes[0].set_ylabel(RECOVERY)
    panel_letters(axes)
    return fig


def smooth_phase(pmf, sigma_bins=2):
    """Convolve all outcomes on the periodic phase grid, preserving their mass."""
    Q = pmf.shape[-1]
    offsets = np.arange(Q)
    distances = np.minimum(offsets, Q - offsets)
    kernel = np.exp(-0.5 * (distances / sigma_bins) ** 2)
    kernel /= kernel.sum()
    return np.fft.irfft(np.fft.rfft(pmf) * np.fft.rfft(kernel), n=Q)


def marker_styles(phases):
    return [
        dict(label=rf"$\chi/2\pi={phase:.3f}$", color=color, linestyle=line)
        for phase, color, line in zip(
            phases, (PURPLE, GREEN, ORANGE), ("-", "--", "-.")
        )
    ]


def marker_data(probability=None, *, dataset="work_markers"):
    with np.load(DATA / f"{dataset}.npz") as data:
        counts = data["counts"]
        if probability is not None:
            (index,) = np.flatnonzero(data["probabilities"] == probability)
            counts = counts[index]
        pmf = counts / int(data["trials"])
        phases = data["marker_bins"] / pmf.shape[-1]
        return (
            smooth_phase(pmf),
            smooth_phase(data["ideal"]),
            marker_styles(phases),
            phases,
        )


def phase_plot_bins(num_bins, start):
    # Include the bins bracketing each end so the line covers a full period.
    first = int(np.floor(start * num_bins))
    last = int(np.ceil((start + 1) * num_bins))
    return np.arange(first, last + 1)


def phase_line(ax, y, *, start=0.0, **style):
    bins = phase_plot_bins(y.size, start)
    ax.plot(bins / y.size, y[bins % y.size], **style)


def marker_phase_ticks(ax):
    ax.set(xlim=(MARKER_PHASE_START, MARKER_PHASE_START + 1), xticks=np.arange(5) / 5)


def draw_marker_distributions(ax, distributions, ideal, styles, *, linewidth=None):
    width = {} if linewidth is None else {"linewidth": linewidth}
    phase_line(ax, 100 * ideal, start=MARKER_PHASE_START, **(IDEAL | width))
    phase_line(
        ax, 100 * distributions[0], start=MARKER_PHASE_START, **(UNMARKED | width)
    )
    # Draw coincident marked and unmarked distributions as one trace.
    if np.any(distributions[1:] != distributions[:1]):
        for y, style in zip(distributions[1:], styles, strict=True):
            phase_line(ax, 100 * y, start=MARKER_PHASE_START, **(style | width))


def draw_marker_differences(ax, distributions, styles, phases, *, label_markers):
    changes = 100 * (distributions[1:] - distributions[:1])
    zero_line(ax)
    for y, style, phase in zip(changes, styles, phases, strict=True):
        position = MARKER_PHASE_START + (phase - MARKER_PHASE_START) % 1
        ax.axvline(
            position, color=style["color"], linestyle=":", linewidth=0.95, zorder=1
        )
        if label_markers:
            ax.annotate(
                f"{phase:.3f}",
                xy=(position, 1),
                xycoords=ax.get_xaxis_transform(),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                color=style["color"],
            )
        phase_line(ax, y, start=MARKER_PHASE_START, linewidth=MARKER_LINEWIDTH, **style)
    marker_phase_ticks(ax)
    ax.set_ylabel(MARKER_DIFFERENCE)


def work_marker_differences(channel):
    fig, axes = subplots(1, 3, size=(WIDE, 2.70), sharey=True)
    smoothed, _, styles, _ = marker_data()
    changed = 100 * (smoothed[:, :, 1:] - smoothed[:, :, :1])
    reference = dict(label=r"Original $Z$", color=GRAY, linestyle=":", linewidth=1.1)
    for row, ax in enumerate(axes):
        phase_ticks(ax)
        ax.set_xlabel(PHASE)
        # Coincident original-frame Z differences share one trace.
        for y in np.unique(changed[row, 1], axis=0):
            phase_line(ax, y, **reference)
        for y, style in zip(changed[row, channel], styles):
            phase_line(ax, y, **style)
    low, high = changed.min(), changed.max()
    padding = 0.08 * (high - low)
    axes[0].set(
        ylim=(low - padding, high + padding),
        ylabel=MARKER_DIFFERENCE,
    )
    panel_letters(axes)
    shared_legend(fig, keys([reference, *styles]), columns=4)
    return fig


def work_markers(dataset="work_markers_independent", *, rows=2):
    fig, axes = subplots(
        rows,
        2,
        size=(WIDE, 4.75 + 2 * (rows - 2)),
        sharex=True,
        sharey="col",
        squeeze=False,
    )
    smoothed, ideal, styles, phases = marker_data(MARKER_COMPARISON_P, dataset=dataset)
    for (absolute, difference), distributions in zip(
        axes, smoothed[:rows], strict=True
    ):
        draw_marker_distributions(
            absolute, distributions, ideal, styles, linewidth=MARKER_LINEWIDTH
        )
        draw_marker_differences(
            difference,
            distributions,
            styles,
            phases,
            label_markers=difference is axes[0, 1],
        )
        marker_phase_ticks(absolute)
        absolute.set_ylabel(MARKED_PHASE_PROBABILITY)
    axes[0, 0].set_ylim(bottom=0)
    for ax in axes[-1]:
        ax.set_xlabel(PHASE)
    panel_letters(axes, x=-0.04)
    return fig


def work_markers_large_x():
    with np.load(DATA / "work_markers_large_x.npz") as data:
        Q = 1 << int(data["t"])
        bins = 1 << int(data["plot_bits"])
        phases = data["marker_bins"] / Q
        outcomes = data["outcomes"]
        trials = int(data["trials"])
    # Assign each full-resolution outcome to its nearest bin on the plot's phase grid.
    width = Q // bins
    rebinned = ((outcomes + width // 2) // width) % bins
    counts = np.array(
        [
            [np.bincount(sample, minlength=bins) for sample in frame]
            for frame in rebinned
        ]
    )
    styles = marker_styles(phases)
    fig, axes = subplots(2, 1, size=(COLUMN, 4.0), sharex=True, sharey=True)
    for index, (ax, distributions) in enumerate(
        zip(axes, smooth_phase(counts / trials), strict=True)
    ):
        draw_marker_differences(
            ax, distributions, styles, phases, label_markers=index == 0
        )
    axes[-1].set_xlabel(PHASE)
    panel_letters(axes, x=-0.04)
    return fig


def control_work_markers(dataset=None):
    if dataset is None:
        control_only, _, styles, phases = marker_data(
            MARKER_COMPARISON_P, dataset="control_markers"
        )
        joint, _, _, joint_phases = marker_data(
            MARKER_COMPARISON_P, dataset="joint_markers"
        )
        if not np.array_equal(phases, joint_phases):
            raise ValueError("Control-only and joint marker phases must agree")
        # Both control channels for work X precede the work Z cases in joint_markers.
        cases = (*control_only, *joint[:2])
    else:
        cases, _, styles, phases = marker_data(MARKER_COMPARISON_P, dataset=dataset)

    fig, axes = subplots(2, 2, size=(WIDE, 4.75), sharex=True, sharey=True)
    for index, (ax, distributions) in enumerate(zip(axes.flat, cases, strict=True)):
        draw_marker_differences(
            ax, distributions, styles, phases, label_markers=index < 2
        )
    for ax in axes[:, 1]:
        ax.set_ylabel("")
    for ax in axes[-1]:
        ax.set_xlabel(PHASE)
    panel_letters(axes, x=-0.04)
    return fig


def marker_difference_standard_error(counts, trials):
    """Estimate the pointwise error of a difference under a common distribution."""
    pooled = counts.mean(axis=0) / trials
    unit_peak = np.zeros(pooled.size)
    unit_peak[0] = 1.0
    weights = smooth_phase(unit_peak)
    second_moment = np.fft.irfft(
        np.fft.rfft(pooled) * np.fft.rfft(weights**2), n=pooled.size
    )
    variance = np.maximum(0, second_moment - smooth_phase(pooled) ** 2)
    return np.sqrt(2 * variance / trials)


def control_x_marker_repeat():
    fig, axes = subplots(2, 2, size=(WIDE, 4.75), sharex="col", sharey=True)
    for index, ((full, detail), dataset) in enumerate(
        zip(axes, ("control_markers", "control_x_marker_repeat"), strict=True)
    ):
        with np.load(DATA / f"{dataset}.npz") as data:
            (rate,) = np.flatnonzero(data["probabilities"] == MARKER_COMPARISON_P)
            (pauli,) = np.flatnonzero(data["paulis"] == "X")
            counts = data["counts"][rate, pauli]
            trials = int(data["trials"])
            num_bins = counts.shape[-1]
            phases = data["marker_bins"] / num_bins
        bins = phase_plot_bins(num_bins, MARKER_PHASE_START)
        errors = marker_difference_standard_error(counts, trials)
        band = 100 * (2 * errors[bins % num_bins])
        distributions = smooth_phase(counts / trials)
        styles = marker_styles(phases)
        for ax in (full, detail):
            ax.fill_between(
                bins / num_bins, -band, band, color="#DBDFE3", linewidth=0, zorder=-1
            )
            draw_marker_differences(
                ax,
                distributions,
                styles,
                phases,
                label_markers=index == 0 and ax is full,
            )
        detail.set(xlim=(-0.0015, 0.0015), xticks=(-0.001, 0, 0.001), ylabel="")
    for ax in axes[-1]:
        ax.set_xlabel(PHASE)
    panel_letters(axes, x=-0.04)
    return fig


def work_markers_hadamard():
    return work_marker_differences(2)


def work_marker_baselines():
    fig, axes = subplots(1, 2, size=(WIDE, 2.7), sharey=True)
    smoothed, ideal, styles, _ = marker_data(
        MARKER_COMPARISON_P, dataset="work_markers_independent"
    )
    for ax, distributions in zip(axes, smoothed[:2], strict=True):
        draw_marker_distributions(ax, distributions, ideal, styles)
        marker_phase_ticks(ax)
        ax.set(xlabel=PHASE, ylim=(0, None))
    axes[0].set_ylabel(MARKED_PHASE_PROBABILITY)
    panel_letters(axes)
    shared_legend(fig, keys([IDEAL, UNMARKED, *styles]), columns=5)
    return fig


FIGURES = {
    "postprocessing": (
        postprocessing,
        "Noiseless one-shot and Ekerå recovery across moduli",
    ),
    "postprocessing_non_power_of_two": (
        partial(postprocessing, "postprocessing_non_power_of_two"),
        "Noiseless recovery averaged over bases with non-power-of-two orders",
    ),
    "readout_positions": (
        readout_positions,
        "Order recovery after one readout flip for both postprocessors and bit counts",
    ),
    "readout_positions_uniform_orders": (
        partial(readout_positions, "readout_positions_uniform_orders"),
        "Order recovery after one readout flip with uniform draws of distinct orders",
    ),
    "readout_positions_ekera_t30": (
        partial(readout_positions_single, "ekera", 30),
        "Order recovery after one readout flip, Ekerå at t=30",
    ),
    "readout_positions_one_shot_t13": (
        partial(readout_positions_single, "one_shot", 13),
        "Order recovery after one readout flip, one-shot at t=13",
    ),
    "readout_positions_one_shot_t30": (
        partial(readout_positions_single, "one_shot", 30),
        "Order recovery after one readout flip, one-shot at t=30",
    ),
    "readout_cumulative": (
        readout_cumulative,
        "Cumulative readout cost difference versus cutoff for Ekerå",
    ),
    "mean_order": (
        mean_order,
        "Base-averaged order exponent versus work-register size",
    ),
    "readout_fixed_count": (
        readout_fixed_count,
        "Signed recovery gaps conditional on a fixed error count",
    ),
    "control_phase": (
        control_phase,
        "Raw phase distributions for three Pauli control-fault cases at N=55",
    ),
    "control_markers": (
        partial(work_markers, dataset="control_markers"),
        "Phase distributions and marker differences under compiled iterative control faults",
    ),
    "control_x_marker_repeat": (
        control_x_marker_repeat,
        "Original and independent repeat of the control X marker differences",
    ),
    "joint_markers": (
        partial(work_markers, dataset="joint_markers", rows=4),
        "Marker distributions for joint work and compiled control Pauli faults",
    ),
    "control_work_markers": (
        control_work_markers,
        "Marker differences under control X and Z with ideal or X-noisy work registers",
    ),
    "control_work_markers_hadamard": (
        partial(control_work_markers, dataset="control_work_markers_hadamard"),
        "Hadamard-frame marker differences with ideal work or physical work Z faults",
    ),
    "control_recovery": (
        control_recovery,
        "Pauli X and Z control-fault recovery with first-order overlays",
    ),
    "control_scaling": (
        control_scaling,
        "Pauli X/Z control costs and their ratios versus size",
    ),
    "rotation_equivalence": (
        rotation_equivalence,
        "Gaussian and equivalent discrete rotation noise",
    ),
    "rotation_scaling": (
        rotation_scaling,
        "Rotation costs, cost ratio and per-gate ratio versus size",
    ),
    "work_recovery": (
        work_recovery,
        "Iterative recovery under Pauli X and Z work faults with two residual phases",
    ),
    "work_markers": (
        work_markers,
        "Phase distributions and residual marker differences under Pauli X and Z",
    ),
    "work_marker_baselines": (
        work_marker_baselines,
        "Ideal, unmarked and marked phase distributions",
    ),
    "work_markers_hadamard": (
        work_markers_hadamard,
        "Matched physical Z noise in the original and Hadamard frames",
    ),
    "work_markers_hadamard_independent": (
        partial(work_markers, dataset="work_markers_hadamard_independent"),
        "Hadamard-conjugated phase distributions and marker differences under X and Z",
    ),
    "work_markers_large_x": (
        work_markers_large_x,
        "Marker differences under physical X faults at N=2173 in both work-register frames",
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--figures",
        nargs="+",
        choices=FIGURES,
        metavar="ID",
        help="Render selected figure IDs",
    )
    selection.add_argument(
        "--all", action="store_true", help="Render every figure (default)"
    )
    selection.add_argument(
        "--list", action="store_true", help="Show figure IDs and exit"
    )
    parser.add_argument(
        "--formats",
        "--format",
        nargs="+",
        choices=("pdf", "eps", "png"),
        default=["pdf"],
    )
    parser.add_argument("--output-dir", type=Path, default=HERE / "figures")
    parser.add_argument(
        "--dpi", type=int, default=600, help="Raster resolution for PNG exports"
    )
    args = parser.parse_args()
    if args.list:
        width = max(map(len, FIGURES))
        for name, (_, description) in FIGURES.items():
            print(f"{name:<{width}}  {description}")
        return
    if args.dpi <= 0:
        parser.error("--dpi must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context(STYLE), TemporaryDirectory(dir=args.output_dir) as stage:
        for name in dict.fromkeys(args.figures or FIGURES):
            build, _ = FIGURES[name]
            fig = build()
            try:
                for ext in dict.fromkeys(args.formats):
                    path = args.output_dir / f"{name}.{ext}"
                    temporary = Path(stage) / path.name
                    fig.savefig(temporary, dpi=args.dpi)
                    temporary.replace(path)
                    print(path)
            finally:
                plt.close(fig)


if __name__ == "__main__":
    main()
