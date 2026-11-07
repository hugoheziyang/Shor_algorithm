"""Matplotlib views of control-fault location sweeps."""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-shor")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as path_effects  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import numpy as np  # noqa: E402

from .base_averaging import base_title  # noqa: E402


COLORS = {"standard": "#0072B2", "kitaev": "#D55E00", "difference": "#7040A0"}
LABELS = {"standard": "Standard", "kitaev": "Kitaev", "difference": "Standard − Kitaev"}
POSTPROCESS_LABELS = {
    "one_shot": "one-shot CF",
    "rescue": "rescue CF",
    "ekera": "Ekerå",
}


def selected_rows(result, algorithm, baseline=False):
    return [
        row
        for row in result.rows
        if row["algorithm"] == algorithm and row["is_baseline"] == baseline
    ]


def title(result):
    config = result.config
    mode = (
        "Exact probabilities"
        if config.method == "exact"
        else f"Monte Carlo, {config.trials:,} trials/{'pair' if config.num_errors == 2 else 'site'}"
    )
    postprocess = POSTPROCESS_LABELS[config.postprocess_mode]
    if config.postprocess_mode == "ekera":
        postprocess += (
            f" (B={config.ekera_config.frequency_search_bound}, "
            f"c={config.ekera_config.smoothness_multiplier:g})"
        )
    error_label = (
        f"{config.pauli} control error"
        if config.num_errors == 1
        else (
            f"two control errors ({'/'.join(config.error_paulis)})"
            + (
                f", regions {' / '.join(config.error_regions)}"
                if any(region != "all" for region in config.error_regions)
                else ""
            )
        )
    )
    return (
        f"Case {config.case}: {error_label} | "
        f"N={config.N}, {base_title(config, result.metadata)}, t={config.num_bits}\n"
        f"{mode}{' per base' if config.base_mode == 'all' and config.method == 'monte-carlo' else ''} | {postprocess}"
    )


def _integer_ticks(axis, t):
    if t <= 16:
        axis.set_xticks(range(1, t + 1))
    else:
        axis.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))


def plot_location_curves(result, output):
    config = result.config
    if config.case not in (1, 2):
        raise ValueError("location curves require case 1 or 2")
    compare = len(config.algorithms) == 2
    figure, axes = plt.subplots(
        2 if compare else 1,
        1,
        figsize=(9, 7 if compare else 5),
        sharex=True,
        squeeze=False,
        layout="constrained",
        gridspec_kw={"height_ratios": [2, 1]} if compare else None,
    )
    axis = axes[0, 0]
    for algorithm in config.algorithms:
        rows = selected_rows(result, algorithm)
        x = [row["k"] for row in rows]
        axis.plot(
            x,
            [row["success_probability"] for row in rows],
            color=COLORS[algorithm],
            marker="o" if algorithm == "standard" else "s",
            linestyle="-" if algorithm == "standard" else "--",
            label=LABELS[algorithm],
        )
        if config.method == "monte-carlo":
            axis.fill_between(
                x,
                [row["ci95_low"] for row in rows],
                [row["ci95_high"] for row in rows],
                color=COLORS[algorithm],
                alpha=0.15,
            )
        baseline = selected_rows(result, algorithm, baseline=True)[0]
        axis.axhline(
            baseline["success_probability"],
            color=COLORS[algorithm],
            linestyle=":",
            linewidth=1.2,
            alpha=0.8,
            label=f"{LABELS[algorithm]}: no error",
        )
    axis.set(ylim=(-0.02, 1.02), ylabel="Exact-order recovery probability")
    axis.legend(loc="best", ncols=2)
    axis.grid(alpha=0.2)
    if compare:
        difference = axes[1, 0]
        rows = selected_rows(result, "difference")
        x = [row["k"] for row in rows]
        difference.plot(
            x,
            [row["success_probability"] for row in rows],
            color=COLORS["difference"],
            marker="o",
        )
        if config.method == "monte-carlo":
            difference.fill_between(
                x,
                [row["ci95_low"] for row in rows],
                [row["ci95_high"] for row in rows],
                color=COLORS["difference"],
                alpha=0.15,
            )
        difference.axhline(0, color="black", linewidth=0.8, linestyle="--")
        extent = max(
            0.02,
            max(abs(row[key]) for row in rows for key in ("ci95_low", "ci95_high")),
        )
        difference.set(
            ylim=(-1.1 * extent, 1.1 * extent), ylabel=r"$\Delta P$ (standard − Kitaev)"
        )
        difference.grid(alpha=0.2)
    axes[-1, 0].set(
        xlabel=r"Pre-SWAP standard wire index $k$", xlim=(0.5, config.num_bits + 0.5)
    )
    _integer_ticks(axes[-1, 0], config.num_bits)
    figure.suptitle(title(result))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200)
    plt.close(figure)


def pair_heatmap_values(result, algorithm):
    """Row is error 2's axis index; column is error 1's axis index."""
    lookup1, lookup2 = _pair_lookups(result)
    values = np.full((len(lookup2), len(lookup1)), np.nan)
    for row in selected_rows(result, algorithm):
        if not row["is_masked"]:
            values[row["axis_index2"] - 1, row["axis_index1"] - 1] = row[
                "success_probability"
            ]
    return values


def _pair_lookups(result):
    lookup1 = result.metadata.get("site_lookup1", result.metadata["site_lookup"])
    return lookup1, result.metadata.get("site_lookup2", lookup1)


def _region_blocks(lookup):
    num_a = sum(item["region"] == "3A" for item in lookup)
    blocks = [("3A", 0.5, num_a + 0.5)] if num_a else []
    if num_a < len(lookup):
        blocks.append(("3B", num_a + 0.5, len(lookup) + 0.5))
    return blocks


def plot_pair_heatmaps(result, output):
    """Pair maps use k1/k2 for cases 1/2, or region-grouped site indices for case 3."""
    config = result.config
    if config.num_errors != 2:
        raise ValueError("pair heatmaps require num_errors=2")
    lookup1, lookup2 = _pair_lookups(result)
    width, height = len(lookup1), len(lookup2)
    blocks1, blocks2 = _region_blocks(lookup1), _region_blocks(lookup2)
    algorithms = list(config.algorithms)
    if len(algorithms) == 2:
        algorithms.append("difference")
    figure, axes = plt.subplots(
        1,
        len(algorithms),
        figsize=(5.4 * len(algorithms), 6.8),
        squeeze=False,
        layout="constrained",
    )
    probability_axes, probability_image = [], None
    same_wire_highlighted = False
    same_wire_style = {
        "fill": False,
        "edgecolor": "#FFD400",
        "linewidth": 0.9,
        "zorder": 3,
        "path_effects": [
            path_effects.Stroke(linewidth=1.5, foreground="#262626"),
            path_effects.Normal(),
        ],
    }
    boundary_style = {
        "color": "black",
        "linestyle": ":",
        "linewidth": 2.6,
        "dash_capstyle": "round",
        "zorder": 4,
        "path_effects": [
            path_effects.Stroke(linewidth=4.2, foreground="white"),
            path_effects.Normal(),
        ],
    }
    for axis, algorithm in zip(axes[0], algorithms):
        values = pair_heatmap_values(result, algorithm)
        cmap = plt.get_cmap("RdBu_r" if algorithm == "difference" else "viridis").copy()
        cmap.set_bad("#e5e5e5")
        finite = np.abs(values[np.isfinite(values)])
        limit = (
            max(0.01, float(finite.max()))
            if algorithm == "difference" and finite.size
            else 0.01
        )
        image = axis.imshow(
            np.ma.masked_invalid(values),
            origin="lower",
            interpolation="nearest",
            extent=(0.5, width + 0.5, 0.5, height + 0.5),
            aspect="equal",
            cmap=cmap,
            vmin=-limit if algorithm == "difference" else 0,
            vmax=limit if algorithm == "difference" else 1,
        )
        axis.set_xticks(np.arange(0.5, width + 1, 1), minor=True)
        axis.set_yticks(np.arange(0.5, height + 1, 1), minor=True)
        axis.tick_params(which="minor", bottom=False, left=False)
        axis.set_axisbelow(True)
        axis.grid(False, which="major")
        axis.grid(
            which="minor",
            color="black",
            linewidth=0.35 if max(width, height) > 30 else 0.55,
            alpha=0.35,
        )
        axis.set(
            title=LABELS[algorithm], xlim=(0.5, width + 0.5), ylim=(0.5, height + 0.5)
        )
        _integer_ticks(axis, width)
        if height <= 16:
            axis.set_yticks(range(1, height + 1))
        else:
            axis.yaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
        if config.case == 3:
            axis.set_xlabel(rf"Error 1 site index $s_1$ ({config.error_paulis[0]})")
            if len(blocks1) > 1:
                axis.axvline(blocks1[0][2], **boundary_style)
            if len(blocks2) > 1:
                axis.axhline(blocks2[0][2], **boundary_style)
            for x_region, left, right in blocks1:
                for y_region, bottom, top in blocks2:
                    axis.text(
                        left + (right - left) / 2,
                        top - min(0.8, (top - bottom) / 2),
                        f"{x_region}–{y_region}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        bbox={
                            "facecolor": "white",
                            "edgecolor": "none",
                            "alpha": 0.85,
                            "boxstyle": "round,pad=0.2",
                        },
                        zorder=5,
                    )
            for label, left, right in blocks1:
                axis.text(
                    (left + right) / 2,
                    1.025,
                    label,
                    transform=axis.get_xaxis_transform(),
                    ha="center",
                    va="bottom",
                    fontsize=10,
                    fontweight="bold",
                )
            for label, bottom, top in blocks2:
                axis.text(
                    1.025,
                    (bottom + top) / 2,
                    label,
                    transform=axis.get_yaxis_transform(),
                    ha="left",
                    va="center",
                    fontsize=10,
                    fontweight="bold",
                )
            axis.set_title(LABELS[algorithm], pad=35)
        else:
            axis.set_xlabel(rf"Error 1: pre-SWAP wire $k_1$ ({config.error_paulis[0]})")
        if algorithm == "difference":
            if config.case == 3:
                same_wire_blocks = {}
                for row in selected_rows(result, algorithm):
                    if (
                        not row["is_masked"]
                        and row["region1"] == row["region2"] == "3B"
                        and row["k1"] == row["k2"]
                    ):
                        x, y = row["axis_index1"], row["axis_index2"]
                        bounds = same_wire_blocks.setdefault(row["k1"], [x, x, y, y])
                        bounds[0], bounds[1] = min(bounds[0], x), max(bounds[1], x)
                        bounds[2], bounds[3] = min(bounds[2], y), max(bounds[3], y)
                for left, right, bottom, top in same_wire_blocks.values():
                    axis.add_patch(
                        Rectangle(
                            (left - 0.5, bottom - 0.5),
                            right - left + 1,
                            top - bottom + 1,
                            **same_wire_style,
                        )
                    )
                    same_wire_highlighted = True
            figure.colorbar(
                image,
                ax=axis,
                shrink=0.78,
                label=r"$\Delta P$ (positive favors standard)",
            )
        else:
            probability_axes.append(axis)
            probability_image = image
    ylabel = (
        rf"Error 2 site index $s_2$ ({config.error_paulis[1]})"
        if config.case == 3
        else (rf"Error 2: pre-SWAP wire $k_2$ ({config.error_paulis[1]})")
    )
    axes[0, 0].set_ylabel(ylabel)
    figure.colorbar(
        probability_image,
        ax=probability_axes,
        shrink=0.78,
        label="Exact-order recovery probability",
    )
    baselines = ", ".join(
        f"{LABELS[a]}={selected_rows(result, a, True)[0]['success_probability']:.4f}"
        for a in config.algorithms
    )
    block_note = "\nBlock labels: error 1 / error 2" if config.case == 3 else ""
    figure.suptitle(title(result) + f"\nNo-error recovery: {baselines}" + block_note)
    legend = []
    if config.case == 3 and (len(blocks1) > 1 or len(blocks2) > 1):
        legend.append(
            plt.Line2D([], [], **boundary_style, label="3A / 3B region boundary")
        )
    if config.distinct_qubits:
        legend.append(Patch(facecolor="#e5e5e5", label="Masked: same standard wire"))
    if same_wire_highlighted:
        legend.append(Patch(**same_wire_style, label="Same standard wire k (3B–3B)"))
    if legend:
        figure.legend(
            handles=legend, loc="outside lower center", ncols=len(legend), fontsize=9
        )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)


def heatmap_values(result, algorithm):
    """Array row is l-1; column is k-1. Excluded regions are NaN."""
    values = np.full((result.config.num_bits, result.config.num_bits), np.nan)
    for row in selected_rows(result, algorithm):
        values[row["l"] - 1, row["k"] - 1] = row["success_probability"]
    return values


def plot_location_heatmaps(result, output):
    config = result.config
    if config.case != 3:
        raise ValueError("heatmaps require case 3")
    algorithms = list(config.algorithms)
    if len(algorithms) == 2:
        algorithms.append("difference")
    figure, axes = plt.subplots(
        1,
        len(algorithms),
        figsize=(5 * len(algorithms), 5.8),
        squeeze=False,
        layout="constrained",
    )
    probability_axes = []
    probability_image = None
    t = config.num_bits
    boundary_x, boundary_y = [], []
    for k in range(1, t + 1):
        boundary_x.extend((k - 0.5, k + 0.5))
        boundary_y.extend((t - k + 1.5, t - k + 1.5))
    boundary_style = {
        "color": "black",
        "linestyle": ":",
        "linewidth": 2.6,
        "dash_capstyle": "round",
        "zorder": 4,
        "path_effects": [
            path_effects.Stroke(linewidth=4.2, foreground="white"),
            path_effects.Normal(),
        ],
    }
    for axis, algorithm in zip(axes[0], algorithms):
        values = heatmap_values(result, algorithm)
        cmap = plt.get_cmap("RdBu_r" if algorithm == "difference" else "viridis").copy()
        cmap.set_bad("#e5e5e5")
        if algorithm == "difference":
            limit = max(0.01, float(np.nanmax(np.abs(values))))
            lower, upper = -limit, limit
        else:
            lower, upper = 0.0, 1.0
        image = axis.imshow(
            np.ma.masked_invalid(values),
            origin="lower",
            interpolation="nearest",
            extent=(0.5, t + 0.5, 0.5, t + 0.5),
            cmap=cmap,
            vmin=lower,
            vmax=upper,
            aspect="equal",
        )
        # Every cell gets the same grid; the region boundary has its own style.
        edges = np.arange(0.5, t + 1, 1)
        axis.set_xticks(edges, minor=True)
        axis.set_yticks(edges, minor=True)
        axis.tick_params(which="minor", bottom=False, left=False)
        axis.set_axisbelow(True)
        axis.grid(False, which="major")
        axis.grid(which="minor", color="black", linewidth=0.55, alpha=0.45)
        axis.plot(boundary_x, boundary_y, **boundary_style)
        axis.set(
            title=LABELS[algorithm],
            xlabel=r"Post-SWAP standard wire index $k$",
            xlim=(0.5, t + 0.5),
            ylim=(0.5, t + 0.5),
        )
        _integer_ticks(axis, t)
        if t <= 16:
            axis.set_yticks(range(1, t + 1))
        else:
            axis.yaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
        if algorithm == "difference":
            figure.colorbar(
                image,
                ax=axis,
                shrink=0.8,
                label=r"$\Delta P$ (positive favors standard)",
            )
        else:
            probability_axes.append(axis)
            probability_image = image
    axes[0, 0].set_ylabel(r"Local IQFT gate index $\ell$")
    figure.colorbar(
        probability_image,
        ax=probability_axes,
        shrink=0.8,
        label="Exact-order recovery probability",
    )
    baselines = ", ".join(
        f"{LABELS[a]}={selected_rows(result, a, True)[0]['success_probability']:.4f}"
        for a in config.algorithms
    )
    figure.suptitle(title(result) + f"\nNo-error recovery: {baselines}")
    legend = [plt.Line2D([], [], **boundary_style, label="3A / 3B boundary")]
    if config.region != "all":
        legend.append(Patch(facecolor="#e5e5e5", label="Outside selected region"))
    figure.legend(
        handles=legend, loc="outside lower center", ncols=len(legend), fontsize=9
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200)
    plt.close(figure)
