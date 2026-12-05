"""Blue/orange recovery and rotation-slope plots with paired uncertainty."""
# ruff: noqa: E402

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-shor")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, NullFormatter
import numpy as np

from .common import ALGORITHM_COLORS, postprocessing_display_label
from shor_common.classical_post import EkeraPostprocessingConfig
from .rotation_experiments import mean_loss_ratio


def save_figure(figure, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def plot_baselines(result, path, postprocess_mode, ekera_config):
    meta = result["metadata"]
    compare = bool(result["differences"])
    figure, axes = plt.subplots(
        1,
        2 if compare else 1,
        figsize=(13 if compare else 9, 5.3),
        squeeze=False,
        layout="constrained",
    )
    axis = axes[0, 0]
    for alg in meta["algorithms"]:
        for rep in meta["representations"]:
            rows = sorted(
                (
                    r
                    for r in result["rows"]
                    if r["algorithm"] == alg and r["representation"] == rep
                ),
                key=lambda r: r["x"],
            )
            x, y = [r["x"] for r in rows], [r["value"] for r in rows]
            axis.plot(
                x,
                y,
                color=ALGORITHM_COLORS[alg],
                linewidth=2.3,
                linestyle="-" if rep == "gaussian" else "--",
                marker="o" if rep == "gaussian" else "s",
                markerfacecolor=ALGORITHM_COLORS[alg] if rep == "gaussian" else "white",
                markevery=max(1, len(rows) // 12),
                markersize=4,
                label=f"{alg.capitalize()} — {rep}",
            )
            axis.fill_between(
                x,
                [r["ci95_low"] for r in rows],
                [r["ci95_high"] for r in rows],
                color=ALGORITHM_COLORS[alg],
                alpha=0.1,
            )
    xlabel = (
        r"Angle-error standard deviation $\sigma$ (radians)"
        if meta["x_axis"] == "sigma"
        else r"Per-rotation fault probability $p$"
    )
    axis.set(xlabel=xlabel, ylabel="Order recovery probability", ylim=(0, 1))
    if compare:
        difference = axes[0, 1]
        for alg, color in (("standard", "#7040A0"), ("kitaev", "#009E73")):
            rows = sorted(
                (r for r in result["differences"] if r["algorithm"] == alg),
                key=lambda r: r["x"],
            )
            if rows:
                x = [r["x"] for r in rows]
                difference.plot(
                    x,
                    [r["value"] for r in rows],
                    color=color,
                    label=f"{alg.capitalize()} difference",
                )
                difference.fill_between(
                    x,
                    [r["ci95_low"] for r in rows],
                    [r["ci95_high"] for r in rows],
                    color=color,
                    alpha=0.16,
                )
        difference.axhline(0, color="gray", linewidth=1)
        difference.set(xlabel=xlabel, ylabel="Gaussian − discrete recovery probability")
    for axis in axes.flat:
        axis.grid(alpha=0.25)
    handles, labels = [], []
    for axis in axes.flat:
        axis_handles, axis_labels = axis.get_legend_handles_labels()
        handles.extend(axis_handles)
        labels.extend(axis_labels)
    figure.legend(handles, labels, loc="outside lower center", ncols=3, fontsize=8)
    base = (
        f"a={meta['a']}"
        if meta["base_mode"] == "fixed"
        else "uniform random coprime bases"
    )
    if meta.get("order_filter", "all") != "all":
        base += "; non-power-of-two orders"
    figure.suptitle(
        f"Rotation-noise trajectories: N={meta['N']}, {base}, t={meta['num_bits']}, trials={meta['trials']}\n"
        + postprocessing_display_label(postprocess_mode, ekera_config),
        fontsize=11,
    )
    save_figure(figure, path)


def ratio_y_limits(ratio_kind, log_log, lower=None, upper=None):
    if ratio_kind == "mean-loss" and not log_log:
        lower = 0.0 if lower is None else lower
        upper = 1.0 if upper is None else upper
    for value in (lower, upper):
        if value is not None and not np.isfinite(value):
            raise ValueError("ratio y-axis limits must be finite")
        if log_log and value is not None and value <= 0:
            raise ValueError("ratio y-axis limits must be positive with --log-log")
    if lower is not None and upper is not None and lower >= upper:
        raise ValueError("ratio y-axis minimum must be smaller than its maximum")
    return lower, upper


def plot_slopes(
    result,
    path,
    *,
    normalization="none",
    x_axis="t",
    log_log=False,
    show_individual=False,
    ratio_kind="slope",
    reference_c=None,
    count_reference=None,
    ratio_y_min=None,
    ratio_y_max=None,
):
    ratio_y_min, ratio_y_max = ratio_y_limits(
        ratio_kind, log_log, ratio_y_min, ratio_y_max
    )
    figure, (axis, ratio_axis) = plt.subplots(
        1, 2, figsize=(12.5, 5.3), layout="constrained"
    )
    rows = result["rows"]
    x = np.array([r[x_axis] for r in rows])
    for alg in ("standard", "kitaev"):
        points = [r["summary"][alg]["display"] for r in rows]
        y = np.array([np.nan if p is None else p["value"] for p in points])
        low = np.array([np.nan if p is None else p["ci95_low"] for p in points])
        high = np.array([np.nan if p is None else p["ci95_high"] for p in points])
        if log_log:
            y = np.where(y > 0, y, np.nan)
            low = np.where(low > 0, low, np.nan)
            high = np.where(high > 0, high, np.nan)
        axis.plot(
            x,
            y,
            color=ALGORITHM_COLORS[alg],
            marker="o",
            linewidth=2.3,
            label=alg.capitalize(),
        )
        axis.fill_between(x, low, high, color=ALGORITHM_COLORS[alg], alpha=0.16)
        if show_individual:
            for record in result["number_rows"]:
                point = record["summary"][alg]["display"]
                if point is not None and (not log_log or point["value"] > 0):
                    axis.scatter(
                        record[x_axis],
                        point["value"],
                        color=ALGORITHM_COLORS[alg],
                        s=24,
                        alpha=0.3,
                        zorder=1,
                    )
    if ratio_kind not in ("slope", "mean-loss"):
        raise ValueError("ratio_kind must be slope or mean-loss")
    ratios = [
        (
            r["summary"].get("mean_loss_ratio")
            or mean_loss_ratio(r["summary"]["ratio"], r["t"])
        )
        if ratio_kind == "mean-loss"
        else r["summary"]["ratio"]
        for r in rows
    ]
    y = np.array([np.nan if p["value"] is None else p["value"] for p in ratios])
    low = np.array([np.nan if p["ci95_low"] is None else p["ci95_low"] for p in ratios])
    high = np.array(
        [np.nan if p["ci95_high"] is None else p["ci95_high"] for p in ratios]
    )
    if log_log:
        y, low, high = [np.where(v > 0, v, np.nan) for v in (y, low, high)]
    ratio_axis.plot(
        x,
        y,
        color="#7040A0",
        marker="o",
        label=r"$Q(t)=\mu_{\rm Standard}/\mu_{\rm Kitaev}$"
        if ratio_kind == "mean-loss"
        else r"$S_{\rm Standard}/S_{\rm Kitaev}$",
    )
    unresolved = np.array([not point["ci_bounded"] for point in ratios]) & np.isfinite(
        y
    )
    if np.any(unresolved):
        ratio_axis.scatter(
            x[unresolved],
            y[unresolved],
            facecolors="white",
            edgecolors="#7040A0",
            zorder=4,
            label="Unbounded ratio interval",
        )
    ratio_axis.fill_between(x, low, high, color="#7040A0", alpha=0.16)
    if show_individual:
        individual_points = []
        for record in result["number_rows"]:
            summary = record["summary"]
            point = (
                summary.get("mean_loss_ratio")
                or mean_loss_ratio(summary["ratio"], record["t"])
                if ratio_kind == "mean-loss"
                else summary["ratio"]
            )
            value = point["value"]
            if value is not None and np.isfinite(value) and (not log_log or value > 0):
                individual_points.append((record[x_axis], value))
        if individual_points:
            individual_x, individual_y = zip(*individual_points, strict=True)
            ratio_axis.scatter(
                individual_x,
                individual_y,
                color="#7040A0",
                s=24,
                alpha=0.3,
                zorder=1,
                label="Individual N estimates",
            )
    if count_reference is None:
        count_reference = ratio_kind == "slope"
    if count_reference:
        ratio_axis.plot(
            x,
            [
                np.nan
                if r["t"] == 1
                else (1 if ratio_kind == "mean-loss" else r["t"] / 2)
                for r in rows
            ],
            color="gray",
            linestyle="--",
            label=r"Equal mean loss per rotation ($Q=1$)"
            if ratio_kind == "mean-loss"
            else r"Gate-count reference $t/2$",
        )
    if reference_c is not None:
        ratio_axis.axhline(
            reference_c,
            color="black",
            linestyle=":",
            linewidth=1.6,
            label=f"Reference c={reference_c:g}",
        )
    ylabel = {
        "none": r"Initial loss slope $S_A=-\partial P_A/\partial p|_0$",
        "p0": r"Initial loss slope / $P_0$",
        "per-gate": r"Mean loss per rotation $S_A/n_A$",
    }[normalization]
    axis.set(ylabel=ylabel)
    ratio_axis.set(
        ylabel="Mean loss ratio per rotation Q(t)"
        if ratio_kind == "mean-loss"
        else "Ratio of raw initial slopes"
    )
    tick_indices = np.rint(np.linspace(0, len(x) - 1, min(11, len(x)))).astype(int)
    ticks = x[tick_indices]
    for ax in (axis, ratio_axis):
        ax.set_xlabel("Control qubits t" if x_axis == "t" else "Problem size L")
        ax.grid(alpha=0.25)
        if log_log:
            positive = any(
                np.any(
                    np.isfinite(line.get_ydata()) & (np.asarray(line.get_ydata()) > 0)
                )
                for line in ax.lines
            )
            if not positive:
                ax.set_xlim(float(x.min()) / 1.1, float(x.max()) * 1.1)
                ax.set_ylim(0.1, 1)
                ax.text(
                    0.5,
                    0.5,
                    "No positive estimates",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    color="gray",
                )
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks(ticks, labels=[str(int(value)) for value in ticks])
    if ratio_y_min is not None or ratio_y_max is not None:
        ratio_axis.set_ylim(bottom=ratio_y_min, top=ratio_y_max)
    if ratio_kind == "mean-loss" and not log_log:
        ratio_axis.yaxis.set_major_locator(MultipleLocator(0.1))
    unbounded = sum(not p["ci_bounded"] for p in ratios)
    title = "Single-rotation noise sensitivity; CZ for Standard, Z for compiled Kitaev"
    counts = [row["number_count"] for row in rows]
    count_label = (
        str(counts[0]) if len(set(counts)) == 1 else f"{min(counts)}–{max(counts)}"
    )
    title += f"\n{result['metadata']['trials_per_N_per_t']} trials per N,t; equal average over {count_label} N per t"
    if result["metadata"].get("order_filter", "all") != "all":
        title += "; non-power-of-two orders"
    if log_log:
        title += "; positive estimates shown on log axes"
    if unbounded:
        title += f"; {unbounded} ratio intervals undefined/unbounded"
    title += "\n" + postprocessing_display_label(
        result["metadata"]["postprocess_mode"],
        EkeraPostprocessingConfig(**result["metadata"]["ekera_config"]),
    )
    figure.suptitle(title, fontsize=10)
    handles, labels = [], []
    for ax in (axis, ratio_axis):
        axis_handles, axis_labels = ax.get_legend_handles_labels()
        handles.extend(axis_handles)
        labels.extend(axis_labels)
    figure.legend(handles, labels, loc="outside lower center", ncols=4, fontsize=8)
    save_figure(figure, path)
