"""Initial readout-error slopes and mean-loss ratios for one fixed base."""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-shor")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .initial_slope import Z95  # noqa: E402
from shor_common.shor_utils import default_num_phase_bits  # noqa: E402


COLORS = {"standard": "#0072B2", "kitaev": "#D55E00", "ratio": "#7040A0"}


def _title(result):
    config = result.config
    sampling_unit = (
        "position per circuit"
        if result.metadata.get("position_sampling") == "exhaustive"
        else "t per nonempty region"
    )
    method = (
        "Exact probabilities"
        if config.method == "exact"
        else f"Monte Carlo: {config.trials:,} paired trials per {sampling_unit}"
    )
    if config.base_mode == "all" and config.method == "monte-carlo":
        method = f"Monte Carlo: {config.trials:,} paired trials per position per base (shared within each order)"
    elif config.base_mode == "random":
        method = f"Monte Carlo: {config.trials:,} paired trials per position; fresh uniform base on each trial"
    postprocess = {"one_shot": "one-shot CF", "rescue": "rescue CF", "ekera": "Ekerå"}[
        config.postprocess_mode
    ]
    if config.postprocess_mode == "ekera":
        ekera = config.ekera_config
        postprocess += (
            f" (B={ekera.frequency_search_bound}, c={ekera.smoothness_multiplier:g}, "
            f"M={result.metadata['effective_ekera_order_bit_bound']}, "
            rf"$q<2^{{{ekera.cutoff_exponent:g}t}}$)"
        )
    if config.base_mode == "fixed":
        context = f"N={config.N}, a={config.a}, r={config.true_order}, m={config.m}"
    else:
        population = (
            "all coprime orders"
            if config.order_filter == "all"
            else "non-power-of-two orders"
        )
        context = f"N={config.N}; uniform mean over {result.metadata['base_count']} coprime bases ({population})"
    return f"Measurement bitflip errors | {context}\n{method} | {postprocess}"


def _series(axis, rows, field, label, color, *, ratio=False, linestyle="-", marker="o"):
    x = [row["num_phase_bits"] for row in rows]
    values = [np.nan if row[field] is None else row[field] for row in rows]
    axis.plot(x, values, color=color, marker=marker, linestyle=linestyle, label=label)
    selected = [
        row
        for row in rows
        if row.get(f"{field}_ci95_low") is not None
        and (not ratio or row.get(f"{field}_ci_bounded"))
    ]
    if selected:
        axis.errorbar(
            [row["num_phase_bits"] for row in selected],
            [row[field] for row in selected],
            yerr=[
                [max(0, row[field] - row[f"{field}_ci95_low"]) for row in selected],
                [max(0, row[f"{field}_ci95_high"] - row[field]) for row in selected],
            ],
            fmt="none",
            color=color,
            capsize=3,
            alpha=0.7,
        )


def _ratio_notices(axis, rows, field):
    missing = [
        str(row["num_phase_bits"]) for row in rows if not row[f"{field}_defined"]
    ]
    unbounded = [
        str(row["num_phase_bits"])
        for row in rows
        if row[f"{field}_defined"]
        and row["method"] == "monte-carlo"
        and not row[f"{field}_ci_bounded"]
    ]
    notices = []
    if missing:
        notices.append("Undefined ratio: t=" + ",".join(missing))
    if unbounded:
        notices.append("Unbounded/unresolved 95% CI: t=" + ",".join(unbounded))
    if notices:
        axis.text(
            0.02,
            0.98,
            "\n".join(notices),
            transform=axis.transAxes,
            va="top",
            fontsize=8,
        )


def _finish(figure, axes, result, output):
    for axis in axes:
        axis.axhline(0, color="black", linewidth=0.7, alpha=0.4)
        axis.grid(alpha=0.2)
        axis.legend(loc="best", fontsize=9)
    axes[-1].set_xlabel("Phase bits t (standard controls / Kitaev rounds)")
    if len(result.config.t_values) <= 20:
        axes[-1].set_xticks(result.config.t_values)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)


def plot_initial_slopes(
    result, output, *, loss_limits=(None, None), ratio_limits=(None, None)
):
    figure, axes = plt.subplots(
        3, 1, figsize=(10, 10), sharex=True, layout="constrained"
    )
    loss, ratio, tail = axes
    rows = result.rows
    for algorithm, marker in (("standard", "o"), ("kitaev", "s")):
        label = "Standard" if algorithm == "standard" else "Kitaev"
        _series(
            loss,
            rows,
            f"{algorithm}_loss_rate",
            label,
            COLORS[algorithm],
            marker=marker,
        )
        _series(
            tail,
            rows,
            f"{algorithm}_tail_loss_rate",
            label,
            COLORS[algorithm],
            marker=marker,
        )
    _series(
        ratio,
        rows,
        "slope_ratio",
        r"Full slope ratio $R=L_{\rm Kit}/L_{\rm std}$",
        COLORS["ratio"],
        ratio=True,
    )
    _series(
        ratio,
        rows,
        "head_only_slope_ratio",
        r"Tail neglected: $(t/n)Q=L_{\rm Kit}/H_{\rm std}$",
        "#009E73",
        ratio=True,
        linestyle="--",
        marker="s",
    )
    ratio.plot(
        [row["num_phase_bits"] for row in rows],
        [row["counting_reference_ratio"] for row in rows],
        color="gray",
        linestyle=":",
        label=r"Count reference $t/n$, $n=\min(2m,t)$",
    )
    _ratio_notices(ratio, rows, "slope_ratio")
    loss.set_ylabel(r"Initial recovery-loss rate $L_A=-P_A'(0)$")
    ratio.set_ylabel(r"Slope ratio $R(t)$")
    tail.set_ylabel(r"Tail loss $T_A=\sum_{i>2m}(P_0-P_{A,i})$")
    loss.set_ylim(*loss_limits)
    ratio.set_ylim(*ratio_limits)
    figure.suptitle(
        _title(result) + "\nCount reference assumes Q=1 and a negligible standard tail"
    )
    _finish(figure, axes, result, output)


def plot_average_loss_ratio(result, output, *, reference_c=None, q_limits=(None, None)):
    figure, axis = plt.subplots(figsize=(10, 6), layout="constrained")
    _series(axis, result.rows, "q", r"$Q(t)$", COLORS["ratio"], ratio=True)
    if reference_c is not None:
        axis.axhline(
            reference_c,
            color="gray",
            linestyle=":",
            label=f"Reference c={reference_c:g}",
        )
    _ratio_notices(axis, result.rows, "q")
    axis.set_ylabel(r"$Q(t)=\dfrac{L_{\rm Kit}/t}{H_{\rm std}/\min(2m,t)}$")
    axis.set_ylim(*q_limits)
    figure.suptitle(
        _title(result)
        + "\nKitaev / standard mean losses; standard tail is exported separately"
        + (
            "\nPointwise approximate 95% Fieller intervals"
            if result.config.method == "monte-carlo"
            else ""
        )
    )
    _finish(figure, [axis], result, output)


def plot_position_losses(
    result,
    output,
    *,
    loss_limits=(None, None),
    cumulative_limits=(None, None),
    difference_limits=(None, None),
):
    """Plot single-flip losses and cumulative sums for a fixed t."""
    config = result.config
    t = config.t_values[0]
    conventional_bits = default_num_phase_bits(config.N)
    mean_m = config.m if config.base_mode == "fixed" else result.metadata["mean_m"]
    boundary = 2 * mean_m
    transition = t / 2 + mean_m
    cutoff_transition = (
        config.ekera_config.cutoff_exponent * t + mean_m
        if config.postprocess_mode == "ekera"
        else None
    )
    m_symbol = "m" if config.base_mode == "fixed" else r"\bar m"
    figure, (loss_axis, cumulative_axis, difference_axis) = plt.subplots(
        3,
        1,
        figsize=(11, 11),
        sharex=True,
        layout="constrained",
    )
    for algorithm, marker in (("standard", "o"), ("kitaev", "s")):
        rows = [row for row in result.site_rows if row["algorithm"] == algorithm]
        x = [row["bit_position"] for row in rows]
        label = "Standard" if algorithm == "standard" else "Kitaev"
        color = COLORS[algorithm]
        loss_axis.plot(
            x,
            [row["loss_contribution"] for row in rows],
            marker=marker,
            color=color,
            label=label,
        )
        cumulative_axis.plot(
            [0, *x],
            [0, *[row["cumulative_loss"] for row in rows]],
            marker=marker,
            color=color,
            label=label,
        )
        if config.method == "monte-carlo":
            loss_axis.errorbar(
                x,
                [row["loss_contribution"] for row in rows],
                yerr=[Z95 * row["loss_standard_error"] for row in rows],
                fmt="none",
                color=color,
                capsize=3,
            )
            cumulative_axis.fill_between(
                [0, *x],
                [0, *[row["cumulative_loss_ci95_low"] for row in rows]],
                [0, *[row["cumulative_loss_ci95_high"] for row in rows]],
                color=color,
                alpha=0.15,
            )
    rows = [row for row in result.site_rows if row["algorithm"] == "kitaev"]
    x = [0, *[row["bit_position"] for row in rows]]
    difference_axis.plot(
        x,
        [0, *[row["cumulative_difference"] for row in rows]],
        marker="o",
        color=COLORS["ratio"],
        label=r"$C_{\rm Kit}-C_{\rm std}$",
    )
    if config.method == "monte-carlo":
        difference_axis.fill_between(
            x,
            [0, *[row["cumulative_difference_ci95_low"] for row in rows]],
            [0, *[row["cumulative_difference_ci95_high"] for row in rows]],
            color=COLORS["ratio"],
            alpha=0.15,
        )
    for axis in (loss_axis, cumulative_axis, difference_axis):
        axis.axhline(0, color="black", linewidth=0.8, alpha=0.5)
        axis.grid(alpha=0.2)
        if boundary <= t:
            axis.axvline(
                boundary + 0.5 if config.base_mode == "fixed" else boundary,
                color="gray",
                linestyle="--",
                alpha=0.7,
                label=f"After 2m={boundary:g}"
                if config.base_mode == "fixed"
                else f"{'Sample mean' if config.base_mode == 'random' else 'Mean'} 2m={boundary:g}",
            )
        if transition <= t:
            axis.axvline(
                transition,
                color="#CC79A7",
                linestyle="-.",
                linewidth=1.5,
                label=rf"Heuristic $t/2+{m_symbol}={transition:.4g}$",
            )
        if (
            cutoff_transition is not None
            and cutoff_transition != transition
            and cutoff_transition <= t
        ):
            axis.axvline(
                cutoff_transition,
                color="#56B4E9",
                linestyle=(0, (3, 1, 1, 1)),
                linewidth=1.5,
                label=rf"Cutoff heuristic $\alpha t+{m_symbol}={cutoff_transition:.4g}$",
            )
        if conventional_bits <= t:
            axis.axvline(
                conventional_bits,
                color="#009E73",
                linestyle=":",
                alpha=0.9,
                label=rf"Conventional $t_0=2\lceil\log_2 N\rceil+1={conventional_bits}$",
            )
    legend_entries = {}
    for axis in (loss_axis, cumulative_axis, difference_axis):
        handles, labels = axis.get_legend_handles_labels()
        for handle, label in zip(handles, labels, strict=True):
            legend_entries.setdefault(label, handle)
    figure.legend(
        list(legend_entries.values()),
        list(legend_entries),
        loc="outside lower center",
        ncols=2,
        fontsize=9,
    )
    loss_axis.set_ylabel(r"Single-position loss $\Delta_{A,i}(t)=P_0(t)-P_{A,i}(t)$")
    cumulative_axis.set_ylabel(
        r"Cumulative loss $C_A(n;t)=\sum_{i=1}^{n}\Delta_{A,i}(t)$"
    )
    difference_axis.set_ylabel(
        r"Cumulative difference $C_{\rm Kit}(n;t)-C_{\rm std}(n;t)$"
    )
    loss_axis.set_ylim(*loss_limits)
    cumulative_axis.set_ylim(*cumulative_limits)
    difference_axis.set_ylim(*difference_limits)
    difference_axis.set_xlabel(
        "Bit position i / cumulative upper limit n (1 = most significant bit)"
    )
    difference_axis.set_xlim(0, t + 0.5)
    if t <= 30:
        difference_axis.set_xticks(range(0, t + 1, 1 if t <= 16 else 2))
    else:
        from matplotlib.ticker import MaxNLocator

        difference_axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    baseline = result.rows[0]["clean_success_probability"]
    figure.suptitle(
        _title(result)
        + f"\nFixed t={t}; conventional t₀={conventional_bits}; clean recovery P₀={baseline:.6g}"
        + (
            "\nPointwise approximate 95% intervals; cumulative covariance included"
            if config.method == "monte-carlo"
            else ""
        )
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)
