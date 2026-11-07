"""Recovery curves for original mapped or compiled-gap Pauli noise."""

from pathlib import Path

# The shared plotting module configures the non-interactive Matplotlib backend.
from .plotting import COLORS, LABELS, POSTPROCESS_LABELS, plt, selected_rows
from .base_averaging import base_title
from .pauli_series import split_pauli_results
from .pauli_plotting import PROBABILITY_DIFFERENCE_COLORS


def plot_probability_curves(result, output):
    parts = split_pauli_results(result)
    if len(parts) > 1:
        from .pauli_plotting import plot_probability_series

        return plot_probability_series(parts, output)
    config = result.config
    compare = len(config.algorithms) == 2
    figure, axes = plt.subplots(
        2 if compare else 1,
        1,
        figsize=(10, 8 if compare else 5.5),
        sharex=True,
        squeeze=False,
        layout="constrained",
        gridspec_kw={"height_ratios": [2, 1]} if compare else None,
    )
    axis = axes[0, 0]
    for algorithm in config.algorithms:
        rows = selected_rows(result, algorithm)
        x = [row["error_probability"] for row in rows]
        axis.plot(
            x,
            [row["success_probability"] for row in rows],
            color=COLORS[algorithm],
            marker="o" if algorithm == "standard" else "s",
            linestyle="-" if algorithm == "standard" else "--",
            label=f"{LABELS[algorithm]} ({result.metadata['site_counts'][algorithm]['total']} sites)",
        )
        axis.fill_between(
            x,
            [row["ci95_low"] for row in rows],
            [row["ci95_high"] for row in rows],
            color=COLORS[algorithm],
            alpha=0.16,
        )
        baseline = selected_rows(result, algorithm, baseline=True)[0]
        axis.axhline(
            baseline["success_probability"],
            color=COLORS[algorithm],
            linestyle=":",
            linewidth=1.1,
            alpha=0.7,
            label=f"{LABELS[algorithm]}: no error (sampled)",
        )
    axis.set(ylim=(-0.02, 1.02), ylabel="Exact-order recovery probability")
    axis.grid(alpha=0.2)
    axis.legend(loc="best", ncols=2, fontsize=9)
    if compare:
        difference = axes[1, 0]
        difference_color = PROBABILITY_DIFFERENCE_COLORS[config.pauli]
        rows = selected_rows(result, "difference")
        x = [row["error_probability"] for row in rows]
        difference.plot(
            x,
            [row["success_probability"] for row in rows],
            color=difference_color,
            marker="o",
        )
        difference.fill_between(
            x,
            [row["ci95_low"] for row in rows],
            [row["ci95_high"] for row in rows],
            color=difference_color,
            alpha=0.16,
        )
        difference.axhline(0, color="black", linestyle=":", linewidth=1)
        difference.set(ylabel="Standard − Kitaev")
        difference.grid(alpha=0.2)
    axes[-1, 0].set_xlabel("Independent error probability per eligible site, p")
    postprocess = POSTPROCESS_LABELS[config.postprocess_mode]
    if config.postprocess_mode == "ekera":
        postprocess += (
            f" (B={config.ekera_config.frequency_search_bound}, "
            f"c={config.ekera_config.smoothness_multiplier:g})"
        )
    pauli = "uniform X/Y/Z per fault" if config.pauli == "all" else config.pauli
    region = f", region {config.region}" if config.region != "all" else ""
    figure.suptitle(
        f"Control noise: {pauli}, cases {','.join(map(str, config.cases))}{region}\n"
        f"N={config.N}, {base_title(config, result.metadata)}, t={config.num_bits}\n"
        f"Monte Carlo: {config.trials:,} trials {'per base ' if config.base_mode == 'all' else ''}per circuit per p\n"
        f"{postprocess} | Bands: 95% confidence intervals\n"
        + (
            "Kitaev: compiled feedback, no errors between final H and measurement"
            if config.kitaev_model == "compiled"
            else "Kitaev: complete original mapping, including all 3B faults before measurement"
        )
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)
