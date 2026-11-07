"""Phase-distribution overlays and separate Standard-minus-Kitaev panels."""

from pathlib import Path

import numpy as np

from .phase_distribution import bin_edges, distribution_estimates
from .common import Z95
from .distribution_axes import PhaseAxisView
from .distribution_smoothing import (
    normalize_distribution_style,
    validate_sigma_bins,
    smooth_phase_masses,
    smoothed_mass_estimate,
)
from .plotting import COLORS, plt


DIFFERENCE_COLORS = {"X": "#7040A0", "Z": "#009E73"}


def plot_phase_distribution(
    result,
    probability,
    output,
    *,
    phase_window=(0.0, 1.0),
    confidence_bands=False,
    distribution_style="raw",
    smooth_sigma_bins=2.0,
):
    config = result.config
    distribution_style = normalize_distribution_style(distribution_style)
    smooth_sigma_bins = validate_sigma_bins(smooth_sigma_bins)
    show_raw = distribution_style in ("raw", "both")
    show_smooth = distribution_style in ("smooth", "both")
    if show_smooth and confidence_bands and config.trials < 2:
        raise ValueError("smoothed confidence bands require at least two trials")
    Q = 1 << config.num_bits
    edges = np.array(
        [value / Q for value in bin_edges(config.num_bits, config.num_bins)]
    )
    centers = (edges[:-1] + edges[1:]) / 2 - 0.5 / Q
    phase_view = PhaseAxisView(edges, centers, phase_window)
    phase_window = phase_view.window
    plot_edges, smooth_x = phase_view.edges, phase_view.smooth_x
    wrap = phase_view.wrap

    def smooth_band(axis, low, high, color):
        axis.fill_between(smooth_x, wrap(low), wrap(high), color=color, alpha=0.12)

    figure, axes = plt.subplots(
        len(config.paulis),
        2,
        figsize=(13, 4.1 * len(config.paulis)),
        sharex=True,
        sharey="col",
        squeeze=False,
        layout="constrained",
    )
    binned = config.num_bins != Q
    for row, pauli in enumerate(config.paulis):
        distribution, difference = axes[row]
        estimates = distribution_estimates(result, pauli, probability)
        smoothed = {}
        for algorithm in ("standard", "kitaev"):
            label = "Standard" if algorithm == "standard" else "Compiled Kitaev"
            values = estimates[f"{algorithm}_probability"]
            if show_raw:
                distribution.stairs(
                    phase_view.repeat(values),
                    plot_edges,
                    color=COLORS[algorithm],
                    linewidth=1.8 if algorithm == "standard" else 1.0,
                    alpha=0.3 if show_smooth else 1.0,
                    label=label + (" (raw)" if show_smooth else ""),
                )
                # Mark peak heights so overlapping discrete spikes stay readable.
                candidates = np.flatnonzero(
                    (values > 0)
                    & (values >= np.r_[-np.inf, values[:-1]])
                    & (values >= np.r_[values[1:], -np.inf])
                )
                peaks = candidates[np.argsort(values[candidates])[-16:]]
                distribution.plot(
                    np.concatenate(
                        [centers[peaks] + offset for offset in phase_view.offsets]
                    ),
                    phase_view.repeat(values[peaks]),
                    linestyle="none",
                    marker="o" if algorithm == "standard" else "s",
                    markersize=3.5,
                    color=COLORS[algorithm],
                    alpha=0.3 if show_smooth else 1.0,
                    zorder=4,
                )
                if confidence_bands:
                    lo, hi = (
                        estimates[f"{algorithm}_ci95_low"],
                        estimates[f"{algorithm}_ci95_high"],
                    )
                    distribution.fill_between(
                        plot_edges,
                        np.r_[phase_view.repeat(lo), lo[-1]],
                        np.r_[phase_view.repeat(hi), hi[-1]],
                        step="post",
                        color=COLORS[algorithm],
                        alpha=0.05 if show_smooth else 0.12,
                    )
            if show_smooth:
                if confidence_bands:
                    mean, variance, lo, hi = smoothed_mass_estimate(
                        result.counts[pauli, probability, algorithm],
                        config.trials,
                        smooth_sigma_bins,
                    )
                    smooth_band(distribution, lo, hi, COLORS[algorithm])
                else:
                    mean, variance = (
                        smooth_phase_masses(values, smooth_sigma_bins),
                        None,
                    )
                smoothed[algorithm] = mean, variance
                # Hollow squares and dash gaps expose the solid blue curve
                # even when the two distributions coincide at a peak.
                candidates = np.flatnonzero(
                    (mean > 0)
                    & (mean >= np.roll(mean, 1))
                    & (mean >= np.roll(mean, -1))
                )
                peaks = np.sort(candidates[np.argsort(mean[candidates])[-16:]])
                marker_indices = np.concatenate(
                    [
                        1 + index * len(mean) + peaks
                        for index in range(len(phase_view.offsets))
                    ]
                )
                distribution.plot(
                    smooth_x,
                    wrap(mean),
                    color=COLORS[algorithm],
                    linewidth=3.8 if algorithm == "standard" else 3.0,
                    linestyle="-" if algorithm == "standard" else (0, (4, 2.5)),
                    marker="o" if algorithm == "standard" else "s",
                    markersize=4.5 if algorithm == "standard" else 6.5,
                    markerfacecolor=COLORS[algorithm]
                    if algorithm == "standard"
                    else "none",
                    markeredgewidth=1.6,
                    markevery=marker_indices,
                    zorder=3 if algorithm == "standard" else 4,
                    label=label + (" (smoothed)" if show_raw else ""),
                )
        reference_label = f"Noiseless ({result.metadata['reference_method']})"
        if show_raw:
            distribution.stairs(
                phase_view.repeat(result.reference),
                plot_edges,
                color="#666666",
                linestyle="--",
                linewidth=1.1,
                alpha=0.3 if show_smooth else 1.0,
                label=reference_label + (" (raw)" if show_smooth else ""),
            )
        if show_smooth:
            distribution.plot(
                smooth_x,
                wrap(smooth_phase_masses(result.reference, smooth_sigma_bins)),
                color="#666666",
                linestyle=":",
                linewidth=1.3,
                alpha=0.65,
                zorder=1.5,
                label=reference_label + " (smoothed)",
            )
        probability_label = (
            "Probability mass per bin" if binned else r"Probability $P(y)$"
        )
        if show_smooth:
            probability_label += " (raw / smoothed)" if show_raw else " (smoothed)"
        distribution.set(
            title=f"{pauli} errors: phase distribution", ylabel=probability_label
        )
        distribution.set_ylim(bottom=0)
        color = DIFFERENCE_COLORS[pauli]
        if show_raw:
            difference.stairs(
                phase_view.repeat(estimates["difference_probability"]),
                plot_edges,
                color=color,
                linewidth=1.2,
                alpha=0.3 if show_smooth else 1.0,
                label=f"{pauli}: Standard − Kitaev" + (" (raw)" if show_smooth else ""),
            )
            if confidence_bands:
                lo, hi = (
                    estimates["difference_ci95_low"],
                    estimates["difference_ci95_high"],
                )
                difference.fill_between(
                    plot_edges,
                    np.r_[phase_view.repeat(lo), lo[-1]],
                    np.r_[phase_view.repeat(hi), hi[-1]],
                    step="post",
                    color=color,
                    alpha=0.05 if show_smooth else 0.15,
                )
        if show_smooth:
            delta = smoothed["standard"][0] - smoothed["kitaev"][0]
            difference.plot(
                smooth_x,
                wrap(delta),
                color=color,
                linewidth=2.8,
                label=f"{pauli}: Standard − Kitaev (smoothed)",
            )
            if confidence_bands:
                half = Z95 * np.sqrt(smoothed["standard"][1] + smoothed["kitaev"][1])
                smooth_band(
                    difference,
                    np.maximum(-1, delta - half),
                    np.minimum(1, delta + half),
                    color,
                )
        difference.axhline(0, color="black", linestyle=":", linewidth=0.9)
        difference.set(
            title=f"{pauli} errors: Standard − compiled Kitaev",
            ylabel="Difference in bin mass"
            if binned
            else r"$P_{\rm std}(y)-P_{\rm Kit}(y)$",
        )
        for axis in (distribution, difference):
            axis.set_xlim(*phase_window)
            axis.grid(alpha=0.2)
            axis.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
    for axis in axes[-1]:
        axis.set_xlabel(
            r"Estimated phase $\hat\phi=y/2^t$"
            + (" (mod 1)" if phase_window[0] < 0 or phase_window[1] > 1 else "")
        )
    legend_items = {}
    for axis in axes.flat:
        handles, labels = axis.get_legend_handles_labels()
        for handle, label in zip(handles, labels, strict=True):
            legend_items.setdefault(label, handle)
    figure.legend(
        list(legend_items.values()),
        list(legend_items),
        loc="outside lower center",
        ncols=3 if len(legend_items) <= 6 else 4,
        fontsize=8,
    )
    counts = result.metadata["site_counts"]
    figure.suptitle(
        f"Phase-estimation distributions | N={config.N}, a={config.a}, r={result.order}, t={config.num_bits}, p={probability:g}\n"
        f"{config.trials:,} trials per circuit/Pauli | Standard: {counts['standard']['total']} native sites; compiled Kitaev: {counts['kitaev']['total']}\n"
        + (
            f"{config.num_bins:,} bins over {Q:,} outcomes"
            if binned
            else f"{Q:,} discrete outcomes"
        )
        + (
            f" | Circular Gaussian: σ={smooth_sigma_bins:g} bins ({distribution_style})"
            if show_smooth
            else "; no smoothing"
        )
        + (
            (
                "\nPointwise 95% intervals: "
                + ("raw Wilson / Newcombe; " if show_raw else "")
                + ("smoothed approximate normal" if show_smooth else "")
            )
            if confidence_bands
            else ""
        )
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)
