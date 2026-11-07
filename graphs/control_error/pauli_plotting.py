"""Combined views of separate Pauli experiments; scalar views stay unchanged."""

from pathlib import Path

import numpy as np

from .base_averaging import base_title
from .plotting import COLORS, POSTPROCESS_LABELS, plt, selected_rows


PAULI_COLORS = {"X": "#0072B2", "Z": "#882E72", "Y": "#009E73", "all": "#A6611A"}
MODEL_STYLES = {
    "standard": ("-", "o"),
    "expanded": ("--", "s"),
    "compiled": ("-.", "^"),
}
PROBABILITY_PAULI_STYLES = {
    "X": ("-", "o"),
    "Z": ("--", "s"),
    "Y": ("-.", "^"),
    "all": (":", "D"),
}
PROBABILITY_DIFFERENCE_COLORS = {
    "X": "#7040A0",
    "Z": "#009E73",
    "Y": "#CC79A7",
    "all": "#666666",
}


def _postprocess(config):
    label = POSTPROCESS_LABELS[config.postprocess_mode]
    if config.postprocess_mode == "ekera":
        label += f" (B={config.ekera_config.frequency_search_bound}, c={config.ekera_config.smoothness_multiplier:g})"
    return label


def _label(pauli):
    return "uniform X/Y/Z" if pauli == "all" else pauli


def _finish(figure, output):
    for axis in figure.axes:
        axis.grid(alpha=0.2)
        axis.legend(loc="best", fontsize=8, ncols=2)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)


def plot_probability_series(parts, output):
    config = parts[0].config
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
    for part in parts:
        pauli = part.config.pauli
        linestyle, marker = PROBABILITY_PAULI_STYLES[pauli]
        for algorithm in config.algorithms:
            color = COLORS[algorithm]
            rows = selected_rows(part, algorithm)
            x = [r["error_probability"] for r in rows]
            axis.plot(
                x,
                [r["success_probability"] for r in rows],
                color=color,
                linestyle=linestyle,
                marker=marker,
                label=f"{algorithm.capitalize()} {_label(pauli)} ({part.metadata['site_counts'][algorithm]['total']} sites)",
            )
            axis.fill_between(
                x,
                [r["ci95_low"] for r in rows],
                [r["ci95_high"] for r in rows],
                color=color,
                alpha=0.12,
            )
        if compare:
            color = PROBABILITY_DIFFERENCE_COLORS[pauli]
            rows = selected_rows(part, "difference")
            x = [r["error_probability"] for r in rows]
            axes[1, 0].plot(
                x,
                [r["success_probability"] for r in rows],
                color=color,
                linestyle=linestyle,
                marker=marker,
                label=_label(pauli),
            )
            axes[1, 0].fill_between(
                x,
                [r["ci95_low"] for r in rows],
                [r["ci95_high"] for r in rows],
                color=color,
                alpha=0.12,
            )
    # The no-error samples are identical across Pauli experiments when seeded
    # together. Show each algorithm's baseline once.
    for algorithm in config.algorithms:
        row = selected_rows(parts[0], algorithm, baseline=True)[0]
        axis.axhline(
            row["success_probability"],
            color=COLORS[algorithm],
            linestyle=":" if algorithm == "standard" else "-.",
            linewidth=1,
            alpha=0.7,
            label=f"{algorithm.capitalize()}: no error (sampled)",
        )
    axis.set(ylim=(-0.02, 1.02), ylabel="Exact-order recovery probability")
    if compare:
        axes[1, 0].axhline(0, color="black", linestyle=":", linewidth=1)
        axes[1, 0].set_ylabel("Standard − Kitaev")
    axes[-1, 0].set_xlabel("Independent error probability per eligible site, p")
    figure.suptitle(
        f"Control noise: separate {' / '.join(_label(p.config.pauli) for p in parts)} experiments\n"
        f"N={config.N}, {base_title(config, parts[0].metadata)}, t={config.num_bits}; cases {','.join(map(str, config.cases))}, region {config.region}\n"
        f"Kitaev: {config.kitaev_model} | {_postprocess(config)}\n"
        f"Monte Carlo: {config.trials:,} trials per {'base, ' if config.base_mode == 'all' else ''}Pauli/circuit/p | Bands: 95% CI"
    )
    _finish(figure, output)


def plot_slope_series(parts, output):
    config = parts[0].config
    figure, (loss, ratio) = plt.subplots(
        2,
        1,
        figsize=(10, 8),
        sharex=True,
        layout="constrained",
        gridspec_kw={"height_ratios": [2, 1]},
    )
    for part in parts:
        pauli = part.config.pauli
        color = PAULI_COLORS[pauli]
        for model in ("standard", *config.kitaev_models):
            rows = [
                r
                for r in part.rows
                if r["kitaev_model"]
                == (config.kitaev_models[0] if model == "standard" else model)
            ]
            x = [r["num_phase_bits"] for r in rows]
            linestyle, marker = MODEL_STYLES[model]
            label = f"{_label(pauli)}: {'Standard' if model == 'standard' else 'Kitaev ' + model}"
            loss.plot(
                x,
                [
                    r[f"{'standard' if model == 'standard' else 'kitaev'}_loss_rate"]
                    for r in rows
                ],
                color=color,
                linestyle=linestyle,
                marker=marker,
                label=label,
            )
            if model != "standard":
                ratio.plot(
                    x,
                    [
                        np.nan if r["slope_ratio"] is None else r["slope_ratio"]
                        for r in rows
                    ],
                    color=color,
                    linestyle=linestyle,
                    marker=marker,
                    label=label,
                )
                refs = [r["counting_reference_ratio"] for r in rows]
                if any(r is not None for r in refs):
                    ratio.plot(
                        x,
                        [np.nan if r is None else r for r in refs],
                        color=color,
                        linestyle=":",
                        alpha=0.6,
                        label=f"{_label(pauli)} {model}: site-count reference",
                    )
                missing = [
                    str(r["num_phase_bits"]) for r in rows if not r["ratio_defined"]
                ]
                if missing:
                    ratio.plot(
                        [],
                        [],
                        color=color,
                        label=f"{_label(pauli)} {model}: undefined at t={','.join(missing)}",
                    )
    loss.axhline(0, color="black", linewidth=0.8, alpha=0.4)
    loss.set_ylabel(r"Initial recovery-loss rate $L=-P'(0)$")
    ratio.set(
        ylabel=r"$L_{\rm std}/L_{\rm Kitaev}$",
        xlabel=r"Phase bits $t$ (standard controls / Kitaev rounds)",
    )
    if len(config.t_values) <= 20:
        ratio.set_xticks(config.t_values)
    figure.suptitle(
        f"Exact initial slopes at p=0 | {' / '.join(_label(p.config.pauli) for p in parts)}\n"
        f"N={config.N}, {base_title(config, parts[0].metadata)} | {_postprocess(config)}\n"
        f"Cases {','.join(map(str, config.cases))}, region {config.region}\n"
        "Site-count references assume equal mean loss per candidate site"
    )
    _finish(figure, output)


def plot_q_series(parts, output, reference_c=None, x_axis=None):
    config = parts[0].config
    across_N = x_axis is not None
    figure, axis = plt.subplots(figsize=(10, 6), layout="constrained")
    notices = []
    for part in parts:
        pauli = part.config.pauli
        for model in part.config.kitaev_models:
            rows = [r for r in part.rows if r["kitaev_model"] == model]
            x = [r["N"] if x_axis == "N" else r["num_phase_bits"] for r in rows]
            linestyle, marker = MODEL_STYLES[model]
            color = PAULI_COLORS[pauli]
            axis.plot(
                x,
                [np.nan if r["q"] is None else r["q"] for r in rows],
                color=color,
                marker=marker,
                linestyle="none" if across_N else linestyle,
                label=f"{pauli}: {model}",
            )
            bounded = [
                (value, r)
                for value, r in zip(x, rows, strict=True)
                if r.get("q_ci_bounded")
            ]
            if bounded:
                axis.errorbar(
                    [x for x, _ in bounded],
                    [r["q"] for _, r in bounded],
                    yerr=[
                        [max(0, r["q"] - r["q_ci95_low"]) for _, r in bounded],
                        [max(0, r["q_ci95_high"] - r["q"]) for _, r in bounded],
                    ],
                    fmt="none",
                    color=color,
                    capsize=3,
                )
            for value, row in zip(x, rows, strict=True):
                if row["q"] is None:
                    notices.append(f"{pauli} {model}: undefined at {value}")
                elif row.get("method") == "monte-carlo" and not row.get("q_ci_bounded"):
                    notices.append(f"{pauli} {model}: unbounded CI at {value}")
    axis.axhline(0, color="black", linewidth=0.7, alpha=0.4)
    if reference_c is not None:
        axis.axhline(
            reference_c,
            color="gray",
            linestyle=":",
            label=f"Reference c={reference_c:g}",
        )
    if x_axis == "N":
        axis.set_xscale("log")
        axis.set_xlabel("Modulus N (logarithmic scale)")
        ticks = config.numbers
    else:
        axis.set_xlabel(
            r"Control bits $t=2\lceil\log_2 N\rceil+1$"
            if across_N
            else "Phase bits t / Kitaev rounds"
        )
        ticks = sorted({r["num_phase_bits"] for r in parts[0].rows})
    if len(ticks) <= 20:
        axis.set_xticks(ticks, labels=list(map(str, ticks)))
    axis.set_ylabel(r"Average loss ratio $Q(t)=\mu_{\rm std}/\mu_{\rm Kit}$")
    if notices:
        axis.text(
            0.02,
            0.98,
            "\n".join(notices),
            transform=axis.transAxes,
            va="top",
            fontsize=8,
        )
    relations = "; ".join(
        r"X compiled: $(t+1)Q_X$"
        if p.config.pauli == "X"
        else r"Z compiled: $\frac{t(t+5)}{2(3t-1)}Q_Z$"
        for p in parts
    )
    method = "Monte Carlo" if parts[0].metadata["method"] == "monte-carlo" else "exact"
    context = (
        f"{config.trials:,} random-base trials per N per Pauli"
        if across_N
        else f"N={config.N}, {base_title(config, parts[0].metadata)}"
    )
    if not across_N and method == "Monte Carlo":
        context += f"; {config.trials:,} trials/base/Pauli"
    figure.suptitle(
        f"Average single-error recovery-loss ratios: {' / '.join(p.config.pauli for p in parts)} | {method}\n"
        f"{context} | {_postprocess(config)}\n"
        f"Slope ratios: {relations}"
        + ("; expanded: Q" if "expanded" in config.kitaev_models else "")
        + (
            "\nPointwise approximate 95% confidence intervals"
            if method == "Monte Carlo"
            else ""
        )
    )
    _finish(figure, output)
