"""Circuit colors and separate ratio colors for slope and loss diagnostics.

Kept separate from probability plotting so its styles can evolve independently.
"""

import numpy as np

from .base_averaging import base_title
from .plotting import COLORS, plt
from .pauli_plotting import _finish, _label, _postprocess


RATIO_COLORS = {"X": "#7040A0", "Z": "#009E73", "Y": "#CC79A7", "all": "#666666"}
PAULI_LINESTYLES = {"X": "-", "Z": "--", "Y": "-.", "all": ":"}
MODEL_MARKERS = {"standard": "o", "expanded": "s", "compiled": "^"}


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
        ratio_color = RATIO_COLORS[pauli]
        for model in ("standard", *config.kitaev_models):
            rows = [
                r
                for r in part.rows
                if r["kitaev_model"]
                == (config.kitaev_models[0] if model == "standard" else model)
            ]
            x = [r["num_phase_bits"] for r in rows]
            linestyle, marker = PAULI_LINESTYLES[pauli], MODEL_MARKERS[model]
            color = COLORS["standard"] if model == "standard" else COLORS["kitaev"]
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
                    color=ratio_color,
                    linestyle=linestyle,
                    marker=marker,
                    label=label,
                )
                refs = [r["counting_reference_ratio"] for r in rows]
                if any(r is not None for r in refs):
                    ratio.plot(
                        x,
                        [np.nan if r is None else r for r in refs],
                        color=ratio_color,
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
                        color=ratio_color,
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
            linestyle, marker = PAULI_LINESTYLES[pauli], MODEL_MARKERS[model]
            color = RATIO_COLORS[pauli]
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
