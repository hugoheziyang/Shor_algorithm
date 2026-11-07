"""Loss rates and initial-slope ratios as phase precision varies."""

from pathlib import Path

import numpy as np

from .base_averaging import base_title
from .plotting import COLORS, POSTPROCESS_LABELS, plt
from .pauli_series import split_pauli_results
from .diagnostic_plotting import RATIO_COLORS


MODEL_STYLES = {
    "expanded": {"color": "#D55E00", "marker": "s", "linestyle": "--"},
    "compiled": {"color": "#D55E00", "marker": "^", "linestyle": "-."},
}


def plot_slope_curves(result, output):
    parts = split_pauli_results(result)
    if len(parts) > 1:
        from .diagnostic_plotting import plot_slope_series

        return plot_slope_series(parts, output)
    config = result.config
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(10, 8),
        sharex=True,
        layout="constrained",
        gridspec_kw={"height_ratios": [2, 1]},
    )
    loss, ratio = axes
    first = [
        row for row in result.rows if row["kitaev_model"] == config.kitaev_models[0]
    ]
    x = [row["num_phase_bits"] for row in first]
    loss.plot(
        x,
        [row["standard_loss_rate"] for row in first],
        color=COLORS["standard"],
        marker="o",
        label="Standard",
    )
    for model in config.kitaev_models:
        rows = [row for row in result.rows if row["kitaev_model"] == model]
        x = [row["num_phase_bits"] for row in rows]
        style = MODEL_STYLES[model]
        loss.plot(
            x,
            [row["kitaev_loss_rate"] for row in rows],
            **style,
            label=f"Kitaev: {model}",
        )
        values = [
            np.nan if row["slope_ratio"] is None else row["slope_ratio"] for row in rows
        ]
        ratio_style = dict(style, color=RATIO_COLORS[config.pauli])
        ratio.plot(x, values, **ratio_style, label=f"Calculated ratio: {model}")
        references = [row["counting_reference_ratio"] for row in rows]
        if any(value is not None for value in references):
            label = f"{config.pauli} site-count reference: {model}"
            if config.cases == (1, 2, 3) and config.region == "all":
                label = (
                    (
                        r"X site-count reference: $1$ (mapped)"
                        if model == "expanded"
                        else r"X site-count reference: $t+1$"
                    )
                    if config.pauli == "X"
                    else (
                        r"Z site-count reference: $1$ (mapped)"
                        if model == "expanded"
                        else r"Z site-count reference: $t(t+5)/[2(3t-1)]$"
                    )
                )
            ratio.plot(
                x,
                [np.nan if value is None else value for value in references],
                color=ratio_style["color"],
                linestyle=":",
                linewidth=1.6,
                label=label,
            )
        missing = [row["num_phase_bits"] for row in rows if not row["ratio_defined"]]
        if missing:
            ratio.plot(
                [],
                [],
                linestyle="none",
                color=ratio_style["color"],
                label=f"{model}: undefined ratio at t={','.join(map(str, missing))}",
            )
    loss.axhline(0, color="black", linewidth=0.8, alpha=0.4)
    loss.set_ylabel(r"Initial recovery-loss rate $L=-P'(0)$")
    ratio.set_ylabel(r"$L_{\rm std}/L_{\rm Kitaev}$")
    ratio.set_xlabel(r"Phase bits $t$ (standard controls / Kitaev rounds)")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend(loc="best", fontsize=9)
    if len(config.t_values) <= 20:
        ratio.set_xticks(config.t_values)
    postprocess = POSTPROCESS_LABELS[config.postprocess_mode]
    if config.postprocess_mode == "ekera":
        postprocess += (
            f" (B={config.ekera_config.frequency_search_bound}, "
            f"c={config.ekera_config.smoothness_multiplier:g})"
        )
    pauli = "uniform X/Y/Z" if config.pauli == "all" else config.pauli
    region = f", region {config.region}" if config.region != "all" else ""
    figure.suptitle(
        f"Exact initial slopes at p=0 | {pauli}, cases {','.join(map(str, config.cases))}{region}\n"
        f"N={config.N}, {base_title(config, result.metadata)} | {postprocess}\n"
        f"Site-count references assume equal mean loss per candidate {pauli} site"
        if config.pauli in ("X", "Z")
        else f"Exact initial slopes at p=0 | {pauli}, cases {','.join(map(str, config.cases))}{region}\n"
        f"N={config.N}, {base_title(config, result.metadata)} | {postprocess}"
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)
