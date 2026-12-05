"""Plot recovery losses and standard-minus-Kitaev gaps at exactly k flips."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-shor")

from graphs.measurement_error.cumulative_difference_sweep import load_numbers_file  # noqa: E402
from graphs.measurement_error.fixed_error_count import (  # noqa: E402
    ErrorCountConfig,
    run_error_count_sweep,
)
from shor_common.classical_post import EkeraPostprocessingConfig  # noqa: E402


DIRECTORY = Path(__file__).resolve().parent
DEFAULT_NUMBERS_FILE = (
    DIRECTORY.parent / "config/order_recovery_numbers_five_per_work_bits_example.json"
)


def build_argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--numbers-file", type=Path)
    source.add_argument("--numbers", type=int, nargs="+")
    source.add_argument(
        "--load-data", type=Path, help="Replot a saved JSON without sampling"
    )
    parser.add_argument(
        "--x-axis",
        choices=("errors", "L", "t", "both"),
        default="both",
        help="t uses the actual QPE bit count (default 2L+1); both produces errors and L views",
    )
    parser.add_argument(
        "--error-counts",
        type=int,
        nargs="+",
        default=None,
        help="Injected flip counts; default 0 1 2 3 4 5 6; also filters saved data",
    )
    parser.add_argument(
        "--work-bits", type=int, nargs="+", help="Only include these L values"
    )
    parser.add_argument(
        "--min-L",
        dest="min_L",
        type=int,
        help="Include only work sizes L >= this inclusive cutoff; filters numbers before fresh sampling",
    )
    parser.add_argument(
        "--log-log",
        action="store_true",
        help="Logarithmic axes for --quantity gap with --x-axis L or t; omit and report nonpositive gaps",
    )
    parser.add_argument(
        "--average-n-within-L",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Equal average of the supplied N values at each L (default)",
    )
    parser.add_argument("--show-individual-n", action="store_true")
    parser.add_argument(
        "--quantity",
        choices=("loss", "success", "gap", "scaling"),
        default="loss",
        help=(
            "loss/success selects the upper recovery panel; gap gives a single "
            "gap panel against L or t; scaling plots "
            "D[k,L]=t*(P_std-P_Kit) and D[k,L]/L, requiring --x-axis L or t"
        ),
    )
    parser.add_argument("--base-mode", choices=("random", "all"), default="random")
    parser.add_argument(
        "--trials",
        "--trials-per-number",
        type=int,
        default=None,
        help="Paired trials per N per k in random mode; default 10000",
    )
    parser.add_argument(
        "--trials-per-base",
        type=int,
        default=None,
        help="Paired trials per eligible base per k in all mode; default 100",
    )
    parser.add_argument(
        "--order-filter", choices=("all", "non-power-of-two"), default="all"
    )
    parser.add_argument("--bits", type=int, help="Common QPE precision; default t=2L+1")
    parser.add_argument(
        "--postprocess",
        nargs="+",
        choices=("one_shot", "ekera"),
        default=None,
        help="Postprocessors to simulate (default one_shot), or select from saved data",
    )
    parser.add_argument("--ekera-frequency-bound", type=int, default=10, metavar="B")
    parser.add_argument(
        "--ekera-smoothness-multiplier", type=float, default=10, metavar="C"
    )
    parser.add_argument("--ekera-order-bit-bound", type=int, default=None, metavar="M")
    parser.add_argument(
        "--ekera-cutoff-exponent", type=float, default=0.5, metavar="ALPHA"
    )
    parser.add_argument(
        "--standard-backend", choices=("eigenphase",), default="eigenphase"
    )
    parser.add_argument(
        "--kitaev-backend", choices=("eigenphase",), default="eigenphase"
    )
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--loss-y-min",
        "--success-y-min",
        "--scaled-gap-y-min",
        dest="upper_y_min",
        type=float,
    )
    parser.add_argument(
        "--loss-y-max",
        "--success-y-max",
        "--scaled-gap-y-max",
        dest="upper_y_max",
        type=float,
    )
    parser.add_argument("--difference-y-min", "--normalized-gap-y-min", type=float)
    parser.add_argument("--difference-y-max", "--normalized-gap-y-max", type=float)
    parser.add_argument(
        "--output-prefix",
        type=Path,
        help="Prefix for PNG/CSV/JSON outputs; defaults to compact settings hash",
    )
    return parser


def _selected_rows(result, args, grouped):
    rows = result["rows"] if grouped else result["number_rows"]
    rows = [
        row
        for row in rows
        if (args.work_bits is None or row["L"] in args.work_bits)
        and (args.min_L is None or row["L"] >= args.min_L)
        and (args.error_counts is None or row["error_count"] in args.error_counts)
        and (args.postprocess is None or row["postprocess"] in args.postprocess)
    ]
    if not rows:
        raise ValueError(
            "no saved results match the requested L/error-count selections"
        )
    available_L = {row["L"] for row in rows}
    requested_L = {
        L for L in (args.work_bits or []) if args.min_L is None or L >= args.min_L
    }
    if requested_L - available_L:
        raise ValueError("requested work-bit values are absent from the data")
    available_k = {row["error_count"] for row in rows}
    if args.error_counts is not None and set(args.error_counts) - available_k:
        raise ValueError("requested error counts are absent from the data")
    if (
        not grouped
        and not args.average_n_within_L
        and args.x_axis in ("L", "t", "both")
    ):
        if any(
            sum(
                row["L"] == L
                and row["error_count"] == min(available_k)
                and row["postprocess"] == rows[0]["postprocess"]
                for row in rows
            )
            > 1
            for L in available_L
        ):
            raise ValueError(
                "L plots with multiple N per L require --average-n-within-L"
            )
    if args.x_axis == "t":
        work_sizes_by_t = {}
        for row in rows:
            work_sizes_by_t.setdefault(row["num_phase_bits"], set()).add(row["L"])
        if any(len(values) > 1 for values in work_sizes_by_t.values()):
            raise ValueError(
                "--x-axis t requires distinct phase-bit counts across L; "
                "omit --bits to use t=2L+1, or plot against L"
            )
    return rows


def gap_plot_row(row, log_log):
    """Retain signed data and record any point excluded from logarithmic axes."""
    result = dict(row)
    included = not log_log or row["difference"] > 0
    result["plot_included"] = included
    result["plot_exclusion_reason"] = "" if included else "nonpositive gap on log axes"
    result["lower_ci_nonpositive"] = row["difference_ci95_low"] <= 0
    return result


def _experiment_description(result, args, mode):
    cfg = result["config"]
    precision = f"t={cfg['bits']}" if cfg["bits"] is not None else "t=2L+1"
    if mode == "ekera":
        ekera = cfg["ekera_config"]
        bound = ekera["order_bit_bound"] or "L"
        mode_label = f"Ekerå: B={ekera['frequency_search_bound']}, c={ekera['smoothness_multiplier']:g}, M={bound}, cutoff exponent={ekera['cutoff_exponent']:g}"
    else:
        mode_label = "One-shot continued fractions"
    averaging = (
        "equal mean over N within L" if args.average_n_within_L else "individual N"
    )
    trials = (
        f"{cfg['trials']:,} trials/"
        + ("N" if cfg["base_mode"] == "random" else "base")
        + "/k"
    )
    return precision, (
        f"{mode_label}\n{cfg['base_mode']} bases; {averaging}; "
        f"{trials}; pointwise 95% MC intervals"
    )


def plot_gap(result, args, x_axis, mode, output, rows, individual):
    """Single signed-gap panel; logarithmic censoring occurs after averaging."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, ScalarFormatter
    import numpy as np

    log_log = args.log_log
    if log_log and not any(row["difference"] > 0 for row in rows):
        raise ValueError(
            "no positive gaps remain for log-log plotting after the L/k filters"
        )
    x_field = "num_phase_bits" if x_axis == "t" else "L"
    fig, axis = plt.subplots(figsize=(10, 6.8))
    if log_log:
        axis.set_xscale("log")
        axis.set_yscale("log")
    counts = sorted({row["error_count"] for row in rows})
    palette = plt.get_cmap("tab10" if len(counts) <= 10 else "tab20")
    crossing_count = 0
    positive_y_limits = []
    for index, k in enumerate(counts):
        selected = sorted(
            (row for row in rows if row["error_count"] == k),
            key=lambda row: row[x_field],
        )
        x = np.array([row[x_field] for row in selected], dtype=float)
        y = np.array([row["difference"] for row in selected], dtype=float)
        widths = 1.96 * np.array([row["difference_standard_error"] for row in selected])
        keep = y > 0 if log_log else np.ones(len(y), dtype=bool)
        if log_log and not keep.all():
            omitted = [
                str(row["L"])
                for row, included in zip(selected, keep, strict=True)
                if not included
            ]
            print(
                f"Log-log {mode}, k={k}: omitted {len(omitted)} nonpositive mean gap point(s) at L={','.join(omitted)}",
                flush=True,
            )
        if not keep.any():
            continue
        color = palette(index)
        # NaNs break the curve at nonpositive points rather than bridging a
        # hidden sign change. They do not alter any base/N averages.
        axis.plot(
            x,
            np.where(keep, y, np.nan),
            color=color,
            marker="o",
            markersize=4,
            label=f"k = {k}",
        )
        crosses = keep & (y - widths <= 0) if log_log else np.zeros(len(y), dtype=bool)
        errors = np.vstack((np.where(crosses, 0, widths), widths))
        axis.errorbar(
            x[keep], y[keep], yerr=errors[:, keep], fmt="none", color=color, capsize=3
        )
        if log_log:
            positive_y_limits.extend((y[keep] + widths[keep]).tolist())
            positive_y_limits.extend(
                np.where(crosses[keep], y[keep], y[keep] - widths[keep]).tolist()
            )
        if crosses.any():
            axis.scatter(
                x[crosses],
                y[crosses],
                marker="v",
                facecolors="white",
                edgecolors=color,
                s=45,
                zorder=4,
            )
            crossing_count += int(crosses.sum())
        for row in individual:
            if row["error_count"] != k or (log_log and row["difference"] <= 0):
                continue
            axis.scatter(
                row[x_field],
                row["difference"],
                marker="x",
                color=color,
                alpha=0.3,
                s=16,
            )
            if log_log:
                positive_y_limits.append(row["difference"])
    if individual:
        axis.scatter([], [], marker="x", color="gray", label="Individual N")
        if log_log:
            omitted = sum(row["difference"] <= 0 for row in individual)
            if omitted:
                print(
                    f"Log-log {mode}: omitted {omitted} nonpositive individual-N markers; averages retain all N",
                    flush=True,
                )
    if log_log:
        print(
            f"Log-log {mode}: {crossing_count} positive mean point(s) have a 95% interval reaching zero; lower whiskers omitted",
            flush=True,
        )
    else:
        axis.axhline(0, color="black", linewidth=0.7)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(alpha=0.22, which="both")
    if len({row[x_field] for row in rows}) <= 16:
        axis.set_xticks(sorted({row[x_field] for row in rows}))
        axis.xaxis.set_major_formatter(ScalarFormatter())
        if log_log:
            axis.tick_params(axis="x", which="minor", labelbottom=False)
    axis.set_xlabel(
        r"Work-register bits $L=\lceil\log_2N\rceil$"
        if x_axis == "L"
        else r"Phase-estimation bits $t$"
    )
    axis.set_ylabel(r"Gap $G_k=P_{\rm std}^{[k]}-P_{\rm Kit}^{[k]}$")
    if log_log:
        # Some Matplotlib versions mix transformed and physical errorbar
        # bounds on log axes. Compute the display range in physical units.
        def bounds(values):
            low, high = min(values), max(values)
            padding = max(0.04 * math.log10(high / low), 0.01)
            return low / 10**padding, high * 10**padding

        axis.set_xlim(*bounds([row[x_field] for row in rows]))
        axis.set_ylim(*bounds(positive_y_limits))
    axis.set_ylim(args.difference_y_min, args.difference_y_max)
    precision, description = _experiment_description(result, args, mode)
    cutoff = f"; L >= {args.min_L}" if args.min_L is not None else ""
    fig.suptitle(
        f"Exact-k recovery gap{' (log-log)' if log_log else ''}; {precision}{cutoff}\n{description}",
        fontsize=11,
        y=0.99,
    )
    fig.legend(
        *axis.get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.045 if log_log else 0),
        ncol=min(5, len(counts) + bool(individual)),
        frameon=False,
    )
    if log_log:
        note = "Nonpositive means omitted; signed data retained in CSV."
        if crossing_count:
            note += "  Hollow triangles: 95% CI reaches zero; lower whisker omitted."
        fig.text(0.5, 0.008, note, ha="center", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.13 if log_log else 0.08, 1, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def rescaled_gap_row(row):
    """Rescale a signed paired gap and its uncertainty using the actual t.

    For k=1, t*G equals the full first-order cumulative loss difference.
    For k>1, it is a diagnostic rescaling, not a sum of single-bit losses.
    """
    result = dict(row)
    t, L = row["num_phase_bits"], row["L"]
    for field, factor in (("rescaled_gap", t), ("rescaled_gap_over_L", t / L)):
        value = factor * row["difference"]
        error = factor * row["difference_standard_error"]
        result[field] = value
        result[field + "_standard_error"] = error
        result[field + "_ci95_low"] = value - 1.96 * error
        result[field + "_ci95_high"] = value + 1.96 * error
    return result


def plot_result(result, args, x_axis, mode, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    import numpy as np

    rows = [
        row
        for row in _selected_rows(result, args, args.average_n_within_L)
        if row["postprocess"] == mode
    ]
    individual = (
        [
            row
            for row in _selected_rows(result, args, False)
            if row["postprocess"] == mode
        ]
        if args.show_individual_n
        else []
    )
    if args.quantity == "gap":
        return plot_gap(result, args, x_axis, mode, output, rows, individual)
    scaling = args.quantity == "scaling"
    if scaling:
        rows = [rescaled_gap_row(row) for row in rows]
        individual = [rescaled_gap_row(row) for row in individual]
    if x_axis == "errors":
        grouping = "L" if args.average_n_within_L else "N"
        group_values = sorted({row[grouping] for row in rows})
        x_field = "error_count"
    else:
        grouping = "error_count"
        x_field = "num_phase_bits" if x_axis == "t" else "L"
        group_values = sorted({row[grouping] for row in rows})
    fig, (upper, lower) = plt.subplots(
        2, 1, figsize=(11, 8.5), sharex=True, gridspec_kw={"height_ratios": [1.1, 1]}
    )
    palette = plt.get_cmap("tab10" if len(group_values) <= 10 else "tab20")
    legend = []
    for index, group in enumerate(group_values):
        selected = sorted(
            (row for row in rows if row[grouping] == group),
            key=lambda row: row[x_field],
        )
        color = palette(index)
        x = np.array([row[x_field] for row in selected])
        label = f"k = {group}" if grouping == "error_count" else f"{grouping} = {group}"
        legend.append(Line2D([], [], color=color, marker="o", label=label))
        upper_metrics = (
            (("rescaled_gap", "-"),)
            if scaling
            else tuple(
                (
                    algorithm
                    + ("_loss" if args.quantity == "loss" else "_success_probability"),
                    style,
                )
                for algorithm, style in (("standard", "-"), ("kitaev", "--"))
            )
        )
        for metric, style in upper_metrics:
            upper.errorbar(
                x,
                [row[metric] for row in selected],
                yerr=[1.96 * row[metric + "_standard_error"] for row in selected],
                color=color,
                linestyle=style,
                marker="o",
                markersize=3.5,
                capsize=2,
                linewidth=1.5,
            )
        lower_metric = "rescaled_gap_over_L" if scaling else "difference"
        lower.errorbar(
            x,
            [row[lower_metric] for row in selected],
            yerr=[1.96 * row[lower_metric + "_standard_error"] for row in selected],
            color=color,
            marker="o",
            markersize=3.5,
            capsize=2,
            linewidth=1.5,
        )
        for row in individual:
            if row[grouping] != group:
                continue
            for metric, style in upper_metrics:
                marker = "x" if scaling or style == "--" else "."
                upper.scatter(
                    row[x_field],
                    row[metric],
                    color=color,
                    marker=marker,
                    alpha=0.3,
                    s=12,
                )
            lower.scatter(
                row[x_field],
                row[lower_metric],
                color=color,
                marker="x",
                alpha=0.3,
                s=14,
            )
    if scaling:
        upper.set_ylabel(r"Rescaled gap $D_{k,L}=t\,G_k(L)$")
        lower.set_ylabel(r"Normalized rescaled gap $D_{k,L}/L$")
    else:
        upper.set_ylabel(
            r"Recovery loss $P_A^{[0]}-P_A^{[k]}$"
            if args.quantity == "loss"
            else r"Exact-order recovery probability $P_A^{[k]}$"
        )
        lower.set_ylabel(r"Gap $P_{\rm std}^{[k]}-P_{\rm Kit}^{[k]}$")
    labels = {
        "errors": "Injected measurement bit flips k",
        "L": r"Work-register bits $L=\lceil\log_2N\rceil$",
        "t": (
            r"Phase-estimation bits $t=2L+1$"
            if result["config"]["bits"] is None
            else r"Phase-estimation bits $t$"
        ),
    }
    lower.set_xlabel(labels[x_axis])
    for axis in (upper, lower):
        axis.grid(alpha=0.22)
        axis.axhline(0, color="black", linewidth=0.65, alpha=0.5)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    if x_axis == "t":
        lower.set_xticks(sorted({row["num_phase_bits"] for row in rows}))
    upper.set_ylim(args.upper_y_min, args.upper_y_max)
    lower.set_ylim(args.difference_y_min, args.difference_y_max)
    cfg = result["config"]
    precision, description = _experiment_description(result, args, mode)
    header = (
        r"Fixed-error-count scaling: $D_{k,L}=t(P_{\rm std}^{[k]}-P_{\rm Kit}^{[k]})$"
        if scaling
        else "Exactly k measurement readout flips"
    )
    fig.suptitle(
        f"{header}; {precision}\n{description}",
        fontsize=11.5,
        y=0.99,
    )
    if not scaling:
        legend.extend(
            [
                Line2D(
                    [], [], color="black", linestyle="-", label="Standard (upper panel)"
                ),
                Line2D(
                    [], [], color="black", linestyle="--", label="Kitaev (upper panel)"
                ),
            ]
        )
    if individual:
        legend.append(
            Line2D(
                [], [], color="gray", marker="x", linestyle="none", label="Individual N"
            )
        )
    columns = min(4, len(legend))
    footer_height = 0.035 if scaling else 0
    legend_height = 0.035 * math.ceil(len(legend) / columns) + 0.035 + footer_height
    fig.legend(
        handles=legend,
        loc="lower center",
        bbox_to_anchor=(0.5, footer_height),
        ncol=columns,
        fontsize=9,
        frameon=False,
    )
    if scaling:
        footer = (
            r"With $t=2L+1$: $D_{k,L}=o(L)$ iff $G_k(L)\to0$. Finite sizes provide evidence, not a limit proof."
            if cfg["bits"] is None
            else r"Fixed $t$: $D_{k,L}=o(L)$ alone does not imply $G_k(L)\to0$; examine $D_{k,L}/t$."
        )
        fig.text(0.5, 0.008, footer, ha="center", fontsize=9)
    fig.tight_layout(rect=(0, legend_height, 1, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value) if isinstance(value, list) else value
                    for key, value in row.items()
                }
            )


def main(argv=None):
    parser = build_argument_parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(argv)
    started = time.monotonic()
    try:
        if args.quantity == "scaling" and args.x_axis not in ("L", "t"):
            raise ValueError("--quantity scaling requires --x-axis L or t")
        if args.quantity == "gap" and args.x_axis not in ("L", "t"):
            raise ValueError("--quantity gap requires --x-axis L or t")
        if args.log_log and args.quantity != "gap":
            raise ValueError("--log-log requires --quantity gap with --x-axis L or t")
        if args.min_L is not None and args.min_L < 1:
            raise ValueError("--min-L must be an integer >= 1 (inclusive cutoff)")
        for prefix in ("upper", "difference"):
            low, high = (
                getattr(args, prefix + "_y_min"),
                getattr(args, prefix + "_y_max"),
            )
            if any(
                value is not None and not math.isfinite(value) for value in (low, high)
            ):
                raise ValueError("axis bounds must be finite")
            if low is not None and high is not None and low >= high:
                raise ValueError("axis minimum must be less than maximum")
        if args.log_log and any(
            value is not None and value <= 0
            for value in (args.difference_y_min, args.difference_y_max)
        ):
            raise ValueError("gap-axis bounds must be strictly positive with --log-log")
        if args.show_individual_n and not args.average_n_within_L:
            raise ValueError("--show-individual-n requires --average-n-within-L")
        if args.load_data:
            simulation_options = {
                "--base-mode",
                "--trials",
                "--trials-per-number",
                "--trials-per-base",
                "--order-filter",
                "--bits",
                "--ekera-frequency-bound",
                "--ekera-smoothness-multiplier",
                "--ekera-order-bit-bound",
                "--ekera-cutoff-exponent",
                "--standard-backend",
                "--kitaev-backend",
                "--batch-size",
                "--seed",
            }
            conflicting = simulation_options.intersection(
                token.split("=", 1)[0] for token in argv
            )
            if conflicting:
                raise ValueError(
                    "--load-data reuses stored simulation settings; omit "
                    + ", ".join(sorted(conflicting))
                )
            result = json.loads(args.load_data.read_text(encoding="utf-8"))
            if result.get("schema_version") != 1:
                raise ValueError("unsupported saved error-count data schema")
            if args.postprocess and set(args.postprocess) - set(
                result["config"]["postprocess_modes"]
            ):
                raise ValueError("requested postprocessor is absent from saved data")
        else:
            if args.base_mode == "all" and args.trials is not None:
                raise ValueError("use --trials-per-base with --base-mode all")
            if args.base_mode == "random" and args.trials_per_base is not None:
                raise ValueError("use --trials with --base-mode random")
            numbers_path = args.numbers_file or DEFAULT_NUMBERS_FILE
            numbers = (
                tuple(args.numbers) if args.numbers else load_numbers_file(numbers_path)
            )
            if args.work_bits is not None:
                present = {(N - 1).bit_length() for N in numbers}
                if set(args.work_bits) - present:
                    raise ValueError(
                        "requested work-bit values are absent from the input"
                    )
                numbers = tuple(
                    N for N in numbers if (N - 1).bit_length() in args.work_bits
                )
            if args.min_L is not None:
                numbers = tuple(
                    N for N in numbers if (N - 1).bit_length() >= args.min_L
                )
            if not numbers:
                raise ValueError(
                    "no numbers match the work-bit selection and --min-L cutoff"
                )
            modes = tuple(args.postprocess or ["one_shot"])
            if args.ekera_cutoff_exponent != 0.5 and "ekera" not in modes:
                raise ValueError("custom Ekerå cutoff requires --postprocess ekera")
            trials = (
                (args.trials if args.trials is not None else 10000)
                if args.base_mode == "random"
                else (args.trials_per_base if args.trials_per_base is not None else 100)
            )
            config = ErrorCountConfig(
                numbers,
                tuple(args.error_counts if args.error_counts is not None else range(7)),
                base_mode=args.base_mode,
                trials=trials,
                seed=args.seed,
                batch_size=args.batch_size,
                order_filter=args.order_filter,
                postprocess_modes=modes,
                bits=args.bits,
                ekera_config=EkeraPostprocessingConfig(
                    args.ekera_frequency_bound,
                    args.ekera_smoothness_multiplier,
                    args.ekera_order_bit_bound,
                    args.ekera_cutoff_exponent,
                ),
            )
            if not args.average_n_within_L and args.x_axis in ("L", "t", "both"):
                if len({(N - 1).bit_length() for N in numbers}) != len(numbers):
                    raise ValueError(
                        "L plots with multiple N per L require --average-n-within-L"
                    )
            if (
                args.x_axis == "t"
                and args.bits is not None
                and len({(N - 1).bit_length() for N in numbers}) > 1
            ):
                raise ValueError(
                    "--x-axis t requires distinct phase-bit counts across L; omit --bits to use t=2L+1, or plot against L"
                )
            print(
                f"Sampling {len(numbers)} N values, k={list(config.error_counts)}, "
                f"{trials:,} paired trials per {'N' if config.base_mode == 'random' else 'base'} per k.",
                flush=True,
            )
            last_print = time.monotonic()

            def progress(N, done, total):
                nonlocal last_print
                now = time.monotonic()
                if done == total or now - last_print >= 20:
                    print(
                        f"N={N}: {done:,}/{total:,} paired trials at every k; "
                        f"elapsed {now - started:.1f}s",
                        flush=True,
                    )
                    last_print = now

            result = run_error_count_sweep(config, progress)
            print(
                f"Simulation elapsed: {result['metadata']['elapsed_seconds']:.2f}s",
                flush=True,
            )
            result["metadata"]["numbers_file"] = (
                str(numbers_path.resolve()) if not args.numbers else None
            )
            if not args.numbers:
                result["metadata"]["numbers_file_sha256"] = hashlib.sha256(
                    numbers_path.read_bytes()
                ).hexdigest()
        _selected_rows(result, args, args.average_n_within_L)
        fingerprint = hashlib.sha256(
            json.dumps(result["config"], sort_keys=True).encode()
        ).hexdigest()[:12]
        stem = f"fixed_error_count_n{len(result['config']['numbers'])}_{result['config']['base_mode']}_{fingerprint}"
        if args.output_prefix:
            figure_prefix = data_prefix = args.output_prefix
        else:
            # A replot receives a separate suffix so changing a view preserves
            # the original figures and always leaves the saved dataset intact.
            if args.load_data:
                view = {
                    key: getattr(args, key)
                    for key in (
                        "work_bits",
                        "min_L",
                        "log_log",
                        "error_counts",
                        "quantity",
                        "average_n_within_L",
                        "show_individual_n",
                        "postprocess",
                        "upper_y_min",
                        "upper_y_max",
                        "difference_y_min",
                        "difference_y_max",
                    )
                }
                stem += (
                    "_view_"
                    + hashlib.sha256(
                        json.dumps(view, sort_keys=True).encode()
                    ).hexdigest()[:8]
                )
            figure_prefix = DIRECTORY / "figures" / stem
            data_prefix = DIRECTORY / "data" / stem
        if not args.load_data:
            data_path = Path(str(data_prefix) + ".json")
            input_file = result["metadata"].get("numbers_file")
            if input_file and data_path.resolve() == Path(input_file).resolve():
                raise ValueError("output must not overwrite the input numbers file")
            data_path.parent.mkdir(parents=True, exist_ok=True)
            data_path.write_text(
                json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            save_csv(Path(str(data_prefix) + "_by_number.csv"), result["number_rows"])
            save_csv(Path(str(data_prefix) + "_by_L.csv"), result["rows"])
            print(f"Saved data: {data_path}", flush=True)
        axes = ("errors", "L") if args.x_axis == "both" else (args.x_axis,)
        for mode in result["config"]["postprocess_modes"]:
            if args.postprocess is not None and mode not in args.postprocess:
                continue
            for x_axis in axes:
                quantity_token = args.quantity + ("_loglog" if args.log_log else "")
                output = Path(
                    str(figure_prefix) + f"_{mode}_vs_{x_axis}_{quantity_token}.png"
                )
                if args.quantity == "gap":
                    for suffix, grouped in (
                        ("", args.average_n_within_L),
                        ("_by_number", False),
                    ):
                        rows = [
                            gap_plot_row(row, args.log_log)
                            for row in _selected_rows(result, args, grouped)
                            if row["postprocess"] == mode
                        ]
                        path = Path(
                            str(data_prefix)
                            + f"_{mode}_vs_{x_axis}_{quantity_token}{suffix}.csv"
                        )
                        save_csv(path, rows)
                        print(f"Saved gap data: {path}", flush=True)
                if args.quantity == "scaling":
                    for suffix, grouped in (
                        ("", args.average_n_within_L),
                        ("_by_number", False),
                    ):
                        rows = [
                            rescaled_gap_row(row)
                            for row in _selected_rows(result, args, grouped)
                            if row["postprocess"] == mode
                        ]
                        path = Path(
                            str(data_prefix)
                            + f"_{mode}_vs_{x_axis}_scaling{suffix}.csv"
                        )
                        save_csv(path, rows)
                        print(f"Saved scaling data: {path}", flush=True)
                plot_result(result, args, x_axis, mode, output)
                print(f"Saved plot: {output}", flush=True)
        print(
            f"Total elapsed: {time.monotonic() - started:.2f}s "
            "(including saving and plotting)",
            flush=True,
        )
    except (ValueError, TypeError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
