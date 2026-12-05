"""Plot Q over configured N at t=2 ceil(log2 N)+1, sampling fresh coprime bases."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from graphs.control_error.cli import DIRECTORY, save_csv  # noqa: E402
from graphs.control_error.number_sweep import (  # noqa: E402
    NumberSweepConfig,
    load_numbers,
    run_number_sweep,
)
from graphs.control_error.order_oracle import ORDER_FILTERS  # noqa: E402
from graphs.control_error.pauli_series import (  # noqa: E402
    pauli_choices,
    pauli_token,
    run_pauli_series,
    split_pauli_results,
)
from shor_common.classical_post import EkeraPostprocessingConfig  # noqa: E402


DEFAULT_NUMBERS_FILE = REPO_ROOT / "graphs/config/control_error_numbers.json"


def build_argument_parser():
    parser = argparse.ArgumentParser(
        description="Monte Carlo Q versus N or t=2 ceil(log2 N)+1; fresh uniform coprime base per trial and independent error sites."
    )
    parser.add_argument("--numbers-file", type=Path, default=DEFAULT_NUMBERS_FILE)
    parser.add_argument(
        "--pauli",
        nargs="+",
        type=str.upper,
        choices=("X", "Z"),
        default="X",
        help="Separate single-error loss ratios for X, Z, or both",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=10_000,
        help="Total paired trials per N, not per base",
    )
    parser.add_argument(
        "--order-filter",
        choices=ORDER_FILTERS,
        default="all",
        help="Restrict uniform base draws to non-power-of-two orders",
    )
    parser.add_argument(
        "--kitaev-model",
        nargs="+",
        choices=("expanded", "compiled"),
        default=("expanded", "compiled"),
    )
    parser.add_argument(
        "--postprocess", choices=("one_shot", "rescue", "ekera"), default="one_shot"
    )
    parser.add_argument("--ekera-frequency-bound", type=int, default=10, metavar="B")
    parser.add_argument(
        "--ekera-smoothness-multiplier", type=float, default=10.0, metavar="C"
    )
    parser.add_argument("--ekera-order-bit-bound", type=int, default=None, metavar="M")
    parser.add_argument(
        "--seed", type=int, default=None, help="Optional seed; omitted by default"
    )
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--zero-slope-tolerance", type=float, default=1e-10)
    parser.add_argument(
        "--x-axis",
        choices=("t", "N"),
        default="t",
        help="N uses a logarithmic horizontal axis",
    )
    parser.add_argument("--reference-c", type=float, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--data-output", type=Path, default=None)
    parser.add_argument("--base-data-output", type=Path, default=None)
    parser.add_argument("--site-data-output", type=Path, default=None)
    parser.add_argument("--metadata-output", type=Path, default=None)
    return parser


def config_from_args(args):
    return NumberSweepConfig(
        load_numbers(args.numbers_file),
        trials=args.trials,
        kitaev_models=tuple(args.kitaev_model),
        postprocess_mode=args.postprocess,
        ekera_config=EkeraPostprocessingConfig(
            args.ekera_frequency_bound,
            args.ekera_smoothness_multiplier,
            args.ekera_order_bit_bound,
        ),
        seed=args.seed,
        batch_size=args.batch_size,
        zero_slope_tolerance=args.zero_slope_tolerance,
        pauli=pauli_choices(args.pauli)[0],
        order_filter=args.order_filter,
    )


def output_paths(args, config):
    digest = hashlib.sha256(json.dumps(config.numbers).encode()).hexdigest()[:12]
    stem = f"average_loss_ratio_vs_number_n{len(config.numbers)}_{digest}_{'_'.join(config.kitaev_models)}_trials{config.trials}_{config.postprocess_mode}"
    if pauli_token(args) != "X":
        stem += "_pauli_" + pauli_token(args)
    if config.postprocess_mode == "ekera":
        ekera = config.ekera_config
        stem += f"_B{ekera.frequency_search_bound}_c{ekera.smoothness_multiplier:g}"
        if ekera.order_bit_bound is not None:
            stem += f"_m{ekera.order_bit_bound}"
    seed = "random" if config.seed is None else str(config.seed)
    stem += f"_seed{seed}_batch{config.batch_size}_x{args.x_axis}"
    if config.zero_slope_tolerance != 1e-10:
        stem += f"_tol{config.zero_slope_tolerance:g}"
    if args.reference_c is not None:
        stem += f"_ref{args.reference_c:g}"
    if config.order_filter == "non-power-of-two":
        stem += "_orders_non_power_of_two"
    figure = args.output or DIRECTORY / "figures" / f"{stem}.png"
    data = args.data_output or DIRECTORY / "data" / f"{stem}.csv"
    bases = args.base_data_output or data.with_name(data.stem + "_bases.csv")
    sites = args.site_data_output or data.with_name(data.stem + "_sites.csv")
    metadata = args.metadata_output or data.with_suffix(".json")
    paths = (figure, data, bases, sites, metadata)
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError(
            "figure, data, base counts, site counts and metadata paths must be different"
        )
    return paths


def plot_number_sweep(result, output, x_axis="t", reference_c=None):
    from graphs.control_error.diagnostic_plotting import RATIO_COLORS

    parts = split_pauli_results(result)
    if len(parts) > 1:
        from graphs.control_error.diagnostic_plotting import plot_q_series

        return plot_q_series(parts, output, reference_c, x_axis=x_axis)
    from graphs.control_error.plotting import POSTPROCESS_LABELS, plt

    figure, axis = plt.subplots(figsize=(10, 6), layout="constrained")
    colors = {
        model: RATIO_COLORS[result.config.pauli] for model in ("expanded", "compiled")
    }
    markers = {"expanded": "s", "compiled": "o"}
    undefined, unbounded = [], []
    interval_label = False
    for model in result.config.kitaev_models:
        rows = [row for row in result.rows if row["kitaev_model"] == model]
        x = [row["num_phase_bits"] if x_axis == "t" else row["N"] for row in rows]
        axis.plot(
            x,
            [float("nan") if row["q"] is None else row["q"] for row in rows],
            linestyle="none",
            marker=markers[model],
            color=colors[model],
            label=model.capitalize(),
        )
        bounded = [
            (value, row)
            for value, row in zip(x, rows, strict=True)
            if row["q_ci_bounded"]
        ]
        if bounded:
            axis.errorbar(
                [value for value, row in bounded],
                [row["q"] for value, row in bounded],
                yerr=[
                    [max(0.0, row["q"] - row["q_ci95_low"]) for value, row in bounded],
                    [max(0.0, row["q_ci95_high"] - row["q"]) for value, row in bounded],
                ],
                fmt="none",
                color=colors[model],
                capsize=3,
                label="Pointwise approximate 95% CI" if not interval_label else None,
            )
            interval_label = True
        undefined += [f"{model}: N={row['N']}" for row in rows if not row["q_defined"]]
        unbounded += [
            f"{model}: N={row['N']}"
            for row in rows
            if row["q_defined"] and not row["q_ci_bounded"]
        ]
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
        ticks = result.config.numbers
    else:
        axis.set_xlabel(r"Control bits $t=2\lceil\log_2 N\rceil+1$")
        ticks = sorted({row["num_phase_bits"] for row in result.rows})
    if len(ticks) <= 15:
        axis.set_xticks(ticks, labels=list(map(str, ticks)))
    axis.set_ylabel(r"Average loss ratio $Q=\mu_{\rm std}/\mu_{\rm Kit}$")
    axis.grid(alpha=0.2)
    axis.legend(loc="best")
    annotations = []
    if undefined:
        annotations.append("Undefined Q: " + "; ".join(undefined))
    if unbounded:
        annotations.append("Unbounded CI: " + "; ".join(unbounded))
    if annotations:
        axis.text(
            0.02,
            0.98,
            "\n".join(annotations),
            transform=axis.transAxes,
            va="top",
            fontsize=8,
            wrap=True,
        )
    postprocess = POSTPROCESS_LABELS[result.config.postprocess_mode]
    if result.config.postprocess_mode == "ekera":
        ekera = result.config.ekera_config
        postprocess += (
            f" (B={ekera.frequency_search_bound}, c={ekera.smoothness_multiplier:g})"
        )
    figure.suptitle(
        f"Average single-{result.config.pauli} recovery-loss ratio across N\n"
        f"{result.config.trials:,} random-base trials per N | {postprocess}\n"
        + (
            r"Slope ratio: expanded $=Q$; compiled $=(t+1)Q$"
            if result.config.pauli == "X"
            else r"Slope ratio: expanded $=Q$; compiled $=\frac{t(t+5)}{2(3t-1)}Q$"
        )
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)


def main():
    start = time.perf_counter()
    parser = build_argument_parser()
    args = parser.parse_args()
    try:
        config = config_from_args(args)
        if args.reference_c is not None and (
            not math.isfinite(args.reference_c) or args.reference_c <= 0
        ):
            raise ValueError("--reference-c must be finite and positive")
        paths = output_paths(args, config)
    except (OSError, ValueError, TypeError, OverflowError) as error:
        parser.error(str(error))
    print(
        f"N={','.join(map(str, config.numbers))}; models={','.join(config.kitaev_models)}; Pauli={' '.join(pauli_choices(args.pauli))}; trials per N per Pauli={config.trials}; order filter={config.order_filter}; postprocess={config.postprocess_mode}",
        flush=True,
    )
    print(
        "Fresh uniform coprime base per trial; standard and all Kitaev locations sampled independently. t=2*ceil(log2(N))+1.",
        flush=True,
    )
    last_progress = time.perf_counter()

    def progress(completed, total, N, t):
        nonlocal last_progress
        now = time.perf_counter()
        if now - last_progress >= 5 or completed == total:
            print(f"Progress: {completed}/{total}; N={N}, t={t}", flush=True)
            last_progress = now

    result = run_pauli_series(config, args.pauli, run_number_sweep, progress=progress)
    figure, data, bases, sites, metadata = paths
    plot_number_sweep(result, figure, args.x_axis, args.reference_c)
    for path, rows in (
        (data, result.rows),
        (bases, result.base_rows),
        (sites, result.site_rows),
    ):
        save_csv(path, rows)
    result.metadata.update(
        numbers_file=str(args.numbers_file.resolve()),
        x_axis=args.x_axis,
        reference_c=args.reference_c,
        figure_path=str(figure.resolve()),
        data_path=str(data.resolve()),
        base_data_path=str(bases.resolve()),
        site_data_path=str(sites.resolve()),
        time_taken_seconds=time.perf_counter() - start,
    )
    metadata.parent.mkdir(parents=True, exist_ok=True)
    metadata.write_text(
        json.dumps(result.metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for row in result.rows:
        q = "undefined" if row["q"] is None else f"{row['q']:.8g}"
        interval = (
            f"[{row['q_ci95_low']:.6g}, {row['q_ci95_high']:.6g}]"
            if row["q_ci_bounded"]
            else "undefined/unbounded"
        )
        print(
            f"N={row['N']}, L={row['L']}, t={row['num_phase_bits']}, {row['pauli']}, {row['kitaev_model']}: Q={q}; approximate 95% CI={interval}; sampled bases={row['sampled_distinct_bases']}/{row['eligible_base_count']}"
        )
    for label, path in zip(
        ("figure", "data", "base_counts", "site_counts", "metadata"), paths, strict=True
    ):
        print(f"{label}: {path.resolve()}")
    print(f"time_taken_seconds: {result.metadata['time_taken_seconds']:.3f}")


if __name__ == "__main__":
    main()
