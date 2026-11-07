"""Plot standard/compiled Kitaev average X- or Z-error loss ratios per site."""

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

from graphs.control_error.base_averaging import (  # noqa: E402
    base_filename_token,
    base_title,
    coprime_bases,
)
from graphs.control_error.average_loss_ratio import run_average_loss_ratio_sweep  # noqa: E402
from graphs.control_error.average_loss_sampling import AverageLossSamplingConfig  # noqa: E402
from graphs.control_error.cli import DIRECTORY, save_csv  # noqa: E402
from graphs.control_error.common import (  # noqa: E402
    DEFAULT_MAX_AMPLITUDES,
    DEFAULT_MAX_EXACT_OUTCOMES,
)
from graphs.control_error.probability_sweep import noise_model_version  # noqa: E402
from graphs.control_error.pauli_series import (  # noqa: E402
    pauli_choices,
    pauli_token,
    run_pauli_series,
    split_pauli_results,
)
from graphs.control_error.slope_cli import (  # noqa: E402
    config_from_args as exact_config_from_args,
    phase_bits_from_args,
)
from shor_common.classical_post import EkeraPostprocessingConfig  # noqa: E402


def build_argument_parser():
    parser = argparse.ArgumentParser(
        description="Plot Q(t), the standard/compiled Kitaev mean loss per candidate X or Z site ratio, using exact probabilities or sequential Monte Carlo."
    )
    parser.add_argument("N", type=int)
    parser.add_argument("--a", type=int, default=None)
    parser.add_argument("--base-mode", choices=("fixed", "all"), default="fixed")
    parser.add_argument("--min-bits", type=int, default=None)
    parser.add_argument("--max-bits", type=int, default=None)
    parser.add_argument("--bits-step", type=int, default=None)
    parser.add_argument("--bits-values", type=int, nargs="+", default=None)
    parser.add_argument("--method", choices=("exact", "monte-carlo"), default="exact")
    parser.add_argument(
        "--pauli",
        nargs="+",
        type=str.upper,
        choices=("X", "Z"),
        default="X",
        help="Single-error loss ratios for X, Z, or both",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=None,
        help="Samples per base, shared within each order group (Monte Carlo default: 10000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional Monte Carlo seed; omitted by default",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Monte Carlo trajectories per batch (default: 1024)",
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
        "--max-statevector-amplitudes", type=int, default=DEFAULT_MAX_AMPLITUDES
    )
    parser.add_argument(
        "--max-exact-outcomes", type=int, default=DEFAULT_MAX_EXACT_OUTCOMES
    )
    parser.add_argument(
        "--reference-c",
        type=float,
        default=None,
        help="Optional positive horizontal reference; not a proven asymptotic bound",
    )
    parser.add_argument(
        "--zero-slope-tolerance",
        type=float,
        default=1e-10,
        help="Mask Q when the absolute Kitaev total loss rate is at most this value",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--data-output", type=Path, default=None)
    parser.add_argument("--base-data-output", type=Path, default=None)
    parser.add_argument("--site-data-output", type=Path, default=None)
    parser.add_argument("--metadata-output", type=Path, default=None)
    # Reuse the slope tool's validated bit ranges/base/postprocessing settings.
    parser.set_defaults(
        kitaev_model=("compiled",),
        cases=(1, 2, 3),
        region="all",
    )
    return parser


def config_from_args(args):
    if args.method == "exact":
        if any(
            value is not None for value in (args.trials, args.seed, args.batch_size)
        ):
            raise ValueError(
                "--trials, --seed and --batch-size require --method monte-carlo"
            )
        return exact_config_from_args(args)
    return AverageLossSamplingConfig(
        args.N,
        args.a,
        phase_bits_from_args(args),
        base_mode=args.base_mode,
        postprocess_mode=args.postprocess,
        ekera_config=EkeraPostprocessingConfig(
            args.ekera_frequency_bound,
            args.ekera_smoothness_multiplier,
            args.ekera_order_bit_bound,
        ),
        trials=10_000 if args.trials is None else args.trials,
        seed=args.seed,
        batch_size=1024 if args.batch_size is None else args.batch_size,
        zero_slope_tolerance=args.zero_slope_tolerance,
        pauli=pauli_choices(args.pauli)[0],
    )


def output_paths(args, config):
    token = "-".join(map(str, config.t_values))
    if len(token) > 65:
        token = (
            f"{config.t_values[0]}_{config.t_values[-1]}_n{len(config.t_values)}_"
            + hashlib.sha256(token.encode()).hexdigest()[:12]
        )
    stem = f"average_loss_ratio_N{config.N}_{base_filename_token(config)}_t{token}_{pauli_token(args)}_compiled_{config.postprocess_mode}"
    if config.postprocess_mode == "ekera":
        ekera = config.ekera_config
        stem += f"_B{ekera.frequency_search_bound}_c{ekera.smoothness_multiplier:g}"
        if ekera.order_bit_bound is not None:
            stem += f"_m{ekera.order_bit_bound}"
    if getattr(config, "method", "exact") == "monte-carlo":
        seed_token = "random" if config.seed is None else str(config.seed)
        stem += f"_monte_carlo_trials{config.trials}_seed{seed_token}_batch{config.batch_size}"
    if args.reference_c is not None:
        stem += f"_ref{args.reference_c:g}"
    if config.zero_slope_tolerance != 1e-10:
        stem += f"_tol{config.zero_slope_tolerance:g}"
    stem += f"_modelv{noise_model_version('compiled')}"
    figure = args.output or DIRECTORY / "figures" / f"{stem}.png"
    data = args.data_output or DIRECTORY / "data" / f"{stem}.csv"
    by_base = args.base_data_output or data.with_name(data.stem + "_by_base.csv")
    sites = args.site_data_output or data.with_name(data.stem + "_sites.csv")
    metadata = args.metadata_output or data.with_suffix(".json")
    paths = (figure, data, by_base, sites, metadata)
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError(
            "figure, data, per-base data, site data, and metadata paths must be different"
        )
    return paths


def plot_average_loss_ratio(result, output, reference_c=None):
    from graphs.control_error.diagnostic_plotting import RATIO_COLORS

    parts = split_pauli_results(result)
    if len(parts) > 1:
        from graphs.control_error.diagnostic_plotting import plot_q_series

        return plot_q_series(parts, output, reference_c)
    import numpy as np

    from graphs.control_error.plotting import POSTPROCESS_LABELS, plt

    figure, axis = plt.subplots(figsize=(9, 5.5), layout="constrained")
    rows = result.rows
    axis.plot(
        [row["num_phase_bits"] for row in rows],
        [float("nan") if row["q"] is None else row["q"] for row in rows],
        color=RATIO_COLORS[result.config.pauli],
        marker="o",
        label=r"$Q(t)$",
    )
    monte_carlo = result.metadata["method"] == "monte-carlo"
    if monte_carlo:
        bounded = [row for row in rows if row["q_ci_bounded"]]
        if bounded:
            axis.errorbar(
                [row["num_phase_bits"] for row in bounded],
                [row["q"] for row in bounded],
                yerr=np.array(
                    [
                        [max(0.0, row["q"] - row["q_ci95_low"]) for row in bounded],
                        [max(0.0, row["q_ci95_high"] - row["q"]) for row in bounded],
                    ]
                ),
                fmt="none",
                ecolor=RATIO_COLORS[result.config.pauli],
                capsize=3,
                label="Pointwise approximate 95% CI (Fieller)",
            )
        unbounded = [
            str(row["num_phase_bits"])
            for row in rows
            if row["q_defined"] and not row["q_ci_bounded"]
        ]
        if unbounded:
            axis.text(
                0.02,
                0.90,
                "Unbounded confidence interval: t=" + ",".join(unbounded),
                transform=axis.transAxes,
                va="top",
                fontsize=9,
            )
    axis.axhline(0, color="black", linewidth=0.7, alpha=0.4)
    if reference_c is not None:
        axis.axhline(
            reference_c,
            color="gray",
            linestyle=":",
            label=f"Reference c={reference_c:g}",
        )
    undefined = [str(row["num_phase_bits"]) for row in rows if not row["q_defined"]]
    if undefined:
        axis.text(
            0.02,
            0.98,
            "Undefined Q (no candidate sites or zero Kitaev loss): t="
            + ",".join(undefined),
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=9,
        )
    axis.set_xlabel("Phase bits t / Kitaev rounds")
    axis.set_ylabel(
        r"Average loss ratio $Q(t)=\dfrac{L_{\rm std}/(t^2-1)}{L_{\rm Kit}/(t-1)}$"
        if result.config.pauli == "X"
        else r"Average loss ratio $Q(t)=\dfrac{L_{\rm std}/[t(t+5)/2]}{L_{\rm Kit}/(3t-1)}$"
    )
    if len(result.config.t_values) <= 20:
        axis.set_xticks(result.config.t_values)
    axis.grid(alpha=0.2)
    axis.legend(loc="best")
    config = result.config
    postprocess = POSTPROCESS_LABELS[config.postprocess_mode]
    if config.postprocess_mode == "ekera":
        postprocess += f" (B={config.ekera_config.frequency_search_bound}, c={config.ekera_config.smoothness_multiplier:g})"
    method = f"Monte Carlo ({config.trials:,} trials/base)" if monte_carlo else "exact"
    figure.suptitle(
        f"Standard / compiled Kitaev: {method} average {config.pauli}-error loss ratio\n"
        f"N={config.N}, {base_title(config, result.metadata)} | {postprocess}\n"
        + (
            r"$L_{\rm std}/L_{\rm Kit}=(t+1)Q(t)$"
            if config.pauli == "X"
            else r"$L_{\rm std}/L_{\rm Kit}=\frac{t(t+5)}{2(3t-1)}Q(t)$"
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
    except (ValueError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
    bases = coprime_bases(config.N) if config.base_mode == "all" else (config.a,)
    print(
        f"N={config.N}; bases={','.join(map(str, bases))}; t={','.join(map(str, config.t_values))}; "
        f"standard / compiled Kitaev {' '.join(pauli_choices(args.pauli))} noise; postprocess={config.postprocess_mode}",
        flush=True,
    )
    print(
        f"Method={args.method}; Q(t) is the ratio of mean losses per candidate site. Common P0 normalization cancels.",
        flush=True,
    )
    last_progress = time.perf_counter()

    def progress(completed, total, t, a):
        nonlocal last_progress
        now = time.perf_counter()
        if now - last_progress >= 5 or completed == total:
            print(f"Progress: {completed}/{total}; t={t}, a={a}", flush=True)
            last_progress = now

    result = run_pauli_series(
        config, args.pauli, run_average_loss_ratio_sweep, progress=progress
    )
    figure, data, by_base, sites, metadata = paths
    plot_average_loss_ratio(result, figure, args.reference_c)
    for path, rows in (
        (data, result.rows),
        (by_base, result.base_rows),
        (sites, result.site_rows),
    ):
        if rows:
            save_csv(path, rows)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                "N,num_phase_bits,true_order,algorithm,sampled_trials\n",
                encoding="utf-8",
            )
    result.metadata.update(
        {
            "reference_c": args.reference_c,
            "figure_path": str(figure.resolve()),
            "data_path": str(data.resolve()),
            "base_data_path": str(by_base.resolve()),
            "site_data_path": str(sites.resolve()),
            "time_taken_seconds": time.perf_counter() - start,
        }
    )
    metadata.parent.mkdir(parents=True, exist_ok=True)
    metadata.write_text(
        json.dumps(result.metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for row in result.rows:
        value = "undefined" if row["q"] is None else f"{row['q']:.10g}"
        interval = ""
        if args.method == "monte-carlo":
            interval = (
                f"; approximate 95% CI=[{row['q_ci95_low']:.6g}, {row['q_ci95_high']:.6g}]"
                if row["q_ci_bounded"]
                else "; confidence interval undefined/unbounded"
            )
        print(
            f"t={row['num_phase_bits']}, {row['pauli']}: L_std={row['standard_loss_rate']:.10g}; "
            f"L_Kit={row['kitaev_loss_rate']:.10g}; Q={value}{interval}"
        )
    print(f"minimum_over_plotted_t: {result.metadata['minimum_over_plotted_t']}")
    for label, path in zip(
        ("figure", "data", "base_data", "site_data", "metadata"), paths, strict=True
    ):
        print(f"{label}: {path.resolve()}")
    print(f"time_taken_seconds: {result.metadata['time_taken_seconds']:.3f}")


if __name__ == "__main__":
    main()
