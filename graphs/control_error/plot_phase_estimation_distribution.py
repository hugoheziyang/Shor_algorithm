"""Compare raw Standard/compiled Kitaev phase distributions under X/Z noise."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from graphs.control_error.phase_distribution import (  # noqa: E402
    PhaseDistributionConfig,
    distribution_rows,
    run_phase_distribution,
)
from shor_common.shor_utils import default_num_phase_bits  # noqa: E402
from graphs.control_error.distribution_smoothing import (  # noqa: E402
    normalize_distribution_style,
    validate_sigma_bins,
)
from graphs.control_error.distribution_axes import validate_phase_window  # noqa: E402


DIRECTORY = Path(__file__).resolve().parent


def build_argument_parser():
    parser = argparse.ArgumentParser(
        description="Phase-estimation distributions under independent per-site X/Z faults: Standard versus compiled Kitaev, with optional Gaussian display smoothing. CSV data remain raw; no classical order postprocessing."
    )
    parser.add_argument("N", type=int)
    parser.add_argument(
        "--a", type=int, required=True, help="Fixed eligible coprime base"
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=None,
        help="Phase bits t (default: 2*ceil(log2(N))+1)",
    )
    parser.add_argument(
        "--pauli", nargs="+", type=str.upper, choices=("X", "Z"), default=("X", "Z")
    )
    parser.add_argument(
        "--probabilities",
        nargs="+",
        type=float,
        default=(0.01,),
        help="Per-native-site fault probabilities; one figure per p",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=100_000,
        help="Trials per circuit, Pauli, and p (default: 100000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional seed; omitted = fresh randomness",
    )
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument(
        "--cases", "--case", nargs="+", type=int, choices=(1, 2, 3), default=(1, 2, 3)
    )
    parser.add_argument("--region", choices=("all", "3A", "3B"), default="all")
    parser.add_argument(
        "--bins",
        type=int,
        default=None,
        help="Sum adjacent outcome probabilities into this many bins; default: one per y",
    )
    parser.add_argument(
        "--max-bins",
        type=int,
        default=2**18,
        help="Plot/CSV bin-count guard (default: 262144)",
    )
    parser.add_argument(
        "--reference-method",
        choices=("auto", "exact", "monte-carlo"),
        default="auto",
        help="Noiseless reference only; noisy curves always use Monte Carlo",
    )
    parser.add_argument(
        "--max-exact-reference-outcomes",
        type=int,
        default=2**18,
        help="auto samples the clean reference above this limit",
    )
    parser.add_argument(
        "--phase-window",
        nargs=2,
        type=float,
        default=(0.0, 1.0),
        metavar=("LOW", "HIGH"),
        help="Display [LOW,HIGH], including negative phases to see zero: e.g. -0.05 1.05; periodic copies, unchanged normalization",
    )
    parser.add_argument(
        "--confidence-bands",
        action="store_true",
        help="Pointwise 95% intervals: raw Wilson/Newcombe; smoothed approximate normal",
    )
    parser.add_argument(
        "--distribution-style",
        type=normalize_distribution_style,
        choices=("raw", "smooth", "both"),
        default="raw",
        help="Display raw steps, circular-Gaussian smoothed curves, or both (default: raw)",
    )
    parser.add_argument(
        "--smooth-sigma-bins",
        type=float,
        default=2.0,
        help="Gaussian standard deviation in displayed histogram bins (default: 2); display only",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Figure path; multiple p values append _pVALUE before the extension",
    )
    parser.add_argument(
        "--data-output",
        type=Path,
        default=None,
        help="One CSV containing every p and Pauli",
    )
    parser.add_argument("--metadata-output", type=Path, default=None)
    return parser


def config_from_args(args):
    return PhaseDistributionConfig(
        args.N,
        args.a,
        default_num_phase_bits(args.N) if args.bits is None else args.bits,
        probabilities=tuple(args.probabilities),
        paulis=tuple(args.pauli),
        trials=args.trials,
        seed=args.seed,
        batch_size=args.batch_size,
        cases=tuple(args.cases),
        region=args.region,
        bins=args.bins,
        max_bins=args.max_bins,
        reference_method=args.reference_method,
        max_exact_reference_outcomes=args.max_exact_reference_outcomes,
    )


def _token(value):
    return str(value).replace(".", "p").replace("-", "m").replace("+", "")


def output_paths(args, config, entropy):
    p_token = "-".join(_token(value) for value in config.probabilities)
    if len(p_token) > 45:
        p_token = (
            f"n{len(config.probabilities)}_"
            + hashlib.sha256(p_token.encode()).hexdigest()[:12]
        )
    stem = (
        f"phase_estimation_distribution_N{config.N}_a{config.a}_t{config.num_bits}"
        f"_{'_'.join(config.paulis)}_cases{''.join(map(str, config.cases))}_{config.region}"
        f"_p{p_token}_bins{config.num_bins}_trials{config.trials}_ref{config.reference_method}_seed{entropy}"
    )
    if tuple(args.phase_window) != (0.0, 1.0):
        stem += "_window" + "-".join(_token(value) for value in args.phase_window)
    if args.confidence_bands:
        stem += "_bands"
    if args.distribution_style != "raw":
        stem += f"_{args.distribution_style}_s{_token(args.smooth_sigma_bins)}"
    figures = {}
    for p in config.probabilities:
        if args.output is None:
            filename = stem + (
                f"_p{_token(p)}" if len(config.probabilities) > 1 else ""
            )
            figures[p] = DIRECTORY / "figures" / (filename + ".png")
        elif len(config.probabilities) == 1:
            figures[p] = args.output
        else:
            figures[p] = args.output.with_name(
                args.output.stem + f"_p{_token(p)}" + args.output.suffix
            )
    data = args.data_output or DIRECTORY / "data" / (stem + ".csv")
    metadata = args.metadata_output or data.with_suffix(".json")
    paths = [*figures.values(), data, metadata]
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("figure, CSV, and metadata output paths must all be different")
    return figures, data, metadata


def save_distribution_csv(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = iter(distribution_rows(result))
    first = next(rows)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def main():
    start = time.perf_counter()
    parser = build_argument_parser()
    args = parser.parse_args()
    try:
        config = config_from_args(args)
        validate_sigma_bins(args.smooth_sigma_bins)
        if (
            args.distribution_style != "raw"
            and args.confidence_bands
            and config.trials < 2
        ):
            raise ValueError("smoothed confidence bands require at least two trials")
        validate_phase_window(args.phase_window)
        output_paths(args, config, config.seed)
    except (ValueError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
    print(
        f"N={config.N}, a={config.a}, t={config.num_bits}; Pauli={' '.join(config.paulis)}; p={','.join(map(str, config.probabilities))}",
        flush=True,
    )
    print(
        f"Display style: {args.distribution_style}"
        + (
            f"; circular Gaussian σ={args.smooth_sigma_bins:g} histogram bins"
            if args.distribution_style != "raw"
            else ""
        ),
        flush=True,
    )
    print(
        f"Standard versus compiled Kitaev; {config.trials:,} trials per circuit/Pauli/p; {config.num_bins:,} bins; seed={config.seed if config.seed is not None else 'None (fresh randomness)'}",
        flush=True,
    )
    print(
        "Independent native-site faults; multiple errors allowed. Compiled feedback gates retain zero angles; no H-to-measurement fault gap.",
        flush=True,
    )
    last_progress = time.perf_counter()

    def progress(done, total, pauli, algorithm, p):
        nonlocal last_progress
        now = time.perf_counter()
        if now - last_progress >= 5 or done == total:
            print(
                f"Progress: {done}/{total}; {algorithm}, {pauli}, p={p:g}", flush=True
            )
            last_progress = now

    result = run_phase_distribution(config, progress=progress)
    figures, data, metadata = output_paths(
        args, config, result.metadata["seed_entropy"]
    )
    from graphs.control_error.distribution_plotting import plot_phase_distribution

    for algorithm, counts in result.metadata["site_counts"].items():
        print(
            f"{algorithm}: {counts['total']} sites; "
            + ", ".join(
                f"case {region}={counts[region]}" for region in ("1", "2", "3A", "3B")
            ),
            flush=True,
        )
    for p, path in figures.items():
        plot_phase_distribution(
            result,
            p,
            path,
            phase_window=tuple(args.phase_window),
            confidence_bands=args.confidence_bands,
            distribution_style=args.distribution_style,
            smooth_sigma_bins=args.smooth_sigma_bins,
        )
        print(f"figure (p={p:g}): {path.resolve()}")
    save_distribution_csv(data, result)
    result.metadata.update(
        figure_paths={str(p): str(path.resolve()) for p, path in figures.items()},
        data_path=str(data.resolve()),
        phase_window=list(args.phase_window),
        phase_axis="periodic display modulo 1; repeated values outside [0,1) are copies, not additional probability mass; raw CSV phases remain in [0,1)",
        confidence_bands=args.confidence_bands,
        distribution_style=args.distribution_style,
        smooth_sigma_bins=args.smooth_sigma_bins
        if args.distribution_style != "raw"
        else None,
        smoothing="display-only normalized circular Gaussian over full histogram before zoom; same kernel for all noisy, noiseless, and difference curves; raw CSV unchanged"
        if args.distribution_style != "raw"
        else None,
        smoothed_confidence_intervals="pointwise approximate normal intervals using kernel-weighted observations and full multinomial covariance; independent circuit variances add for differences"
        if args.distribution_style != "raw" and args.confidence_bands
        else None,
        time_taken_seconds=time.perf_counter() - start,
    )
    metadata.parent.mkdir(parents=True, exist_ok=True)
    metadata.write_text(
        json.dumps(result.metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"true_order: {result.order}; noiseless_reference: {result.metadata['reference_method']}"
    )
    print(f"data: {data.resolve()}\nmetadata: {metadata.resolve()}")
    print(f"seed_entropy: {result.metadata['seed_entropy']}")
    print(f"time_taken_seconds: {result.metadata['time_taken_seconds']:.3f}")


if __name__ == "__main__":
    main()
