"""CLI and exports for independent control-fault probability sweeps."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from shor_common.classical_post import EkeraPostprocessingConfig
from shor_common.shor_utils import VALID_POSTPROCESS_MODES, default_num_phase_bits

from .cli import DIRECTORY, save_csv
from .base_averaging import base_filename_token, coprime_bases
from .common import ALGORITHMS, DEFAULT_MAX_AMPLITUDES
from .pauli_series import pauli_choices, pauli_token, run_pauli_series
from .probability_sweep import (
    noise_model_version,
    ProbabilitySweepConfig,
    native_error_sites,
    run_probability_sweep,
    site_counts,
)


def build_argument_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Monte Carlo exact-order recovery versus independent per-site control-error "
            "probability, with expanded or compiled Kitaev feedback."
        )
    )
    parser.add_argument("N", type=int)
    parser.add_argument(
        "--a", type=int, default=None, help="Coprime base for fixed-base mode"
    )
    parser.add_argument(
        "--base-mode",
        choices=("fixed", "all"),
        default="fixed",
        help="all averages every coprime base with 2 <= a <= N-2; omit --a",
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=None,
        help="Phase bit count t (default: 2*ceil(log2(N))+1)",
    )
    parser.add_argument(
        "--cases",
        "--case",
        nargs="+",
        type=int,
        choices=(1, 2, 3),
        default=(1, 2, 3),
        help="Cases enabled together (default: 1 2 3)",
    )
    parser.add_argument(
        "--region",
        choices=("all", "3A", "3B"),
        default="all",
        help="Case-3 subset; expanded maps all 3B faults, compiled excludes post-H errors",
    )
    parser.add_argument(
        "--pauli",
        nargs="+",
        type=lambda value: value.upper() if value.lower() != "all" else "all",
        choices=("X", "Y", "Z", "all"),
        default="X",
        help="Separate curves for each choice, e.g. X Z; all = uniform X/Y/Z per faulty site",
    )
    parser.add_argument(
        "--min-p", type=float, default=None, help="Grid minimum (default: 0)"
    )
    parser.add_argument(
        "--max-p", type=float, default=None, help="Grid maximum (default: 0.1)"
    )
    parser.add_argument(
        "--num-points", type=int, default=None, help="Linear grid size (default: 11)"
    )
    parser.add_argument(
        "--probabilities",
        nargs="+",
        type=float,
        default=None,
        help="Explicit p values, instead of --min-p/--max-p/--num-points",
    )
    parser.add_argument(
        "--trials",
        "--trials-per-base",
        type=int,
        default=1000,
        help="Trials per base per algorithm per p (default: 1000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional reproducible seed; omitted = fresh randomness",
    )
    parser.add_argument(
        "--algorithm", nargs="+", choices=ALGORITHMS, default=ALGORITHMS
    )
    parser.add_argument(
        "--kitaev-model",
        choices=("expanded", "compiled"),
        default="expanded",
        help="expanded preserves every original mapped fault including 3B; compiled merges feedback and excludes the H-to-measurement gap",
    )
    parser.add_argument(
        "--postprocess", choices=VALID_POSTPROCESS_MODES, default="one_shot"
    )
    parser.add_argument("--ekera-frequency-bound", type=int, default=10, metavar="B")
    parser.add_argument(
        "--ekera-smoothness-multiplier", type=float, default=10.0, metavar="C"
    )
    parser.add_argument("--ekera-order-bit-bound", type=int, default=None, metavar="M")
    parser.add_argument(
        "--max-statevector-amplitudes",
        type=int,
        default=DEFAULT_MAX_AMPLITUDES,
        help="Standard uses 2^t control amplitudes; Kitaev uses 2",
    )
    parser.add_argument("--output", type=Path, default=None, help="Figure path")
    parser.add_argument("--data-output", type=Path, default=None, help="CSV path")
    parser.add_argument("--metadata-output", type=Path, default=None, help="JSON path")
    return parser


def config_from_args(args):
    if args.probabilities is not None:
        if any(
            value is not None for value in (args.min_p, args.max_p, args.num_points)
        ):
            raise ValueError("--probabilities cannot be combined with grid options")
        probabilities = tuple(args.probabilities)
    else:
        low = 0.0 if args.min_p is None else args.min_p
        high = 0.1 if args.max_p is None else args.max_p
        points = 11 if args.num_points is None else args.num_points
        if not np.isfinite(low) or not np.isfinite(high) or not 0 <= low <= high <= 1:
            raise ValueError("grid must satisfy 0 <= --min-p <= --max-p <= 1")
        if points < 1 or (points == 1 and low != high):
            raise ValueError(
                "--num-points must be positive; one point requires equal bounds"
            )
        probabilities = tuple(np.linspace(low, high, points))
    return ProbabilitySweepConfig(
        N=args.N,
        a=args.a,
        num_bits=default_num_phase_bits(args.N) if args.bits is None else args.bits,
        probabilities=probabilities,
        cases=tuple(args.cases),
        region=args.region,
        pauli=pauli_choices(args.pauli)[0],
        trials=args.trials,
        seed=args.seed,
        postprocess_mode=args.postprocess,
        ekera_config=EkeraPostprocessingConfig(
            args.ekera_frequency_bound,
            args.ekera_smoothness_multiplier,
            args.ekera_order_bit_bound,
        ),
        algorithms=tuple(args.algorithm),
        max_statevector_amplitudes=args.max_statevector_amplitudes,
        base_mode=args.base_mode,
        kitaev_model=args.kitaev_model,
    )


def output_paths(args, config, seed_entropy):
    probabilities = config.probabilities
    # An explicit probability list can be irregular, so encode the entire list.
    grid_token = "-".join(format(p, ".17g") for p in probabilities)
    if len(grid_token) > 80:
        import hashlib

        grid_token = (
            f"{probabilities[0]:g}_{probabilities[-1]:g}_n{len(probabilities)}_"
            + hashlib.sha256(grid_token.encode()).hexdigest()[:12]
        )
    stem = (
        f"order_recovery_vs_p_cases{''.join(map(str, config.cases))}_{config.region}_{pauli_token(args)}"
        f"_N{config.N}_{base_filename_token(config)}_t{config.num_bits}_p{grid_token}"
        f"_{config.postprocess_mode}_{'_'.join(config.algorithms)}"
    )
    if config.postprocess_mode == "ekera":
        ekera = config.ekera_config
        stem += f"_B{ekera.frequency_search_bound}_c{ekera.smoothness_multiplier:g}"
        if ekera.order_bit_bound is not None:
            stem += f"_m{ekera.order_bit_bound}"
    if config.kitaev_model == "compiled":
        stem += "_kitaev_compiled"
    stem += f"_modelv{noise_model_version(config.kitaev_model)}"
    stem += f"_n{config.trials}_seed{seed_entropy}"
    figure = args.output or DIRECTORY / "figures" / f"{stem}.png"
    data = args.data_output or DIRECTORY / "data" / f"{stem}.csv"
    metadata = args.metadata_output or data.with_suffix(".json")
    if len({path.resolve() for path in (figure, data, metadata)}) != 3:
        raise ValueError("figure, CSV, and metadata output paths must be different")
    return figure, data, metadata


def run_cli():
    start = time.perf_counter()
    parser = build_argument_parser()
    args = parser.parse_args()
    try:
        config = config_from_args(args)
        # Validate collisions before doing any simulation. Fresh seed is generated
        # by the sweep; it is substituted in the default filenames afterwards.
        output_paths(args, config, config.seed)
    except (ValueError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
    print(
        f"N={config.N}, a={'all eligible bases' if config.base_mode == 'all' else config.a}, t={config.num_bits}, cases={config.cases}, "
        f"region={config.region}, Pauli={' '.join(pauli_choices(args.pauli))}, method=monte-carlo, "
        f"postprocess={config.postprocess_mode}",
        flush=True,
    )
    print(f"Kitaev model: {config.kitaev_model}", flush=True)
    print(
        f"Noise model version: {noise_model_version(config.kitaev_model)}", flush=True
    )
    print(
        "Noise opportunities: standard expanded slots; Kitaev compiled gates, one fault opportunity per gap."
        if config.kitaev_model == "compiled"
        else "Noise opportunities: every original standard site is mapped into expanded Kitaev, including all 3B faults before measurement.",
        flush=True,
    )
    if config.kitaev_model == "compiled":
        print(
            "Shared CU-to-feedback/H gaps count once (case 2 takes priority over 3A); "
            "zero-angle feedback gates retained; H-to-measurement gap excluded (ideal X-basis measurement).",
            flush=True,
        )
    if config.base_mode == "all":
        bases = coprime_bases(config.N)
        print(
            f"Base mode: all; equal weight over {len(bases)} coprime bases: {','.join(map(str, bases))}",
            flush=True,
        )
        print(
            f"Trials per base per algorithm per p: {config.trials}; "
            f"total per averaged point: {config.trials * len(bases)}",
            flush=True,
        )
    for algorithm in config.algorithms:
        counts = site_counts(native_error_sites(config, algorithm), config.num_bits)
        print(
            f"{algorithm}: {counts['total']} sites; "
            + ", ".join(
                f"case {region}={counts[region]}" for region in ("1", "2", "3A", "3B")
            ),
            flush=True,
        )
    print(
        f"trials_per_{'base_per_' if config.base_mode == 'all' else ''}algorithm_per_probability_per_pauli: {config.trials}; "
        f"seed: {config.seed if config.seed is not None else 'None (fresh randomness)'}",
        flush=True,
    )
    last_progress = time.perf_counter()

    def progress(completed, total, algorithm, p, trial):
        nonlocal last_progress
        now = time.perf_counter()
        if now - last_progress >= 5 or completed == total:
            print(
                f"Progress: {completed}/{total}; {algorithm}, p={p:g}, trial={trial}",
                flush=True,
            )
            last_progress = now

    result = run_pauli_series(
        config, args.pauli, run_probability_sweep, progress=progress
    )
    figure, data, metadata = output_paths(args, config, result.metadata["seed_entropy"])
    from .probability_plotting import plot_probability_curves

    plot_probability_curves(result, figure)
    save_csv(data, result.rows)
    result.metadata.update(
        {
            "figure_path": str(figure.resolve()),
            "data_path": str(data.resolve()),
            "time_taken_seconds": time.perf_counter() - start,
        }
    )
    metadata.parent.mkdir(parents=True, exist_ok=True)
    metadata.write_text(
        json.dumps(result.metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if config.base_mode == "all":
        print(
            "true_orders_by_base: "
            + ", ".join(
                f"a={item['a']}:r={item['true_order']}"
                for item in result.metadata["base_records"]
            )
        )
    else:
        print(f"true_order: {result.metadata['true_order']}")
    print(
        f"seed_entropy: {result.metadata['seed_entropy']} (saved for reproducibility)"
    )
    for label, path in (("figure", figure), ("data", data), ("metadata", metadata)):
        print(f"{label}: {path.resolve()}")
    print(f"time_taken_seconds: {result.metadata['time_taken_seconds']:.3f}")
