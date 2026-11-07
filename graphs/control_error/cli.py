"""Shared CLI and reproducible data export for the control-error figures."""

import argparse
import csv
import json
from pathlib import Path
import time

from shor_common.classical_post import EkeraPostprocessingConfig
from shor_common.control_errors import control_error_location
from shor_common.shor_utils import VALID_POSTPROCESS_MODES, default_num_phase_bits

from .base_averaging import base_filename_token, coprime_bases

from .common import (
    ALGORITHMS,
    DEFAULT_MAX_AMPLITUDES,
    DEFAULT_MAX_EXACT_OUTCOMES,
    SweepConfig,
    run_sweep,
    scan_errors,
)


DIRECTORY = Path(__file__).resolve().parent


def build_argument_parser():
    parser = argparse.ArgumentParser(
        description="Plot exact-order recovery for standard-numbered control-qubit Pauli faults."
    )
    parser.add_argument("N", type=int)
    parser.add_argument(
        "--a", type=int, default=None, help="Coprime modular base for fixed-base mode"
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
        help="Control/phase bit count t (default: 2*ceil(log2(N))+1)",
    )
    parser.add_argument(
        "--case",
        type=int,
        choices=(1, 2, 3),
        required=True,
        help="Standard-circuit region: cases 1/2 use curves for one error or heatmaps for two; case 3 uses heatmaps",
    )
    parser.add_argument(
        "--region",
        nargs="+",
        choices=("all", "3A", "3B"),
        default="all",
        help="Case-3 subset: one value for both errors, or R1 R2 for horizontal/vertical error axes",
    )
    parser.add_argument("--pauli", type=str.upper, choices=("X", "Y", "Z"), default="X")
    parser.add_argument(
        "--num-errors",
        type=int,
        choices=(1, 2),
        default=1,
        help="Number of configured faults in each circuit run (default: 1)",
    )
    parser.add_argument(
        "--paulis",
        nargs=2,
        type=str.upper,
        choices=("X", "Y", "Z"),
        default=None,
        metavar=("P1", "P2"),
        help="Paulis for errors 1 and 2; requires --num-errors 2. Defaults to --pauli twice.",
    )
    parser.add_argument(
        "--distinct-qubits",
        action="store_true",
        help="With two faults, mask pairs on the same standard wire",
    )
    parser.add_argument(
        "--algorithm", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS)
    )
    parser.add_argument("--method", choices=("exact", "monte-carlo"), default="exact")
    parser.add_argument(
        "--trials",
        "--trials-per-base",
        type=int,
        default=1000,
        help="Trials per base, algorithm, and site/pair in Monte Carlo mode (default: 1000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional Monte Carlo seed; omitted = fresh randomness; exact mode ignores it",
    )
    parser.add_argument(
        "--postprocess", choices=VALID_POSTPROCESS_MODES, default="one_shot"
    )
    parser.add_argument("--ekera-frequency-bound", type=int, default=10, metavar="B")
    parser.add_argument(
        "--ekera-smoothness-multiplier", type=float, default=10.0, metavar="C"
    )
    parser.add_argument("--ekera-order-bit-bound", type=int, default=None, metavar="M")
    parser.add_argument("--work-qubits", type=int, default=None)
    parser.add_argument(
        "--max-statevector-amplitudes", type=int, default=DEFAULT_MAX_AMPLITUDES
    )
    parser.add_argument(
        "--max-exact-outcomes", type=int, default=DEFAULT_MAX_EXACT_OUTCOMES
    )
    parser.add_argument(
        "--output", type=Path, default=None, help="Figure path (PNG, PDF, etc.)"
    )
    parser.add_argument("--data-output", type=Path, default=None, help="CSV path")
    parser.add_argument(
        "--metadata-output", type=Path, default=None, help="JSON metadata path"
    )
    parser.add_argument(
        "--site-lookup-output",
        type=Path,
        default=None,
        help="Two-error axis-index lookup CSV (default: data filename + _sites.csv)",
    )
    return parser


def config_from_args(args):
    return SweepConfig(
        N=args.N,
        a=args.a,
        num_bits=default_num_phase_bits(args.N) if args.bits is None else args.bits,
        case=args.case,
        region=args.region,
        pauli=args.pauli,
        method=args.method,
        trials=args.trials,
        seed=args.seed,
        postprocess_mode=args.postprocess,
        ekera_config=EkeraPostprocessingConfig(
            frequency_search_bound=args.ekera_frequency_bound,
            smoothness_multiplier=args.ekera_smoothness_multiplier,
            order_bit_bound=args.ekera_order_bit_bound,
        ),
        num_work_qubits=args.work_qubits,
        algorithms=tuple(args.algorithm),
        max_statevector_amplitudes=args.max_statevector_amplitudes,
        max_exact_outcomes=args.max_exact_outcomes,
        num_errors=args.num_errors,
        paulis=None if args.paulis is None else tuple(args.paulis),
        distinct_qubits=args.distinct_qubits,
        base_mode=args.base_mode,
    )


def output_paths(args, result):
    config = result.config
    pauli_token = (
        config.pauli
        if config.num_errors == 1
        else f"errors2_{''.join(config.error_paulis)}"
    )
    stem = (
        f"order_recovery_case{config.case}_{config.region_token}_{pauli_token}"
        f"_N{config.N}_{base_filename_token(config)}_t{config.num_bits}_L{config.num_work_qubits}"
        f"_{config.method}_{config.postprocess_mode}_{'_'.join(config.algorithms)}"
    )
    if config.postprocess_mode == "ekera":
        ekera = config.ekera_config
        stem += f"_B{ekera.frequency_search_bound}_c{ekera.smoothness_multiplier:g}"
        if ekera.order_bit_bound is not None:
            stem += f"_m{ekera.order_bit_bound}"
    if config.method == "monte-carlo":
        stem += f"_n{config.trials}_seed{result.metadata['seed_entropy']}"
    if config.distinct_qubits:
        stem += "_distinct"
    figure = args.output or DIRECTORY / "figures" / f"{stem}.png"
    data = args.data_output or DIRECTORY / "data" / f"{stem}.csv"
    metadata = args.metadata_output or data.with_suffix(".json")
    if len({path.resolve() for path in (figure, data, metadata)}) != 3:
        raise ValueError("figure, CSV, and metadata output paths must be different")
    return figure, data, metadata


def save_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_cli():
    start = time.perf_counter()
    parser = build_argument_parser()
    args = parser.parse_args()
    try:
        config = config_from_args(args)
        if args.site_lookup_output is not None and config.num_errors != 2:
            raise ValueError("--site-lookup-output requires --num-errors 2")
    except ValueError as exc:
        parser.error(str(exc))
    errors = scan_errors(config)
    counts = {
        region: sum(
            control_error_location(error, config.num_bits)["region"] == region
            for error in errors
        )
        for region in ("1", "2", "3A", "3B")
    }
    print(
        f"N={config.N}, a={'all eligible bases' if config.base_mode == 'all' else config.a}, t={config.num_bits}, L={config.num_work_qubits}, "
        f"Paulis={','.join(config.error_paulis)}, errors_per_run={config.num_errors}, "
        f"method={config.method}, postprocess={config.postprocess_mode}",
        flush=True,
    )
    if config.base_mode == "all":
        bases = coprime_bases(config.N)
        print(
            f"Base mode: all; equal weight over {len(bases)} coprime bases: {','.join(map(str, bases))}",
            flush=True,
        )
        if config.method == "monte-carlo":
            print(
                f"Trials per base per algorithm per point: {config.trials}; "
                f"total per averaged point: {config.trials * len(bases)}",
                flush=True,
            )
    if config.num_errors == 2:
        errors2 = scan_errors(config, 2)
        print(
            f"Pair grid: {len(errors)} x {len(errors2)}; "
            f"same-wire pairs {'masked' if config.distinct_qubits else 'included'}; "
            "horizontal=error 1, vertical=error 2",
            flush=True,
        )
        for number, selected in ((1, errors), (2, errors2)):
            summary = (
                ", ".join(
                    f"{region}: {sum(control_error_location(error, config.num_bits)['region'] == region for error in selected)}"
                    for region in ("3A", "3B")
                )
                if config.case == 3
                else f"case {config.case}: {len(selected)}"
            )
            print(
                f"Error {number} region={config.error_regions[number - 1]}, "
                f"sites={len(selected)} ({summary})",
                flush=True,
            )
    if config.num_errors == 1:
        print(
            f"Standard-numbered error sites: {len(errors)}; "
            + ", ".join(f"case {region}: {count}" for region, count in counts.items()),
            flush=True,
        )
    if config.method == "monte-carlo":
        print(
            f"trials_per_{'base_per_' if config.base_mode == 'all' else ''}algorithm_per_{'pair' if config.num_errors == 2 else 'site'}: {config.trials}; "
            f"seed: {config.seed if config.seed is not None else 'None (fresh randomness)'}",
            flush=True,
        )
    else:
        print(
            "Exact probabilities; no measurement sampling. Seed and trials are unused.",
            flush=True,
        )
    last_progress = time.perf_counter()

    def progress(completed, total, algorithm, error):
        nonlocal last_progress
        now = time.perf_counter()
        if now - last_progress >= 5 or completed == total:
            faults = (
                error
                if isinstance(error, tuple)
                else (() if error is None else (error,))
            )
            label = (
                "+".join(
                    str(control_error_location(fault, config.num_bits)["site_label"])
                    for fault in faults
                )
                if faults
                else "clean"
            )
            print(
                f"Progress: {completed}/{total}; {algorithm}, site {label}", flush=True
            )
            last_progress = now

    result = run_sweep(config, progress=progress)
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
    if config.method == "monte-carlo":
        print(
            f"seed_entropy: {result.metadata['seed_entropy']} (saved for reproducibility)"
        )
    try:
        figure_path, data_path, metadata_path = output_paths(args, result)
        lookup_path = None
        if config.num_errors == 2:
            lookup_path = args.site_lookup_output or data_path.with_name(
                data_path.stem + "_sites.csv"
            )
            if lookup_path.resolve() in {
                path.resolve() for path in (figure_path, data_path, metadata_path)
            }:
                raise ValueError(
                    "site lookup, figure, data, and metadata paths must be different"
                )
    except ValueError as exc:
        parser.error(str(exc))
    from .plotting import (
        plot_location_curves,
        plot_location_heatmaps,
        plot_pair_heatmaps,
    )

    plot = (
        plot_pair_heatmaps
        if config.num_errors == 2
        else (plot_location_heatmaps if config.case == 3 else plot_location_curves)
    )
    plot(result, figure_path)
    save_csv(data_path, result.rows)
    if lookup_path is not None:
        save_csv(lookup_path, result.metadata["site_lookup"])
        result.metadata["site_lookup_path"] = str(lookup_path.resolve())
    result.metadata.update(
        {
            "figure_path": str(figure_path.resolve()),
            "data_path": str(data_path.resolve()),
            "time_taken_seconds": time.perf_counter() - start,
        }
    )
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(result.metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for label, path in (
        ("figure", figure_path),
        ("data", data_path),
        ("metadata", metadata_path),
    ):
        print(f"{label}: {path.resolve()}")
    if lookup_path is not None:
        print(f"site_lookup: {lookup_path.resolve()}")
    print(f"time_taken_seconds: {result.metadata['time_taken_seconds']:.3f}")
