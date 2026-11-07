"""CLI for exact initial recovery-loss slopes versus phase-bit count."""

import argparse
import hashlib
import json
from pathlib import Path
import time

from shor_common.classical_post import EkeraPostprocessingConfig
from shor_common.shor_utils import VALID_POSTPROCESS_MODES, default_num_phase_bits

from .base_averaging import base_filename_token, coprime_bases
from .cli import DIRECTORY, save_csv
from .common import DEFAULT_MAX_AMPLITUDES, DEFAULT_MAX_EXACT_OUTCOMES
from .slope_sweep import SlopeSweepConfig, run_slope_sweep
from .probability_sweep import noise_model_version
from .pauli_series import pauli_choices, pauli_token, run_pauli_series


def build_argument_parser():
    parser = argparse.ArgumentParser(
        description="Exact initial recovery slopes at p=0 versus t; no noise probability or sampling required."
    )
    parser.add_argument("N", type=int)
    parser.add_argument(
        "--a", type=int, default=None, help="Coprime base for fixed-base mode"
    )
    parser.add_argument("--base-mode", choices=("fixed", "all"), default="fixed")
    parser.add_argument(
        "--min-bits",
        type=int,
        default=None,
        help="Minimum t (default: max(2, standard default t minus 5))",
    )
    parser.add_argument(
        "--max-bits",
        type=int,
        default=None,
        help="Maximum t, inclusive when reached by step (default: standard default t plus 1)",
    )
    parser.add_argument(
        "--bits-step", type=int, default=None, help="Positive t increment (default: 1)"
    )
    parser.add_argument(
        "--bits-values",
        type=int,
        nargs="+",
        default=None,
        help="Explicit t values instead of range options",
    )
    parser.add_argument(
        "--kitaev-model",
        nargs="+",
        choices=("expanded", "compiled"),
        default=("expanded",),
        help="Choose either or both models; compiled excludes H-to-measurement errors (default: expanded)",
    )
    parser.add_argument(
        "--pauli",
        nargs="+",
        type=lambda value: "all" if value.lower() == "all" else value.upper(),
        choices=("X", "Y", "Z", "all"),
        default="X",
    )
    parser.add_argument(
        "--cases", "--case", nargs="+", type=int, choices=(1, 2, 3), default=(1, 2, 3)
    )
    parser.add_argument("--region", choices=("all", "3A", "3B"), default="all")
    parser.add_argument(
        "--postprocess", choices=VALID_POSTPROCESS_MODES, default="one_shot"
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
        "--zero-slope-tolerance",
        type=float,
        default=1e-10,
        help="Mask ratios when the absolute Kitaev loss rate is at most this value",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--data-output", type=Path, default=None, help="Averaged slopes/ratios CSV"
    )
    parser.add_argument(
        "--base-data-output", type=Path, default=None, help="Per-base slopes/ratios CSV"
    )
    parser.add_argument(
        "--site-data-output",
        type=Path,
        default=None,
        help="Single-fault contributions CSV",
    )
    parser.add_argument("--metadata-output", type=Path, default=None)
    return parser


def phase_bits_from_args(args):
    if args.bits_values is not None:
        if any(
            value is not None
            for value in (args.min_bits, args.max_bits, args.bits_step)
        ):
            raise ValueError("--bits-values cannot be combined with bit-range options")
        values = tuple(args.bits_values)
    else:
        default = default_num_phase_bits(args.N)
        low = max(2, default - 5) if args.min_bits is None else args.min_bits
        high = default + 1 if args.max_bits is None else args.max_bits
        step = 1 if args.bits_step is None else args.bits_step
        if not 1 <= low <= high or step < 1:
            raise ValueError(
                "bit range requires 1 <= --min-bits <= --max-bits and --bits-step >= 1"
            )
        values = tuple(range(low, high + 1, step))
    return values


def config_from_args(args):
    values = phase_bits_from_args(args)
    return SlopeSweepConfig(
        args.N,
        args.a,
        values,
        kitaev_models=tuple(args.kitaev_model),
        base_mode=args.base_mode,
        pauli=pauli_choices(args.pauli)[0],
        cases=tuple(args.cases),
        region=args.region,
        postprocess_mode=args.postprocess,
        ekera_config=EkeraPostprocessingConfig(
            args.ekera_frequency_bound,
            args.ekera_smoothness_multiplier,
            args.ekera_order_bit_bound,
        ),
        max_statevector_amplitudes=args.max_statevector_amplitudes,
        max_exact_outcomes=args.max_exact_outcomes,
        zero_slope_tolerance=args.zero_slope_tolerance,
    )


def output_paths(args, config):
    t_token = "-".join(map(str, config.t_values))
    if len(t_token) > 65:
        t_token = (
            f"{config.t_values[0]}_{config.t_values[-1]}_n{len(config.t_values)}_"
            + hashlib.sha256(t_token.encode()).hexdigest()[:12]
        )
    stem = (
        f"initial_slope_N{config.N}_{base_filename_token(config)}_t{t_token}"
        f"_{pauli_token(args)}_cases{''.join(map(str, config.cases))}_{config.region}"
        f"_{'_'.join(config.kitaev_models)}_{config.postprocess_mode}"
    )
    if config.postprocess_mode == "ekera":
        ekera = config.ekera_config
        stem += f"_B{ekera.frequency_search_bound}_c{ekera.smoothness_multiplier:g}"
        if ekera.order_bit_bound is not None:
            stem += f"_m{ekera.order_bit_bound}"
    if config.zero_slope_tolerance != 1e-10:
        stem += f"_tol{config.zero_slope_tolerance:g}"
    stem += (
        f"_modelv{max(noise_model_version(model) for model in config.kitaev_models)}"
    )
    figure = args.output or DIRECTORY / "figures" / f"{stem}.png"
    data = args.data_output or DIRECTORY / "data" / f"{stem}.csv"
    by_base = args.base_data_output or data.with_name(data.stem + "_by_base.csv")
    sites = args.site_data_output or data.with_name(data.stem + "_sites.csv")
    metadata = args.metadata_output or data.with_suffix(".json")
    paths = (figure, data, by_base, sites, metadata)
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError(
            "figure, slope data, per-base data, site data, and metadata paths must be different"
        )
    return paths


def run_cli():
    start = time.perf_counter()
    parser = build_argument_parser()
    args = parser.parse_args()
    try:
        config = config_from_args(args)
        paths = output_paths(args, config)
    except (ValueError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
    bases = coprime_bases(config.N) if config.base_mode == "all" else (config.a,)
    print(
        f"N={config.N}; bases={','.join(map(str, bases))}; t={','.join(map(str, config.t_values))}; "
        f"Pauli={' '.join(pauli_choices(args.pauli))}; Kitaev={','.join(config.kitaev_models)}; postprocess={config.postprocess_mode}",
        flush=True,
    )
    print(
        "Exact initial slopes at p=0; clean and single-fault circuits, no sampling.",
        flush=True,
    )
    if config.cases == (1, 2, 3) and config.region == "all":
        for pauli in pauli_choices(args.pauli):
            if pauli in ("X", "Z"):
                factor = "t+1 (t>1)" if pauli == "X" else "t(t+5)/(2(3t-1))"
                print(
                    f"{pauli} site-count references (equal mean loss assumed): expanded=1, compiled={factor}.",
                    flush=True,
                )
    last_progress = time.perf_counter()

    def progress(completed, total, t, a):
        nonlocal last_progress
        now = time.perf_counter()
        if now - last_progress >= 5 or completed == total:
            print(f"Progress: {completed}/{total}; t={t}, a={a}", flush=True)
            last_progress = now

    result = run_pauli_series(config, args.pauli, run_slope_sweep, progress=progress)
    from .slope_plotting import plot_slope_curves

    figure, data, by_base, sites, metadata = paths
    plot_slope_curves(result, figure)
    save_csv(data, result.rows)
    save_csv(by_base, result.base_rows)
    save_csv(sites, result.site_rows)
    result.metadata.update(
        {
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
        ratio = (
            "undefined" if row["slope_ratio"] is None else f"{row['slope_ratio']:.8g}"
        )
        print(
            f"t={row['num_phase_bits']}, {row['pauli']}, {row['kitaev_model']}: "
            f"L_standard={row['standard_loss_rate']:.8g}, L_kitaev={row['kitaev_loss_rate']:.8g}, ratio={ratio}"
        )
    for label, path in zip(
        ("figure", "data", "base_data", "site_data", "metadata"), paths, strict=True
    ):
        print(f"{label}: {path.resolve()}")
    print(f"time_taken_seconds: {result.metadata['time_taken_seconds']:.3f}")
