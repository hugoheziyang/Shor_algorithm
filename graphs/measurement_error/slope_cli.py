"""Shared CLI for fixed-base readout-error slope and mean-loss-ratio plots."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import time

from shor_common.classical_post import (
    DEFAULT_EKERA_CUTOFF_EXPONENT,
    DEFAULT_EKERA_FREQUENCY_SEARCH_BOUND,
    DEFAULT_EKERA_SMOOTHNESS_MULTIPLIER,
    EkeraPostprocessingConfig,
)
from shor_common.shor_utils import VALID_POSTPROCESS_MODES, default_num_phase_bits

from .initial_slope import (
    DEFAULT_MAX_EXACT_OUTCOMES,
    MeasurementSlopeConfig,
    run_measurement_slope_sweep,
)


DIRECTORY = Path(__file__).resolve().parent


def build_argument_parser(kind="initial_slope"):
    parser = argparse.ArgumentParser(
        description="Single-position readout losses P0-Pi and cumulative sums at fixed t; fixed, all-coprime, or random-coprime bases."
        if kind == "position_loss"
        else "Fixed-base measurement-bitflip initial recovery slopes and mean loss ratio Q versus t; exact probabilities or paired eigenphase Monte Carlo."
    )
    parser.add_argument("N", type=int)
    parser.add_argument(
        "--a",
        type=int,
        required=kind != "position_loss",
        help="Fixed coprime base; omit when averaging bases",
    )
    if kind == "position_loss":
        parser.add_argument(
            "--base-mode",
            choices=("fixed", "all", "random"),
            default="fixed",
            help="fixed: --a; all: equal average over every eligible base; random: fresh uniform base on each trial",
        )
        parser.add_argument(
            "--order-filter",
            choices=("non-power-of-two", "all"),
            default="non-power-of-two",
            help="Default retains the earlier non-power-of-two order restriction; all includes every eligible coprime base",
        )
        parser.add_argument(
            "--bits",
            type=int,
            default=None,
            help="Fixed phase precision t; default is 2*ceil(log2(N))+1",
        )
    else:
        parser.add_argument("--min-bits", type=int, default=None)
        parser.add_argument("--max-bits", type=int, default=None)
        parser.add_argument("--bits-step", type=int, default=None)
        parser.add_argument("--bits-values", type=int, nargs="+", default=None)
    parser.add_argument("--method", choices=("exact", "monte-carlo"), default="exact")
    parser.add_argument(
        "--trials",
        type=int,
        default=None,
        help="Monte Carlo samples per position/circuit: per base in all mode, total in random mode (default: 10000)"
        if kind == "position_loss"
        else "Paired samples per t per circuit per nonempty head/tail region (Monte Carlo default: 10000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional seed; omitted gives fresh Monte Carlo samples",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Monte Carlo batch size (default: 1024)",
    )
    parser.add_argument(
        "--postprocess", choices=VALID_POSTPROCESS_MODES, default="one_shot"
    )
    parser.add_argument(
        "--ekera-frequency-bound",
        type=int,
        default=DEFAULT_EKERA_FREQUENCY_SEARCH_BOUND,
        metavar="B",
    )
    parser.add_argument(
        "--ekera-smoothness-multiplier",
        type=float,
        default=DEFAULT_EKERA_SMOOTHNESS_MULTIPLIER,
        metavar="C",
    )
    parser.add_argument("--ekera-order-bit-bound", type=int, default=None, metavar="M")
    parser.add_argument(
        "--ekera-cutoff-exponent",
        type=float,
        default=DEFAULT_EKERA_CUTOFF_EXPONENT,
        metavar="ALPHA",
        help=(
            "Ekera CF denominator cutoff q < 2**(ALPHA*t), with 0 <= ALPHA <= 1. "
            "Default 0.5 gives sqrt(2**t); 0 admits no denominator; 1 gives 2**t."
        ),
    )
    parser.add_argument(
        "--max-exact-outcomes", type=int, default=DEFAULT_MAX_EXACT_OUTCOMES
    )
    parser.add_argument(
        "--zero-slope-tolerance",
        type=float,
        default=1e-10,
        help="Mask each ratio when its own denominator is zero within this tolerance",
    )
    if kind == "average_loss_ratio":
        parser.add_argument(
            "--reference-c",
            type=float,
            default=None,
            help="Positive horizontal reference for Q; finite-grid diagnostic only",
        )
        parser.add_argument("--q-y-min", type=float, default=None)
        parser.add_argument("--q-y-max", type=float, default=None)
    elif kind == "position_loss":
        parser.add_argument("--loss-y-min", type=float, default=None)
        parser.add_argument("--loss-y-max", type=float, default=None)
        parser.add_argument("--cumulative-y-min", type=float, default=None)
        parser.add_argument("--cumulative-y-max", type=float, default=None)
        parser.add_argument("--difference-y-min", type=float, default=None)
        parser.add_argument("--difference-y-max", type=float, default=None)
    else:
        parser.add_argument("--loss-y-min", type=float, default=None)
        parser.add_argument("--loss-y-max", type=float, default=None)
        parser.add_argument("--ratio-y-min", type=float, default=None)
        parser.add_argument("--ratio-y-max", type=float, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--data-output", type=Path, default=None)
    parser.add_argument("--site-data-output", type=Path, default=None)
    parser.add_argument("--metadata-output", type=Path, default=None)
    return parser


def config_from_args(args):
    if hasattr(args, "bits"):
        values = (default_num_phase_bits(args.N) if args.bits is None else args.bits,)
    elif args.bits_values is not None:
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
                "bit range requires 1 <= min-bits <= max-bits and bits-step >= 1"
            )
        values = tuple(range(low, high + 1, step))
    if args.method == "exact" and any(
        value is not None for value in (args.trials, args.seed, args.batch_size)
    ):
        raise ValueError(
            "--trials, --seed and --batch-size require --method monte-carlo"
        )
    if (
        args.ekera_cutoff_exponent != DEFAULT_EKERA_CUTOFF_EXPONENT
        and args.postprocess != "ekera"
    ):
        raise ValueError("--ekera-cutoff-exponent requires --postprocess ekera")
    config = MeasurementSlopeConfig(
        args.N,
        args.a,
        values,
        method=args.method,
        postprocess_mode=args.postprocess,
        ekera_config=EkeraPostprocessingConfig(
            args.ekera_frequency_bound,
            args.ekera_smoothness_multiplier,
            args.ekera_order_bit_bound,
            cutoff_exponent=args.ekera_cutoff_exponent,
        ),
        trials=10_000 if args.trials is None else args.trials,
        seed=args.seed,
        batch_size=1024 if args.batch_size is None else args.batch_size,
        max_exact_outcomes=args.max_exact_outcomes,
        zero_slope_tolerance=args.zero_slope_tolerance,
        base_mode=getattr(args, "base_mode", "fixed"),
        order_filter=getattr(args, "order_filter", "non-power-of-two"),
    )
    for prefix in ("q", "loss", "ratio", "cumulative", "difference"):
        low, high = (
            getattr(args, f"{prefix}_y_min", None),
            getattr(args, f"{prefix}_y_max", None),
        )
        if any(value is not None and not math.isfinite(value) for value in (low, high)):
            raise ValueError(f"--{prefix}-y-min/max must be finite")
        if low is not None and high is not None and low >= high:
            raise ValueError(f"--{prefix}-y-min must be less than --{prefix}-y-max")
    reference = getattr(args, "reference_c", None)
    if reference is not None and (not math.isfinite(reference) or reference <= 0):
        raise ValueError("--reference-c must be finite and positive")
    return config


def output_paths(args, config, kind):
    token = "-".join(map(str, config.t_values))
    if len(token) > 60:
        token = (
            f"{config.t_values[0]}_{config.t_values[-1]}_n{len(config.t_values)}_"
            + hashlib.sha256(token.encode()).hexdigest()[:12]
        )
    base_token = (
        f"a{config.a}" if config.base_mode == "fixed" else f"bases_{config.base_mode}"
    )
    if kind == "position_loss":
        base_token += "_orders_" + config.order_filter.replace("-", "_")
    stem = f"{kind}_measurement_bitflip_N{config.N}_{base_token}_t{token}_{config.method.replace('-', '_')}_{config.postprocess_mode}"
    if config.postprocess_mode == "ekera":
        ekera = config.ekera_config
        stem += f"_B{ekera.frequency_search_bound}_c{ekera.smoothness_multiplier:g}"
        stem += f"_cut{ekera.cutoff_exponent}"
        if ekera.order_bit_bound is not None:
            stem += f"_M{ekera.order_bit_bound}"
    if config.method == "monte-carlo":
        stem += f"_trials{config.trials}_seed{config.seed if config.seed is not None else 'random'}_batch{config.batch_size}"
    for attribute in (
        "reference_c",
        "q_y_min",
        "q_y_max",
        "loss_y_min",
        "loss_y_max",
        "ratio_y_min",
        "ratio_y_max",
        "cumulative_y_min",
        "cumulative_y_max",
        "difference_y_min",
        "difference_y_max",
    ):
        value = getattr(args, attribute, None)
        if value is not None:
            stem += f"_{attribute.replace('_', '')}{value:g}"
    if config.zero_slope_tolerance != 1e-10:
        stem += f"_tol{config.zero_slope_tolerance:g}"
    stem += "_modelv3" if kind == "position_loss" else "_modelv1"
    if len(stem) > 240:
        digest = hashlib.sha256(stem.encode()).hexdigest()[:12]
        stem = stem[:227].rstrip("_") + "_" + digest
    figure = args.output or DIRECTORY / "figures" / f"{stem}.png"
    data = args.data_output or DIRECTORY / "data" / f"{stem}.csv"
    sites = args.site_data_output or data.with_name(data.stem + "_sites.csv")
    metadata = args.metadata_output or data.with_suffix(".json")
    paths = (figure, data, sites, metadata)
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError(
            "figure, summary CSV, site CSV and metadata paths must be different"
        )
    return paths


def _save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_cli(kind="initial_slope"):
    start = time.perf_counter()
    parser = build_argument_parser(kind)
    args = parser.parse_args()
    try:
        config = config_from_args(args)
        paths = output_paths(args, config, kind)
    except (ValueError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
    base_context = (
        f"a={config.a}, r={config.true_order}, m={config.m}"
        if config.base_mode == "fixed"
        else f"base-mode={config.base_mode}, order-filter={config.order_filter}"
    )
    print(
        f"N={config.N}, {base_context}; t={','.join(map(str, config.t_values))}; {config.method}; postprocess={config.postprocess_mode}",
        flush=True,
    )
    if config.postprocess_mode == "ekera":
        print(
            f"Ekera denominator cutoff: q < 2**({config.ekera_config.cutoff_exponent:g}*t)",
            flush=True,
        )
    if kind == "position_loss":
        print(
            "Delta_A,i=P0-P_A,i; C_A(n;t)=sum_(i<=n) Delta_A,i(t), with t fixed. Every position is evaluated.",
            flush=True,
        )
    else:
        print(
            "R=L_Kit/L_std; Q=(L_Kit/t)/(H_std/min(2m,t)). Standard tail included in R.",
            flush=True,
        )
    if config.method == "monte-carlo":
        unit = (
            "position per circuit per base"
            if config.base_mode == "all"
            else "position per circuit (fresh base per trial)"
            if config.base_mode == "random"
            else "position per circuit"
            if kind == "position_loss"
            else "t per circuit per nonempty region"
        )
        print(
            f"{config.trials:,} paired trials per {unit}; seed={config.seed}",
            flush=True,
        )
    last_progress = time.perf_counter()

    def progress(t, stage, done, total):
        nonlocal last_progress
        now = time.perf_counter()
        if now - last_progress >= 5 or done == total:
            print(f"Progress: t={t}, {stage}: {done:,}/{total:,}", flush=True)
            last_progress = now

    if kind == "position_loss":
        from .position_loss import run_position_loss

        result = run_position_loss(config, progress=progress)
    else:
        result = run_measurement_slope_sweep(config, progress=progress)
    from .slope_plotting import (
        plot_average_loss_ratio,
        plot_initial_slopes,
        plot_position_losses,
    )

    figure, data, sites, metadata = paths
    if kind == "average_loss_ratio":
        plot_average_loss_ratio(
            result,
            figure,
            reference_c=args.reference_c,
            q_limits=(args.q_y_min, args.q_y_max),
        )
    elif kind == "position_loss":
        plot_position_losses(
            result,
            figure,
            loss_limits=(args.loss_y_min, args.loss_y_max),
            cumulative_limits=(args.cumulative_y_min, args.cumulative_y_max),
            difference_limits=(args.difference_y_min, args.difference_y_max),
        )
    else:
        plot_initial_slopes(
            result,
            figure,
            loss_limits=(args.loss_y_min, args.loss_y_max),
            ratio_limits=(args.ratio_y_min, args.ratio_y_max),
        )
    _save_csv(data, result.rows)
    _save_csv(sites, result.site_rows)
    result.metadata.update(
        figure_path=str(figure.resolve()),
        data_path=str(data.resolve()),
        site_data_path=str(sites.resolve()),
        model_version=3 if kind == "position_loss" else 1,
        reference_c=getattr(args, "reference_c", None),
        plot_limits={name: getattr(args, name) for name in vars(args) if "_y_" in name},
        time_taken_seconds=time.perf_counter() - start,
    )
    metadata.parent.mkdir(parents=True, exist_ok=True)
    metadata.write_text(
        json.dumps(result.metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for row in result.rows:
        if config.base_mode != "fixed":
            print(
                f"t={row['num_phase_bits']}: base population={row['base_count']}; L_std={row['standard_loss_rate']:.8g}; L_Kit={row['kitaev_loss_rate']:.8g}; cumulative difference={row['difference_initial_slope']:.8g}"
            )
            continue
        q = "undefined" if row["q"] is None else f"{row['q']:.8g}"
        ratio = (
            "undefined" if row["slope_ratio"] is None else f"{row['slope_ratio']:.8g}"
        )
        print(
            f"t={row['num_phase_bits']}: L_std={row['standard_loss_rate']:.8g}; L_Kit={row['kitaev_loss_rate']:.8g}; R={ratio}; Q={q}; T_std={row['standard_tail_loss_rate']:.8g}"
        )
    if config.base_mode == "fixed":
        print(f"minimum_over_plotted_t: {result.metadata['minimum_over_plotted_t']}")
    else:
        print(
            f"distinct bases evaluated: {result.metadata['distinct_bases_evaluated']}; mean 2m: {2 * result.metadata['mean_m']:.8g}"
        )
    for label, path in zip(
        ("figure", "data", "site_data", "metadata"), paths, strict=True
    ):
        print(f"{label}: {path.resolve()}")
    print(f"time_taken_seconds: {result.metadata['time_taken_seconds']:.3f}")
