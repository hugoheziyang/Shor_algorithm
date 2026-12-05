"""CLI orchestration for the trajectory baseline and t-scaling experiments."""

import argparse
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from .base_sampling import add_base_arguments, validate_base_selection
from .common import (
    DEFAULT_DATA_DIR,
    DEFAULT_FIGURE_DIR,
    add_postprocessing_arguments,
    ekera_config_from_arguments,
    normalize_algorithms,
    postprocessing_filename_suffix,
)
from .rotation_experiments import (
    TrajectoryConfig,
    run_baselines,
    run_slopes,
    slope_summary,
)
from .rotation_plotting import plot_baselines, plot_slopes, ratio_y_limits
from .rotation_sampling import integer
from .order_filters import order_filter_suffix
from shor_common.modular_unitaries import validate_work_register_size


def add_trajectory_arguments(parser):
    parser.add_argument(
        "--backend", choices=("statevector", "trajectory"), default="statevector"
    )
    parser.add_argument(
        "--noise-representation",
        choices=("gaussian", "discrete", "compare"),
        default="gaussian",
    )
    parser.add_argument("--x-axis", choices=("sigma", "p"), default="sigma")
    parser.add_argument("--probabilities", "--p", nargs="+", type=float, default=None)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--max-p", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--metadata-output", type=Path, default=None)


def output_paths(args, stem):
    output = args.output or DEFAULT_FIGURE_DIR / f"{stem}.png"
    data = args.data_output or DEFAULT_DATA_DIR / f"{stem}.csv"
    metadata = args.metadata_output or data.with_suffix(".json")
    if len({p.resolve() for p in (output, data, metadata)}) != 3:
        raise ValueError("figure, CSV and metadata output paths must be distinct")
    return output, data, metadata


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def progress_printer(label):
    last = [0.0]
    start = time.perf_counter()

    def progress(done, total):
        now = time.perf_counter()
        if done == total or now - last[0] >= 10:
            print(
                f"{label}: {done}/{total} trials; elapsed {now - start:.1f}s",
                flush=True,
            )
            last[0] = now

    return progress


def baseline_main(args, *, parser, start_time=None):
    start_time = time.perf_counter() if start_time is None else start_time
    try:
        if args.backend != "trajectory":
            raise ValueError("use --backend trajectory for this baseline workflow")
        t = 2 * (args.N - 1).bit_length() + 1 if args.bits is None else args.bits
        a = validate_base_selection(
            args.N, args.a, t, args.base_mode, args.order_filter
        )
        ekera = ekera_config_from_arguments(args)
        config = TrajectoryConfig(
            args.N,
            t,
            a,
            args.base_mode,
            args.trials,
            args.batch_size,
            args.seed,
            args.postprocess,
            ekera,
            order_filter=args.order_filter,
        )
        work_qubits = validate_work_register_size(args.N, args.work_qubits)
        algorithms = normalize_algorithms(args.algorithms)
        representations = (
            ("gaussian", "discrete")
            if args.noise_representation == "compare"
            else (args.noise_representation,)
        )
        if args.x_axis == "sigma":
            if args.probabilities is not None:
                raise ValueError("--probabilities requires --x-axis p")
            explicit, low, high = args.sigma, args.min_sigma, args.max_sigma
        else:
            if args.sigma is not None:
                raise ValueError("--sigma requires --x-axis sigma")
            explicit, low, high = args.probabilities, args.min_p, args.max_p
        if explicit is None:
            if not np.isfinite(low) or not np.isfinite(high) or low < 0 or high < low:
                raise ValueError(
                    "noise grid bounds must be finite, nonnegative and increasing"
                )
            values = np.linspace(
                low, high, integer(args.num_points, "num-points")
            ).tolist()
        else:
            values = list(dict.fromkeys(explicit))
        values = list(dict.fromkeys(values))
        # Validate the complete grid before sampling bases or creating output files.
        from .rotation_sampling import probability_from_sigma, sigma_from_probability

        for value in values:
            if args.x_axis == "sigma":
                probability_from_sigma(value)
            elif not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("fault probabilities must be in [0, 1]")
            elif "gaussian" in representations:
                if value >= 0.5:
                    raise ValueError("Gaussian/compare mode requires p < 1/2")
                sigma_from_probability(value)
        entropy = int(np.random.SeedSequence(config.seed).entropy)
        run_config = replace(config, seed=entropy)
        digest = hashlib.sha256(
            json.dumps([values, representations, algorithms]).encode()
        ).hexdigest()[:10]
        stem = f"rotation_baselines_N{config.N}_{'bases_random' if a is None else f'a{a}'}_t{t}_{args.x_axis}_{args.noise_representation}_trials{config.trials}_seed{entropy}_{digest}"
        stem += order_filter_suffix(args.order_filter)
        stem += postprocessing_filename_suffix(config.postprocess_mode, ekera)
        output, data, metadata = output_paths(args, stem)
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(
        f"Physical rotation sites: Standard={t * (t - 1) // 2}, Kitaev={t - 1}; backend=trajectory",
        flush=True,
    )
    result = run_baselines(
        run_config,
        values,
        x_axis=args.x_axis,
        representations=representations,
        algorithms=algorithms,
        progress=progress_printer(f"N={args.N}, t={t}"),
    )
    result["metadata"].update(
        requested_seed=args.seed,
        output=str(output),
        data_output=str(data),
        metadata_output=str(metadata),
        simulation_elapsed_seconds=time.perf_counter() - start_time,
        num_work_qubits=work_qubits,
    )
    write_csv(
        data,
        [
            {
                "N": config.N,
                "a": a,
                "base_mode": config.base_mode,
                "order_filter": config.order_filter,
                "num_bits": t,
                "postprocess_mode": config.postprocess_mode,
                **row,
            }
            for row in result["rows"]
        ],
    )
    write_json(metadata, result)
    plot_baselines(result, output, config.postprocess_mode, ekera)
    result["metadata"]["total_elapsed_seconds"] = time.perf_counter() - start_time
    write_json(metadata, result)
    print(f"saved figure: {output}\nsaved data: {data}\nsaved metadata: {metadata}")
    print(f"total_elapsed_seconds: {time.perf_counter() - start_time:.3f}")


def slope_parser():
    parser = argparse.ArgumentParser(
        description="Plot physical-rotation initial loss slopes S_A(t) = -dP_A/dp at p=0 using paired single-fault trajectories."
    )
    parser.add_argument(
        "N",
        nargs="?",
        type=int,
        help="Optional single fixed modulus; otherwise use --numbers/--numbers-file",
    )
    parser.add_argument("--numbers", nargs="+", type=int)
    parser.add_argument(
        "--numbers-file",
        type=Path,
        help="JSON numbers list; default: five distinct N per L=6,...,16",
    )
    parser.add_argument("--min-L", type=int)
    parser.add_argument("--max-L", type=int)
    parser.add_argument(
        "--load-data",
        type=Path,
        help="Replot saved slope statistics using plotting options only; no new trajectories",
    )
    add_base_arguments(parser)
    parser.set_defaults(base_mode=None)
    parser.add_argument(
        "--bits",
        nargs="+",
        type=int,
        help="Explicit t values; default t=2L+1 for each N",
    )
    parser.add_argument("--min-bits", type=int)
    parser.add_argument("--max-bits", type=int)
    parser.add_argument("--bits-step", type=int, default=1)
    parser.add_argument(
        "--trials", type=int, default=10000, help="Total paired trials per N,t"
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=None)
    add_postprocessing_arguments(parser)
    parser.add_argument(
        "--normalization", choices=("none", "p0", "per-gate"), default="none"
    )
    parser.add_argument("--x-axis", choices=("t", "L"), default="t")
    parser.add_argument(
        "--ratio",
        choices=("slope", "mean-loss"),
        default="slope",
        help="Right panel: raw slope ratio or Q=(S_std/n_std)/(S_Kit/n_Kit)=2R/t",
    )
    parser.add_argument(
        "--reference-c",
        type=float,
        default=None,
        help="Optional positive horizontal reference in the ratio panel (for example, 0.5)",
    )
    parser.add_argument(
        "--count-reference",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Show the equal-per-gate-loss reference: Q=1 or raw ratio=t/2; default: shown only for the raw slope ratio",
    )
    parser.add_argument(
        "--ratio-y-min",
        "--y-min",
        type=float,
        help="Ratio-panel y minimum (default: 0 for linear mean-loss plots)",
    )
    parser.add_argument(
        "--ratio-y-max",
        "--y-max",
        type=float,
        help="Ratio-panel y maximum (default: 1 for linear mean-loss plots)",
    )
    parser.add_argument("--log-log", action="store_true")
    parser.add_argument(
        "--show-individual-n",
        action="store_true",
        help="Show faint per-N estimates behind the averaged loss and ratio curves",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--data-output", type=Path)
    parser.add_argument("--metadata-output", type=Path)
    return parser


def validate_reference_c(value):
    if value is not None and (not np.isfinite(value) or value <= 0):
        raise ValueError("--reference-c must be finite and positive")
    return value


def flatten_slope(record):
    row = {key: record[key] for key in ("N", "L", "t", "number_count") if key in record}
    summary = record["summary"]
    for name in ("P0", "standard", "kitaev", "ratio", "mean_loss_ratio"):
        for key, value in summary[name].items():
            if key == "display":
                for field in ("value", "standard_error", "ci95_low", "ci95_high"):
                    row[f"{name}_display_{field}"] = (
                        None if value is None else value[field]
                    )
            else:
                row[f"{name}_{key}"] = value
    row["gate_count_ratio"] = summary["gate_count_ratio"]
    row["slope_covariance"] = record["covariance"][1][2]
    return row


def replot_slopes_main(args, parser, start_time):
    """Recompute display quantities from saved moments, without drawing trials."""
    allowed = {
        "--load-data",
        "--ratio",
        "--reference-c",
        "--count-reference",
        "--no-count-reference",
        "--ratio-y-min",
        "--ratio-y-max",
        "--y-min",
        "--y-max",
        "--normalization",
        "--x-axis",
        "--log-log",
        "--show-individual-n",
        "--output",
        "--data-output",
        "--metadata-output",
    }
    explicit = {word.split("=", 1)[0] for word in sys.argv[1:] if word.startswith("--")}
    try:
        unsupported = explicit - allowed
        if unsupported or args.N is not None:
            raise ValueError(
                "--load-data accepts plotting/output options only; changing bases, order filtering or postprocessing requires new simulations"
            )
        source = args.load_data.resolve()
        saved = json.loads(source.read_text())
        if (
            not saved.get("rows")
            or "number_rows" not in saved
            or "metadata" not in saved
        ):
            raise ValueError(
                "--load-data requires saved initial-slope JSON with means and covariance"
            )
        metadata = dict(saved["metadata"])
        normalization = (
            args.normalization
            if "--normalization" in explicit
            else metadata.get("normalization", "none")
        )
        ratio_kind = (
            args.ratio if "--ratio" in explicit else metadata.get("ratio_kind", "slope")
        )
        reference_c = validate_reference_c(
            args.reference_c
            if "--reference-c" in explicit
            else metadata.get("reference_c")
        )
        count_reference = (
            args.count_reference
            if args.count_reference is not None
            else (
                metadata.get("count_reference", ratio_kind == "slope")
                if ratio_kind == metadata.get("ratio_kind", "slope")
                else ratio_kind == "slope"
            )
        )
        x_axis = args.x_axis if "--x-axis" in explicit else metadata.get("x_axis", "t")
        log_log = args.log_log or metadata.get("log_log", False)
        ratio_y_min = (
            args.ratio_y_min
            if explicit.intersection({"--ratio-y-min", "--y-min"})
            else metadata.get("ratio_y_min")
        )
        ratio_y_max = (
            args.ratio_y_max
            if explicit.intersection({"--ratio-y-max", "--y-max"})
            else metadata.get("ratio_y_max")
        )
        ratio_y_limits(ratio_kind, log_log, ratio_y_min, ratio_y_max)
        show_individual = args.show_individual_n or metadata.get(
            "show_individual_n", False
        )
        if x_axis == "L" and any(
            r["t"] != 2 * r["L"] + 1 for r in saved["number_rows"]
        ):
            raise ValueError("--x-axis L requires the default t=2L+1 convention")
        collections = []
        for collection in (saved["rows"], saved["number_rows"]):
            records = []
            for original in collection:
                if "mean" not in original or "covariance" not in original:
                    raise ValueError(
                        "saved result lacks raw means/covariance needed to replot"
                    )
                record = {
                    key: value for key, value in original.items() if key != "metadata"
                }
                record["summary"] = slope_summary(
                    record["mean"], record["covariance"], record["t"], normalization
                )
                records.append(record)
            collections.append(records)
        metadata.update(
            source_data=str(source),
            normalization=normalization,
            ratio_kind=ratio_kind,
            reference_c=reference_c,
            count_reference=count_reference,
            ratio_y_min=ratio_y_min,
            ratio_y_max=ratio_y_max,
            x_axis=x_axis,
            log_log=log_log,
            show_individual_n=show_individual,
            order_filter=metadata.get("order_filter", "all"),
            base_sampling_records="Retained in source_data; this replot stores moments and derived quantities only",
        )
        result = {
            "rows": collections[0],
            "number_rows": collections[1],
            "metadata": metadata,
        }
        tag = hashlib.sha256(str(source).encode()).hexdigest()[:10]
        stem = f"rotation_slopes_replot_{tag}_{ratio_kind.replace('-', '_')}_{normalization}_vs{x_axis}"
        if reference_c is not None:
            stem += f"_ref{reference_c:g}"
        if count_reference != (ratio_kind == "slope"):
            stem += "_countref" if count_reference else "_nocountref"
        if log_log:
            stem += "_loglog"
        if show_individual:
            stem += "_individual_n"
        output, data, metadata_path = output_paths(args, stem)
        number_data = data.with_name(f"{data.stem}_by_number.csv")
        if source in {
            path.resolve() for path in (output, data, metadata_path, number_data)
        }:
            raise ValueError("replot outputs must not overwrite the source JSON")
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))
    order_filter = metadata["order_filter"]
    write_csv(
        data,
        [{"order_filter": order_filter, **flatten_slope(r)} for r in result["rows"]],
    )
    write_csv(
        number_data,
        [
            {"order_filter": order_filter, **flatten_slope(r)}
            for r in result["number_rows"]
        ],
    )
    write_json(metadata_path, result)
    plot_slopes(
        result,
        output,
        normalization=normalization,
        x_axis=x_axis,
        log_log=log_log,
        show_individual=show_individual,
        ratio_kind=ratio_kind,
        reference_c=reference_c,
        count_reference=count_reference,
        ratio_y_min=ratio_y_min,
        ratio_y_max=ratio_y_max,
    )
    result["metadata"]["replot_elapsed_seconds"] = time.perf_counter() - start_time
    write_json(metadata_path, result)
    print("Replotted saved means and covariance; no new trajectories sampled.")
    print(
        f"saved figure: {output}\nsaved data: {data}\nsaved per-N data: {number_data}\nsaved metadata: {metadata_path}"
    )
    print(f"total_elapsed_seconds: {time.perf_counter() - start_time:.3f}")


def slopes_main():
    start_time = time.perf_counter()
    parser = slope_parser()
    args = parser.parse_args()
    if args.load_data is not None:
        replot_slopes_main(args, parser, start_time)
        return
    try:
        validate_reference_c(args.reference_c)
        ratio_y_limits(args.ratio, args.log_log, args.ratio_y_min, args.ratio_y_max)
        count_reference = (
            args.count_reference
            if args.count_reference is not None
            else args.ratio == "slope"
        )
        if sum(x is not None for x in (args.N, args.numbers, args.numbers_file)) > 1:
            raise ValueError("select a single N, --numbers, or --numbers-file")
        if args.N is not None:
            numbers = [args.N]
        elif args.numbers is not None:
            numbers = args.numbers
        else:
            path = (
                args.numbers_file
                or Path(__file__).resolve().parents[1]
                / "config/order_recovery_numbers_five_per_work_bits_example.json"
            )
            raw = json.loads(path.read_text())
            numbers = raw["numbers"] if isinstance(raw, dict) else raw
        if not isinstance(numbers, list) or not numbers:
            raise ValueError("numbers must be a nonempty list")
        numbers = sorted(set(integer(n, "N", 4) for n in numbers))
        if args.min_L is not None:
            numbers = [n for n in numbers if (n - 1).bit_length() >= args.min_L]
        if args.max_L is not None:
            numbers = [n for n in numbers if (n - 1).bit_length() <= args.max_L]
        if not numbers:
            raise ValueError("no N values remain after L filtering")
        ranged = args.min_bits is not None or args.max_bits is not None
        if ranged and (
            args.bits is not None or args.min_bits is None or args.max_bits is None
        ):
            raise ValueError("supply both --min-bits and --max-bits, or use --bits")
        if ranged:
            low, high = (
                integer(args.min_bits, "min-bits"),
                integer(args.max_bits, "max-bits"),
            )
            if high < low:
                raise ValueError("max-bits must be >= min-bits")
            bits = list(range(low, high + 1, integer(args.bits_step, "bits-step")))
        else:
            bits = (
                sorted(set(integer(t, "bits") for t in args.bits))
                if args.bits
                else None
            )
        mode = args.base_mode or ("fixed" if args.a is not None else "random")
        ekera = ekera_config_from_arguments(args)
        configs = [
            TrajectoryConfig(
                N,
                t,
                args.a,
                mode,
                args.trials,
                args.batch_size,
                args.seed,
                args.postprocess,
                ekera,
                order_filter=args.order_filter,
            )
            for N in numbers
            for t in (bits or [2 * (N - 1).bit_length() + 1])
        ]
        if args.x_axis == "L" and any(
            c.t != 2 * (c.N - 1).bit_length() + 1 for c in configs
        ):
            raise ValueError("--x-axis L requires the default t=2L+1 convention")
        entropy = int(np.random.SeedSequence(args.seed).entropy)
        digest = hashlib.sha256(
            json.dumps([(c.N, c.t, c.a) for c in configs]).encode()
        ).hexdigest()[:10]
        stem = f"rotation_initial_slopes_n{len(numbers)}_trials{args.trials}_seed{entropy}_{digest}_{args.normalization}"
        stem += order_filter_suffix(args.order_filter)
        if args.ratio == "mean-loss":
            stem += "_mean_loss_ratio"
        if args.reference_c is not None:
            stem += f"_ref{args.reference_c:g}"
        if count_reference != (args.ratio == "slope"):
            stem += "_countref" if count_reference else "_nocountref"
        stem += postprocessing_filename_suffix(args.postprocess, ekera)
        if args.log_log:
            stem += "_loglog"
        if args.x_axis == "L":
            stem += "_vsL"
        if args.show_individual_n:
            stem += "_individual_n"
        output, data, metadata = output_paths(args, stem)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))
    groups = {t: sum(c.t == t for c in configs) for t in sorted({c.t for c in configs})}
    print(
        "Numbers averaged per t: "
        + ", ".join(f"t={t}: {count}" for t, count in groups.items()),
        flush=True,
    )
    print(
        f"Base mode: {mode}; order filter: {args.order_filter}; paired trials per N,t: {args.trials}",
        flush=True,
    )
    records = []
    for index, config in enumerate(configs):
        print(
            f"Instance {index + 1}/{len(configs)}: N={config.N}, L={(config.N - 1).bit_length()}, t={config.t}; Standard rotations={config.t * (config.t - 1) // 2}, Kitaev={config.t - 1}",
            flush=True,
        )
        record = run_slopes(
            replace(config, seed=entropy),
            progress=progress_printer(f"N={config.N}, t={config.t}"),
        )
        record["summary"] = slope_summary(
            record["mean"], record["covariance"], record["t"], args.normalization
        )
        records.append(record)
    rows = []
    for t in sorted({r["t"] for r in records}):
        group = [r for r in records if r["t"] == t]
        count = len(group)
        mean = np.mean([r["mean"] for r in group], axis=0)
        covariance = np.sum([r["covariance"] for r in group], axis=0) / count**2
        rows.append(
            {
                "t": t,
                "L": float(np.mean([r["L"] for r in group])),
                "number_count": count,
                "mean": mean.tolist(),
                "covariance": covariance.tolist(),
                "summary": slope_summary(mean, covariance, t, args.normalization),
            }
        )
    result = {
        "rows": rows,
        "number_rows": records,
        "metadata": {
            "numbers": numbers,
            "requested_seed": args.seed,
            "seed_entropy": entropy,
            "postprocess_mode": args.postprocess,
            "ekera_config": configs[0].ekera_config.to_dict(),
            "base_mode": mode,
            "order_filter": args.order_filter,
            "ratio_kind": args.ratio,
            "reference_c": args.reference_c,
            "count_reference": count_reference,
            "ratio_y_min": args.ratio_y_min,
            "ratio_y_max": args.ratio_y_max,
            "log_log": args.log_log,
            "show_individual_n": args.show_individual_n,
            "normalization": args.normalization,
            "x_axis": args.x_axis,
            "trials_per_N_per_t": args.trials,
            "batch_size": args.batch_size,
            "estimator": "unbiased S_A = n_A * mean(I_clean-I_single_fault); C_A=S_A/4",
            "aggregation": "average slopes equally over supplied N within t, then take ratios",
            "uncertainty": "pointwise Monte Carlo intervals, conditional on supplied N; paired covariance retained; independent N streams",
            "precision_convention": "default t=2L+1; explicit bits/range overrides supported",
            "simulation_elapsed_seconds": time.perf_counter() - start_time,
        },
    }
    number_data = data.with_name(f"{data.stem}_by_number.csv")
    write_csv(
        data, [{"order_filter": args.order_filter, **flatten_slope(r)} for r in rows]
    )
    write_csv(
        number_data,
        [{"order_filter": args.order_filter, **flatten_slope(r)} for r in records],
    )
    write_json(metadata, result)
    plot_slopes(
        result,
        output,
        normalization=args.normalization,
        x_axis=args.x_axis,
        log_log=args.log_log,
        show_individual=args.show_individual_n,
        ratio_kind=args.ratio,
        reference_c=args.reference_c,
        count_reference=count_reference,
        ratio_y_min=args.ratio_y_min,
        ratio_y_max=args.ratio_y_max,
    )
    result["metadata"]["total_elapsed_seconds"] = time.perf_counter() - start_time
    write_json(metadata, result)
    print(
        f"saved figure: {output}\nsaved data: {data}\nsaved per-N data: {number_data}\nsaved metadata: {metadata}"
    )
    print(f"total_elapsed_seconds: {time.perf_counter() - start_time:.3f}")
