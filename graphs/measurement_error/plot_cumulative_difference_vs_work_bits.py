"""Plot cumulative Kitaev-minus-standard loss, averaged over bases and moduli."""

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
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

from graphs.measurement_error.cumulative_difference_sweep import (  # noqa: E402
    DEFAULT_NUMBERS_FILE,
    CumulativeDifferenceSweepConfig,
    build_tasks,
    load_numbers_file,
    run_cumulative_difference_sweep,
)
from graphs.measurement_error.initial_slope import DEFAULT_MAX_EXACT_OUTCOMES, Z95  # noqa: E402
from shor_common.classical_post import (  # noqa: E402
    DEFAULT_EKERA_FREQUENCY_SEARCH_BOUND,
    DEFAULT_EKERA_SMOOTHNESS_MULTIPLIER,
    EkeraPostprocessingConfig,
)
from shor_common.shor_utils import VALID_POSTPROCESS_MODES  # noqa: E402


DIRECTORY = Path(__file__).resolve().parent


def build_argument_parser():
    parser = argparse.ArgumentParser(
        description="Plot mean_N E_base[C_Kit(n;t)-C_std(n;t)] against work bits L. Default t=n=2L+1; equal weight per supplied N within L."
    )
    parser.add_argument(
        "--numbers-file",
        type=Path,
        default=DEFAULT_NUMBERS_FILE,
        help='JSON with a "numbers" list; default has five moduli for every L from 6 through 16',
    )
    parser.add_argument("--base-mode", choices=("all", "random"), default="random")
    parser.add_argument(
        "--order-filter",
        choices=("all", "non-power-of-two"),
        default="non-power-of-two",
    )
    parser.add_argument(
        "--method", choices=("exact", "monte-carlo"), default="monte-carlo"
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=None,
        help="Per N per position: total base draws in random mode, per base in all mode (default: 10000)",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument(
        "--bits",
        type=int,
        default=None,
        help="Use this same QPE precision t for every N",
    )
    precision.add_argument(
        "--extra-bits", type=int, default=0, help="Use t_N=2L+1+K (default K=0)"
    )
    parser.add_argument(
        "--cumulative-limit",
        type=int,
        default=None,
        help="Same cumulative cutoff n for every N; omitted means n_N=2L+1",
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
        "--max-exact-outcomes", type=int, default=DEFAULT_MAX_EXACT_OUTCOMES
    )
    parser.add_argument(
        "--difference-y-min",
        "--y-min",
        dest="difference_y_min",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--difference-y-max",
        "--y-max",
        dest="difference_y_max",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--show-individual-n",
        action="store_true",
        help="Overlay each N's base-averaged value",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--data-output", type=Path, default=None)
    parser.add_argument("--number-data-output", type=Path, default=None)
    parser.add_argument("--metadata-output", type=Path, default=None)
    return parser


def config_from_args(args):
    if args.method == "exact" and any(
        value is not None for value in (args.trials, args.seed, args.batch_size)
    ):
        raise ValueError(
            "--trials, --seed and --batch-size require --method monte-carlo"
        )
    low, high = args.difference_y_min, args.difference_y_max
    if any(value is not None and not math.isfinite(value) for value in (low, high)):
        raise ValueError("y-axis limits must be finite")
    if low is not None and high is not None and low >= high:
        raise ValueError("--difference-y-min must be less than --difference-y-max")
    return CumulativeDifferenceSweepConfig(
        load_numbers_file(args.numbers_file),
        base_mode=args.base_mode,
        method=args.method,
        trials=10_000 if args.trials is None else args.trials,
        seed=args.seed,
        batch_size=1024 if args.batch_size is None else args.batch_size,
        order_filter=args.order_filter,
        postprocess_mode=args.postprocess,
        ekera_config=EkeraPostprocessingConfig(
            args.ekera_frequency_bound,
            args.ekera_smoothness_multiplier,
            args.ekera_order_bit_bound,
        ),
        bits=args.bits,
        extra_bits=args.extra_bits,
        cumulative_limit=args.cumulative_limit,
        max_exact_outcomes=args.max_exact_outcomes,
    )


def output_paths(args, config, metadata=None):
    settings = {
        key: value for key, value in vars(config).items() if key != "ekera_config"
    }
    settings["ekera_config"] = config.ekera_config.to_dict()
    settings.update(
        difference_y_min=args.difference_y_min,
        difference_y_max=args.difference_y_max,
        show_individual_n=args.show_individual_n,
        seed_entropy=metadata.get("seed_entropy") if metadata else config.seed,
    )
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[
        :12
    ]
    bits = [(N - 1).bit_length() for N in config.numbers]
    stem = f"cumulative_difference_vs_work_bits_n{len(config.numbers)}_L{min(bits)}_{max(bits)}_{digest}_{config.base_mode}_{config.method.replace('-', '_')}_{config.postprocess_mode}_modelv1"
    figure = args.output or DIRECTORY / "figures" / (stem + ".png")
    data = args.data_output or DIRECTORY / "data" / (stem + ".csv")
    numbers = args.number_data_output or data.with_name(data.stem + "_by_number.csv")
    metadata_path = args.metadata_output or data.with_suffix(".json")
    paths = (figure, data, numbers, metadata_path)
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError(
            "figure, L-average CSV, per-N CSV and metadata paths must differ"
        )
    return paths


def plot_sweep(result, output, *, y_limits=(None, None), show_individual_n=False):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(10, 6), layout="constrained")
    if show_individual_n:
        axis.scatter(
            [row["L"] for row in result.number_rows],
            [row["cumulative_difference"] for row in result.number_rows],
            color="#999999",
            marker="x",
            alpha=0.7,
            label="Individual N (base averaged)",
        )
    rows = result.rows
    x, y = [row["L"] for row in rows], [row["cumulative_difference"] for row in rows]
    axis.plot(x, y, color="#7040A0", marker="o", label="Equal mean over N at each L")
    if result.config.method == "monte-carlo":
        half = [Z95 * row["cumulative_difference_standard_error"] for row in rows]
        axis.errorbar(
            x,
            y,
            yerr=half,
            fmt="none",
            color="#7040A0",
            capsize=4,
            label="Pointwise 95% Monte Carlo interval",
        )
    axis.axhline(0, color="black", linewidth=0.8, alpha=0.5)
    axis.grid(alpha=0.2)
    axis.set_xticks(x)
    axis.set_xlabel(r"Work-register bits $L=\lceil\log_2N\rceil$")
    axis.set_ylabel(r"Mean cumulative difference $C_{\rm Kit}(n;t)-C_{\rm std}(n;t)$")
    axis.set_ylim(*y_limits)
    figure.legend(loc="outside lower center", ncols=3, fontsize=9)
    config = result.config
    counts = sorted({row["number_count"] for row in rows})
    ensemble = (
        f"{counts[0]} moduli per L"
        if len(counts) == 1
        else "different N counts per L; equal N weights"
    )
    mode = (
        "complete base average" if config.base_mode == "all" else "uniform random bases"
    )
    postprocess = config.postprocess_mode
    if postprocess == "ekera":
        ekera = config.ekera_config
        postprocess = f"Ekerå (B={ekera.frequency_search_bound}, c={ekera.smoothness_multiplier:g}, M={ekera.order_bit_bound if ekera.order_bit_bound is not None else 'L'})"
    budget = (
        "exact probabilities"
        if config.method == "exact"
        else f"{config.trials:,} trials/{'N' if config.base_mode == 'random' else 'base/N'}"
    )
    figure.suptitle(
        f"Measurement bitflip cumulative-loss difference | {ensemble}\n"
        f"{result.metadata['phase_bits_rule']}; {result.metadata['cumulative_limit_rule']} | {mode} | {postprocess}\n"
        f"{budget}; order filter: {config.order_filter}; uncertainty conditions on the supplied N values"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = build_argument_parser()
    args = parser.parse_args()
    try:
        config = config_from_args(args)
        build_tasks(config)
        output_paths(args, config)
    except (ValueError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
    last_progress = time.perf_counter()

    def progress(index, count, task, stage, done, total):
        nonlocal last_progress
        now = time.perf_counter()
        if stage == "starting" or now - last_progress >= 5:
            print(
                f"N {index}/{count}: N={task.config.N}, L={task.L}, t={task.config.t_values[0]}, cutoff n={task.cumulative_limit}; {stage}: {done:,}/{total:,}",
                flush=True,
            )
            last_progress = now

    print(
        f"Equal N averaging within L; {config.base_mode} bases; method={config.method}; order filter={config.order_filter}",
        flush=True,
    )
    print(f"Input: {args.numbers_file.resolve()}", flush=True)
    result = run_cumulative_difference_sweep(config, progress=progress)
    figure, data, numbers, metadata_path = output_paths(args, config, result.metadata)
    plot_sweep(
        result,
        figure,
        y_limits=(args.difference_y_min, args.difference_y_max),
        show_individual_n=args.show_individual_n,
    )
    save_csv(data, result.rows)
    save_csv(numbers, result.number_rows)
    result.metadata.update(
        numbers_file=str(args.numbers_file.resolve()),
        model_version=1,
        figure_path=str(figure.resolve()),
        data_path=str(data.resolve()),
        number_data_path=str(numbers.resolve()),
        difference_y_min=args.difference_y_min,
        difference_y_max=args.difference_y_max,
        show_individual_n=args.show_individual_n,
    )
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(result.metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    for row in result.rows:
        se = (
            "exact"
            if row["cumulative_difference_standard_error"] is None
            else f"MC SE={row['cumulative_difference_standard_error']:.6g}"
        )
        print(
            f"L={row['L']}: {row['number_count']} N values; t={row['num_phase_bits']}, n={row['cumulative_limit']}; mean difference={row['cumulative_difference']:.8g}; {se}; between-N SD={row['between_number_difference_std']}"
        )
    for label, path in zip(
        ("figure", "L_average_data", "per_N_data", "metadata"),
        (figure, data, numbers, metadata_path),
        strict=True,
    ):
        print(f"{label}: {path.resolve()}")
    print(f"calculation_elapsed_seconds: {result.metadata['time_taken_seconds']:.3f}")


if __name__ == "__main__":
    main()
