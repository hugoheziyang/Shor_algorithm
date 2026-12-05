"""Base-averaged log2(order), equally averaged over N at each work size L."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-shor")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

from graphs.control_error.order_oracle import ExactOrderOracle  # noqa: E402
from graphs.measurement_error.cumulative_difference_sweep import (  # noqa: E402
    load_numbers_file,
)
from graphs.measurement_error.position_base_averaging import (  # noqa: E402
    eligible_base_count,
    sample_filtered_bases,
)


DIRECTORY = Path(__file__).resolve().parent
DEFAULT_NUMBERS_FILE = (
    DIRECTORY.parent / "config/order_recovery_numbers_five_per_work_bits_example.json"
)


def validate_numbers(numbers, order_filter="all"):
    """Validate the same modulus/base population used by recovery sweeps."""
    if order_filter not in ("all", "non-power-of-two"):
        raise ValueError("order_filter must be all or non-power-of-two")
    numbers = tuple(numbers)
    if not numbers or len(numbers) != len(set(numbers)):
        raise ValueError("numbers must be nonempty and distinct")
    oracles = {}
    for N in sorted(numbers):
        if isinstance(N, bool) or not isinstance(N, int) or N < 9 or N % 2 == 0:
            raise ValueError(f"N={N} must be an odd composite non-perfect-power")
        oracle = ExactOrderOracle(N)
        if sum(oracle.factors.values()) < 2 or math.gcd(*oracle.factors.values()) > 1:
            raise ValueError(f"N={N} must be an odd composite non-perfect-power")
        if eligible_base_count(oracle, order_filter) == 0:
            raise ValueError(
                f"N={N} has no bases satisfying --order-filter {order_filter}"
            )
        oracles[N] = oracle
    if len({(N - 1).bit_length() for N in oracles}) < 2:
        raise ValueError("a linear fit requires at least two distinct work sizes L")
    return oracles


def number_statistics(
    oracle,
    *,
    base_mode="all",
    order_filter="all",
    m_definition="log2",
    trials=10000,
    seed=None,
):
    """Return the uniform base mean, retaining order multiplicities."""
    if base_mode not in ("all", "random") or m_definition not in ("log2", "ceil"):
        raise ValueError("invalid base mode or m definition")
    population = eligible_base_count(oracle, order_filter)
    if population == 0:
        raise ValueError(f"N={oracle.N} has no eligible bases")
    counts = Counter()
    if base_mode == "all":
        for a in range(2, oracle.N - 1):
            if math.gcd(a, oracle.N) != 1:
                continue
            r = oracle.order(a)
            if order_filter == "all" or r & (r - 1):
                counts[r] += 1
        if sum(counts.values()) != population:
            raise RuntimeError(
                "enumerated base count differs from the target population"
            )
    else:
        if isinstance(trials, bool) or not isinstance(trials, int) or trials < 2:
            raise ValueError("--trials must be an integer >= 2")
        rng = np.random.default_rng(seed)
        for offset in range(0, trials, 8192):
            _, orders = sample_filtered_bases(
                oracle, min(8192, trials - offset), rng, order_filter
            )
            counts.update(map(int, orders))
    count = sum(counts.values())
    values = {
        r: math.log2(r) if m_definition == "log2" else (r - 1).bit_length()
        for r in counts
    }
    mean = math.fsum(counts[r] * values[r] for r in counts) / count
    squared_deviations = math.fsum(counts[r] * (values[r] - mean) ** 2 for r in counts)
    variance = squared_deviations / (count - 1 if base_mode == "random" else count)
    se = math.sqrt(variance / count) if base_mode == "random" else None
    return {
        "N": oracle.N,
        "L": (oracle.N - 1).bit_length(),
        "base_mode": base_mode,
        "order_filter": order_filter,
        "m_definition": m_definition,
        "base_population": population,
        "bases_evaluated": count,
        "distinct_orders": len(counts),
        "mean_m": mean,
        "base_standard_deviation": math.sqrt(variance),
        "mean_m_standard_error": se,
        "mean_m_ci95_low": mean - 1.96 * se if se is not None else None,
        "mean_m_ci95_high": mean + 1.96 * se if se is not None else None,
        "seed": seed,
    }


def average_within_work_bits(number_rows):
    """Give each supplied N equal weight, regardless of its base population."""
    groups = defaultdict(list)
    for row in number_rows:
        groups[row["L"]].append(row)
    rows = []
    for L, members in sorted(groups.items()):
        count = len(members)
        mean = math.fsum(row["mean_m"] for row in members) / count
        errors = [row["mean_m_standard_error"] for row in members]
        if any(error is None for error in errors) and not all(
            error is None for error in errors
        ):
            raise ValueError("cannot combine exact and sampled base means")
        se = (
            math.sqrt(math.fsum(error**2 for error in errors)) / count
            if errors[0] is not None
            else None
        )
        rows.append(
            {
                "L": L,
                "number_count": count,
                "numbers": [row["N"] for row in members],
                "mean_m": mean,
                "mean_m_standard_error": se,
                "mean_m_ci95_low": mean - 1.96 * se if se is not None else None,
                "mean_m_ci95_high": mean + 1.96 * se if se is not None else None,
                "between_number_standard_deviation": (
                    math.sqrt(
                        math.fsum((row["mean_m"] - mean) ** 2 for row in members)
                        / (count - 1)
                    )
                    if count > 1
                    else None
                ),
                "minimum_number_mean": min(row["mean_m"] for row in members),
                "maximum_number_mean": max(row["mean_m"] for row in members),
            }
        )
    return rows


def fit_linear(rows, through_origin=False):
    """Unweighted least squares: each distinct L has equal fit weight."""
    x = np.asarray([row["L"] for row in rows], dtype=float)
    y = np.asarray([row["mean_m"] for row in rows], dtype=float)
    if len(set(x)) < 2:
        raise ValueError("a linear fit requires at least two distinct work sizes L")
    if through_origin:
        alpha, beta = float(x @ y / (x @ x)), 0.0
    else:
        alpha, beta = map(
            float,
            np.linalg.lstsq(np.column_stack((x, np.ones_like(x))), y, rcond=None)[0],
        )
    residuals = y - (alpha * x + beta)
    sse = float(residuals @ residuals)
    centered = y - y.mean()
    sst = float(centered @ centered)
    return {
        "model": "mean_m = alpha*L" if through_origin else "mean_m = alpha*L + beta",
        "through_origin": through_origin,
        "alpha": alpha,
        "beta": beta,
        "r_squared": 1 - sse / sst if sst > 0 else None,
        "rmse": math.sqrt(sse / len(x)),
        "maximum_absolute_residual": float(np.max(np.abs(residuals))),
        "weighting": "equal weight per L",
        "interpretation": "descriptive fit for the supplied N values; R squared uses centered total variation",
    }


def plot_result(rows, number_rows, fit, args, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.asarray([row["L"] for row in rows])
    y = np.asarray([row["mean_m"] for row in rows])
    prediction = fit["alpha"] * x + fit["beta"]
    figure, (axis, residual_axis) = plt.subplots(
        2,
        1,
        figsize=(10, 8),
        sharex=True,
        layout="constrained",
        gridspec_kw={"height_ratios": [3, 1]},
    )
    if args.show_individual_n:
        axis.scatter(
            [row["L"] for row in number_rows],
            [row["mean_m"] for row in number_rows],
            color="#999999",
            marker="x",
            alpha=0.7,
            label="Individual N (base averaged)",
        )
    axis.plot(x, y, color="#7040A0", marker="o", label="Equal mean over N within L")
    axis.plot(
        x, prediction, color="#303030", linestyle="--", label="Linear least-squares fit"
    )
    residual_axis.plot(x, y - prediction, color="#7040A0", marker="o")
    if args.base_mode == "random":
        errors = [1.96 * row["mean_m_standard_error"] for row in rows]
        axis.errorbar(
            x,
            y,
            yerr=errors,
            fmt="none",
            color="#7040A0",
            capsize=3,
            label="Pointwise 95% MC interval",
        )
        residual_axis.errorbar(
            x, y - prediction, yerr=errors, fmt="none", color="#7040A0", capsize=3
        )
    residual_axis.axhline(0, color="black", linewidth=0.8)
    for panel in (axis, residual_axis):
        panel.grid(alpha=0.2)
    axis.set_ylabel(
        r"Mean $m=\log_2 r$"
        if args.m_definition == "log2"
        else r"Mean $m=\lceil\log_2 r\rceil$"
    )
    axis.set_ylim(args.y_min, args.y_max)
    residual_axis.set_ylabel("Fit residual")
    residual_axis.set_xlabel(r"Work-register bits $L=\lceil\log_2N\rceil$")
    residual_axis.set_xticks(x)
    r2 = "undefined" if fit["r_squared"] is None else f"{fit['r_squared']:.5f}"
    formula = f"mean m = {fit['alpha']:.6f} L" + (
        f" {fit['beta']:+.6f}" if not fit["through_origin"] else ""
    )
    mode = (
        "Exact average over all eligible bases"
        if args.base_mode == "all"
        else f"{args.trials:,} uniform base draws per N"
    )
    figure.suptitle(
        f"Base-averaged order size vs work bits | {mode}\n{formula}; R²={r2}; RMSE={fit['rmse']:.4g}\nEqual N weights within each L; order filter: {args.order_filter}",
        fontsize=12,
    )
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=2, fontsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(figure)


def build_argument_parser():
    parser = argparse.ArgumentParser(
        description="Plot the uniform coprime-base mean of log2(order), equally averaged over N within L, and fit alpha*L+beta."
    )
    parser.add_argument("--numbers-file", type=Path, default=DEFAULT_NUMBERS_FILE)
    parser.add_argument("--base-mode", choices=("all", "random"), default="all")
    parser.add_argument(
        "--order-filter", choices=("all", "non-power-of-two"), default="all"
    )
    parser.add_argument(
        "--m-definition",
        choices=("log2", "ceil"),
        default="log2",
        help="log2: real log2(r); ceil: ceil(log2(r)), matching the position-loss m marker",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=None,
        help="Uniform base draws per N in random mode (default 10000)",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--fit-through-origin",
        action="store_true",
        help="Fit mean m=alpha*L, fixing beta=0",
    )
    parser.add_argument("--show-individual-n", action="store_true")
    parser.add_argument("--y-min", type=float, default=None)
    parser.add_argument("--y-max", type=float, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--data-output", type=Path, default=None)
    parser.add_argument("--number-data-output", type=Path, default=None)
    parser.add_argument("--metadata-output", type=Path, default=None)
    return parser


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    started = time.perf_counter()
    parser = build_argument_parser()
    args = parser.parse_args()
    try:
        if args.base_mode == "all" and (
            args.trials is not None or args.seed is not None
        ):
            raise ValueError("--trials and --seed apply only to --base-mode random")
        if args.trials is not None and args.trials < 2:
            raise ValueError("--trials must be >= 2")
        if args.seed is not None and args.seed < 0:
            raise ValueError("--seed must be nonnegative")
        if any(
            value is not None and not math.isfinite(value)
            for value in (args.y_min, args.y_max)
        ):
            raise ValueError("--y-min/max must be finite")
        if (
            args.y_min is not None
            and args.y_max is not None
            and args.y_min >= args.y_max
        ):
            raise ValueError("--y-min must be less than --y-max")
        oracles = validate_numbers(
            load_numbers_file(args.numbers_file), args.order_filter
        )
        entropy = (
            int(np.random.SeedSequence(args.seed).entropy)
            if args.base_mode == "random"
            else None
        )
        settings = dict(
            numbers=list(oracles),
            base_mode=args.base_mode,
            order_filter=args.order_filter,
            m_definition=args.m_definition,
            trials=(args.trials or 10000) if args.base_mode == "random" else None,
            seed=args.seed,
            seed_entropy=entropy,
            fit_through_origin=args.fit_through_origin,
        )
        digest = hashlib.sha256(
            json.dumps(
                {
                    **settings,
                    "show_individual_n": args.show_individual_n,
                    "y_min": args.y_min,
                    "y_max": args.y_max,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()[:12]
        sizes = [(N - 1).bit_length() for N in oracles]
        stem = f"mean_log_order_vs_work_bits_n{len(oracles)}_L{min(sizes)}_{max(sizes)}_{args.base_mode}_{args.m_definition}_{digest}"
        figure = args.output or DIRECTORY / "figures" / (stem + ".png")
        data = args.data_output or DIRECTORY / "data" / (stem + ".csv")
        numbers = args.number_data_output or data.with_name(
            data.stem + "_by_number.csv"
        )
        metadata = args.metadata_output or data.with_suffix(".json")
        paths = (figure, data, numbers, metadata)
        if len(
            {path.resolve() for path in paths}
        ) != 4 or args.numbers_file.resolve() in {path.resolve() for path in paths}:
            raise ValueError(
                "all output paths must differ from each other and the input file"
            )
    except (ValueError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
    number_rows = []
    for index, (N, oracle) in enumerate(oracles.items(), 1):
        seed = (
            int(
                np.random.SeedSequence([entropy, N]).generate_state(1, dtype=np.uint64)[
                    0
                ]
            )
            if entropy is not None
            else None
        )
        row = number_statistics(
            oracle,
            base_mode=args.base_mode,
            order_filter=args.order_filter,
            m_definition=args.m_definition,
            trials=args.trials or 10000,
            seed=seed,
        )
        number_rows.append(row)
        print(
            f"[{index}/{len(oracles)}] N={N}, L={row['L']}: mean m={row['mean_m']:.8g}; "
            f"{row['bases_evaluated']:,} bases; elapsed {time.perf_counter() - started:.1f}s",
            flush=True,
        )
    rows = average_within_work_bits(number_rows)
    fit = fit_linear(rows, args.fit_through_origin)
    for row in rows:
        row["fitted_mean_m"] = fit["alpha"] * row["L"] + fit["beta"]
        row["fit_residual"] = row["mean_m"] - row["fitted_mean_m"]
    print(f"Calculation elapsed: {time.perf_counter() - started:.2f}s", flush=True)
    save_csv(data, rows)
    save_csv(numbers, number_rows)
    payload = {
        **settings,
        "numbers_file": str(args.numbers_file.resolve()),
        "base_population": "2 <= a <= N-2 and gcd(a,N)=1, with the selected order filter",
        "averaging": "uniform eligible base average per N, then equal N weights within L",
        "fit": fit,
        "uncertainty": "all mode gives exact finite-base means; random-mode intervals include base sampling only; between-number SD is descriptive spread over the supplied N values; residual bars are mean MC errors, without fit-parameter uncertainty",
        "outputs": {
            key: str(path.resolve())
            for key, path in zip(("figure", "data", "by_number", "metadata"), paths)
        },
        "time_taken_seconds": time.perf_counter() - started,
    }
    metadata.parent.mkdir(parents=True, exist_ok=True)
    metadata.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    args.trials = args.trials or 10000
    plot_result(rows, number_rows, fit, args, figure)
    print(
        f"Fit: alpha={fit['alpha']:.10g}, beta={fit['beta']:.10g}, R_squared={fit['r_squared']}, RMSE={fit['rmse']:.8g}"
    )
    for label, path in zip(("figure", "data", "by_number", "metadata"), paths):
        print(f"{label}: {path.resolve()}")
    print(
        f"Total elapsed: {time.perf_counter() - started:.2f}s "
        "(including saving and plotting)",
        flush=True,
    )


if __name__ == "__main__":
    main()
