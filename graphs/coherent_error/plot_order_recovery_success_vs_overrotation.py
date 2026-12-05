from __future__ import annotations
# ruff: noqa: E402

import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path

MPLCONFIGDIR = Path("/tmp/matplotlib-shor")
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from graphs.coherent_error.base_sampling import (
    BASE_DATA_FIELDS,
    RandomBaseSchedule,
    add_base_arguments,
    base_display_label,
    base_filename_token,
    base_selection_metadata,
    validate_base_selection,
)
from graphs.coherent_error.common import (
    ALGORITHM_CHOICES,
    ALGORITHM_COLORS,
    DEFAULT_DATA_DIR,
    DEFAULT_FIGURE_DIR,
    DEFAULT_MAX_STATEVECTOR_AMPLITUDES,
    POSTPROCESSING_DATA_FIELDS,
    add_postprocessing_arguments,
    algorithm_display_label,
    ekera_config_from_arguments,
    normalize_algorithms,
    postprocessing_display_label,
    postprocessing_filename_suffix,
    postprocessing_metadata,
    run_order_attempt,
    validate_overrotations,
    validate_statevector_budget,
)
from shor_common.classical_post import EkeraPostprocessingConfig
from graphs.coherent_error.order_filters import order_filter_suffix
from shor_common.shor_utils import default_num_phase_bits
from shor_standard.analytic_sampling import multiplicative_order


DEFAULT_TRIALS = 1000
DEFAULT_MIN_OVERROTATION = -0.1
DEFAULT_MAX_OVERROTATION = 0.1
DEFAULT_NUM_POINTS = 21


def build_overrotation_values(
    explicit_values,
    minimum: float,
    maximum: float,
    num_points: int,
) -> list[float]:
    if explicit_values is not None:
        return validate_overrotations(explicit_values)
    if not np.isfinite(minimum) or not np.isfinite(maximum):
        raise ValueError("overrotation bounds must be finite")
    if minimum > maximum:
        raise ValueError("min_overrotation must not exceed max_overrotation")
    if num_points < 1:
        raise ValueError("num_points must be >= 1")
    return list(np.linspace(minimum, maximum, num_points))


def estimate_exact_order_success(
    algorithm: str,
    N: int,
    a: int | None,
    true_order: int | None,
    num_phase_bits: int,
    overrotation: float,
    trials: int,
    rng,
    postprocess_mode: str = "one_shot",
    num_work_qubits: int | None = None,
    ekera_config: EkeraPostprocessingConfig | None = None,
    base_schedule: RandomBaseSchedule | None = None,
) -> tuple[int, float, float]:
    if trials < 1:
        raise ValueError("trials must be >= 1")
    if base_schedule is not None:
        base_schedule.validate_run(N, trials)
    elif a is None or true_order is None:
        raise ValueError("a and true_order are required without a random base schedule")

    successes = 0
    for trial in range(trials):
        trial_a, trial_order = (
            base_schedule.trial(trial) if base_schedule is not None else (a, true_order)
        )
        result = run_order_attempt(
            algorithm=algorithm,
            N=N,
            a=trial_a,
            num_phase_bits=num_phase_bits,
            overrotation=overrotation,
            rng=rng,
            postprocess_mode=postprocess_mode,
            num_work_qubits=num_work_qubits,
            ekera_config=ekera_config,
        )
        successes += result["order"] == trial_order

    probability = successes / trials
    standard_error = math.sqrt(probability * (1.0 - probability) / trials)
    return successes, probability, standard_error


def save_success_data(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "algorithm",
                "coherent_overrotation",
                "successful_trials",
                "trials",
                "success_probability",
                "standard_error",
                "true_order",
                "num_phase_bits",
                *POSTPROCESSING_DATA_FIELDS,
                *BASE_DATA_FIELDS,
            ),
        )
        writer.writeheader()
        writer.writerows(rows)


def plot_success_curves(
    rows: list[dict],
    algorithms: list[str],
    N: int,
    a: int | None,
    true_order: int | None,
    num_phase_bits: int,
    output_path: Path,
    postprocess_mode: str = "one_shot",
    ekera_config: EkeraPostprocessingConfig | None = None,
    order_filter: str = "all",
) -> None:
    figure, axis = plt.subplots(figsize=(8.5, 5.5))
    for algorithm in algorithms:
        selected = [row for row in rows if row["algorithm"] == algorithm]
        x = np.array([row["coherent_overrotation"] for row in selected])
        y = np.array([row["success_probability"] for row in selected])
        error = np.array([row["standard_error"] for row in selected])
        axis.plot(
            x,
            y,
            marker="o",
            color=ALGORITHM_COLORS[algorithm],
            label=algorithm_display_label(algorithm),
        )
        axis.fill_between(
            x,
            np.maximum(0.0, y - error),
            np.minimum(1.0, y + error),
            color=ALGORITHM_COLORS[algorithm],
            alpha=0.15,
        )

    axis.axvline(0.0, color="black", linewidth=0.8, alpha=0.5)
    axis.set(
        ylim=(0.0, 1.0),
        xlabel=(
            r"Systematic coherent overrotation $\epsilon$ in "
            r"$\theta\mapsto(1+\epsilon)\theta$"
        ),
        ylabel="Exact-order recovery probability",
        title=(
            f"Coherent inverse-QFT error: N={N}, {base_display_label(a, true_order, order_filter)}, "
            f"t={num_phase_bits}\n"
            f"{num_phase_bits * (num_phase_bits - 1) // 2} rotation locations\n"
            f"{postprocessing_display_label(postprocess_mode, ekera_config)}"
        ),
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plot exact-order recovery against systematic coherent inverse-QFT "
            "overrotation for standard and Kitaev Shor."
        )
    )
    parser.add_argument("N", type=int, help="Composite integer")
    add_base_arguments(parser)
    parser.add_argument(
        "--algorithm",
        nargs="+",
        choices=ALGORITHM_CHOICES,
        dest="algorithms",
        help="One or both algorithms to include (default: both)",
    )
    parser.add_argument(
        "--overrotation",
        nargs="+",
        type=float,
        default=None,
        metavar="EPSILON",
        help="Explicit epsilon values; overrides the evenly spaced sweep",
    )
    parser.add_argument(
        "--min-overrotation",
        type=float,
        default=DEFAULT_MIN_OVERROTATION,
    )
    parser.add_argument(
        "--max-overrotation",
        type=float,
        default=DEFAULT_MAX_OVERROTATION,
    )
    parser.add_argument("--num-points", type=int, default=DEFAULT_NUM_POINTS)
    parser.add_argument("--bits", type=int, default=None, help="Phase-bit count t")
    parser.add_argument(
        "--trials",
        type=int,
        default=DEFAULT_TRIALS,
        help="Total Monte Carlo trials per point per algorithm, including in random-base mode",
    )
    add_postprocessing_arguments(parser)
    parser.add_argument("--work-qubits", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed")
    parser.add_argument(
        "--max-statevector-amplitudes",
        type=int,
        default=DEFAULT_MAX_STATEVECTOR_AMPLITUDES,
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--data-output", type=Path, default=None)
    return parser


def main() -> None:
    start_time = time.perf_counter()
    parser = build_argument_parser()
    args = parser.parse_args()
    num_phase_bits = default_num_phase_bits(args.N) if args.bits is None else args.bits

    try:
        ekera_config = ekera_config_from_arguments(args)
        algorithms = normalize_algorithms(args.algorithms)
        overrotations = build_overrotation_values(
            args.overrotation,
            args.min_overrotation,
            args.max_overrotation,
            args.num_points,
        )
        a = validate_base_selection(
            args.N, args.a, num_phase_bits, args.base_mode, args.order_filter
        )
        effective_work_qubits = validate_statevector_budget(
            algorithms,
            args.N,
            num_phase_bits,
            args.work_qubits,
            args.max_statevector_amplitudes,
        )
        if args.trials < 1:
            raise ValueError("trials must be >= 1")
        base_schedule = (
            RandomBaseSchedule.sample(args.N, args.trials, args.seed, args.order_filter)
            if args.base_mode == "random"
            else None
        )
        true_order = multiplicative_order(a, args.N) if a is not None else None
    except ValueError as exc:
        parser.error(str(exc))

    stem = f"coherent_iqft_order_recovery_N{args.N}_{base_filename_token(a, base_schedule)}_t{num_phase_bits}"
    stem += order_filter_suffix(args.order_filter)
    stem += postprocessing_filename_suffix(args.postprocess, ekera_config)
    output_path = args.output or DEFAULT_FIGURE_DIR / f"{stem}.png"
    data_path = args.data_output or DEFAULT_DATA_DIR / f"{stem}.csv"

    seed_rng = np.random.default_rng(
        args.seed if base_schedule is None else base_schedule.seed_entropy
    )
    rows = []
    for algorithm in algorithms:
        for overrotation in overrotations:
            sample_rng = np.random.default_rng(int(seed_rng.integers(0, 2**63 - 1)))
            successes, probability, standard_error = estimate_exact_order_success(
                algorithm=algorithm,
                N=args.N,
                a=a,
                true_order=true_order,
                num_phase_bits=num_phase_bits,
                overrotation=overrotation,
                trials=args.trials,
                rng=sample_rng,
                postprocess_mode=args.postprocess,
                num_work_qubits=effective_work_qubits,
                ekera_config=ekera_config,
                base_schedule=base_schedule,
            )
            rows.append(
                {
                    "algorithm": algorithm,
                    "coherent_overrotation": overrotation,
                    "successful_trials": successes,
                    "trials": args.trials,
                    "success_probability": probability,
                    "standard_error": standard_error,
                    "true_order": true_order,
                    "num_phase_bits": num_phase_bits,
                    **postprocessing_metadata(args.postprocess, ekera_config),
                    **base_selection_metadata(
                        args.N, a, base_schedule, data_path, args.order_filter
                    ),
                }
            )

    save_success_data(data_path, rows)
    if base_schedule is not None:
        metadata_path = base_schedule.save_metadata(
            data_path,
            algorithms=algorithms,
            coherent_overrotations=overrotations,
            num_phase_bits=num_phase_bits,
            postprocess_mode=args.postprocess,
            ekera_config=None if ekera_config is None else ekera_config.to_dict(),
            noise_model="systematic_fractional_overrotation",
            num_work_qubits=effective_work_qubits,
        )
        print(f"saved base metadata: {metadata_path}")
    plot_success_curves(
        rows,
        algorithms=algorithms,
        N=args.N,
        a=a,
        true_order=true_order,
        num_phase_bits=num_phase_bits,
        output_path=output_path,
        postprocess_mode=args.postprocess,
        ekera_config=ekera_config,
        order_filter=args.order_filter,
    )
    print(f"saved figure: {output_path}")
    print(f"saved data: {data_path}")
    print(f"total_elapsed_seconds: {time.perf_counter() - start_time:.3f}")


if __name__ == "__main__":
    main()
