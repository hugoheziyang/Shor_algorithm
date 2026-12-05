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
    KITAEV_ALGORITHM,
    POSTPROCESSING_DATA_FIELDS,
    STANDARD_ALGORITHM,
    add_postprocessing_arguments,
    ekera_config_from_arguments,
    normalize_algorithms,
    postprocessing_display_label,
    postprocessing_filename_suffix,
    postprocessing_metadata,
    run_gaussian_angle_error_order_attempt,
    validate_angle_error_stddevs,
    validate_statevector_budget,
)
from shor_common.classical_post import EkeraPostprocessingConfig
from graphs.coherent_error.order_filters import order_filter_suffix
from shor_common.shor_utils import default_num_phase_bits
from shor_standard.analytic_sampling import multiplicative_order


DEFAULT_TRIALS = 1000
DEFAULT_MIN_SIGMA = 0.0
DEFAULT_MAX_SIGMA = 0.1
DEFAULT_NUM_POINTS = 21


def build_angle_error_stddev_values(
    explicit_values,
    minimum: float,
    maximum: float,
    num_points: int,
) -> list[float]:
    if explicit_values is not None:
        return validate_angle_error_stddevs(explicit_values)
    if not np.isfinite(minimum) or not np.isfinite(maximum):
        raise ValueError("sigma bounds must be finite")
    if minimum < 0.0:
        raise ValueError("min_sigma must be >= 0")
    if minimum > maximum:
        raise ValueError("min_sigma must not exceed max_sigma")
    if num_points < 1:
        raise ValueError("num_points must be >= 1")
    return list(np.linspace(minimum, maximum, num_points))


def inverse_qft_angle_error_location_count(
    algorithm: str,
    num_phase_bits: int,
) -> int:
    if num_phase_bits < 1:
        raise ValueError("num_phase_bits must be >= 1")
    if algorithm == KITAEV_ALGORITHM:
        return num_phase_bits - 1
    if algorithm == STANDARD_ALGORITHM:
        return num_phase_bits * (num_phase_bits - 1) // 2
    raise ValueError(f"unknown algorithm: {algorithm}")


def gate_type_for_algorithm(algorithm: str) -> str:
    if algorithm == KITAEV_ALGORITHM:
        return "single_qubit_compiled_feedback"
    if algorithm == STANDARD_ALGORITHM:
        return "two_qubit_controlled_phase"
    raise ValueError(f"unknown algorithm: {algorithm}")


def curve_label(algorithm: str, num_phase_bits: int) -> str:
    locations = inverse_qft_angle_error_location_count(
        algorithm,
        num_phase_bits,
    )
    if algorithm == KITAEV_ALGORITHM:
        return rf"Kitaev: $\sigma_{{1q}}$ ({locations} 1q rotations)"
    return rf"Standard: $\sigma_{{2q}}$ ({locations} 2q rotations)"


def estimate_exact_order_success(
    algorithm: str,
    N: int,
    a: int | None,
    true_order: int | None,
    num_phase_bits: int,
    angle_error_stddev: float,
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
        result = run_gaussian_angle_error_order_attempt(
            algorithm=algorithm,
            N=N,
            a=trial_a,
            num_phase_bits=num_phase_bits,
            angle_error_stddev=angle_error_stddev,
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
                "gate_type",
                "sigma_radians",
                "num_error_locations",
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
        x = np.array([row["sigma_radians"] for row in selected])
        y = np.array([row["success_probability"] for row in selected])
        error = np.array([row["standard_error"] for row in selected])
        axis.plot(
            x,
            y,
            marker="o",
            color=ALGORITHM_COLORS[algorithm],
            label=curve_label(algorithm, num_phase_bits),
        )
        axis.fill_between(
            x,
            np.maximum(0.0, y - error),
            np.minimum(1.0, y + error),
            color=ALGORITHM_COLORS[algorithm],
            alpha=0.15,
        )

    axis.set(
        ylim=(0.0, 1.0),
        xlabel=r"Gaussian absolute angle-error std. dev. $\sigma$ (radians)",
        ylabel="Exact-order recovery probability",
        title=(
            f"Physical inverse-QFT angle noise: N={N}, "
            f"{base_display_label(a, true_order, order_filter)}, t={num_phase_bits}\n"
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
            "Plot exact-order recovery against independent Gaussian absolute "
            "inverse-QFT rotation-angle errors. Kitaev uses sigma_1q at t-1 "
            "compiled one-qubit rotations; standard QPE uses sigma_2q at "
            "t(t-1)/2 controlled-phase rotations."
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
        "--sigma",
        nargs="+",
        type=float,
        default=None,
        metavar="RADIANS",
        help="Explicit sigma values; overrides the evenly spaced sweep",
    )
    parser.add_argument("--min-sigma", type=float, default=DEFAULT_MIN_SIGMA)
    parser.add_argument("--max-sigma", type=float, default=DEFAULT_MAX_SIGMA)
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
    from graphs.coherent_error.rotation_cli import add_trajectory_arguments

    add_trajectory_arguments(parser)
    return parser


def main() -> None:
    start_time = time.perf_counter()
    parser = build_argument_parser()
    args = parser.parse_args()
    if args.backend == "trajectory":
        from graphs.coherent_error.rotation_cli import baseline_main

        baseline_main(args, parser=parser, start_time=start_time)
        return
    if (
        args.noise_representation != "gaussian"
        or args.x_axis != "sigma"
        or args.probabilities is not None
    ):
        parser.error(
            "discrete/compare noise and probability-axis plots require --backend trajectory"
        )
    num_phase_bits = default_num_phase_bits(args.N) if args.bits is None else args.bits

    try:
        ekera_config = ekera_config_from_arguments(args)
        algorithms = normalize_algorithms(args.algorithms)
        stddevs = build_angle_error_stddev_values(
            args.sigma,
            args.min_sigma,
            args.max_sigma,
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

    stem = f"gaussian_iqft_angle_error_order_recovery_N{args.N}_{base_filename_token(a, base_schedule)}_t{num_phase_bits}"
    stem += order_filter_suffix(args.order_filter)
    stem += postprocessing_filename_suffix(args.postprocess, ekera_config)
    output_path = args.output or DEFAULT_FIGURE_DIR / f"{stem}.png"
    data_path = args.data_output or DEFAULT_DATA_DIR / f"{stem}.csv"

    seed_rng = np.random.default_rng(
        args.seed if base_schedule is None else base_schedule.seed_entropy
    )
    rows = []
    for algorithm in algorithms:
        for stddev in stddevs:
            sample_rng = np.random.default_rng(int(seed_rng.integers(0, 2**63 - 1)))
            successes, probability, standard_error = estimate_exact_order_success(
                algorithm=algorithm,
                N=args.N,
                a=a,
                true_order=true_order,
                num_phase_bits=num_phase_bits,
                angle_error_stddev=stddev,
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
                    "gate_type": gate_type_for_algorithm(algorithm),
                    "sigma_radians": stddev,
                    "num_error_locations": inverse_qft_angle_error_location_count(
                        algorithm,
                        num_phase_bits,
                    ),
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
            sigma_radians=stddevs,
            num_phase_bits=num_phase_bits,
            postprocess_mode=args.postprocess,
            ekera_config=None if ekera_config is None else ekera_config.to_dict(),
            noise_model="independent_gaussian_physical_rotation_errors",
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
