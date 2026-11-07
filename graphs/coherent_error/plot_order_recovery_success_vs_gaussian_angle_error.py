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


from graphs.coherent_error.common import (
    ALGORITHM_CHOICES,
    DEFAULT_DATA_DIR,
    DEFAULT_FIGURE_DIR,
    DEFAULT_MAX_STATEVECTOR_AMPLITUDES,
    KITAEV_ALGORITHM,
    STANDARD_ALGORITHM,
    normalize_algorithms,
    run_gaussian_angle_error_order_attempt,
    validate_angle_error_stddevs,
    validate_instance,
    validate_statevector_budget,
)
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
    a: int,
    true_order: int,
    num_phase_bits: int,
    angle_error_stddev: float,
    trials: int,
    rng,
    postprocess_mode: str = "one_shot",
    num_work_qubits: int | None = None,
) -> tuple[int, float, float]:
    if trials < 1:
        raise ValueError("trials must be >= 1")

    successes = 0
    for _ in range(trials):
        result = run_gaussian_angle_error_order_attempt(
            algorithm=algorithm,
            N=N,
            a=a,
            num_phase_bits=num_phase_bits,
            angle_error_stddev=angle_error_stddev,
            rng=rng,
            postprocess_mode=postprocess_mode,
            num_work_qubits=num_work_qubits,
        )
        successes += result["order"] == true_order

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
            ),
        )
        writer.writeheader()
        writer.writerows(rows)


def plot_success_curves(
    rows: list[dict],
    algorithms: list[str],
    N: int,
    a: int,
    true_order: int,
    num_phase_bits: int,
    output_path: Path,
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
            label=curve_label(algorithm, num_phase_bits),
        )
        axis.fill_between(
            x,
            np.maximum(0.0, y - error),
            np.minimum(1.0, y + error),
            alpha=0.15,
        )

    axis.set(
        ylim=(0.0, 1.0),
        xlabel=r"Gaussian absolute angle-error std. dev. $\sigma$ (radians)",
        ylabel="Exact-order recovery probability",
        title=(
            f"Physical inverse-QFT angle noise: N={N}, a={a}, "
            f"r={true_order}, t={num_phase_bits}"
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
    parser.add_argument("--a", type=int, default=2, help="Coprime modular base")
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
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    parser.add_argument(
        "--postprocess",
        choices=("one_shot", "rescue"),
        default="one_shot",
    )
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
        algorithms = normalize_algorithms(args.algorithms)
        stddevs = build_angle_error_stddev_values(
            args.sigma,
            args.min_sigma,
            args.max_sigma,
            args.num_points,
        )
        validate_instance(args.N, args.a, num_phase_bits)
        effective_work_qubits = validate_statevector_budget(
            algorithms,
            args.N,
            num_phase_bits,
            args.work_qubits,
            args.max_statevector_amplitudes,
        )
        if args.trials < 1:
            raise ValueError("trials must be >= 1")
        true_order = multiplicative_order(args.a, args.N)
    except ValueError as exc:
        parser.error(str(exc))

    stem = f"gaussian_iqft_angle_error_order_recovery_N{args.N}_a{args.a}_t{num_phase_bits}"
    output_path = args.output or DEFAULT_FIGURE_DIR / f"{stem}.png"
    data_path = args.data_output or DEFAULT_DATA_DIR / f"{stem}.csv"

    seed_rng = np.random.default_rng(args.seed)
    rows = []
    for algorithm in algorithms:
        for stddev in stddevs:
            sample_rng = np.random.default_rng(int(seed_rng.integers(0, 2**63 - 1)))
            successes, probability, standard_error = estimate_exact_order_success(
                algorithm=algorithm,
                N=args.N,
                a=args.a,
                true_order=true_order,
                num_phase_bits=num_phase_bits,
                angle_error_stddev=stddev,
                trials=args.trials,
                rng=sample_rng,
                postprocess_mode=args.postprocess,
                num_work_qubits=effective_work_qubits,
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
                }
            )

    save_success_data(data_path, rows)
    plot_success_curves(
        rows,
        algorithms=algorithms,
        N=args.N,
        a=args.a,
        true_order=true_order,
        num_phase_bits=num_phase_bits,
        output_path=output_path,
    )
    print(f"saved figure: {output_path}")
    print(f"saved data: {data_path}")
    print(f"total_elapsed_seconds: {time.perf_counter() - start_time:.3f}")


if __name__ == "__main__":
    main()
