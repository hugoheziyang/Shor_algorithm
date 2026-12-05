from __future__ import annotations
# ruff: noqa: E402

import argparse
import csv
import os
import sys
import time
from collections import Counter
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
    bits_to_integer,
    ekera_config_from_arguments,
    normalize_algorithms,
    postprocessing_filename_suffix,
    postprocessing_metadata,
    run_order_attempt,
    validate_overrotations,
    validate_statevector_budget,
)
from shor_common.classical_post import EkeraPostprocessingConfig
from graphs.coherent_error.order_filters import order_filter_suffix
from shor_common.shor_utils import default_num_phase_bits


DEFAULT_TRIALS = 1000
DEFAULT_OVERROTATIONS = (0.0, 0.05)


def sample_phase_distribution(
    algorithm: str,
    N: int,
    a: int | None,
    num_phase_bits: int,
    overrotation: float,
    trials: int,
    rng,
    postprocess_mode: str = "one_shot",
    num_work_qubits: int | None = None,
    ekera_config: EkeraPostprocessingConfig | None = None,
    base_schedule: RandomBaseSchedule | None = None,
) -> np.ndarray:
    if trials < 1:
        raise ValueError("trials must be >= 1")
    if base_schedule is not None:
        base_schedule.validate_run(N, trials)
    elif a is None:
        raise ValueError("a is required without a random base schedule")

    counts = Counter()
    for trial in range(trials):
        trial_a = a if base_schedule is None else base_schedule.trial(trial)[0]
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
        counts[bits_to_integer(result["bits"])] += 1

    probabilities = np.zeros(2**num_phase_bits, dtype=float)
    for outcome, count in counts.items():
        probabilities[outcome] = count / trials
    return probabilities


def save_distribution_data(
    path: Path,
    samples: dict[tuple[str, float], np.ndarray],
    num_phase_bits: int,
    trials: int,
    postprocess_mode: str = "one_shot",
    ekera_config: EkeraPostprocessingConfig | None = None,
    base_metadata: dict | None = None,
) -> None:
    metadata = postprocessing_metadata(postprocess_mode, ekera_config)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "algorithm",
                "coherent_overrotation",
                "outcome_integer",
                "phase_estimate",
                "count",
                "probability",
                *POSTPROCESSING_DATA_FIELDS,
                *BASE_DATA_FIELDS,
            ),
        )
        writer.writeheader()
        Q = 2**num_phase_bits
        for (algorithm, overrotation), probabilities in samples.items():
            for outcome, probability in enumerate(probabilities):
                writer.writerow(
                    {
                        "algorithm": algorithm,
                        "coherent_overrotation": overrotation,
                        "outcome_integer": outcome,
                        "phase_estimate": outcome / Q,
                        "count": int(round(probability * trials)),
                        "probability": probability,
                        **metadata,
                        **(base_metadata or {}),
                    }
                )


def plot_distributions(
    samples: dict[tuple[str, float], np.ndarray],
    N: int,
    a: int | None,
    num_phase_bits: int,
    output_path: Path,
    order_filter: str = "all",
) -> None:
    figure, axis = plt.subplots(figsize=(10, 5.5))
    Q = 2**num_phase_bits
    phases = np.arange(Q) / Q
    overrotations = list(dict.fromkeys(epsilon for _, epsilon in samples))
    styles = ("-", "--", "-.", ":")
    rotation_styles = {
        epsilon: styles[index % len(styles)]
        for index, epsilon in enumerate(overrotations)
    }
    for (algorithm, overrotation), probabilities in samples.items():
        axis.plot(
            phases,
            probabilities,
            drawstyle="steps-mid",
            linewidth=1.4,
            color=ALGORITHM_COLORS[algorithm],
            linestyle=rotation_styles[overrotation],
            label=(
                f"{algorithm_display_label(algorithm)}, "
                rf"$\epsilon={overrotation:g}$"
            ),
        )

    axis.set(
        xlim=(0.0, 1.0),
        xlabel=r"Measured phase $y/2^t$",
        ylabel="Empirical probability",
        title=(
            f"Coherent inverse-QFT overrotation: N={N}, {base_display_label(a, order_filter=order_filter)}, t={num_phase_bits}\n"
            rf"$\theta\mapsto(1+\epsilon)\theta$ at "
            rf"$t(t-1)/2={num_phase_bits * (num_phase_bits - 1) // 2}$ locations"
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
            "Compare standard and Kitaev phase-estimation distributions under "
            "systematic coherent inverse-QFT overrotation."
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
        default=list(DEFAULT_OVERROTATIONS),
        metavar="EPSILON",
        help="Fractional angle errors in theta -> (1 + epsilon) theta",
    )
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
        overrotations = validate_overrotations(args.overrotation)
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
    except ValueError as exc:
        parser.error(str(exc))

    stem = f"coherent_iqft_phase_distribution_N{args.N}_{base_filename_token(a, base_schedule)}_t{num_phase_bits}"
    stem += order_filter_suffix(args.order_filter)
    stem += postprocessing_filename_suffix(args.postprocess, ekera_config)
    output_path = args.output or DEFAULT_FIGURE_DIR / f"{stem}.png"
    data_path = args.data_output or DEFAULT_DATA_DIR / f"{stem}.csv"

    seed_rng = np.random.default_rng(
        args.seed if base_schedule is None else base_schedule.seed_entropy
    )
    samples = {}
    for algorithm in algorithms:
        for overrotation in overrotations:
            sample_rng = np.random.default_rng(int(seed_rng.integers(0, 2**63 - 1)))
            probabilities = sample_phase_distribution(
                algorithm=algorithm,
                N=args.N,
                a=a,
                num_phase_bits=num_phase_bits,
                overrotation=overrotation,
                trials=args.trials,
                rng=sample_rng,
                postprocess_mode=args.postprocess,
                num_work_qubits=effective_work_qubits,
                ekera_config=ekera_config,
                base_schedule=base_schedule,
            )
            samples[(algorithm, overrotation)] = probabilities

    save_distribution_data(
        data_path,
        samples,
        num_phase_bits,
        args.trials,
        postprocess_mode=args.postprocess,
        ekera_config=ekera_config,
        base_metadata=base_selection_metadata(
            args.N, a, base_schedule, data_path, args.order_filter
        ),
    )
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
    plot_distributions(
        samples,
        N=args.N,
        a=a,
        num_phase_bits=num_phase_bits,
        output_path=output_path,
        order_filter=args.order_filter,
    )
    print(f"saved figure: {output_path}")
    print(f"saved data: {data_path}")
    print(f"total_elapsed_seconds: {time.perf_counter() - start_time:.3f}")


if __name__ == "__main__":
    main()
