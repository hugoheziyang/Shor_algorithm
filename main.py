import argparse
import time
import numpy as np

from shor_common.classical_post import (
    EkeraPostprocessingConfig,
    validate_ekera_postprocessing_config,
)
from shor_common.control_error_cli import add_control_error_arguments, print_control_error_report
from shor_common.control_errors import validate_control_errors
from shor_common.errors import (
    ErrorConfig,
    MEASUREMENT_BITFLIP_SINGLE_TOKEN,
    parse_measurement_bitflip_error_arg,
    validate_error_config,
)
from shor_common.shor_utils import VALID_POSTPROCESS_MODES, default_num_phase_bits
from shor_common.work_register_frames import (
    COMPUTATIONAL_WORK_REGISTER_FRAME,
    WORK_REGISTER_FRAME_CHOICES,
)
from shor_one_qubit.shor import shor_factor, shor_attempt


def main():
    start_time = time.perf_counter()

    parser = argparse.ArgumentParser(description="One-control-qubit Shor simulator")
    parser.add_argument("N", type=int, help="Integer to factor")
    parser.add_argument("--a", type=int, default=None, help="Base a to use")
    parser.add_argument("--bits", type=int, default=None, help="Number of phase bits")
    parser.add_argument(
        "--attempts",
        type=int,
        default=None,
        help=(
            "Maximum number of attempts (default: 1 for one_shot/ekera, "
            "10 for rescue)"
        ),
    )
    parser.add_argument(
        "--postprocess",
        choices=VALID_POSTPROCESS_MODES,
        default="one_shot",
        help="Classical post-processing mode after phase estimation",
    )
    parser.add_argument(
        "--ekera-frequency-bound",
        type=int,
        default=10,
        metavar="B",
        help="For --postprocess ekera, solve measured frequencies j-B through j+B",
    )
    parser.add_argument(
        "--ekera-smoothness-multiplier",
        type=float,
        default=10.0,
        metavar="C",
        help="For --postprocess ekera, use the cm-smooth missing-factor bound",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed for reproducibility",
    )
    parser.add_argument(
        "--work-register-frame",
        choices=WORK_REGISTER_FRAME_CHOICES,
        default=COMPUTATIONAL_WORK_REGISTER_FRAME,
        help="Physical work-register frame used by the modular-unitary blocks",
    )
    parser.add_argument(
        "--measurement-bitflip-error",
        nargs="?",
        const=MEASUREMENT_BITFLIP_SINGLE_TOKEN,
        default=None,
        metavar="P",
        help=(
            "Enable measurement bit-flip errors. Use without a value for "
            "exactly one random bit-flip per iterative phase-estimation run, "
            "or provide P in [0,1] for independent per-detection bit-flips."
        ),
    )
    parser.add_argument(
        "--controlled-unitary-depolarizing-error",
        type=float,
        default=None,
        metavar="P",
        help=(
            "Enable trajectory depolarizing errors after each controlled-U block. "
            "With probability P in [0,1], apply a random X/Y/Z to one random "
            "work-register qubit."
        ),
    )
    parser.add_argument(
        "--controlled-unitary-per-qubit-depolarizing-error",
        type=float,
        default=None,
        metavar="P",
        help=(
            "Enable trajectory depolarizing errors after each controlled-U block. "
            "Each work-register qubit independently gets a random X/Y/Z error "
            "with probability P in [0,1]."
        ),
    )
    parser.add_argument(
        "--inverse-qft-coherent-overrotation",
        type=float,
        default=None,
        metavar="EPSILON",
        help=(
            "Systematically replace every inverse-QFT rotation angle theta "
            "by (1 + EPSILON) * theta at all t(t-1)/2 logical locations."
        ),
    )
    parser.add_argument(
        "--inverse-qft-single-qubit-angle-error-stddev",
        type=float,
        default=None,
        metavar="SIGMA1Q",
        help=(
            "Add an independent N(0, SIGMA1Q^2) absolute angle error, in "
            "radians, to each of the t-1 compiled single-qubit inverse-QFT "
            "feedback rotations."
        ),
    )

    add_control_error_arguments(parser)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    try:
        effective_num_bits = args.bits if args.bits is not None else default_num_phase_bits(args.N)
        control_errors = validate_control_errors(args.control_errors, effective_num_bits)
        ekera_config = validate_ekera_postprocessing_config(
            EkeraPostprocessingConfig(
                frequency_search_bound=args.ekera_frequency_bound,
                smoothness_multiplier=args.ekera_smoothness_multiplier,
            )
        )
        measurement_error_config = parse_measurement_bitflip_error_arg(
            args.measurement_bitflip_error
        )
        error_config = validate_error_config(
            ErrorConfig(
                control_errors=control_errors,
                measurement_bitflip=measurement_error_config.measurement_bitflip,
                measurement_bitflip_probability=measurement_error_config.measurement_bitflip_probability,
                controlled_unitary_depolarizing_probability=args.controlled_unitary_depolarizing_error,
                controlled_unitary_per_qubit_depolarizing_probability=args.controlled_unitary_per_qubit_depolarizing_error,
                inverse_qft_coherent_overrotation=args.inverse_qft_coherent_overrotation,
                inverse_qft_single_qubit_angle_error_stddev=args.inverse_qft_single_qubit_angle_error_stddev,
            )
        )
    except ValueError as exc:
        parser.error(str(exc))

    if args.a is None:
        result = shor_factor(
            N=args.N,
            max_attempts=args.attempts,
            num_phase_bits=args.bits,
            rng=rng,
            postprocess_mode=args.postprocess,
            error_config=error_config,
            work_register_frame=args.work_register_frame,
            ekera_config=ekera_config,
        )
    else:
        result = shor_attempt(
            N=args.N,
            a=args.a,
            num_phase_bits=args.bits,
            rng=rng,
            postprocess_mode=args.postprocess,
            error_config=error_config,
            work_register_frame=args.work_register_frame,
            ekera_config=ekera_config,
        )

    print_control_error_report(error_config.control_errors, effective_num_bits)
    print("Result:")
    for key, value in result.items():
        if key == "final_work_state":
            print(f"{key}: <state vector omitted>")
        else:
            print(f"{key}: {value}")
    print(f"time_taken_seconds: {time.perf_counter() - start_time:.3f}")


if __name__ == "__main__":
    main()
