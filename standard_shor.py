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
from shor_standard.analytic_sampling import qpe_window_mass_diagnostics
from shor_standard.backends import (
    ANALYTIC_STANDARD_BACKEND,
    STANDARD_BACKEND_CHOICES,
    STATEVECTOR_STANDARD_BACKEND,
)
from shor_standard.shor import shor_attempt, shor_factor


def main():
    start_time = time.perf_counter()

    parser = argparse.ArgumentParser(
        description="Standard Shor simulator with a t-qubit control register"
    )
    parser.add_argument("N", type=int, help="Integer to factor")
    parser.add_argument("--a", type=int, default=None, help="Base a to use")
    parser.add_argument(
        "--control-qubits",
        "--bits",
        dest="num_control_qubits",
        type=int,
        default=None,
        help=(
            "Number t of control-register qubits. If omitted, the default is "
            "2 * ceil(log2(N)) + 1."
        ),
    )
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
        "--standard-backend",
        choices=STANDARD_BACKEND_CHOICES,
        default="statevector",
        help=(
            "Backend for standard phase estimation. 'statevector' simulates the "
            "full control/work state; 'analytic' samples from the order-based "
            "distribution in a truncated local window; 'eigenphase' samples the "
            "exact ideal distribution sequentially in O(t). The latter two support "
            "measurement bit-flip errors only."
        ),
    )
    parser.add_argument(
        "--analytic-window",
        type=int,
        default=100,
        help=(
            "Number of integer outcomes on each side of a standard-QPE peak to "
            "include when --standard-backend analytic is used."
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
        help=(
            "Statevector backend only: physical work-register frame used by "
            "the modular-unitary blocks"
        ),
    )
    parser.add_argument(
        "--measurement-bitflip-error",
        nargs="?",
        const=MEASUREMENT_BITFLIP_SINGLE_TOKEN,
        default=None,
        metavar="P",
        help=(
            "Enable final control-register measurement bit-flip errors. Use "
            "without a value for exactly one random bit-flip, or provide P in "
            "[0,1] for independent per-bit flips."
        ),
    )
    parser.add_argument(
        "--controlled-unitary-depolarizing-error",
        type=float,
        default=None,
        metavar="P",
        help=(
            "Statevector backend only: after each controlled-U block, with "
            "probability P in [0,1], apply a random X/Y/Z to one random "
            "work-register qubit."
        ),
    )
    parser.add_argument(
        "--controlled-unitary-per-qubit-depolarizing-error",
        type=float,
        default=None,
        metavar="P",
        help=(
            "Statevector backend only: after each controlled-U block, each "
            "work-register qubit independently gets a random X/Y/Z error with "
            "probability P in [0,1]."
        ),
    )
    parser.add_argument(
        "--inverse-qft-coherent-overrotation",
        type=float,
        default=None,
        metavar="EPSILON",
        help=(
            "Statevector backend only: systematically replace every inverse-QFT "
            "rotation angle theta by (1 + EPSILON) * theta."
        ),
    )
    parser.add_argument(
        "--inverse-qft-two-qubit-angle-error-stddev",
        type=float,
        default=None,
        metavar="SIGMA2Q",
        help=(
            "Statevector backend only: add an independent N(0, SIGMA2Q^2) "
            "absolute angle error, in radians, to each of the t(t-1)/2 "
            "controlled-phase rotations."
        ),
    )

    add_control_error_arguments(parser)
    args = parser.parse_args()
    if args.analytic_window < 0:
        parser.error("--analytic-window must be >= 0")

    rng = np.random.default_rng(args.seed)
    try:
        effective_num_bits = (
            args.num_control_qubits if args.num_control_qubits is not None
            else default_num_phase_bits(args.N)
        )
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
                inverse_qft_two_qubit_angle_error_stddev=args.inverse_qft_two_qubit_angle_error_stddev,
            )
        )
    except ValueError as exc:
        parser.error(str(exc))

    if error_config.control_errors and args.standard_backend != STATEVECTOR_STANDARD_BACKEND:
        parser.error("control-qubit faults require --standard-backend statevector")

    if (
        args.work_register_frame != COMPUTATIONAL_WORK_REGISTER_FRAME
        and args.standard_backend != STATEVECTOR_STANDARD_BACKEND
    ):
        parser.error("Hadamard work-register frame requires --standard-backend statevector")

    if args.standard_backend != STATEVECTOR_STANDARD_BACKEND and (
        error_config.controlled_unitary_depolarizing_probability is not None
        or error_config.controlled_unitary_per_qubit_depolarizing_probability
        is not None
    ):
        parser.error(
            "controlled-unitary depolarizing errors require "
            "--standard-backend statevector; order-based backends sample ideal "
            "outcomes from the true order and have no work state to perturb"
        )

    if args.standard_backend != STATEVECTOR_STANDARD_BACKEND and (
        error_config.inverse_qft_coherent_overrotation not in (None, 0.0)
        or error_config.inverse_qft_two_qubit_angle_error_stddev not in (None, 0.0)
    ):
        parser.error(
            "coherent inverse-QFT errors require --standard-backend statevector"
        )

    if args.a is None:
        result = shor_factor(
            N=args.N,
            max_attempts=args.attempts,
            num_control_qubits=args.num_control_qubits,
            rng=rng,
            postprocess_mode=args.postprocess,
            error_config=error_config,
            standard_backend=args.standard_backend,
            analytic_window=args.analytic_window,
            work_register_frame=args.work_register_frame,
            ekera_config=ekera_config,
        )
    else:
        result = shor_attempt(
            N=args.N,
            a=args.a,
            num_control_qubits=args.num_control_qubits,
            rng=rng,
            postprocess_mode=args.postprocess,
            error_config=error_config,
            standard_backend=args.standard_backend,
            analytic_window=args.analytic_window,
            work_register_frame=args.work_register_frame,
            ekera_config=ekera_config,
        )

    if (
        args.standard_backend == ANALYTIC_STANDARD_BACKEND
        and "sampling_order" in result
    ):
        diagnostics = qpe_window_mass_diagnostics(
            order=result["sampling_order"],
            num_control_qubits=result["num_control_qubits"],
            window=args.analytic_window,
        )
        result.update(
            {
                "analytic_window_min_captured_mass": diagnostics.min_mass,
                "analytic_window_mean_captured_mass": diagnostics.mean_mass,
                "analytic_window_max_captured_mass": diagnostics.max_mass,
                "analytic_window_worst_eigenphase_numerator": (
                    diagnostics.worst_eigenphase_numerator
                ),
            }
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
