import math

import numpy as np

from shor_common.classical_post import (
    EkeraPostprocessingConfig,
    shor_factors_from_order,
    validate_ekera_postprocessing_config,
)
from shor_common.errors import choose_measurement_bitflip_mask, validate_error_config
from shor_common.control_errors import validate_control_errors
from shor_common.modular_unitaries import (
    IDENTITY_WORK_UNITARY_EXTENSION,
    register_size,
    validate_padding_phase_radians,
    validate_work_register_size,
    validate_work_unitary_extension,
    work_dim,
)
from shor_common.shor_utils import (
    choose_random_a,
    default_max_attempts,
    default_num_phase_bits,
    is_even,
    is_trivial_case,
    make_basis_state,
    make_controlled_power_factory,
    perfect_power_decomposition,
    recover_order_with_mode,
    validate_postprocess_mode,
)
from shor_common.work_register_frames import (
    COMPUTATIONAL_WORK_REGISTER_FRAME,
    apply_work_register_frame,
    validate_work_register_frame,
)

from .analytic_sampling import (
    multiplicative_order,
    sample_standard_phase_bits_from_order,
    sample_standard_phase_bits_from_order_eigenphase,
    validate_analytic_error_config,
)
from .backends import (
    ANALYTIC_STANDARD_BACKEND,
    EIGENPHASE_STANDARD_BACKEND,
    STATEVECTOR_STANDARD_BACKEND,
    validate_standard_backend,
)
from .phase_estimation import standard_phase_estimation


def default_num_control_qubits(N: int) -> int:
    """
    Default number t of control qubits for standard phase estimation.
    """
    return default_num_phase_bits(N)


def shor_order_finding_attempt(
    N: int,
    a: int,
    num_control_qubits: int,
    rng=None,
    postprocess_mode: str = "one_shot",
    error_config=None,
    standard_backend: str = STATEVECTOR_STANDARD_BACKEND,
    analytic_window: int = 100,
    num_work_qubits: int | None = None,
    padding_phase_radians: float = 0.0,
    work_unitary_extension: str = IDENTITY_WORK_UNITARY_EXTENSION,
    work_register_frame: str = COMPUTATIONAL_WORK_REGISTER_FRAME,
    ekera_config: EkeraPostprocessingConfig | None = None,
) -> dict:
    """
    Run one textbook phase-estimation attempt for U_a and recover the order.
    """
    postprocess_mode = validate_postprocess_mode(postprocess_mode)
    recover_kwargs = {}
    if postprocess_mode == "ekera":
        ekera_config = validate_ekera_postprocessing_config(ekera_config)
        recover_kwargs["ekera_config"] = ekera_config
    standard_backend = validate_standard_backend(standard_backend)
    error_config = validate_error_config(error_config)
    validate_control_errors(error_config.control_errors, num_control_qubits)
    padding_phase_radians = validate_padding_phase_radians(
        padding_phase_radians
    )
    work_unitary_extension = validate_work_unitary_extension(
        work_unitary_extension
    )
    work_register_frame = validate_work_register_frame(work_register_frame)
    if rng is None:
        rng = np.random.default_rng()

    result_metadata = {}
    if standard_backend == STATEVECTOR_STANDARD_BACKEND:
        effective_num_work_qubits = validate_work_register_size(N, num_work_qubits)
        M = work_dim(N, num_work_qubits=effective_num_work_qubits)
        initial_work_state = apply_work_register_frame(
            make_basis_state(1, M),
            work_register_frame,
        )
        controlled_power_factory = make_controlled_power_factory(
            a,
            N,
            num_work_qubits=effective_num_work_qubits,
            padding_phase_radians=padding_phase_radians,
            work_unitary_extension=work_unitary_extension,
            work_register_frame=work_register_frame,
        )

        bits, phase_estimate, final_work_state = standard_phase_estimation(
            initial_work_state=initial_work_state,
            controlled_power_factory=controlled_power_factory,
            num_control_qubits=num_control_qubits,
            rng=rng,
            error_config=error_config,
        )
    else:
        if work_register_frame != COMPUTATIONAL_WORK_REGISTER_FRAME:
            raise ValueError(
                "work_register_frame is only supported by the standard "
                "statevector backend"
            )
        if padding_phase_radians != 0.0:
            raise ValueError(
                "padding_phase_radians is only supported by the standard "
                "statevector backend"
            )
        if num_work_qubits is not None:
            raise ValueError(
                "num_work_qubits is only supported by the standard statevector backend"
            )
        if work_unitary_extension != IDENTITY_WORK_UNITARY_EXTENSION:
            raise ValueError(
                "work_unitary_extension is only supported by the standard "
                "statevector backend"
            )
        effective_num_work_qubits = register_size(N)
        error_config = validate_analytic_error_config(error_config)
        true_order = multiplicative_order(a, N)
        measurement_bitflip_mask = choose_measurement_bitflip_mask(
            num_control_qubits,
            error_config=error_config,
            rng=rng,
        )
        if standard_backend == ANALYTIC_STANDARD_BACKEND:
            sample_phase_bits = sample_standard_phase_bits_from_order
            sampling_kwargs = {"window": analytic_window}
        elif standard_backend == EIGENPHASE_STANDARD_BACKEND:
            sample_phase_bits = sample_standard_phase_bits_from_order_eigenphase
            sampling_kwargs = {}
        else:  # pragma: no cover - validate_standard_backend guards this branch
            raise ValueError("unknown standard backend")
        bits, phase_estimate, sampled_integer, eigenphase_numerator = (
            sample_phase_bits(
                order=true_order,
                num_control_qubits=num_control_qubits,
                rng=rng,
                measurement_bitflip_mask=measurement_bitflip_mask,
                **sampling_kwargs,
            )
        )
        final_work_state = None
        result_metadata = {
            "sampling_order": true_order,
            "sampled_integer": sampled_integer,
            "sampled_eigenphase_numerator": eigenphase_numerator,
        }
        if standard_backend == ANALYTIC_STANDARD_BACKEND:
            result_metadata["analytic_window"] = analytic_window

    order = recover_order_with_mode(
        bits,
        a,
        N,
        postprocess_mode=postprocess_mode,
        **recover_kwargs,
    )

    result = {
        "algorithm": "standard",
        "standard_backend": standard_backend,
        "a": a,
        "num_control_qubits": num_control_qubits,
        "num_work_qubits": effective_num_work_qubits,
        "padding_phase_radians": padding_phase_radians,
        "work_unitary_extension": work_unitary_extension,
        "work_register_frame": work_register_frame,
        "bits": bits,
        "phase_estimate": phase_estimate,
        "order": order,
        "postprocess_mode": postprocess_mode,
        "error_config": error_config.to_dict(),
        "final_work_state": final_work_state,
    }
    result.update(result_metadata)
    if postprocess_mode == "ekera":
        result["ekera_config"] = ekera_config.to_dict()
    return result


def shor_attempt(
    N: int,
    a: int | None = None,
    num_control_qubits: int | None = None,
    rng=None,
    postprocess_mode: str = "one_shot",
    error_config=None,
    standard_backend: str = STATEVECTOR_STANDARD_BACKEND,
    analytic_window: int = 100,
    num_work_qubits: int | None = None,
    padding_phase_radians: float = 0.0,
    work_unitary_extension: str = IDENTITY_WORK_UNITARY_EXTENSION,
    work_register_frame: str = COMPUTATIONAL_WORK_REGISTER_FRAME,
    ekera_config: EkeraPostprocessingConfig | None = None,
) -> dict:
    """
    Perform one top-level standard Shor attempt.
    """
    postprocess_mode = validate_postprocess_mode(postprocess_mode)
    standard_backend = validate_standard_backend(standard_backend)
    error_config = validate_error_config(error_config)
    work_register_frame = validate_work_register_frame(work_register_frame)

    if is_trivial_case(N):
        raise ValueError("N must be >= 2")

    if is_even(N):
        return {
            "algorithm": "standard",
            "standard_backend": standard_backend,
            "N": N,
            "postprocess_mode": postprocess_mode,
            "error_config": error_config.to_dict(),
            "work_register_frame": work_register_frame,
            "success": True,
            "reason": "N is even",
            "factors": (2, N // 2),
        }

    pp = perfect_power_decomposition(N)
    if pp is not None:
        b, k = pp
        return {
            "algorithm": "standard",
            "standard_backend": standard_backend,
            "N": N,
            "postprocess_mode": postprocess_mode,
            "error_config": error_config.to_dict(),
            "work_register_frame": work_register_frame,
            "success": True,
            "reason": f"N is a perfect power: {b}^{k}",
            "factors": (b, N // b),
        }

    if rng is None:
        rng = np.random.default_rng()

    if num_control_qubits is None:
        num_control_qubits = default_num_control_qubits(N)

    if a is None:
        a = choose_random_a(N, rng=rng)
    else:
        if not (2 <= a <= N - 2):
            raise ValueError("a must satisfy 2 <= a <= N - 2")

    g = math.gcd(a, N)
    if g > 1:
        return {
            "algorithm": "standard",
            "standard_backend": standard_backend,
            "N": N,
            "a": a,
            "postprocess_mode": postprocess_mode,
            "error_config": error_config.to_dict(),
            "work_register_frame": work_register_frame,
            "success": True,
            "reason": "nontrivial gcd found before quantum step",
            "factors": (g, N // g),
        }

    order_finding_kwargs = dict(
        N=N,
        a=a,
        num_control_qubits=num_control_qubits,
        rng=rng,
        postprocess_mode=postprocess_mode,
        error_config=error_config,
        standard_backend=standard_backend,
        analytic_window=analytic_window,
        num_work_qubits=num_work_qubits,
        padding_phase_radians=padding_phase_radians,
        work_unitary_extension=work_unitary_extension,
        work_register_frame=work_register_frame,
    )
    if postprocess_mode == "ekera":
        order_finding_kwargs["ekera_config"] = ekera_config
    order_result = shor_order_finding_attempt(**order_finding_kwargs)

    r = order_result["order"]
    factors = shor_factors_from_order(a, r, N)
    success = factors is not None

    result = {
        "algorithm": "standard",
        "standard_backend": standard_backend,
        "N": N,
        "a": a,
        "num_control_qubits": num_control_qubits,
        "num_work_qubits": order_result["num_work_qubits"],
        "padding_phase_radians": order_result["padding_phase_radians"],
        "work_unitary_extension": order_result["work_unitary_extension"],
        "work_register_frame": order_result["work_register_frame"],
        "postprocess_mode": postprocess_mode,
        "error_config": error_config.to_dict(),
        "bits": order_result["bits"],
        "phase_estimate": order_result["phase_estimate"],
        "order": r,
        "factors": factors,
        "success": success,
        "reason": "success" if success else "order/factor extraction failed",
        "final_work_state": order_result["final_work_state"],
    }
    if standard_backend != STATEVECTOR_STANDARD_BACKEND:
        result.update({
            "sampling_order": order_result["sampling_order"],
            "sampled_integer": order_result["sampled_integer"],
            "sampled_eigenphase_numerator": order_result[
                "sampled_eigenphase_numerator"
            ],
        })
        if standard_backend == ANALYTIC_STANDARD_BACKEND:
            result["analytic_window"] = order_result["analytic_window"]
    if postprocess_mode == "ekera":
        result["ekera_config"] = order_result["ekera_config"]
    return result


def shor_factor(
    N: int,
    max_attempts: int | None = None,
    num_control_qubits: int | None = None,
    rng=None,
    postprocess_mode: str = "one_shot",
    error_config=None,
    standard_backend: str = STATEVECTOR_STANDARD_BACKEND,
    analytic_window: int = 100,
    num_work_qubits: int | None = None,
    padding_phase_radians: float = 0.0,
    work_unitary_extension: str = IDENTITY_WORK_UNITARY_EXTENSION,
    work_register_frame: str = COMPUTATIONAL_WORK_REGISTER_FRAME,
    ekera_config: EkeraPostprocessingConfig | None = None,
) -> dict:
    """
    Repeat standard Shor attempts until factors are found or attempts run out.
    """
    postprocess_mode = validate_postprocess_mode(postprocess_mode)
    standard_backend = validate_standard_backend(standard_backend)
    error_config = validate_error_config(error_config)
    work_register_frame = validate_work_register_frame(work_register_frame)

    if max_attempts is None:
        max_attempts = default_max_attempts(postprocess_mode)

    if rng is None:
        rng = np.random.default_rng()

    last_result = None

    for _ in range(max_attempts):
        attempt_kwargs = dict(
            N=N,
            a=None,
            num_control_qubits=num_control_qubits,
            rng=rng,
            postprocess_mode=postprocess_mode,
            error_config=error_config,
            standard_backend=standard_backend,
            analytic_window=analytic_window,
            num_work_qubits=num_work_qubits,
        )
        if padding_phase_radians != 0.0:
            attempt_kwargs["padding_phase_radians"] = padding_phase_radians
        if work_unitary_extension != IDENTITY_WORK_UNITARY_EXTENSION:
            attempt_kwargs["work_unitary_extension"] = work_unitary_extension
        if work_register_frame != COMPUTATIONAL_WORK_REGISTER_FRAME:
            attempt_kwargs["work_register_frame"] = work_register_frame
        if postprocess_mode == "ekera":
            attempt_kwargs["ekera_config"] = ekera_config
        result = shor_attempt(**attempt_kwargs)

        if result["success"]:
            return result

        last_result = result

    return {
        "algorithm": "standard",
        "standard_backend": standard_backend,
        "N": N,
        "postprocess_mode": postprocess_mode,
        "error_config": error_config.to_dict(),
        "work_register_frame": work_register_frame,
        "success": False,
        "reason": "all attempts failed",
        "last_result": last_result,
    }
