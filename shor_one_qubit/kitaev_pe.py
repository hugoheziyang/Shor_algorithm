import numpy as np

from shor_common.control_errors import (
    apply_control_errors_at_site,
    apply_control_pauli,
    validate_control_errors,
)

from shor_common.errors import (
    apply_measurement_bitflip,
    apply_controlled_unitary_depolarizing_error,
    choose_measurement_bitflip_mask,
    controlled_unitary_depolarizing_allowed_for_phase_bit,
    validate_error_config,
)
from .gates import H, phase
from .state_ops import (
    make_joint_state,
    apply_control_gate,
    apply_controlled_work_operator,
    measure_control,
)


def inverse_qft_feedback_rotation_angle(
    j: int,
    lower_bit_index: int,
    coherent_overrotation: float = 0.0,
) -> float:
    """Return the semiclassical IQFT rotation at logical location (j, l)."""
    if j < 1 or lower_bit_index <= j:
        raise ValueError("inverse-QFT feedback indices must satisfy 1 <= j < l")

    coherent_overrotation = float(coherent_overrotation)
    if not np.isfinite(coherent_overrotation):
        raise ValueError("coherent_overrotation must be finite")

    ideal_angle = -2.0 * np.pi / (2 ** (lower_bit_index - j + 1))
    return (1.0 + coherent_overrotation) * ideal_angle


def feedback_angle(bits, j, coherent_overrotation=0.0):
    """
    Compute the semiclassical inverse-QFT feedback angle used when extracting
    bit b_j of the phase.

    Convention:
      - bits[k] stores b_{k+1}
      - j is 1-indexed, so j=1 means the most significant bit

    To determine b_j, the less-significant bits b_{j+1}, ..., b_t must
    already have been measured.
    """
    t = len(bits)

    if not (1 <= j <= t):
        raise ValueError("j must satisfy 1 <= j <= len(bits)")

    angle = 0.0
    for lower_bit_index in range(j + 1, t + 1):
        b = bits[lower_bit_index - 1]
        if b is None:
            raise ValueError("feedback requires lower-significance bits to be known")
        if b not in (0, 1):
            raise ValueError("feedback bits must contain only 0, 1, or None")
        angle += b * inverse_qft_feedback_rotation_angle(
            j,
            lower_bit_index,
            coherent_overrotation=coherent_overrotation,
        )

    return angle


def apply_inverse_qft_feedback_angle_error(
    angle: float,
    error_config=None,
    rng=None,
) -> float:
    """Add one Gaussian absolute-angle error to a compiled feedback rotation."""
    error_config = validate_error_config(error_config)
    two_qubit_stddev = error_config.inverse_qft_two_qubit_angle_error_stddev
    if two_qubit_stddev not in (None, 0.0):
        raise ValueError(
            "Kitaev QPE does not support inverse-QFT two-qubit angle noise"
        )

    single_qubit_stddev = (
        error_config.inverse_qft_single_qubit_angle_error_stddev or 0.0
    )
    if single_qubit_stddev == 0.0:
        return float(angle)
    if rng is None:
        rng = np.random.default_rng()
    return float(angle) + float(rng.normal(0.0, single_qubit_stddev))


def iterative_pe_round_state(
    work_state,
    controlled_power_op,
    round_index,
    num_bits,
    bits,
    error_config=None,
    rng=None,
    feedback_angle_error=0.0,
):
    """Return the joint state before measurement, with mapped control faults.

    Feedback slots run from b_t down to b_(round_index+1), including slots
    whose bit is zero. A compiled Gaussian feedback error, if supplied, is
    applied once after those slots and before the pre-Hadamard fault site.
    This function also allows exact enumeration of measurement branches.
    """
    error_config = validate_error_config(error_config)
    errors = validate_control_errors(error_config.control_errors, num_bits)
    if not 1 <= round_index <= num_bits or len(bits) != num_bits:
        raise ValueError("invalid iterative round or bit-history length")
    if error_config.inverse_qft_two_qubit_angle_error_stddev not in (None, 0.0):
        raise ValueError("Kitaev QPE does not support inverse-QFT two-qubit angle noise")
    psi = apply_control_gate(make_joint_state(work_state), H())
    pre_swap_wire = num_bits + 1 - round_index
    psi = apply_control_errors_at_site(
        psi, errors, case=1, k=pre_swap_wire,
        control_qubit=0, num_control_qubits=1,
    )
    psi = apply_controlled_work_operator(psi, controlled_power_op)
    if controlled_unitary_depolarizing_allowed_for_phase_bit(error_config, round_index):
        psi = apply_controlled_unitary_depolarizing_error(
            psi, error_config=error_config, rng=rng,
        )
    psi = apply_control_errors_at_site(
        psi, errors, case=2, k=pre_swap_wire,
        control_qubit=0, num_control_qubits=1,
    )
    for partner in range(num_bits, round_index, -1):
        psi = apply_control_errors_at_site(
            psi, errors, case=3, k=round_index, l=num_bits - partner + 1,
            control_qubit=0, num_control_qubits=1,
        )
        bit = bits[partner - 1]
        if bit not in (0, 1):
            raise ValueError("feedback requires measured lower-significance bits")
        if bit:
            angle = inverse_qft_feedback_rotation_angle(
                round_index, partner, error_config.inverse_qft_coherent_overrotation or 0.0,
            )
            psi = apply_control_gate(psi, phase(angle))
    if feedback_angle_error != 0.0:
        psi = apply_control_gate(psi, phase(feedback_angle_error))
    hadamard_l = num_bits - round_index + 1
    psi = apply_control_errors_at_site(
        psi, errors, case=3, k=round_index, l=hadamard_l,
        control_qubit=0, num_control_qubits=1,
    )
    psi = apply_control_gate(psi, H())
    # Different original sites share this slot; retain original local order.
    after_h = sorted(
        (error for error in errors
         if error.case == 3 and error.k == round_index and error.l > hadamard_l),
        key=lambda error: error.l,
    )
    for error in after_h:
        psi = apply_control_pauli(psi, 0, error.pauli, 1)
    return psi


def one_iterative_pe_step(
    work_state,
    controlled_power_op,
    feedback=0.0,
    rng=None,
    error_config=None,
    phase_bit_number: int | None = None,
    num_bits: int | None = None,
    feedback_bits=None,
):
    """
    Perform one single-control-qubit phase-estimation step.
    """
    error_config = validate_error_config(error_config)
    if error_config.control_errors:
        if num_bits is None or phase_bit_number is None or feedback_bits is None:
            raise ValueError("mapped control faults require num_bits, phase_bit_number and feedback_bits")
        psi = iterative_pe_round_state(
            work_state, controlled_power_op, phase_bit_number, num_bits,
            feedback_bits, error_config=error_config, rng=rng,
            feedback_angle_error=feedback,
        )
        bit, collapsed = measure_control(psi, rng=rng)
        return bit, collapsed[bit, :].copy()
    psi = make_joint_state(work_state)

    psi = apply_control_gate(psi, H())
    psi = apply_controlled_work_operator(psi, controlled_power_op)
    if (
        phase_bit_number is None
        or controlled_unitary_depolarizing_allowed_for_phase_bit(
            error_config,
            phase_bit_number,
        )
    ):
        psi = apply_controlled_unitary_depolarizing_error(
            psi,
            error_config=error_config,
            rng=rng,
        )

    if feedback != 0.0:
        psi = apply_control_gate(psi, phase(feedback))

    psi = apply_control_gate(psi, H())

    bit, collapsed = measure_control(psi, rng=rng)
    new_work_state = collapsed[bit, :].copy()

    return bit, new_work_state


def iterative_phase_estimation(
    initial_work_state,
    controlled_power_factory,
    num_bits,
    rng=None,
    error_config=None,
):
    """
    Estimate `num_bits` binary digits of the eigenphase using one reusable
    control qubit and semiclassical feedback.
    """
    if num_bits < 1:
        raise ValueError("num_bits must be >= 1")

    if rng is None:
        rng = np.random.default_rng()

    error_config = validate_error_config(error_config)
    validate_control_errors(error_config.control_errors, num_bits)
    if error_config.inverse_qft_two_qubit_angle_error_stddev not in (None, 0.0):
        raise ValueError(
            "Kitaev QPE does not support inverse-QFT two-qubit angle noise"
        )
    work_state = np.asarray(initial_work_state, dtype=complex)
    bits = [None] * num_bits
    measurement_bitflip_mask = choose_measurement_bitflip_mask(
        num_bits,
        error_config=error_config,
        rng=rng,
    )

    for j in range(num_bits, 0, -1):
        power = 2 ** (j - 1)
        work_op = controlled_power_factory(power)

        if error_config.control_errors:
            # Keep one Gaussian draw per compiled round feedback, as before.
            angle = (
                apply_inverse_qft_feedback_angle_error(0.0, error_config, rng)
                if j < num_bits else 0.0
            )
        elif j == num_bits:
            angle = 0.0
        else:
            angle = feedback_angle(
                bits,
                j,
                coherent_overrotation=(
                    error_config.inverse_qft_coherent_overrotation or 0.0
                ),
            )
            angle = apply_inverse_qft_feedback_angle_error(
                angle,
                error_config=error_config,
                rng=rng,
            )

        extra = (
            {"num_bits": num_bits, "feedback_bits": bits}
            if error_config.control_errors else {}
        )
        measured_bit, work_state = one_iterative_pe_step(
            work_state=work_state,
            controlled_power_op=work_op,
            feedback=angle,
            rng=rng,
            error_config=error_config,
            phase_bit_number=j,
            **extra,
        )

        bit = apply_measurement_bitflip(
            measured_bit,
            should_flip=measurement_bitflip_mask[j - 1],
        )
        bits[j - 1] = bit

    phase_estimate = sum(bits[j - 1] / (2**j) for j in range(1, num_bits + 1))

    return bits, phase_estimate, work_state
