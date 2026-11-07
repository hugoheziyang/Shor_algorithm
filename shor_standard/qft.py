import numpy as np

from shor_common.control_errors import apply_control_errors_at_site, validate_control_errors


def _control_dim(num_qubits: int) -> int:
    if num_qubits < 1:
        raise ValueError("num_qubits must be >= 1")
    return 2**num_qubits


def qft_matrix(num_qubits: int) -> np.ndarray:
    """
    Return the QFT matrix for a register with `num_qubits` qubits.

    The convention is

        |x> -> 1/sqrt(Q) sum_y exp(2*pi*i*x*y/Q) |y>,

    where Q = 2**num_qubits and integer labels use the usual big-endian
    binary representation.
    """
    Q = _control_dim(num_qubits)
    labels = np.arange(Q)
    exponents = np.outer(labels, labels)
    return np.exp(2j * np.pi * exponents / Q) / np.sqrt(Q)


def inverse_qft_matrix(num_qubits: int) -> np.ndarray:
    """
    Return the inverse-QFT matrix for a register with `num_qubits` qubits.
    """
    return qft_matrix(num_qubits).conj().T


def _validate_control_state(psi: np.ndarray, num_control_qubits: int) -> np.ndarray:
    Q = _control_dim(num_control_qubits)
    psi = np.asarray(psi, dtype=complex)

    if psi.ndim < 1 or psi.shape[0] != Q:
        raise ValueError(f"psi must have first dimension {Q}")

    return psi


def apply_qft_to_control(psi: np.ndarray, num_control_qubits: int) -> np.ndarray:
    """
    Apply the QFT to the first axis of a state array.

    For Shor, the state has shape (2**t, 2**L), with the first axis being the
    control register and the second axis being the work register.
    """
    psi = _validate_control_state(psi, num_control_qubits)
    Q = psi.shape[0]
    return np.fft.ifft(psi, axis=0) * np.sqrt(Q)


def apply_inverse_qft_to_control(
    psi: np.ndarray, num_control_qubits: int
) -> np.ndarray:
    """
    Apply the inverse QFT to the first axis of a state array.
    """
    psi = _validate_control_state(psi, num_control_qubits)
    Q = psi.shape[0]
    return np.fft.fft(psi, axis=0) / np.sqrt(Q)


def inverse_qft_rotation_locations(
    num_control_qubits: int,
    coherent_overrotation: float = 0.0,
) -> tuple[tuple[int, int, float], ...]:
    """
    Return all gatewise inverse-QFT phase rotations.

    Each tuple is ``(target_qubit, control_qubit, angle)`` using big-endian
    qubit indices.  There are exactly t(t-1)/2 locations.  A systematic
    fractional coherent error replaces every ideal angle theta by
    ``(1 + coherent_overrotation) * theta``.
    """
    _control_dim(num_control_qubits)
    coherent_overrotation = float(coherent_overrotation)
    if not np.isfinite(coherent_overrotation):
        raise ValueError("coherent_overrotation must be finite")

    scale = 1.0 + coherent_overrotation
    locations = []
    for target_qubit in range(num_control_qubits - 1, -1, -1):
        for control_qubit in range(
            num_control_qubits - 1,
            target_qubit,
            -1,
        ):
            separation = control_qubit - target_qubit
            ideal_angle = -2.0 * np.pi / (2 ** (separation + 1))
            locations.append((target_qubit, control_qubit, scale * ideal_angle))
    return tuple(locations)


def _apply_control_hadamard(
    psi: np.ndarray,
    control_qubit: int,
    num_control_qubits: int,
) -> np.ndarray:
    Q = _control_dim(num_control_qubits)
    if not (0 <= control_qubit < num_control_qubits):
        raise ValueError("control_qubit out of range")

    bit_mask = 1 << (num_control_qubits - 1 - control_qubit)
    zero_labels = np.flatnonzero((np.arange(Q) & bit_mask) == 0)
    one_labels = zero_labels | bit_mask
    out = psi.copy()
    out[zero_labels] = (psi[zero_labels] + psi[one_labels]) / np.sqrt(2.0)
    out[one_labels] = (psi[zero_labels] - psi[one_labels]) / np.sqrt(2.0)
    return out


def _apply_controlled_phase(
    psi: np.ndarray,
    first_qubit: int,
    second_qubit: int,
    angle: float,
    num_control_qubits: int,
) -> np.ndarray:
    if first_qubit == second_qubit:
        raise ValueError("controlled-phase qubits must be distinct")
    for qubit in (first_qubit, second_qubit):
        if not (0 <= qubit < num_control_qubits):
            raise ValueError("controlled-phase qubit out of range")

    first_mask = 1 << (num_control_qubits - 1 - first_qubit)
    second_mask = 1 << (num_control_qubits - 1 - second_qubit)
    labels = np.arange(2**num_control_qubits)
    active = ((labels & first_mask) != 0) & ((labels & second_mask) != 0)
    out = psi.copy()
    out[active] *= np.exp(1j * angle)
    return out


def _swap_control_qubits(
    psi: np.ndarray,
    first_qubit: int,
    second_qubit: int,
    num_control_qubits: int,
) -> np.ndarray:
    if first_qubit == second_qubit:
        return psi.copy()
    for qubit in (first_qubit, second_qubit):
        if not (0 <= qubit < num_control_qubits):
            raise ValueError("swap qubit out of range")

    first_mask = 1 << (num_control_qubits - 1 - first_qubit)
    second_mask = 1 << (num_control_qubits - 1 - second_qubit)
    labels = np.arange(2**num_control_qubits)
    different = ((labels & first_mask) == 0) != ((labels & second_mask) == 0)
    swapped_labels = labels.copy()
    swapped_labels[different] ^= first_mask | second_mask
    out = np.empty_like(psi)
    out[swapped_labels] = psi
    return out


def apply_inverse_qft_gatewise_to_control(
    psi: np.ndarray,
    num_control_qubits: int,
    coherent_overrotation: float = 0.0,
    two_qubit_angle_error_stddev: float = 0.0,
    rng=None,
    control_errors=(),
) -> np.ndarray:
    """
    Apply a gatewise inverse QFT with optional systematic and Gaussian errors.

    Hadamards and final-register-order swaps remain ideal.  Only the
    t(t-1)/2 controlled-phase rotations are changed. Each receives an
    independent additive N(0, two_qubit_angle_error_stddev**2) angle in radians.
    Case-3 control faults are inserted before the specified local IQFT gate.
    Cases 1 and 2 are handled by the phase-estimation driver before this call.
    """
    out = _validate_control_state(psi, num_control_qubits).copy()
    errors = validate_control_errors(control_errors, num_control_qubits)

    two_qubit_angle_error_stddev = float(two_qubit_angle_error_stddev)
    if (
        not np.isfinite(two_qubit_angle_error_stddev)
        or two_qubit_angle_error_stddev < 0.0
    ):
        raise ValueError("two_qubit_angle_error_stddev must be finite and >= 0")
    if two_qubit_angle_error_stddev > 0.0 and rng is None:
        rng = np.random.default_rng()

    for first_qubit in range(num_control_qubits // 2):
        out = _swap_control_qubits(
            out,
            first_qubit,
            num_control_qubits - 1 - first_qubit,
            num_control_qubits,
        )

    locations = inverse_qft_rotation_locations(
        num_control_qubits,
        coherent_overrotation=coherent_overrotation,
    )
    locations_by_target = {target: [] for target in range(num_control_qubits)}
    for target_qubit, control_qubit, angle in locations:
        locations_by_target[target_qubit].append((control_qubit, angle))

    for target_qubit in range(num_control_qubits - 1, -1, -1):
        for control_qubit, angle in locations_by_target[target_qubit]:
            # Each CP has one local insertion site on each endpoint.
            out = apply_control_errors_at_site(
                out, errors, case=3, k=target_qubit + 1,
                l=num_control_qubits - control_qubit,
                control_qubit=target_qubit, num_control_qubits=num_control_qubits,
            )
            out = apply_control_errors_at_site(
                out, errors, case=3, k=control_qubit + 1,
                l=num_control_qubits - target_qubit,
                control_qubit=control_qubit, num_control_qubits=num_control_qubits,
            )
            applied_angle = angle
            if two_qubit_angle_error_stddev > 0.0:
                applied_angle += float(rng.normal(0.0, two_qubit_angle_error_stddev))
            out = _apply_controlled_phase(
                out,
                target_qubit,
                control_qubit,
                applied_angle,
                num_control_qubits,
            )
        out = apply_control_errors_at_site(
            out, errors, case=3, k=target_qubit + 1,
            l=num_control_qubits - target_qubit,
            control_qubit=target_qubit, num_control_qubits=num_control_qubits,
        )
        out = _apply_control_hadamard(
            out,
            target_qubit,
            num_control_qubits,
        )

    return out
