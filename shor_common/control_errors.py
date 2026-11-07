"""Local Pauli faults addressed using the standard QPE circuit's numbering."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class ControlError:
    """A deterministic fault; all indices are one-based standard wire indices.

    Cases 1 and 2 use pre-SWAP wires. Case 3 uses post-SWAP wires, and l
    counts all IQFT gates touching that wire, including either CP endpoint.
    """

    case: int
    k: int
    pauli: str
    l: int | None = None  # noqa: E741 -- the circuit's published local index

    def __post_init__(self):
        for name in ("case", "k"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f"control error {name} must be an integer")
            object.__setattr__(self, name, int(value))
        if self.case not in (1, 2, 3):
            raise ValueError("control error case must be 1, 2, or 3")
        if self.k < 1:
            raise ValueError("control error k must be >= 1")
        if self.case == 3:
            if isinstance(self.l, bool) or not isinstance(self.l, Integral):
                raise ValueError("case 3 control error l must be an integer")
            if self.l < 1:
                raise ValueError("case 3 control error l must be >= 1")
            object.__setattr__(self, "l", int(self.l))
        elif self.l is not None:
            raise ValueError("control error l is only allowed for case 3")
        pauli = str(self.pauli).upper()
        if pauli not in ("X", "Y", "Z"):
            raise ValueError("control error pauli must be X, Y, or Z")
        object.__setattr__(self, "pauli", pauli)

    def to_dict(self) -> dict:
        out = {"case": self.case, "k": self.k, "pauli": self.pauli}
        if self.l is not None:
            out["l"] = self.l
        return out


def normalize_control_errors(errors) -> tuple[ControlError, ...]:
    if errors is None:
        return ()
    out = tuple(errors)
    if any(not isinstance(error, ControlError) for error in out):
        raise TypeError("control_errors must contain ControlError instances")
    return out


def validate_control_errors(errors, num_bits: int) -> tuple[ControlError, ...]:
    if isinstance(num_bits, bool) or not isinstance(num_bits, Integral) or num_bits < 1:
        raise ValueError("number of control/phase bits must be a positive integer")
    out = normalize_control_errors(errors)
    for error in out:
        if error.k > num_bits:
            raise ValueError(f"control error k must satisfy 1 <= k <= {num_bits}")
        if error.case == 3 and error.l > num_bits:
            raise ValueError(
                f"case 3 control error l must satisfy 1 <= l <= {num_bits}"
            )
    return out


def apply_control_pauli(psi, control_qubit: int, pauli: str, num_control_qubits: int):
    """Apply a Pauli to a zero-based, big-endian control qubit, on axis 0."""
    psi = np.asarray(psi, dtype=complex)
    if psi.ndim < 1 or psi.shape[0] != 2**num_control_qubits:
        raise ValueError("psi has the wrong control-register dimension")
    if not 0 <= control_qubit < num_control_qubits:
        raise ValueError("control_qubit out of range")
    pauli = pauli.upper()
    if pauli not in ("X", "Y", "Z"):
        raise ValueError("pauli must be X, Y, or Z")
    labels = np.arange(psi.shape[0])
    mask = 1 << (num_control_qubits - 1 - control_qubit)
    signs = np.where((labels & mask) == 0, 1.0, -1.0)
    signs = signs.reshape((-1,) + (1,) * (psi.ndim - 1))
    if pauli == "Z":
        return signs * psi
    out = np.empty_like(psi)
    out[labels ^ mask] = psi if pauli == "X" else 1j * signs * psi
    return out


def apply_control_errors_at_site(
    psi,
    errors,
    *,
    case,
    k,
    control_qubit,
    num_control_qubits,
    l=None,  # noqa: E741
):
    """Keep input order for multiple faults at the same original site."""
    for error in errors:
        if (error.case, error.k, error.l) == (case, k, l):
            psi = apply_control_pauli(
                psi, control_qubit, error.pauli, num_control_qubits
            )
    return psi


def control_error_location(error: ControlError, num_bits: int) -> dict:
    """Describe an original site and its mapped iterative insertion slot."""
    validate_control_errors((error,), num_bits)
    k, local_index = error.k, error.l
    if error.case in (1, 2):
        region = str(error.case)
        label = num_bits**2 + (error.case - 1) * num_bits + k
        standard = f"q{k} before " + ("CU" if error.case == 1 else "SWAP sequence")
        round_index = num_bits + 1 - k
        position = "before CU" if error.case == 1 else "after CU, before feedback"
    else:
        before_h = local_index <= num_bits - k + 1
        region = "3A" if before_h else "3B"
        label = (k - 1) * num_bits + local_index
        partner = num_bits - local_index + 1
        if partner == k:
            gate = f"H{k}"
        else:
            a, b = sorted((k, partner))
            gate = f"CP(q{a}, q{b}, -2*pi/2^{b - a + 1})"
        standard = f"post-SWAP q{k}, l={local_index}, before {gate}"
        round_index = k
        if not before_h:
            position = "after final H, before measurement"
        elif partner == k:
            position = "before final H"
        else:
            position = (
                f"before feedback from b{partner} (slot retained if b{partner}=0)"
            )
    return {
        **error.to_dict(),
        "region": region,
        "site_label": label,
        "standard_location": standard,
        "kitaev_round": round_index,
        "kitaev_position": position,
    }


def control_error_locations(num_bits: int) -> tuple[dict, ...]:
    """Catalogue all t(t+2) sites in diagram-label order, without choosing a Pauli."""
    validate_control_errors((), num_bits)
    sites = []
    specifications = [
        (3, k, local_index)
        for k in range(1, num_bits + 1)
        for local_index in range(1, num_bits + 1)
    ]
    specifications += [
        (case, k, None) for case in (1, 2) for k in range(1, num_bits + 1)
    ]
    for case, k, local_index in specifications:
        location = control_error_location(
            ControlError(case, k, "X", local_index), num_bits
        )
        del location["pauli"]
        sites.append(location)
    return tuple(sites)
