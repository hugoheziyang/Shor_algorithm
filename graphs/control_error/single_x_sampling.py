"""Sequential single-X/Z sampling of the original coherent control circuit.

Conditional on a modular eigenphase, the inputs are product states. Once a
wire's H has executed, every remaining gate on that wire is diagonal, apart
from a specified X. Its bit can therefore be sampled immediately, keeping
track of an X at each later controlled phase, or the pre-H Z phase. No
2**t statevector, truncated frequency window, or Kitaev remapping is used.
"""

import math

import numpy as np


def single_pauli_paths(
    numerators,
    order,
    num_bits,
    cases,
    wires,
    slots,
    *,
    uniforms=None,
    outcomes=None,
    pauli="X",
):
    """Return sampled final bits and, when forced, their exact path masses.

    Arrays cases/wires/slots describe one original standard Pauli fault per row;
    case 0 means clean. Cases 1/2 use pre-SWAP wires, case 3 post-SWAP wires.
    ``outcomes`` forces final bits for distribution validation; otherwise
    ``uniforms[:, 0]`` samples the first executed H, on post-SWAP wire t.
    Work and storage are polynomial in t and the number of rows.
    """
    if pauli not in ("X", "Z"):
        raise ValueError("sequential single-fault sampling supports X or Z")
    if not isinstance(order, int) or isinstance(order, bool) or order < 1:
        raise ValueError("order must be a positive integer")
    if not isinstance(num_bits, int) or isinstance(num_bits, bool) or num_bits < 1:
        raise ValueError("num_bits must be a positive integer")
    numerators = np.asarray(numerators, dtype=np.int64)
    cases, wires, slots = (
        np.asarray(value, dtype=np.int64) for value in (cases, wires, slots)
    )
    if numerators.ndim != 1 or any(
        value.shape != numerators.shape for value in (cases, wires, slots)
    ):
        raise ValueError("one numerator and fault specification are required per row")
    if np.any((numerators < 0) | (numerators >= order)):
        raise ValueError("eigenphase numerators must satisfy 0 <= s < order")
    if np.any((cases < 0) | (cases > 3)) or np.any(
        (cases != 0) & ((wires < 1) | (wires > num_bits))
    ):
        raise ValueError("invalid original fault case or wire")
    if np.any((cases == 3) & ((slots < 1) | (slots > num_bits))):
        raise ValueError("case 3 local slots must be between 1 and t")
    shape = (len(numerators), num_bits)
    if (uniforms is None) == (outcomes is None):
        raise ValueError(
            "supply either uniforms for sampling or final outcomes for validation"
        )
    if uniforms is not None:
        uniforms = np.asarray(uniforms, dtype=float)
        if (
            uniforms.shape != shape
            or np.any(~np.isfinite(uniforms))
            or np.any((uniforms < 0) | (uniforms >= 1))
        ):
            raise ValueError("uniforms must have shape (rows,t) with values in [0,1)")
    else:
        outcomes = np.asarray(outcomes)
        if outcomes.shape != shape or np.any((outcomes != 0) & (outcomes != 1)):
            raise ValueError(
                "outcomes must contain final zero/one bits with shape (rows,t)"
            )

    bits = np.zeros(shape, dtype=np.int8)
    feedback = np.zeros(len(numerators))
    masses = np.ones(len(numerators)) if outcomes is not None else None
    post_h = (pauli == "X") & (cases == 3) & (slots > num_bits - wires + 1)
    partner = num_bits - slots + 1
    for k in range(num_bits, 0, -1):
        power = pow(2, k - 1, order)
        if order <= math.isqrt(np.iinfo(np.int64).max):
            phase = ((numerators * power) % order) / order
        else:
            phase = np.fromiter(
                ((int(s) * power % order) / order for s in numerators),
                dtype=float,
                count=len(numerators),
            )
        effective = phase - feedback

        # A pre-SWAP case-2 X reverses the initial phase on its swapped wire.
        active = (pauli == "X") & (cases == 2) & (num_bits + 1 - wires == k)
        effective[active] = -phase[active] - feedback[active]

        # Before H, X reverses the phase accumulated before its local slot.
        indices = np.flatnonzero((pauli == "X") & (cases == 3) & ~post_h & (wires == k))
        if len(indices):
            previous = np.zeros(len(indices))
            for j in range(num_bits, k, -1):
                earlier = slots[indices] > num_bits - j + 1
                previous += (
                    earlier * bits[indices, j - 1] * math.ldexp(1.0, -(j - k + 1))
                )
            effective[indices] = -phase[indices] - feedback[indices] + 2 * previous

        # A 3B flip affects only CPs at/after its actual standard slot.
        indices = np.flatnonzero(post_h & (k <= partner))
        if len(indices):
            delta = 1 - 2 * bits[indices, wires[indices] - 1]
            effective[indices] -= delta * np.ldexp(
                np.ones(len(indices)), -(wires[indices] - k + 1)
            )

        if pauli == "Z":
            # Z commutes through CU and every CP. Before this wire's H it
            # adds pi to the phase, changing the sampled bit and all later
            # feedback. After H it commutes to Z measurement and is harmless.
            active = (((cases == 1) | (cases == 2)) & (num_bits + 1 - wires == k)) | (
                (cases == 3) & (wires == k) & (slots <= num_bits - wires + 1)
            )
            effective[active] += 0.5
        probability_zero = np.cos(np.pi * effective) ** 2
        if outcomes is None:
            bit = (uniforms[:, num_bits - k] >= probability_zero).astype(np.int8)
        else:
            bit = outcomes[:, k - 1].astype(np.int8) ^ (post_h & (wires == k)).astype(
                np.int8
            )
            masses *= np.where(bit == 0, probability_zero, 1 - probability_zero)
        bits[:, k - 1] = bit
        feedback = bit / 4.0 + feedback / 2.0

    indices = np.flatnonzero(post_h)
    bits[indices, wires[indices] - 1] ^= 1
    return bits, masses


def single_x_paths(*args, **kwargs):
    """Backward-compatible entry point for the original single-X sampler."""
    return single_pauli_paths(*args, **kwargs, pauli="X")
