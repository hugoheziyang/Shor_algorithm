"""Full-distribution conditional trajectories for physical IQFT rotation noise.

Standard CP faults retain their two-qubit action: after the partner's H,
its bit can be sampled early, and its CP angle error acts only if that bit
is one. Compiled Kitaev feedback has one unconditional angle error per
round after the first. No control/work statevector or outcome window is used.
"""

from functools import lru_cache
import math
from numbers import Integral

import numpy as np


def integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def probability_from_sigma(sigma):
    sigma = float(sigma)
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and >= 0")
    return -math.expm1(-0.5 * sigma * sigma) / 2


def sigma_from_probability(p):
    p = float(p)
    if not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("fault probability must be finite and in [0, 1]")
    if p > 0.5:
        raise ValueError("p > 1/2 has no equivalent zero-mean Gaussian angle model")
    return math.inf if p == 0.5 else math.sqrt(-2 * math.log1p(-2 * p))


@lru_cache(maxsize=128)
def rotation_sites(t, algorithm):
    """Return (post-SWAP target, partner) in execution order, one-based.

    A zero partner denotes one compiled single-qubit feedback gate.
    """
    t = integer(t, "num_bits")
    if algorithm == "standard":
        return tuple((k, j) for k in range(t, 0, -1) for j in range(t, k, -1))
    if algorithm == "kitaev":
        return tuple((k, 0) for k in range(t - 1, 0, -1))
    raise ValueError("algorithm must be standard or kitaev")


def rotation_paths(
    numerators,
    orders,
    t,
    algorithm,
    *,
    uniforms=None,
    outcomes=None,
    angle_errors=None,
    faults=None,
    single_sites=None,
):
    """Sample bits, or force outcomes and return exact conditional path masses.

    Noise arrays have one column per physical rotation, in rotation_sites order.
    single_sites selects one Z/CZ fault per row; -1 means no fault.
    Uniform columns follow execution order t,...,1; returned bits are big-endian.
    """
    t = integer(t, "num_bits")
    sites = rotation_sites(t, algorithm)
    numerators = np.asarray(numerators)
    orders = np.asarray(orders)
    if numerators.ndim != 1 or numerators.dtype.kind not in "iu":
        raise ValueError("numerators must be a one-dimensional integer array")
    if orders.ndim == 0:
        order = integer(orders.item(), "order")
        if order > np.iinfo(np.int64).max:
            raise ValueError("orders must fit signed 64-bit integers")
        orders = np.full(len(numerators), order, dtype=np.int64)
    if orders.shape != numerators.shape or orders.dtype.kind not in "iu":
        raise ValueError("orders must be an integer scalar or match numerators")
    if np.any(orders < 1) or np.any(numerators < 0) or np.any(numerators >= orders):
        raise ValueError("require 0 <= numerator < order and order >= 1")
    if np.any(orders > np.iinfo(np.int64).max):
        raise ValueError("orders must fit signed 64-bit integers")
    size = len(numerators)
    if (uniforms is None) == (outcomes is None):
        raise ValueError("provide exactly one of uniforms or outcomes")
    values = np.asarray(uniforms if outcomes is None else outcomes)
    if values.shape != (size, t):
        raise ValueError("uniforms/outcomes must have shape (batch, num_bits)")
    if outcomes is None:
        if np.any(~np.isfinite(values)) or np.any((values < 0) | (values >= 1)):
            raise ValueError("uniforms must be finite and in [0, 1)")
    elif np.any((values != 0) & (values != 1)):
        raise ValueError("outcomes must contain only zero and one")
    if sum(x is not None for x in (angle_errors, faults, single_sites)) > 1:
        raise ValueError("choose one of angle_errors, faults, or single_sites")
    if angle_errors is not None:
        angle_errors = np.asarray(angle_errors, dtype=float)
        if angle_errors.shape != (size, len(sites)) or np.any(
            ~np.isfinite(angle_errors)
        ):
            raise ValueError("angle_errors must be finite with one column per rotation")
    if faults is not None:
        faults = np.asarray(faults)
        if faults.shape != (size, len(sites)) or np.any((faults != 0) & (faults != 1)):
            raise ValueError("faults must have one binary column per rotation")
    if single_sites is not None:
        single_sites = np.asarray(single_sites)
        if (
            single_sites.shape != (size,)
            or single_sites.dtype.kind not in "iu"
            or np.any(single_sites < -1)
            or np.any(single_sites >= len(sites))
        ):
            raise ValueError("single_sites must select a valid rotation or -1 per row")

    bits = np.zeros((size, t), dtype=np.int8)
    masses = np.ones(size) if outcomes is not None else None
    feedback = np.zeros(size)
    groups = [(int(r), np.flatnonzero(orders == r)) for r in np.unique(orders)]
    location = 0
    for k in range(t, 0, -1):
        phase = np.empty(size)
        for order, indices in groups:
            power = pow(2, k - 1, order)
            if order <= math.isqrt(np.iinfo(np.int64).max):
                phase[indices] = (numerators[indices] * power % order) / order
            else:
                phase[indices] = np.fromiter(
                    (int(s) * power % order / order for s in numerators[indices]),
                    dtype=float,
                    count=len(indices),
                )
        effective = phase - feedback
        partners = (
            range(t, k, -1) if algorithm == "standard" else ((0,) if k < t else ())
        )
        for partner in partners:
            if angle_errors is not None:
                delta = np.remainder(angle_errors[:, location] / (2 * np.pi), 1.0)
            elif faults is not None:
                delta = 0.5 * faults[:, location]
            elif single_sites is not None:
                delta = 0.5 * (single_sites == location)
            else:
                delta = 0.0
            effective += delta * bits[:, partner - 1] if partner else delta
            location += 1
        probability_zero = np.cos(np.pi * np.remainder(effective, 1.0)) ** 2
        if outcomes is None:
            bit = (values[:, t - k] >= probability_zero).astype(np.int8)
        else:
            bit = values[:, k - 1].astype(np.int8)
            masses *= np.where(bit == 0, probability_zero, 1 - probability_zero)
        bits[:, k - 1] = bit
        feedback = bit / 4.0 + feedback / 2.0
    return bits, masses


def bits_to_labels(bits):
    bits = np.asarray(bits)
    labels = np.zeros(len(bits), dtype=np.uint64 if bits.shape[1] <= 63 else object)
    for column in bits.T:
        labels = labels * 2 + column
    return labels
