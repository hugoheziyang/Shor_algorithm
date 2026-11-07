"""Exact conditional path probabilities with arbitrary pure-X or pure-Z faults.

After a wire's IQFT H, its remaining gates are diagonal apart from known X
faults. Sampling that wire early and updating its bit at each actual X site
preserves the standard circuit's joint distribution. No noisy opportunities
are merged, and no full control statevector is required.
"""

import math

import numpy as np

from .common import _integer
from .compiled_kitaev import CompiledKitaevSite
from shor_common.control_errors import ControlError, validate_control_errors


class PhaseNoiseLayout:
    def __init__(self, algorithm, num_bits, sites):
        self.num_bits = _integer(num_bits, "num_bits")
        if algorithm not in ("standard", "kitaev"):
            raise ValueError("algorithm must be standard or kitaev")
        self.algorithm, self.sites = algorithm, tuple(sites)
        self.index = {}
        if algorithm == "standard":
            if any(not isinstance(site, ControlError) for site in self.sites):
                raise ValueError("standard requires original control-error sites")
            validate_control_errors(self.sites, num_bits)
        for index, site in enumerate(self.sites):
            if algorithm == "standard":
                key = (site.case, site.k, site.l or 0)
            else:
                if (
                    not isinstance(site, CompiledKitaevSite)
                    or site.round_index > num_bits
                ):
                    raise ValueError("Kitaev requires valid compiled sites")
                if site.round_index == num_bits and site.gap == "before_feedback":
                    raise ValueError("the first compiled round has no feedback gate")
                key = (site.gap, site.round_index)
            if key in self.index:
                raise ValueError("noise opportunities must be unique")
            self.index[key] = index

    def mask(self, active, key):
        index = self.index.get(key)
        return None if index is None else active[:, index]


def _phases(numerators, order, t):
    phase = np.empty((len(numerators), t))
    for j in range(t):
        power = pow(2, j, order)
        if order <= math.isqrt(np.iinfo(np.int64).max):
            phase[:, j] = (numerators * power % order) / order
        else:
            phase[:, j] = np.fromiter(
                (int(s) * power % order / order for s in numerators),
                dtype=float,
                count=len(numerators),
            )
    return phase


def _insert_phase(phase, mask, pauli):
    if mask is not None:
        if pauli == "X":
            phase[mask] *= -1
        else:
            phase[mask] += 0.5


def noisy_phase_paths(
    layout, numerators, order, active, pauli, *, uniforms=None, outcomes=None
):
    """Sample final bits, or force final outcomes and return their path masses.

    ``active`` has one Bernoulli mask column per native opportunity. All
    active sites receive the same Pauli. Uniform columns follow execution
    order t,...,1; output bit columns retain the repository's big-endian order.
    """
    if pauli not in ("X", "Z"):
        raise ValueError("distribution sampling supports X or Z")
    order = _integer(order, "order")
    if order > np.iinfo(np.int64).max:
        raise ValueError("order must fit a signed 64-bit integer")
    numerators = np.asarray(numerators)
    if numerators.ndim != 1 or numerators.dtype.kind not in "iu":
        raise ValueError("numerators must be a one-dimensional integer array")
    if np.any(numerators < 0) or np.any(numerators >= order):
        raise ValueError("eigenphase numerators must satisfy 0 <= s < order")
    numerators = numerators.astype(np.int64)
    active = np.asarray(active)
    if active.dtype != bool or active.shape != (len(numerators), len(layout.sites)):
        raise ValueError(
            "active must be a boolean array with one column per native site"
        )
    t, size = layout.num_bits, len(numerators)
    if (uniforms is None) == (outcomes is None):
        raise ValueError(
            "supply uniforms for sampling or final outcomes for validation"
        )
    if uniforms is not None:
        uniforms = np.asarray(uniforms, dtype=float)
        if (
            uniforms.shape != (size, t)
            or np.any(~np.isfinite(uniforms))
            or np.any((uniforms < 0) | (uniforms >= 1))
        ):
            raise ValueError("uniforms must have shape (rows,t) and lie in [0,1)")
    else:
        outcomes = np.asarray(outcomes)
        if outcomes.shape != (size, t) or np.any((outcomes != 0) & (outcomes != 1)):
            raise ValueError(
                "outcomes must have shape (rows,t) and contain zero/one bits"
            )
    phase, bits = _phases(numerators, order, t), np.zeros((size, t), dtype=np.int8)
    masses = None if outcomes is None else np.ones(size)
    future_flips = np.zeros((size, t), dtype=bool)
    if outcomes is not None and pauli == "X" and layout.algorithm == "standard":
        for (case, wire, slot), index in layout.index.items():
            if case == 3 and slot > t - wire + 1:
                future_flips[:, wire - 1] ^= active[:, index]

    def measure(k):
        probability_zero = np.cos(np.pi * phase[:, k - 1]) ** 2
        if outcomes is None:
            bit = (uniforms[:, t - k] >= probability_zero).astype(np.int8)
        else:
            bit = outcomes[:, k - 1].astype(np.int8) ^ future_flips[:, k - 1]
            masses[:] *= np.where(bit == 0, probability_zero, 1 - probability_zero)
        bits[:, k - 1] = bit
        return bit

    if layout.algorithm == "standard":
        for k in range(1, t + 1):
            post_wire = t - k
            if pauli == "Z":
                _insert_phase(
                    phase[:, post_wire], layout.mask(active, (1, k, 0)), pauli
                )
            _insert_phase(phase[:, post_wire], layout.mask(active, (2, k, 0)), pauli)
        for k in range(t, 0, -1):
            for j in range(t, k, -1):
                # Faults on both participating wires precede this CP.
                _insert_phase(
                    phase[:, k - 1], layout.mask(active, (3, k, t - j + 1)), pauli
                )
                partner_mask = layout.mask(active, (3, j, t - k + 1))
                if pauli == "X" and partner_mask is not None:
                    bits[:, j - 1] ^= partner_mask
                phase[:, k - 1] -= np.ldexp(bits[:, j - 1].astype(float), -(j - k + 1))
            _insert_phase(
                phase[:, k - 1], layout.mask(active, (3, k, t - k + 1)), pauli
            )
            measure(k)
    else:
        feedback = np.zeros(size)
        for k in range(t, 0, -1):
            if pauli == "Z":
                _insert_phase(
                    phase[:, k - 1], layout.mask(active, ("before_cu", k)), pauli
                )
            if k < t:
                _insert_phase(
                    phase[:, k - 1], layout.mask(active, ("before_feedback", k)), pauli
                )
                phase[:, k - 1] -= feedback
            _insert_phase(phase[:, k - 1], layout.mask(active, ("before_h", k)), pauli)
            feedback = measure(k) / 4 + feedback / 2
    return bits, masses


def outcome_bins(bits, num_bins):
    """Integer bin assignment, including bit counts beyond machine precision."""
    t = bits.shape[1]
    dtype = np.uint64 if t + num_bins.bit_length() <= 63 else object
    labels = np.zeros(len(bits), dtype=dtype)
    for column in bits.T:
        labels = labels * 2 + column.astype(dtype)
    return np.asarray(labels * num_bins // (1 << t), dtype=np.int64)
