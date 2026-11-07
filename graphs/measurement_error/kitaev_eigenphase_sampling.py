from __future__ import annotations

import math

import numpy as np

from graphs.measurement_error.phase_distance_vs_order_common import (
    choose_single_measurement_bitflip_mask,
    validate_measurement_error_probability,
)
from graphs.measurement_error.plot_cf_bound_order_recovery_vs_order import (
    within_cf_sufficient_bound,
)
from shor_common.errors import ErrorConfig, choose_measurement_bitflip_mask


KITAEV_EIGENPHASE_BACKEND = "eigenphase"
KITAEV_STATEVECTOR_BACKEND = "statevector"
KITAEV_BACKEND_CHOICES = (
    KITAEV_EIGENPHASE_BACKEND,
    KITAEV_STATEVECTOR_BACKEND,
)


def validate_kitaev_backend(kitaev_backend: str) -> str:
    """Validate the backend used by the Kitaev simulator."""
    if kitaev_backend not in KITAEV_BACKEND_CHOICES:
        choices = ", ".join(KITAEV_BACKEND_CHOICES)
        raise ValueError(f"kitaev_backend must be one of: {choices}")
    return kitaev_backend


def sample_kitaev_phase_bits_for_eigenphase(
    eigenphase_numerator: int,
    order: int,
    num_phase_bits: int,
    measurement_bitflip_mask: list[bool],
    rng: np.random.Generator,
) -> list[int]:
    """
    Sample semiclassical inverse-QFT bits for one exact eigenphase s/r.

    This is the eigenphase-level equivalent of the one-control-qubit Kitaev
    circuit. A flipped measured bit is stored immediately and therefore enters
    every later adaptive feedback angle, preserving classical-error
    propagation without evolving the modular work-register state.
    """
    if order < 1:
        raise ValueError("order must be >= 1")
    if not 0 <= eigenphase_numerator < order:
        raise ValueError("eigenphase_numerator must satisfy 0 <= s < order")
    if num_phase_bits < 1:
        raise ValueError("num_phase_bits must be >= 1")
    if len(measurement_bitflip_mask) != num_phase_bits:
        raise ValueError("measurement_bitflip_mask must have length num_phase_bits")

    bits = [0] * num_phase_bits
    feedback_fraction = 0.0
    for j in range(num_phase_bits, 0, -1):
        modular_power = pow(2, j - 1, order)
        powered_phase_fraction = (modular_power * eigenphase_numerator % order) / order
        effective_phase_fraction = powered_phase_fraction - feedback_fraction
        probability_zero = math.cos(math.pi * effective_phase_fraction) ** 2
        raw_bit = 0 if float(rng.random()) < probability_zero else 1
        bit = 1 - raw_bit if measurement_bitflip_mask[j - 1] else raw_bit
        bits[j - 1] = bit

        # If x_j is the feedback fraction used at phase bit j, then
        # x_(j-1) = b_j/4 + x_j/2.
        feedback_fraction = (bit / 4.0) + (feedback_fraction / 2.0)

    return bits


def sample_kitaev_phase_bits_from_order(
    order: int,
    num_phase_bits: int,
    measurement_error_probability: float,
    rng: np.random.Generator,
    single_measurement_bitflip_bits: tuple[int, ...] | None = None,
) -> list[int]:
    """Sample noisy Kitaev bits after drawing a uniform eigenphase s/r.

    When ``single_measurement_bitflip_bits`` is supplied, exactly one bit is
    selected uniformly from those 1-indexed positions and flipped. This
    overrides independent-p bit-flip sampling, matching the statevector
    measurement-error diagnostics.
    """
    if order < 1:
        raise ValueError("order must be >= 1")
    if num_phase_bits < 1:
        raise ValueError("num_phase_bits must be >= 1")
    probability = validate_measurement_error_probability(measurement_error_probability)
    eigenphase_numerator = int(rng.integers(0, order))
    if single_measurement_bitflip_bits is not None:
        measurement_bitflip_mask = choose_single_measurement_bitflip_mask(
            num_phase_bits=num_phase_bits,
            rng=rng,
            bit_numbers=single_measurement_bitflip_bits,
        )
    else:
        error_config = (
            ErrorConfig()
            if probability == 0.0
            else ErrorConfig(
                measurement_bitflip=True,
                measurement_bitflip_probability=probability,
            )
        )
        measurement_bitflip_mask = choose_measurement_bitflip_mask(
            num_phase_bits,
            error_config=error_config,
            rng=rng,
        )
    return sample_kitaev_phase_bits_for_eigenphase(
        eigenphase_numerator=eigenphase_numerator,
        order=order,
        num_phase_bits=num_phase_bits,
        measurement_bitflip_mask=measurement_bitflip_mask,
        rng=rng,
    )


def simulate_kitaev_cf_membership_from_order(
    order: int,
    num_phase_bits: int,
    measurement_error_probability: float,
    trials: int,
    rng: np.random.Generator,
    single_measurement_bitflip_bits: tuple[int, ...] | None = None,
) -> int:
    """Return the number of trials whose noisy Kitaev bits lie inside S."""
    if trials < 1:
        raise ValueError("trials must be >= 1")
    inside_trials = 0
    for _ in range(trials):
        bits = sample_kitaev_phase_bits_from_order(
            order=order,
            num_phase_bits=num_phase_bits,
            measurement_error_probability=measurement_error_probability,
            rng=rng,
            single_measurement_bitflip_bits=single_measurement_bitflip_bits,
        )
        if within_cf_sufficient_bound(bits, true_order=order):
            inside_trials += 1
    return inside_trials
