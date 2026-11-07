import numpy as np
import pytest

from graphs.measurement_error.kitaev_eigenphase_sampling import (
    sample_kitaev_phase_bits_for_eigenphase,
    sample_kitaev_phase_bits_from_order,
    simulate_kitaev_cf_membership_from_order,
)
from shor_standard.analytic_sampling import qpe_outcome_probability


def bits_to_integer(bits):
    value = 0
    for bit in bits:
        value = (2 * value) + bit
    return value


@pytest.mark.parametrize(
    ("eigenphase_numerator", "expected_bits"),
    [
        (0, [0, 0, 0, 0]),
        (1, [0, 1, 0, 0]),
        (2, [1, 0, 0, 0]),
        (3, [1, 1, 0, 0]),
    ],
)
def test_power_of_two_eigenphases_are_exact(eigenphase_numerator, expected_bits):
    assert (
        sample_kitaev_phase_bits_for_eigenphase(
            eigenphase_numerator=eigenphase_numerator,
            order=4,
            num_phase_bits=4,
            measurement_bitflip_mask=[False] * 4,
            rng=np.random.default_rng(123),
        )
        == expected_bits
    )


def test_flipped_measured_bit_enters_later_feedback():
    clean = sample_kitaev_phase_bits_for_eigenphase(
        eigenphase_numerator=0,
        order=3,
        num_phase_bits=4,
        measurement_bitflip_mask=[False] * 4,
        rng=np.random.default_rng(1),
    )
    noisy = sample_kitaev_phase_bits_for_eigenphase(
        eigenphase_numerator=0,
        order=3,
        num_phase_bits=4,
        measurement_bitflip_mask=[False, True, False, False],
        rng=np.random.default_rng(1),
    )

    assert clean == [0, 0, 0, 0]
    assert noisy == [1, 1, 0, 0]
    assert noisy != [0, 1, 0, 0]


def test_forced_single_flip_uses_only_requested_bit_positions():
    bits = sample_kitaev_phase_bits_from_order(
        order=1,
        num_phase_bits=4,
        measurement_error_probability=0.0,
        rng=np.random.default_rng(123),
        single_measurement_bitflip_bits=(2,),
    )

    assert bits[1] == 1


def test_clean_sampled_distribution_matches_exact_qpe_distribution():
    order = 3
    num_phase_bits = 4
    num_trials = 40_000
    rng = np.random.default_rng(123)
    counts = np.zeros(2**num_phase_bits, dtype=int)

    for _ in range(num_trials):
        bits = sample_kitaev_phase_bits_from_order(
            order=order,
            num_phase_bits=num_phase_bits,
            measurement_error_probability=0.0,
            rng=rng,
        )
        counts[bits_to_integer(bits)] += 1

    observed = counts / num_trials
    expected = np.array(
        [
            sum(
                qpe_outcome_probability(
                    y=outcome,
                    eigenphase_numerator=numerator,
                    order=order,
                    num_control_qubits=num_phase_bits,
                )
                for numerator in range(order)
            )
            / order
            for outcome in range(2**num_phase_bits)
        ]
    )
    np.testing.assert_allclose(observed, expected, atol=0.006)


def test_clean_power_of_two_order_is_always_inside_cf_set():
    assert (
        simulate_kitaev_cf_membership_from_order(
            order=4,
            num_phase_bits=8,
            measurement_error_probability=0.0,
            trials=100,
            rng=np.random.default_rng(123),
        )
        == 100
    )
