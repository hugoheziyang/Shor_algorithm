import math
from fractions import Fraction

import pytest

from shor_common.classical_post import (
    EkeraPostprocessingConfig,
    validate_ekera_postprocessing_config,
    bits_to_fraction,
    continued_fraction_expansion,
    convergents_from_cf,
    convergents,
    recover_order_from_fraction_one_shot,
    recover_order_from_bits_one_shot,
    ekera_reduced_order_candidates,
    recover_order_from_bits_ekera,
    recover_order_from_frequency_ekera,
    recover_order_from_reduced_candidate_ekera,
    reduce_to_order,
    recover_order_from_fraction,
    recover_order_from_bits,
    shor_factors_from_order,
)


def test_bits_to_fraction():
    assert bits_to_fraction([1, 0, 1]) == Fraction(5, 8)
    assert bits_to_fraction([0, 1, 0, 0]) == Fraction(1, 4)


def test_continued_fraction_expansion():
    assert continued_fraction_expansion(Fraction(11, 16)) == [0, 1, 2, 5]
    assert continued_fraction_expansion(Fraction(1, 4)) == [0, 4]


def test_convergents_from_cf():
    cf = [0, 4]
    convs = convergents_from_cf(cf)
    assert convs == [Fraction(0, 1), Fraction(1, 4)]


def test_convergents_wrapper():
    convs = convergents(Fraction(11, 16))
    assert convs[-1] == Fraction(11, 16)


def test_reduce_to_order():
    # For a=2 mod 15, the true order is 4.
    # 8 is also a valid exponent, but should reduce to 4.
    assert reduce_to_order(2, 8, 15) == 4


def test_recover_order_from_fraction():
    r = recover_order_from_fraction(Fraction(1, 4), a=2, N=15)
    assert r == 4


def test_recover_order_from_fraction_reduced_phase():
    # 1/2 corresponds to 2/4, so the denominator alone is not the true order.
    # The routine should recover the true order by checking multiples.
    r = recover_order_from_fraction(Fraction(1, 2), a=2, N=15)
    assert r == 4


def test_recover_order_from_fraction_one_shot():
    r = recover_order_from_fraction_one_shot(Fraction(1, 4), a=2, N=15)
    assert r == 4


def test_one_shot_keeps_verified_convergent_denominator_without_reducing():
    # The true order is 4, but 12 is a verified convergent denominator and the
    # one-shot policy intentionally leaves it unreduced.
    candidate = recover_order_from_fraction_one_shot(Fraction(5, 64), a=2, N=15)
    assert candidate == 12


def test_recover_order_from_fraction_one_shot_reduced_phase_returns_none():
    # A single hardware-like shot only reveals denominator 2 here, not the
    # full order 4, so post-processing should fail cleanly and rely on a rerun.
    r = recover_order_from_fraction_one_shot(Fraction(1, 2), a=2, N=15)
    assert r is None


def test_recover_order_from_fraction_one_shot_checks_all_bounded_convergents():
    # The convergents of 2/9 include 1/4 and then 2/9. For a=2 mod 15 the true
    # order is 4, so a one-shot routine should not insist on the last bounded
    # convergent if an earlier bounded convergent already verifies.
    r = recover_order_from_fraction_one_shot(Fraction(2, 9), a=2, N=15)
    assert r == 4


def test_recover_order_from_bits():
    bits = [0, 1, 0, 0]  # 0.0100_2 = 1/4
    r = recover_order_from_bits(bits, a=2, N=15)
    assert r == 4


def test_recover_order_from_bits_one_shot():
    bits = [0, 1, 0, 0]  # 0.0100_2 = 1/4
    r = recover_order_from_bits_one_shot(bits, a=2, N=15)
    assert r == 4


def test_recover_order_from_bits_one_shot_reduced_phase_returns_none():
    bits = [1, 0, 0, 0]  # 0.1000_2 = 1/2
    r = recover_order_from_bits_one_shot(bits, a=2, N=15)
    assert r is None


def test_ekera_recovers_order_from_non_coprime_peak_index():
    # For order 6, z=3 reduces the convergent denominator to 2. Ekera's
    # cm-smooth completion recovers the missing factor 3 from the same shot.
    assert recover_order_from_frequency_ekera(512, 10, a=2, N=21) == 6
    assert recover_order_from_bits_ekera(
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        a=2,
        N=21,
    ) == 6


def test_ekera_smooth_completion_can_recover_order_from_zero_peak():
    # Here z=0 gives the reduced candidate r/gcd(r, 0) = 1. Because r=6 is
    # cm-smooth for the default m=5 and c=10, Algorithm 2 completes 1 to 6.
    assert recover_order_from_bits_ekera([0] * 11, a=11, N=21) == 6


def test_ekera_frequency_search_recovers_neighboring_optimal_frequency():
    without_search = recover_order_from_frequency_ekera(
        177,
        10,
        a=2,
        N=21,
        config=EkeraPostprocessingConfig(frequency_search_bound=0),
    )
    with_search = recover_order_from_frequency_ekera(
        177,
        10,
        a=2,
        N=21,
        config=EkeraPostprocessingConfig(frequency_search_bound=2),
    )

    assert without_search == 174
    assert with_search == 6


def test_ekera_uses_last_convergent_below_sqrt_q():
    # 341/1024 is close to 1/3 and the last denominator below sqrt(1024)
    # is therefore 3.
    assert ekera_reduced_order_candidates(341, 10, 0) == {3}


def test_default_ekera_cutoff_preserves_the_original_integer_rule():
    for t in range(1, 9):
        Q = 1 << t
        for frequency in range(Q):
            bounded = [
                approximation.denominator
                for approximation in convergents(Fraction(frequency, Q))
                if approximation.denominator**2 < Q
            ]
            assert ekera_reduced_order_candidates(frequency, t, 0) == {bounded[-1]}


@pytest.mark.parametrize(
    "exponent,expected",
    [(0, set()), (0.25, {20}), (0.5, {855}), (0.75, {2048}), (1, {2048})],
)
def test_ekera_cutoff_exponent_changes_the_selected_candidate(exponent, expected):
    # Identical measured phase 103/2048, represented with t=20 bits.
    assert ekera_reduced_order_candidates(103 << 9, 20, 0, exponent) == expected


def test_custom_ekera_cutoff_reaches_full_order_recovery():
    default = EkeraPostprocessingConfig(0, 1, 6)
    custom = EkeraPostprocessingConfig(0, 1, 6, cutoff_exponent=0.25)
    assert recover_order_from_frequency_ekera(103 << 9, 20, 2, 55, default) is None
    assert recover_order_from_frequency_ekera(103 << 9, 20, 2, 55, custom) == 20
    assert validate_ekera_postprocessing_config(custom).to_dict()["cutoff_exponent"] == 0.25


def test_cutoff_comparisons_are_strict_at_power_of_two_boundaries():
    # The only nontrivial convergent is 1/8. At q<8 it must be excluded.
    assert ekera_reduced_order_candidates(8, 6, 0, 0.5) == {1}
    assert ekera_reduced_order_candidates(8, 6, 0, math.nextafter(0.5, 1)) == {8}
    assert ekera_reduced_order_candidates(8, 6, 0, math.nextafter(0.5, 0)) == {1}
    # At alpha=1, the full denominator 2**t is still excluded.
    assert ekera_reduced_order_candidates(1, 6, 0, 1) == {1}
    # Fractional exponents retain eligible integer denominators.
    assert ekera_reduced_order_candidates(21, 6, 0, 0.3) == {3}


def test_cutoff_exponent_handles_large_phase_registers_without_float_overflow():
    # 2**(0.731*2048) cannot be represented as a binary float.
    t, denominator_bits = 2048, 1497
    frequency = 1 << (t - denominator_bits)
    assert ekera_reduced_order_candidates(frequency, t, 0, 0.731) == {
        1 << denominator_bits
    }
    assert ekera_reduced_order_candidates(frequency, t, 0, 0.73) == {1}


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf"), True])
def test_invalid_ekera_cutoff_exponents_are_rejected(value):
    with pytest.raises(ValueError, match="cutoff_exponent"):
        validate_ekera_postprocessing_config(EkeraPostprocessingConfig(cutoff_exponent=value))
    with pytest.raises(ValueError, match="cutoff_exponent"):
        ekera_reduced_order_candidates(341, 10, 0, value)


def test_ekera_reduced_candidate_completion_returns_exact_order():
    assert recover_order_from_reduced_candidate_ekera(
        2,
        a=2,
        N=21,
        order_bit_bound=5,
    ) == 6


def test_ekera_accepts_tighter_explicit_order_bound_below_n():
    config = EkeraPostprocessingConfig(order_bit_bound=3)

    assert recover_order_from_frequency_ekera(
        0,
        10,
        a=2,
        N=21,
        config=config,
    ) == 6


def test_shor_factors_from_order():
    factors = shor_factors_from_order(a=2, r=4, N=15)
    assert factors in [(3, 5), (5, 3)]


def test_shor_factors_from_order_rejects_odd_order():
    assert shor_factors_from_order(a=2, r=3, N=15) is None
