from pathlib import Path

import numpy as np
import pytest

from graphs.measurement_error.plot_nearest_peak_decimal_distance_vs_error_probability import (
    build_fixed_instance,
)
from graphs.measurement_error.plot_noisy_order_recovery_success_vs_order import (
    NoisyOrderRecoveryResult,
    analytic_recovery_reference_values,
    build_argument_parser,
    coprime_numerator_probability,
    euler_totient,
    plot_noisy_order_recovery_success_vs_order,
    predicted_recovery_probability,
    simulate_noisy_order_recovery_vs_order,
)
from graphs.measurement_error.plot_order_recovery_success_vs_order import (
    KITAEV_ALGORITHM,
    STANDARD_ALGORITHM,
)
from shor_standard.backends import ANALYTIC_STANDARD_BACKEND


@pytest.mark.parametrize(
    ("value", "expected"),
    [(1, 1), (2, 1), (4, 2), (6, 2), (9, 6), (10, 4), (49, 42)],
)
def test_euler_totient(value, expected):
    assert euler_totient(value) == expected


def test_predicted_recovery_probability_uses_coprime_fraction():
    assert coprime_numerator_probability(4) == 0.5
    assert predicted_recovery_probability(0.25, 4) == pytest.approx(0.375)


def test_analytic_recovery_references_transform_outside_probability():
    instances = [build_fixed_instance(15, 2)]

    assert analytic_recovery_reference_values(
        instances=instances,
        measurement_error_probability=0.1,
        reference_curve="mp",
    ) == pytest.approx([np.exp(-0.2) * 0.5])
    assert analytic_recovery_reference_values(
        instances=instances,
        measurement_error_probability=0.1,
        reference_curve="2mp",
    ) == pytest.approx([np.exp(-0.4) * 0.5])


def test_argument_parser_matches_membership_script_options():
    args = build_argument_parser().parse_args(
        [
            "--algorithm",
            "kitaev",
            "standard",
            "--single-measurement-bitflip-range",
            "safe-tail",
            "--classical-error-correction",
            "--reference-curves",
            "mp",
            "2mp",
            "--include-safe-tail-propagation-reference",
            "--log-x",
        ]
    )

    assert args.algorithm == [KITAEV_ALGORITHM, STANDARD_ALGORITHM]
    assert args.single_measurement_bitflip_range == ["safe-tail"]
    assert args.classical_error_correction
    assert args.reference_curves == ["mp", "2mp"]
    assert args.include_safe_tail_propagation_reference
    assert args.log_x


def test_simulate_noisy_order_recovery_runs_standard_analytic():
    instance = build_fixed_instance(15, 2)
    results = simulate_noisy_order_recovery_vs_order(
        instances=[instance],
        algorithms=[STANDARD_ALGORITHM],
        num_phase_bits=8,
        measurement_error_probability=0.1,
        trials_per_instance=3,
        rng=np.random.default_rng(123),
        standard_backend=ANALYTIC_STANDARD_BACKEND,
        analytic_window=20,
    )

    assert len(results) == 1
    assert results[0].trials == 3
    assert 0 <= results[0].successful_trials <= 3


def test_plot_noisy_order_recovery_success_writes_file(tmp_path):
    instance = build_fixed_instance(15, 2)
    results = [
        NoisyOrderRecoveryResult(
            instance=instance,
            algorithm=KITAEV_ALGORITHM,
            measurement_error_probability=0.1,
            trials=10,
            num_phase_bits=8,
            successful_trials=4,
            standard_backend=ANALYTIC_STANDARD_BACKEND,
        ),
        NoisyOrderRecoveryResult(
            instance=instance,
            algorithm=STANDARD_ALGORITHM,
            measurement_error_probability=0.1,
            trials=10,
            num_phase_bits=8,
            successful_trials=5,
            standard_backend=ANALYTIC_STANDARD_BACKEND,
        ),
    ]
    output_path = Path(tmp_path) / "order_recovery.png"

    plot_noisy_order_recovery_success_vs_order(
        output_path=output_path,
        results=results,
        algorithms=[KITAEV_ALGORITHM, STANDARD_ALGORITHM],
        num_phase_bits=8,
        measurement_error_probability=0.1,
        trials_per_instance=10,
        reference_curves=("mp", "2mp"),
    )

    assert output_path.exists()
