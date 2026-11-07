import numpy as np
import pytest

import graphs.coherent_error.common as common
import graphs.coherent_error.plot_order_recovery_success_vs_gaussian_angle_error as gaussian_plot
import graphs.coherent_error.plot_order_recovery_success_vs_overrotation as order_plot
import graphs.coherent_error.plot_phase_estimation_distribution as distribution_plot
from shor_common.errors import ErrorConfig


def test_coherent_error_config_sets_only_inverse_qft_error():
    config = common.coherent_error_config(0.125)

    assert config == ErrorConfig(inverse_qft_coherent_overrotation=0.125)


def test_normalize_algorithms_defaults_to_both_and_deduplicates():
    assert common.normalize_algorithms(None) == ["kitaev", "standard"]
    assert common.normalize_algorithms(["standard", "standard"]) == ["standard"]


def test_build_overrotation_values_accepts_explicit_or_even_grid():
    assert order_plot.build_overrotation_values(
        [0.2, -0.1],
        -1.0,
        1.0,
        5,
    ) == [0.2, -0.1]
    np.testing.assert_allclose(
        order_plot.build_overrotation_values(None, -0.1, 0.1, 3),
        [-0.1, 0.0, 0.1],
    )


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_validate_overrotations_rejects_nonfinite_values(value):
    with pytest.raises(ValueError, match="finite"):
        common.validate_overrotations([value])


def test_sample_phase_distribution_counts_bit_strings(monkeypatch):
    outcomes = iter(([0, 0], [0, 1], [0, 1], [1, 1]))

    def fake_attempt(**kwargs):
        return {"bits": list(next(outcomes))}

    monkeypatch.setattr(distribution_plot, "run_order_attempt", fake_attempt)

    probabilities = distribution_plot.sample_phase_distribution(
        algorithm="kitaev",
        N=15,
        a=2,
        num_phase_bits=2,
        overrotation=0.1,
        trials=4,
        rng=np.random.default_rng(1),
    )

    np.testing.assert_allclose(probabilities, [0.25, 0.5, 0.0, 0.25])


def test_exact_order_success_uses_exact_true_order(monkeypatch):
    recovered_orders = iter((4, 8, None, 4))

    def fake_attempt(**kwargs):
        return {"order": next(recovered_orders)}

    monkeypatch.setattr(order_plot, "run_order_attempt", fake_attempt)

    successes, probability, standard_error = order_plot.estimate_exact_order_success(
        algorithm="standard",
        N=15,
        a=2,
        true_order=4,
        num_phase_bits=3,
        overrotation=0.1,
        trials=4,
        rng=np.random.default_rng(1),
    )

    assert successes == 2
    assert probability == 0.5
    assert np.isclose(standard_error, 0.25)


@pytest.mark.parametrize(
    ("algorithm", "expected_keyword"),
    [("kitaev", "num_phase_bits"), ("standard", "num_control_qubits")],
)
def test_run_order_attempt_dispatches_with_coherent_config(
    monkeypatch,
    algorithm,
    expected_keyword,
):
    calls = []

    def fake_attempt(**kwargs):
        calls.append(kwargs)
        return {"bits": [0, 0], "order": None}

    monkeypatch.setattr(common, f"{algorithm}_order_attempt", fake_attempt)

    common.run_order_attempt(
        algorithm=algorithm,
        N=15,
        a=2,
        num_phase_bits=2,
        overrotation=-0.2,
        rng=np.random.default_rng(1),
    )

    assert calls[0][expected_keyword] == 2
    assert calls[0]["error_config"] == ErrorConfig(
        inverse_qft_coherent_overrotation=-0.2
    )
    if algorithm == "standard":
        assert calls[0]["standard_backend"] == "statevector"


def test_coherent_plot_seed_defaults_to_fresh_randomness():
    assert distribution_plot.build_argument_parser().parse_args(["15"]).seed is None
    assert order_plot.build_argument_parser().parse_args(["15"]).seed is None
    assert gaussian_plot.build_argument_parser().parse_args(["15"]).seed is None


@pytest.mark.parametrize(
    ("algorithm", "expected_config"),
    [
        (
            "kitaev",
            ErrorConfig(inverse_qft_single_qubit_angle_error_stddev=0.125),
        ),
        (
            "standard",
            ErrorConfig(inverse_qft_two_qubit_angle_error_stddev=0.125),
        ),
    ],
)
def test_gaussian_angle_error_config_is_algorithm_specific(
    algorithm,
    expected_config,
):
    assert common.gaussian_angle_error_config(algorithm, 0.125) == expected_config


def test_build_angle_error_stddev_values_accepts_explicit_or_even_grid():
    assert gaussian_plot.build_angle_error_stddev_values(
        [0.2, 0.1],
        0.0,
        1.0,
        5,
    ) == [0.2, 0.1]
    np.testing.assert_allclose(
        gaussian_plot.build_angle_error_stddev_values(None, 0.0, 0.1, 3),
        [0.0, 0.05, 0.1],
    )


@pytest.mark.parametrize("value", [-0.1, np.nan, np.inf])
def test_validate_angle_error_stddevs_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="finite and >= 0"):
        common.validate_angle_error_stddevs([value])


def test_gaussian_plot_records_physical_location_counts():
    assert gaussian_plot.inverse_qft_angle_error_location_count("kitaev", 5) == 4
    assert gaussian_plot.inverse_qft_angle_error_location_count("standard", 5) == 10


@pytest.mark.parametrize(
    ("algorithm", "expected_keyword", "expected_field"),
    [
        ("kitaev", "num_phase_bits", "inverse_qft_single_qubit_angle_error_stddev"),
        ("standard", "num_control_qubits", "inverse_qft_two_qubit_angle_error_stddev"),
    ],
)
def test_run_gaussian_angle_error_attempt_dispatches_physical_model(
    monkeypatch,
    algorithm,
    expected_keyword,
    expected_field,
):
    calls = []

    def fake_attempt(**kwargs):
        calls.append(kwargs)
        return {"bits": [0, 0], "order": None}

    monkeypatch.setattr(common, f"{algorithm}_order_attempt", fake_attempt)
    common.run_gaussian_angle_error_order_attempt(
        algorithm=algorithm,
        N=15,
        a=2,
        num_phase_bits=4,
        angle_error_stddev=0.125,
        rng=np.random.default_rng(1),
    )

    assert calls[0][expected_keyword] == 4
    assert getattr(calls[0]["error_config"], expected_field) == 0.125
    if algorithm == "standard":
        assert calls[0]["standard_backend"] == "statevector"
