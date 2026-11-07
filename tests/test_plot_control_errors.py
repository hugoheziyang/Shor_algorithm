"""Probability, postprocessing, sampling, and export checks for location plots."""

from dataclasses import replace
from pathlib import Path
import json
import math
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import graphs.control_error.common as common
from graphs.control_error.cli import build_argument_parser, config_from_args, save_csv
from graphs.control_error.common import (
    RecoveryEvaluator,
    SweepConfig,
    run_sweep,
    scan_errors,
)
from graphs.control_error.plotting import heatmap_values
from shor_common import ControlError
from shor_common.classical_post import EkeraPostprocessingConfig
from shor_common.control_errors import control_error_location
from shor_common.shor_utils import recover_order_with_mode
from shor_standard.analytic_sampling import qpe_outcome_probability
from shor_standard.phase_estimation import integer_to_bits


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("N,a,t", [(15, 2, 4), (21, 11, 6), (33, 2, 7)])
def test_clean_distributions_match_independent_analytic_qpe(N, a, t):
    evaluator = RecoveryEvaluator(SweepConfig(N, a, t, 1))
    order = evaluator.true_order
    expected = np.array(
        [
            sum(qpe_outcome_probability(y, s, order, t) for s in range(order)) / order
            for y in range(2**t)
        ]
    )
    for algorithm in common.ALGORITHMS:
        probabilities = evaluator.probabilities(algorithm)
        np.testing.assert_allclose(probabilities, expected, atol=2e-13)
        assert probabilities.sum() == pytest.approx(1.0)
        assert np.all(probabilities >= 0)


def kraus_reference_probabilities(unitary, work, t, error):
    """Independent round operators as 2M-by-M matrices, then project each bit."""
    dimension = len(work)
    identity = np.eye(dimension, dtype=complex)
    hadamard = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    pauli = {
        "X": np.array([[0, 1], [1, 0]]),
        "Y": np.array([[0, -1j], [1j, 0]]),
        "Z": np.diag([1, -1]),
    }[error.pauli]
    fault = np.kron(pauli, identity)
    probabilities = np.zeros(2**t)

    def recurse(k, bits, branch_work):
        if k == 0:
            probabilities[int("".join(map(str, bits)), 2)] = np.vdot(
                branch_work, branch_work
            ).real
            return
        matrix = np.vstack([identity, identity]) / np.sqrt(2)
        if error.case == 1 and error.k == t + 1 - k:
            matrix = fault @ matrix
        matrix[dimension:] = (
            np.linalg.matrix_power(unitary, 2 ** (k - 1)) @ matrix[dimension:]
        )
        if error.case == 2 and error.k == t + 1 - k:
            matrix = fault @ matrix
        for local_index, partner in enumerate(range(t, k, -1), 1):
            if error.case == 3 and (error.k, error.l) == (k, local_index):
                matrix = fault @ matrix
            angle = -2 * np.pi * bits[partner - 1] / 2 ** (partner - k + 1)
            matrix = np.kron(np.diag([1, np.exp(1j * angle)]), identity) @ matrix
        if error.case == 3 and (error.k, error.l) == (k, t - k + 1):
            matrix = fault @ matrix
        matrix = np.kron(hadamard, identity) @ matrix
        if error.case == 3 and error.k == k and error.l > t - k + 1:
            matrix = fault @ matrix
        for bit in (0, 1):
            updated = bits.copy()
            updated[k - 1] = bit
            recurse(
                k - 1,
                updated,
                matrix[bit * dimension : (bit + 1) * dimension] @ branch_work,
            )

    recurse(t, [0] * t, work)
    return probabilities


@pytest.mark.parametrize("pauli", ["X", "Y", "Z"])
def test_exact_branch_enumeration_matches_independent_kraus_matrices(pauli):
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    unitary = h @ np.diag(np.exp(2j * np.pi * np.array([0.137, 0.371]))) @ h
    work = np.array([1, 0.4j]) / np.sqrt(1.16)

    def power_factory(power):
        return np.linalg.matrix_power(unitary, power)

    for case in (1, 2, 3):
        config = SweepConfig(21, 11, 4, case, pauli=pauli)
        for error in scan_errors(config):
            actual = common.exact_kitaev_probabilities(work, power_factory, 4, error)
            expected = kraus_reference_probabilities(unitary, work, 4, error)
            np.testing.assert_allclose(actual, expected, atol=2e-13, err_msg=str(error))


@pytest.mark.parametrize("postprocess", ["one_shot", "rescue", "ekera"])
@pytest.mark.parametrize("case", [1, 2, 3])
def test_exact_success_is_sum_of_actual_postprocessor_outcomes(postprocess, case):
    config = SweepConfig(
        21,
        11,
        6,
        case,
        postprocess_mode=postprocess,
        ekera_config=EkeraPostprocessingConfig(0, 1.0),
    )
    evaluator = RecoveryEvaluator(config)
    successful = np.array(
        [
            recover_order_with_mode(
                integer_to_bits(y, 6), 11, 21, postprocess, config.ekera_config
            )
            == 6
            for y in range(64)
        ]
    )
    for algorithm in common.ALGORITHMS:
        for error in (None, scan_errors(config)[0], scan_errors(config)[-1]):
            estimate = evaluator.estimate(algorithm, error)
            expected = evaluator.probabilities(algorithm, error)[successful].sum()
            assert estimate.probability == pytest.approx(expected, abs=2e-13)
            assert estimate.trials is None
            assert estimate.standard_error == 0
            assert estimate.ci95_low == estimate.probability == estimate.ci95_high


def test_exact_recovery_criterion_requires_true_order_not_a_multiple():
    evaluator = RecoveryEvaluator(SweepConfig(15, 2, 4, 1))
    assert recover_order_with_mode(integer_to_bits(2, 4), 2, 15, "one_shot") == 8
    assert not evaluator.is_success(2)
    for algorithm in common.ALGORITHMS:
        assert evaluator.estimate(algorithm).probability == pytest.approx(0.5)


@pytest.mark.parametrize("pauli", ["X", "Y", "Z"])
def test_sweep_equivalence_regions_and_heatmap_orientation(pauli):
    result = run_sweep(SweepConfig(21, 11, 6, 3, pauli=pauli))
    delta = heatmap_values(result, "difference")
    found_difference = False
    for row in result.rows:
        if row["algorithm"] != "difference" or row["is_baseline"]:
            continue
        assert delta[row["l"] - 1, row["k"] - 1] == row["success_probability"]
        assert row["potentially_distinguishing"] == (row["l"] >= 6 - row["k"] + 3)
        if pauli == "Z" or not row["potentially_distinguishing"]:
            assert row["success_probability"] == pytest.approx(0.0, abs=2e-13)
        found_difference |= abs(row["success_probability"]) > 1e-8
    assert found_difference == (pauli != "Z")


@pytest.mark.parametrize("case", [1, 2])
def test_case1_case2_exact_differences_vanish(case):
    for pauli in ("X", "Y", "Z"):
        result = run_sweep(SweepConfig(21, 11, 6, case, pauli=pauli))
        assert result.metadata["site_count"] == 6
        assert all(
            abs(row["success_probability"]) < 2e-13
            for row in result.rows
            if row["algorithm"] == "difference"
        )


@pytest.mark.parametrize("region,count", [("all", 16), ("3A", 10), ("3B", 6)])
def test_selected_regions_preserve_grid_and_mapping(region, count):
    config = SweepConfig(21, 11, 4, 3, region=region)
    errors = scan_errors(config)
    assert len(errors) == count
    result = run_sweep(config)
    values = heatmap_values(result, "standard")
    assert np.isfinite(values).sum() == count
    for error in errors:
        location = control_error_location(error, 4)
        assert region == "all" or location["region"] == region
        assert np.isfinite(values[error.l - 1, error.k - 1])


def test_exact_runs_are_seed_independent_and_repeatable():
    config = SweepConfig(21, 11, 5, 3)
    first = run_sweep(config)
    second = run_sweep(replace(config, seed=273, trials=7))
    assert first.rows == second.rows
    assert first.metadata["seed_entropy"] is None
    assert second.metadata["seed_entropy"] is None


def test_fixed_seed_sampled_runs_repeat_and_match_region_subsets():
    config = SweepConfig(21, 11, 4, 3, method="monte-carlo", trials=75, seed=9)
    first = run_sweep(config)
    second = run_sweep(config)
    assert first.rows == second.rows
    region = run_sweep(replace(config, region="3B", algorithms=("kitaev", "standard")))
    expected = [
        row for row in first.rows if row["region"] == "3B" or row["is_baseline"]
    ]

    def key(row):
        return row["site_label"] or 0, row["algorithm"]

    assert sorted(region.rows, key=key) == sorted(expected, key=key)


def test_seed_omitted_requests_fresh_entropy_and_exact_mode_does_not(monkeypatch):
    requests = []

    def seed_sequence(seed):
        requests.append(seed)
        return SimpleNamespace(entropy=100 + len(requests))

    monkeypatch.setattr(common.np.random, "SeedSequence", seed_sequence)
    config = SweepConfig(21, 11, 4, 1, method="monte-carlo")
    first, second = RecoveryEvaluator(config), RecoveryEvaluator(config)
    assert requests == [None, None]
    assert first.seed_entropy != second.seed_entropy
    assert RecoveryEvaluator(replace(config, method="exact")).seed_entropy is None
    assert requests == [None, None]


def test_large_t_sampled_kitaev_never_enumerates_full_distribution(monkeypatch):
    evaluator = RecoveryEvaluator(
        SweepConfig(
            21,
            11,
            29,
            3,
            method="monte-carlo",
            algorithms=("kitaev",),
            trials=3,
            seed=2,
        )
    )

    def fail(*args, **kwargs):
        raise AssertionError("sampled Kitaev must not build the full distribution")

    monkeypatch.setattr(evaluator, "probabilities", fail)
    monkeypatch.setattr(common, "exact_kitaev_probabilities", fail)
    estimate = evaluator.estimate("kitaev", ControlError(3, 29, "X", 29))
    assert estimate.trials == 3
    assert 0 <= estimate.probability <= 1


def test_standard_sampling_evolves_only_once_and_postprocessing_is_cached(monkeypatch):
    evaluator = RecoveryEvaluator(
        SweepConfig(21, 11, 6, 1, method="monte-carlo", seed=2)
    )
    original = evaluator.probabilities
    calls = []

    def probabilities(algorithm, error=None):
        calls.append((algorithm, error))
        return original(algorithm, error)

    monkeypatch.setattr(evaluator, "probabilities", probabilities)
    estimate = evaluator.estimate("standard", ControlError(1, 1, "Z"))
    assert len(calls) == 1
    assert estimate.trials == 1000
    assert len(evaluator.recovery_cache) <= 64
    before = len(evaluator.recovery_cache)
    evaluator.estimate("standard", ControlError(1, 1, "Z"))
    assert len(evaluator.recovery_cache) == before


@pytest.mark.parametrize("algorithm", common.ALGORITHMS)
@pytest.mark.parametrize("postprocess", ["one_shot", "ekera"])
def test_monte_carlo_agrees_with_exact_probabilities(algorithm, postprocess):
    config = SweepConfig(
        21,
        11,
        5,
        3,
        postprocess_mode=postprocess,
        ekera_config=EkeraPostprocessingConfig(0, 1.0),
        seed=41,
        algorithms=(algorithm,),
        trials=2000,
    )
    error = ControlError(3, 5, "X", 4)
    exact = RecoveryEvaluator(config).estimate(algorithm, error).probability
    estimate = RecoveryEvaluator(replace(config, method="monte-carlo")).estimate(
        algorithm, error
    )
    sigma = math.sqrt(exact * (1 - exact) / config.trials)
    assert abs(estimate.probability - exact) < 6 * sigma + 1e-12
    assert estimate.ci95_low <= estimate.probability <= estimate.ci95_high


def test_probability_intervals_and_independent_difference_intervals():
    zero = common.sampled_estimate(0, 100)
    one = common.sampled_estimate(100, 100)
    assert zero.ci95_low == pytest.approx(0, abs=1e-15)
    assert zero.ci95_high > 0
    assert one.ci95_high == pytest.approx(1)
    assert one.ci95_low < 1
    difference = common.difference_estimate(zero, zero)
    assert difference.probability == 0
    assert difference.ci95_low < 0 < difference.ci95_high
    negative = common.difference_estimate(zero, one)
    assert negative.probability == -1
    assert negative.ci95_low == -1
    assert -1 < negative.ci95_high < 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"N": 1},
        {"a": 3},
        {"num_bits": 0},
        {"case": 4},
        {"pauli": "Q"},
        {"region": "wrong"},
        {"case": 1, "region": "3B"},
        {"method": "wrong"},
        {"trials": 0},
        {"seed": -1},
        {"num_bits": True},
        {"algorithms": ()},
        {"algorithms": ("wrong",)},
        {"num_work_qubits": 1},
        {"num_bits": 29},
        {"num_bits": 29, "method": "monte-carlo"},
        {"num_bits": 19, "algorithms": ("kitaev",)},
        {"num_bits": 1, "region": "3B"},
    ],
)
def test_invalid_configurations_fail_before_simulation(kwargs):
    defaults = {"N": 21, "a": 11, "num_bits": 4, "case": 3}
    with pytest.raises(ValueError):
        SweepConfig(**(defaults | kwargs))


def test_cli_defaults_seed_and_ekera_options():
    parser = build_argument_parser()
    args = parser.parse_args(
        ["21", "--a", "11", "--case", "3", "--method", "monte-carlo"]
    )
    assert args.seed is None
    assert config_from_args(args).seed is None
    assert config_from_args(args).num_bits == 11
    args = parser.parse_args(
        [
            "21",
            "--a",
            "11",
            "--bits",
            "6",
            "--case",
            "3",
            "--postprocess",
            "ekera",
            "--ekera-frequency-bound",
            "3",
            "--ekera-smoothness-multiplier",
            "2",
            "--ekera-order-bit-bound",
            "5",
        ]
    )
    assert config_from_args(args).ekera_config == EkeraPostprocessingConfig(3, 2.0, 5)


def test_general_entry_point_accepts_case3_region_and_ekera_parameters():
    args = build_argument_parser().parse_args(
        [
            "21",
            "--a",
            "11",
            "--bits",
            "11",
            "--case",
            "3",
            "--region",
            "3A",
            "--pauli",
            "X",
            "--method",
            "exact",
            "--postprocess",
            "ekera",
            "--ekera-frequency-bound",
            "0",
            "--ekera-smoothness-multiplier",
            "1",
        ]
    )
    config = config_from_args(args)
    assert config.case == 3
    assert config.region == "3A"
    assert config.ekera_config == EkeraPostprocessingConfig(0, 1.0)
    assert len(scan_errors(config)) == 66


@pytest.mark.parametrize(
    "script,options",
    [
        (
            "plot_order_recovery_vs_location.py",
            ["--case", "1", "--postprocess", "ekera"],
        ),
        (
            "plot_order_recovery_vs_location.py",
            ["--case", "2", "--method", "monte-carlo", "--trials", "8"],
        ),
        (
            "plot_order_recovery_vs_location.py",
            ["--case", "3", "--region", "3B", "--pauli", "Y"],
        ),
        (
            "plot_order_recovery_vs_location.py",
            [
                "--case",
                "3",
                "--region",
                "3A",
                "--postprocess",
                "ekera",
                "--ekera-frequency-bound",
                "0",
                "--ekera-smoothness-multiplier",
                "1",
            ],
        ),
        (
            "plot_order_recovery_vs_location.py",
            ["--case", "3", "--region", "3A", "--algorithm", "kitaev"],
        ),
    ],
)
def test_cli_writes_figures_csv_metadata_and_elapsed_time(tmp_path, script, options):
    figure = tmp_path / "figure.png"
    data = tmp_path / "results.csv"
    command = [
        sys.executable,
        str(ROOT / "graphs" / "control_error" / script),
        "21",
        "--a",
        "11",
        "--bits",
        "4",
        "--output",
        str(figure),
        "--data-output",
        str(data),
        *options,
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stderr
    assert figure.stat().st_size > 1000
    assert "site_label" in data.read_text()
    assert "time_taken_seconds:" in completed.stdout
    metadata = json.loads(data.with_suffix(".json").read_text())
    assert metadata["true_order"] == 6
    assert metadata["site_count"] > 0
    if "monte-carlo" in options:
        assert "seed: None (fresh randomness)" in completed.stdout
        assert metadata["requested_seed"] is None
        assert isinstance(metadata["seed_entropy"], int)
    else:
        assert metadata["seed_entropy"] is None


def test_csv_includes_per_site_uncertainty_and_difference_sign(tmp_path):
    result = run_sweep(
        SweepConfig(21, 11, 4, 1, method="monte-carlo", seed=2, trials=10)
    )
    path = tmp_path / "results.csv"
    save_csv(path, result.rows)
    import csv

    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    assert "ci95_low" in rows[0]
    assert "kitaev_round" in rows[0]
    for row in result.rows:
        if row["algorithm"] != "difference":
            continue
        matching = {
            other["algorithm"]: other
            for other in result.rows
            if other["site_label"] == row["site_label"]
        }
        assert row["success_probability"] == (
            matching["standard"]["success_probability"]
            - matching["kitaev"]["success_probability"]
        )


def test_normalization_errors_are_not_silently_hidden():
    for probabilities in ([0.2, 0.3], [0.2, -0.1, 0.9], [np.nan, 1]):
        with pytest.raises(RuntimeError, match="normalized"):
            common._normalized_probabilities(probabilities)
