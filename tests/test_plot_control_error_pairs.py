"""Two-fault physics, vectorized site ordering, and pair-plot CLI integration."""

from dataclasses import replace
from itertools import product
from pathlib import Path
import csv
import json
import subprocess
import sys

import numpy as np
import pytest

import graphs.control_error.common as common
from graphs.control_error.cli import build_argument_parser, config_from_args
from graphs.control_error.common import (
    RecoveryEvaluator,
    SweepConfig,
    pair_axis_errors,
    pair_site_lookup,
    run_sweep,
)
from graphs.control_error.plotting import pair_heatmap_values
from shor_common import ControlError


ROOT = Path(__file__).resolve().parents[1]
PAULIS = {
    "X": np.array([[0, 1], [1, 0]], complex),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1, -1]),
}


def independent_kraus_probabilities(unitary, work, t, errors):
    """Explicit 2M-by-M round matrices with projectors for all output branches."""
    dimension = len(work)
    identity = np.eye(dimension, dtype=complex)
    h = np.kron(np.array([[1, 1], [1, -1]]) / np.sqrt(2), identity)
    probabilities = np.zeros(2**t)

    def insert(matrix, case, k, local_index=None):
        for error in errors:
            if (error.case, error.k, error.l) == (case, k, local_index):
                matrix = np.kron(PAULIS[error.pauli], identity) @ matrix
        return matrix

    def visit(k, bits, branch):
        if not k:
            probabilities[int("".join(map(str, bits)), 2)] = np.vdot(
                branch, branch
            ).real
            return
        matrix = np.vstack([identity, identity]) / np.sqrt(2)
        matrix = insert(matrix, 1, t + 1 - k)
        matrix[dimension:] = (
            np.linalg.matrix_power(unitary, 2 ** (k - 1)) @ matrix[dimension:]
        )
        matrix = insert(matrix, 2, t + 1 - k)
        for local_index, partner in enumerate(range(t, k, -1), 1):
            matrix = insert(matrix, 3, k, local_index)
            angle = -2 * np.pi * bits[partner - 1] / 2 ** (partner - k + 1)
            matrix = np.kron(np.diag([1, np.exp(1j * angle)]), identity) @ matrix
        matrix = h @ insert(matrix, 3, k, t - k + 1)
        # Distinct original post-H sites collapse into this slot in local-index order.
        for local_index in range(t - k + 2, t + 1):
            matrix = insert(matrix, 3, k, local_index)
        for bit in (0, 1):
            next_bits = bits.copy()
            next_bits[k - 1] = bit
            visit(
                k - 1,
                next_bits,
                matrix[bit * dimension : (bit + 1) * dimension] @ branch,
            )

    visit(t, [0] * t, work)
    return probabilities


@pytest.mark.parametrize("case", [1, 2, 3])
@pytest.mark.parametrize("paulis", [("X", "X"), ("X", "Z"), ("Z", "Y")])
def test_every_small_pair_matches_independent_branch_matrices(case, paulis):
    config = SweepConfig(21, 11, 3, case, num_errors=2, paulis=paulis)
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    unitary = h @ np.diag(np.exp(2j * np.pi * np.array([0.137, 0.371]))) @ h
    work = np.array([1, 0.4j]) / np.sqrt(1.16)

    def factory(power):
        return np.linalg.matrix_power(unitary, power)

    for first, site2 in product(pair_axis_errors(config), repeat=2):
        second = replace(site2, pauli=paulis[1])
        errors = (first, second)
        actual = common.exact_kitaev_probabilities(work, factory, 3, errors)
        expected = independent_kraus_probabilities(unitary, work, 3, errors)
        np.testing.assert_allclose(actual, expected, atol=3e-13, err_msg=str(errors))


def test_case3_grouping_keeps_original_indices_and_site_labels():
    config = SweepConfig(21, 11, 4, 3, num_errors=2)
    lookup = pair_site_lookup(config)
    assert [row["axis_index"] for row in lookup] == list(range(1, 17))
    assert [row["site_label"] for row in lookup] == [
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        9,
        10,
        13,
        8,
        11,
        12,
        14,
        15,
        16,
    ]
    assert [row["region"] for row in lookup] == ["3A"] * 10 + ["3B"] * 6
    assert (lookup[9]["k"], lookup[9]["l"]) == (4, 1)
    assert (lookup[10]["k"], lookup[10]["l"]) == (2, 4)
    assert all("pauli" not in row for row in lookup)


@pytest.fixture(scope="module")
def exact_case3():
    return run_sweep(SweepConfig(21, 11, 5, 3, num_errors=2))


def test_full_case3_grid_quadrants_and_orientation(exact_case3):
    result = exact_case3
    assert result.metadata["pair_count"] == 625
    assert result.metadata["evaluated_pair_count"] == 325
    assert len(result.rows) == 3 * 626
    delta = pair_heatmap_values(result, "difference")
    assert delta.shape == (25, 25)
    # First 15 sites are 3A, and both faults in 3A remain equivalent.
    np.testing.assert_allclose(delta[:15, :15], 0, atol=3e-13)
    assert np.max(abs(delta)) > 1e-5
    regions = {row["region"] for row in result.rows if not row["is_baseline"]}
    assert regions == {"3A-3A", "3A-3B", "3B-3A", "3B-3B"}
    standard = pair_heatmap_values(result, "standard")
    for row in result.rows:
        if row["algorithm"] == "standard" and not row["is_baseline"]:
            assert (
                standard[row["axis_index2"] - 1, row["axis_index1"] - 1]
                == row["success_probability"]
            )


def test_identical_pauli_pairs_are_symmetric_and_diagonal_cancels(exact_case3):
    for algorithm in common.ALGORITHMS:
        values = pair_heatmap_values(exact_case3, algorithm)
        baseline = next(
            row["success_probability"]
            for row in exact_case3.rows
            if row["is_baseline"] and row["algorithm"] == algorithm
        )
        np.testing.assert_allclose(values, values.T, atol=3e-13)
        np.testing.assert_allclose(values.diagonal(), baseline, atol=3e-13)


@pytest.mark.parametrize("case", [1, 2])
def test_case1_case2_pair_heatmaps_and_equivalence(case):
    result = run_sweep(SweepConfig(21, 11, 5, case, num_errors=2, paulis=("X", "Z")))
    assert pair_heatmap_values(result, "standard").shape == (5, 5)
    np.testing.assert_allclose(pair_heatmap_values(result, "difference"), 0, atol=3e-13)
    assert result.metadata["evaluated_pair_count"] == 25
    if case == 2:
        values = pair_heatmap_values(result, "standard")
        assert np.max(abs(values - values.T)) > 1e-5


@pytest.mark.parametrize("case", [1, 2, 3])
def test_same_site_mixed_pair_reduces_to_y_in_both_algorithms(case):
    evaluator = RecoveryEvaluator(SweepConfig(21, 11, 5, case, num_errors=2))
    sites = pair_axis_errors(evaluator.config)
    for site in (sites[0], sites[-1]):
        errors = (replace(site, pauli="X"), replace(site, pauli="Z"))
        for algorithm in common.ALGORITHMS:
            np.testing.assert_allclose(
                evaluator.probabilities(algorithm, errors),
                evaluator.probabilities(algorithm, replace(site, pauli="Y")),
                atol=3e-13,
            )


def test_distinct_wire_option_masks_same_wire_even_at_different_sites():
    result = run_sweep(SweepConfig(21, 11, 3, 3, num_errors=2, distinct_qubits=True))
    values = pair_heatmap_values(result, "standard")
    assert result.metadata["pair_count"] == 81
    assert result.metadata["masked_pair_count"] == 27
    assert result.metadata["evaluated_pair_count"] == 27
    assert np.isnan(values).sum() == 27
    for row in result.rows:
        if row["is_baseline"]:
            continue
        assert row["is_masked"] == (row["k1"] == row["k2"])
        if row["is_masked"]:
            assert row["success_probability"] is None


def test_pair_regions_select_both_axes_and_keep_seeded_samples():
    config = SweepConfig(
        15, 2, 3, 3, num_errors=2, method="monte-carlo", trials=12, seed=7
    )
    full = run_sweep(config)
    subset = run_sweep(replace(config, region="3B", algorithms=("kitaev", "standard")))
    assert subset.metadata["pair_count"] == 9

    def indexed(result):
        return {
            (row["algorithm"], row["k1"], row["l1"], row["k2"], row["l2"]): (
                row["success_probability"],
                row["successful_trials"],
            )
            for row in result.rows
            if row["is_baseline"] or row["region"] == "3B-3B"
        }

    assert indexed(full) == indexed(subset)
    repeated = run_sweep(config)
    assert full.rows == repeated.rows


def test_symmetry_cache_reuses_probabilities_and_monte_carlo_counts(monkeypatch):
    original = common.RecoveryEvaluator.estimate
    calls = []

    def tracked(self, algorithm, error=None):
        calls.append((algorithm, error))
        return original(self, algorithm, error)

    monkeypatch.setattr(common.RecoveryEvaluator, "estimate", tracked)
    result = run_sweep(
        SweepConfig(15, 2, 3, 2, num_errors=2, method="monte-carlo", trials=20, seed=2)
    )
    assert len(calls) == (1 + 3 * 4 // 2) * 2
    for algorithm in common.ALGORITHMS:
        values = pair_heatmap_values(result, algorithm)
        np.testing.assert_array_equal(values, values.T)


def test_pair_kitaev_monte_carlo_does_not_enumerate_large_distribution(monkeypatch):
    evaluator = RecoveryEvaluator(
        SweepConfig(
            21,
            11,
            29,
            3,
            num_errors=2,
            method="monte-carlo",
            trials=2,
            seed=3,
            algorithms=("kitaev",),
        )
    )

    def fail(*args, **kwargs):
        raise AssertionError("full distribution should not be computed")

    monkeypatch.setattr(evaluator, "probabilities", fail)
    estimate = evaluator.estimate(
        "kitaev", (ControlError(3, 29, "X", 29), ControlError(3, 28, "Z", 27))
    )
    assert estimate.trials == 2
    assert 0 <= estimate.probability <= 1


@pytest.mark.parametrize("algorithm", common.ALGORITHMS)
@pytest.mark.parametrize("postprocess", ["one_shot", "ekera"])
def test_joint_monte_carlo_matches_exact_pair_probability(algorithm, postprocess):
    from shor_common.classical_post import EkeraPostprocessingConfig

    config = SweepConfig(
        21,
        11,
        5,
        3,
        num_errors=2,
        algorithms=(algorithm,),
        postprocess_mode=postprocess,
        ekera_config=EkeraPostprocessingConfig(0, 1.0),
    )
    errors = (ControlError(3, 4, "X", 4), ControlError(3, 5, "Z", 3))
    exact = RecoveryEvaluator(config).estimate(algorithm, errors).probability
    estimate = RecoveryEvaluator(
        replace(config, method="monte-carlo", trials=1000, seed=82)
    ).estimate(algorithm, errors)
    sigma = np.sqrt(exact * (1 - exact) / 1000)
    assert abs(estimate.probability - exact) < 6 * sigma + 1e-12


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_errors": 0},
        {"num_errors": 3},
        {"num_errors": True},
        {"paulis": ("X", "Z")},
        {"num_errors": 2, "paulis": ("X",)},
        {"num_errors": 2, "paulis": "XZ"},
        {"num_errors": 2, "paulis": ("X", "Q")},
        {"distinct_qubits": True},
        {"num_errors": 2, "distinct_qubits": True, "num_bits": 1},
    ],
)
def test_invalid_pair_settings(kwargs):
    with pytest.raises(ValueError):
        SweepConfig(**({"N": 21, "a": 11, "num_bits": 4, "case": 3} | kwargs))


def test_pair_cli_defaults_and_overrides():
    parser = build_argument_parser()
    args = parser.parse_args(
        ["21", "--a", "11", "--case", "3", "--num-errors", "2", "--pauli", "Y"]
    )
    assert config_from_args(args).error_paulis == ("Y", "Y")
    assert config_from_args(args).seed is None
    args = parser.parse_args(
        ["21", "--a", "11", "--case", "3", "--num-errors", "2", "--paulis", "x", "z"]
    )
    assert config_from_args(args).error_paulis == ("X", "Z")


@pytest.mark.parametrize(
    "regions,shape",
    [
        (("3A", "3B"), (6, 10)),
        (("3B", "3A"), (10, 6)),
        (("all", "3B"), (6, 16)),
        (("3A", "all"), (16, 10)),
    ],
)
def test_rectangular_regions_have_independent_axis_indices(regions, shape):
    result = run_sweep(SweepConfig(15, 2, 4, 3, num_errors=2, region=regions))
    assert pair_heatmap_values(result, "standard").shape == shape
    assert result.metadata["pair_grid_shape"] == list(shape)
    assert result.metadata["pair_count"] == shape[0] * shape[1]
    assert len(result.metadata["site_lookup1"]) == shape[1]
    assert len(result.metadata["site_lookup2"]) == shape[0]
    assert result.metadata["site_lookup_layout"] == "per-error"
    for row in result.rows:
        if row["is_baseline"]:
            continue
        assert regions[0] == "all" or row["region1"] == regions[0]
        assert regions[1] == "all" or row["region2"] == regions[1]
        assert 1 <= row["axis_index1"] <= shape[1]
        assert 1 <= row["axis_index2"] <= shape[0]
    for number, count in ((1, shape[1]), (2, shape[0])):
        lookup = result.metadata[f"site_lookup{number}"]
        assert [row["axis_index"] for row in lookup] == list(range(1, count + 1))


@pytest.mark.parametrize("method", ["exact", "monte-carlo"])
@pytest.mark.parametrize("paulis", [("X", "X"), ("X", "Z")])
def test_mixed_region_results_match_the_same_full_scan_cells(method, paulis):
    config = SweepConfig(
        15, 2, 3, 3, num_errors=2, paulis=paulis, method=method, trials=10, seed=19
    )
    full = run_sweep(config)
    mixed = run_sweep(replace(config, region=("3A", "3B")))

    def indexed(result):
        return {
            (row["algorithm"], row["k1"], row["l1"], row["k2"], row["l2"]): (
                row["success_probability"],
                row["successful_trials"],
                row["ci95_low"],
                row["ci95_high"],
            )
            for row in result.rows
            if row["is_baseline"] or row["region"] == "3A-3B"
        }

    assert indexed(full) == indexed(mixed)
    reversed_regions = run_sweep(replace(config, region=("3B", "3A")))
    if paulis[0] == paulis[1]:
        for algorithm in common.ALGORITHMS:
            np.testing.assert_array_equal(
                pair_heatmap_values(mixed, algorithm),
                pair_heatmap_values(reversed_regions, algorithm).T,
            )


def test_distinct_wire_mask_works_for_rectangular_mixed_regions():
    result = run_sweep(
        SweepConfig(
            15, 2, 4, 3, num_errors=2, region=("3A", "3B"), distinct_qubits=True
        )
    )
    values = pair_heatmap_values(result, "standard")
    assert values.shape == (6, 10)
    assert np.isnan(values).sum() == 10
    assert result.metadata["masked_pair_count"] == 10
    assert result.metadata["evaluated_pair_count"] == 50


@pytest.mark.parametrize(
    "kwargs",
    [
        {"region": ("3A", "3B")},
        {"num_errors": 2, "case": 2, "region": ("all", "all")},
        {"num_errors": 2, "region": ("3A", "3B", "all")},
        {"num_errors": 2, "region": ()},
        {"num_errors": 2, "region": ("3A", "wrong")},
        {"num_errors": 2, "num_bits": 1, "region": ("all", "3B")},
    ],
)
def test_invalid_per_error_region_selections(kwargs):
    with pytest.raises(ValueError):
        SweepConfig(**({"N": 15, "a": 2, "num_bits": 4, "case": 3} | kwargs))


def test_region_cli_accepts_one_or_two_values():
    parser = build_argument_parser()
    prefix = ["15", "--a", "2", "--bits", "4", "--case", "3", "--num-errors", "2"]
    for options, expected in (
        ([], ("all", "all")),
        (["--region", "3A"], ("3A", "3A")),
        (["--region", "3A", "3B"], ("3A", "3B")),
        (["--region", "all", "3B"], ("all", "3B")),
    ):
        config = config_from_args(parser.parse_args(prefix + options))
        assert config.error_regions == expected
    equivalent = config_from_args(parser.parse_args(prefix + ["--region", "3A", "3A"]))
    assert equivalent.region == "3A"


@pytest.mark.parametrize(
    "case,extra",
    [
        (1, ["--paulis", "X", "Z", "--postprocess", "ekera"]),
        (
            2,
            [
                "--pauli",
                "Y",
                "--method",
                "monte-carlo",
                "--trials",
                "5",
                "--distinct-qubits",
            ],
        ),
        (3, ["--paulis", "X", "Z"]),
        (3, ["--region", "3B", "--algorithm", "kitaev"]),
        (3, ["--region", "3A", "3B"]),
        (3, ["--region", "3B", "3A", "--algorithm", "kitaev"]),
        (3, ["--region", "all", "3B"]),
    ],
)
def test_pair_cli_exports_plot_data_and_site_lookup(tmp_path, case, extra):
    figure, data = tmp_path / "pairs.png", tmp_path / "pairs.csv"
    command = [
        sys.executable,
        str(ROOT / "graphs/control_error/plot_order_recovery_vs_location.py"),
        "15",
        "--a",
        "2",
        "--bits",
        "3",
        "--case",
        str(case),
        "--num-errors",
        "2",
        "--output",
        str(figure),
        "--data-output",
        str(data),
        *extra,
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0, completed.stderr
    assert figure.stat().st_size > 1000
    assert "errors_per_run=2" in completed.stdout
    assert "horizontal=error 1, vertical=error 2" in completed.stdout
    assert "time_taken_seconds:" in completed.stdout
    metadata = json.loads(data.with_suffix(".json").read_text())
    assert metadata["num_errors"] == 2
    assert Path(metadata["site_lookup_path"]).exists()
    with Path(metadata["site_lookup_path"]).open() as handle:
        lookup = list(csv.DictReader(handle))
    expected_lookup_count = (
        metadata["site_count"]
        if metadata["site_lookup_layout"] == "shared"
        else (metadata["site_count1"] + metadata["site_count2"])
    )
    assert len(lookup) == expected_lookup_count
    if metadata["site_lookup_layout"] == "per-error":
        assert {row["error_number"] for row in lookup} == {"1", "2"}
        assert {row["axis"] for row in lookup} == {"horizontal", "vertical"}
    with data.open() as handle:
        rows = list(csv.DictReader(handle))
    assert "k1" in rows[0] and "k2" in rows[0]
    assert "axis_index1" in rows[0] and "axis_index2" in rows[0]
    if case == 3 and "--region" not in extra:
        assert [row["region"] for row in lookup] == ["3A"] * 6 + ["3B"] * 3
        assert metadata["pair_count"] == 81
    if "monte-carlo" in extra:
        assert metadata["requested_seed"] is None
        assert "None (fresh randomness)" in completed.stdout
