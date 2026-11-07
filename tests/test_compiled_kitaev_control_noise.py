"""Compiled feedback, unique gaps, full-work round matrices, and stochastic noise."""

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from graphs.control_error.cli import build_argument_parser as location_parser
from graphs.control_error.common import RecoveryEvaluator, SweepConfig
from graphs.control_error.compiled_kitaev import (
    CompiledKitaevSite,
    compiled_kitaev_round_state,
)
from graphs.control_error.probability_cli import (
    build_argument_parser,
    config_from_args,
    output_paths,
)
from graphs.control_error.probability_sweep import (
    ProbabilitySweepConfig,
    native_error_sites,
    run_probability_sweep,
    sample_control_faults,
    site_counts,
)
from shor_common.classical_post import EkeraPostprocessingConfig


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "graphs/control_error/plot_order_recovery_vs_error_probability.py"
H = np.array([[1, 1], [1, -1]], complex) / np.sqrt(2)
PAULIS = {
    "X": np.array([[0, 1], [1, 0]], complex),
    "Y": np.array([[0, -1j], [1j, 0]], complex),
    "Z": np.diag([1, -1]).astype(complex),
}


def config(**kwargs):
    return ProbabilitySweepConfig(
        21, 11, 5, (0, 0.05), kitaev_model="compiled", **kwargs
    )


@pytest.mark.parametrize("t", [1, 2, 6, 11])
def test_compiled_full_model_has_unique_3t_minus_1_gaps(t):
    cfg = replace(config(), num_bits=t)
    sites = native_error_sites(cfg, "kitaev")
    assert (
        len(sites) == len({(site.round_index, site.gap) for site in sites}) == 3 * t - 1
    )
    assert site_counts(sites, t) == {
        "1": t,
        "2": t,
        "3A": t - 1,
        "3B": 0,
        "total": 3 * t - 1,
    }
    first_round = [site for site in sites if site.round_index == t]
    assert [site.gap for site in first_round] == [
        "before_cu",
        "before_h",
    ]
    assert first_round[1].regions == ("2", "3A")
    standard = native_error_sites(cfg, "standard")
    assert standard == native_error_sites(
        replace(cfg, kitaev_model="expanded"), "standard"
    )


@pytest.mark.parametrize(
    "cases,region,expected",
    [
        ((1,), "all", 5),
        ((2,), "all", 5),
        ((3,), "all", 9),
        ((3,), "3A", 9),
        ((3,), "3B", 0),
        ((1, 2), "all", 10),
        ((2, 3), "all", 9),
        ((1, 3), "all", 14),
        ((1, 2, 3), "3B", 10),
    ],
)
def test_case_filters_select_union_of_compiled_gaps(cases, region, expected):
    cfg = replace(config(), cases=cases, region=region)
    sites = native_error_sites(cfg, "kitaev")
    assert len(sites) == expected
    assert len(set((site.round_index, site.gap) for site in sites)) == expected
    enabled = {str(case) for case in cases if case != 3}
    if 3 in cases and region != "3B":
        enabled.add("3A")
    assert all(set(site.regions) <= enabled for site in sites)
    if cases == (2, 3):
        assert {(site.round_index, site.gap) for site in sites} == {
            (site.round_index, site.gap)
            for site in native_error_sites(replace(cfg, cases=(3,)), "kitaev")
        }


def dense_round(work, unitary, j, t, bits, faults):
    """Independent 2M-by-M round matrix using Kronecker products."""
    dimension = len(work)
    identity = np.eye(dimension, dtype=complex)
    matrix = np.vstack([identity, identity]) / np.sqrt(2)

    def insert(matrix, gap):
        for fault in faults:
            if fault.round_index == j and fault.gap == gap:
                matrix = np.kron(PAULIS[fault.pauli], identity) @ matrix
        return matrix

    matrix = insert(matrix, "before_cu")
    matrix[dimension:] = (
        np.linalg.matrix_power(unitary, 2 ** (j - 1)) @ matrix[dimension:]
    )
    if j < t:
        matrix = insert(matrix, "before_feedback")
        angle = -sum(
            2 * np.pi * bits[partner - 1] / 2 ** (partner - j + 1)
            for partner in range(j + 1, t + 1)
        )
        matrix = np.kron(np.diag([1, np.exp(1j * angle)]), identity) @ matrix
    matrix = insert(matrix, "before_h")
    return (np.kron(H, identity) @ matrix @ work).reshape(2, dimension)


@pytest.mark.parametrize("pauli", ["X", "Y", "Z"])
def test_compiled_round_matches_independent_full_work_kronecker_matrices(pauli):
    unitary = H @ np.diag(np.exp(2j * np.pi * np.array([0.137, 0.371]))) @ H
    work = np.array([1, 0.4j]) / np.sqrt(1.16)
    sites = native_error_sites(replace(config(), num_bits=4), "kitaev")
    rng = np.random.default_rng(14)
    faults = sample_control_faults(sites, 1, pauli, rng)
    for j in range(4, 0, -1):
        for suffix in (0, 1, 2 ** (4 - j) - 1):
            bits = [None] * 4
            for partner in range(j + 1, 5):
                bits[partner - 1] = (suffix >> (4 - partner)) & 1
            # Check the combined placement and each single gap independently.
            choices = [faults, ()] + [
                (fault,) for fault in faults if fault.round_index == j
            ]
            for selected in choices:
                actual = compiled_kitaev_round_state(
                    work,
                    np.linalg.matrix_power(unitary, 2 ** (j - 1)),
                    j,
                    4,
                    bits,
                    selected,
                )
                np.testing.assert_allclose(
                    actual, dense_round(work, unitary, j, 4, bits, selected), atol=3e-14
                )


def density_probabilities(order, t, p, pauli):
    """Independent exact branch/channel evolution; faults are averaged as channels."""
    names = tuple(PAULIS) if pauli == "all" else (pauli,)

    def channel(rho):
        return (1 - p) * rho + p * sum(
            PAULIS[name] @ rho @ PAULIS[name].conj().T for name in names
        ) / len(names)

    probabilities = np.zeros(2**t)

    def visit(j, bits, s, weight):
        if j == 0:
            probabilities[int("".join(map(str, bits)), 2)] += weight / order
            return
        rho = channel(np.ones((2, 2), complex) / 2)
        gate = np.diag(
            [1, np.exp(2j * np.pi * ((s * pow(2, j - 1, order)) % order) / order)]
        )
        rho = gate @ rho @ gate.conj().T
        if j < t:
            rho = channel(rho)
            angle = -sum(
                2 * np.pi * bits[m - 1] / 2 ** (m - j + 1) for m in range(j + 1, t + 1)
            )
            gate = np.diag([1, np.exp(1j * angle)])
            rho = gate @ rho @ gate.conj().T
        rho = H @ channel(rho) @ H
        for bit in (0, 1):
            updated = bits.copy()
            updated[j - 1] = bit
            visit(j - 1, updated, s, weight * float(rho[bit, bit].real))

    for s in range(order):
        visit(t, [0] * t, s, 1)
    return probabilities


@pytest.mark.parametrize("pauli", ["X", "Y", "Z", "all"])
def test_compiled_monte_carlo_matches_independent_noisy_channel_probabilities(pauli):
    cfg = replace(
        config(trials=2000, seed=84),
        probabilities=(0.13,),
        pauli=pauli,
        postprocess_mode="ekera",
        ekera_config=EkeraPostprocessingConfig(0, 1),
    )
    result = run_probability_sweep(cfg)
    evaluator = RecoveryEvaluator(
        SweepConfig(
            21, 11, 5, 3, postprocess_mode="ekera", ekera_config=cfg.ekera_config
        )
    )
    success = np.array([evaluator.is_success(y) for y in range(32)])
    expected = density_probabilities(6, 5, 0.13, pauli)[success].sum()
    row = next(
        row
        for row in result.rows
        if row["algorithm"] == "kitaev" and not row["is_baseline"]
    )
    assert row["success_probability"] == pytest.approx(expected, abs=0.045)
    assert row["eligible_sites"] == 14


@pytest.mark.parametrize("order,t", [(3, 4), (6, 5), (4, 3)])
def test_compiled_clean_distribution_matches_full_modular_circuit(order, t):
    a = {3: 4, 6: 11, 4: 2}[order]
    N = 15 if order == 4 else 21
    evaluator = RecoveryEvaluator(SweepConfig(N, a, t, 3))
    expected = evaluator.probabilities("kitaev")
    np.testing.assert_allclose(
        density_probabilities(order, t, 0, "X"), expected, atol=3e-14
    )


def test_fixed_seed_keeps_standard_results_across_models_and_compiled_grid_subsets():
    cfg = config(trials=50, seed=15)
    compiled = run_probability_sweep(cfg)
    expanded = run_probability_sweep(replace(cfg, kitaev_model="expanded"))
    fields = ("success_probability", "successful_trials", "sampled_faults_total")
    for first, second in zip(compiled.rows, expanded.rows, strict=True):
        if first["algorithm"] == "standard":
            assert all(first[key] == second[key] for key in fields)
    subset = run_probability_sweep(
        replace(cfg, algorithms=("kitaev",), probabilities=(0.05,))
    )
    assert subset.rows == [
        row
        for row in compiled.rows
        if row["algorithm"] == "kitaev"
        and (row["is_baseline"] or row["error_probability"] == 0.05)
    ]
    assert compiled.rows == run_probability_sweep(cfg).rows


def test_compiled_base_average_metadata_and_fault_count_endpoints():
    cfg = replace(
        config(trials=8, seed=3),
        a=None,
        base_mode="all",
        probabilities=(0, 1),
        pauli="all",
    )
    result = run_probability_sweep(cfg)
    assert result.metadata["kitaev_model"] == "compiled"
    assert result.metadata["base_count"] == 10
    assert result.metadata["site_counts"]["kitaev"]["total"] == 14
    one = next(
        row
        for row in result.rows
        if row["algorithm"] == "kitaev" and row["error_probability"] == 1
    )
    assert one["sampled_faults_total"] == 10 * 8 * 14
    assert len(json.loads(one["base_success_probabilities"])) == 10
    locations = result.metadata["eligible_locations"]["kitaev"]
    assert len({location["site_label"] for location in locations}) == 14
    assert sum(location["region_aliases"] == ["2", "3A"] for location in locations) == 5


def test_only_probability_parser_exposes_model_and_default_stays_expanded():
    parser = build_argument_parser()
    args = parser.parse_args(["21", "--a", "11"])
    assert config_from_args(args).kitaev_model == "expanded"
    compiled_args = parser.parse_args(["21", "--a", "11", "--kitaev-model", "compiled"])
    cfg = config_from_args(compiled_args)
    assert cfg.kitaev_model == "compiled"
    assert all(
        "kitaev_compiled" in path.name for path in output_paths(compiled_args, cfg, 1)
    )
    assert "--kitaev-model" not in location_parser().format_help()
    with pytest.raises(ValueError, match="kitaev_model"):
        replace(cfg, kitaev_model="other")


def test_cli_exports_compiled_gap_counts_and_mode(tmp_path):
    figure, data, metadata = (
        tmp_path / name for name in ("compiled.png", "compiled.csv", "compiled.json")
    )
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "21",
            "--base-mode",
            "all",
            "--bits",
            "4",
            "--pauli",
            "X",
            "--kitaev-model",
            "compiled",
            "--probabilities",
            "0",
            "0.02",
            "--trials",
            "10",
            "--seed",
            "8",
            "--postprocess",
            "ekera",
            "--ekera-frequency-bound",
            "0",
            "--ekera-smoothness-multiplier",
            "1",
            "--output",
            str(figure),
            "--data-output",
            str(data),
            "--metadata-output",
            str(metadata),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    meta = json.loads(metadata.read_text())
    assert meta["kitaev_model"] == "compiled"
    assert meta["site_counts"]["kitaev"] == {
        "1": 4,
        "2": 4,
        "3A": 3,
        "3B": 0,
        "total": 11,
    }
    assert "kitaev: 11 sites" in completed.stdout
    assert meta["noise_model_version"] == 3
    assert "Kitaev model: compiled" in completed.stdout
    assert "time_taken_seconds:" in completed.stdout
    assert figure.read_bytes().startswith(b"\x89PNG")


def test_compiled_excludes_measurement_gap_but_expanded_preserves_all_3b_mapping():
    cfg = config(trials=2, seed=2)
    with pytest.raises(ValueError, match="unknown compiled Kitaev gap"):
        CompiledKitaevSite(2, "before_measurement", ("3B",))
    assert all(
        site.gap in ("before_cu", "before_feedback", "before_h")
        for site in native_error_sites(cfg, "kitaev")
    )
    compiled = run_probability_sweep(cfg)
    assert compiled.metadata["compiled_measurement_gap"] == "excluded"
    assert compiled.metadata["site_counts"]["kitaev"]["3B"] == 0
    expanded = run_probability_sweep(replace(cfg, kitaev_model="expanded"))
    assert expanded.metadata["noise_model_version"] == 2
    assert expanded.metadata["site_counts"]["kitaev"]["3B"] == 10
    assert (
        expanded.metadata["site_counts"]["kitaev"]
        == expanded.metadata["site_counts"]["standard"]
    )
