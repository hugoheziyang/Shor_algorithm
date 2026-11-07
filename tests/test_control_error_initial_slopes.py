"""Single-fault derivatives, compiled deferral, base averaging, and slope exports."""

from dataclasses import replace
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from graphs.control_error.common import RecoveryEvaluator, SweepConfig
from graphs.control_error.compiled_kitaev import compiled_kitaev_round_state
from graphs.control_error.probability_sweep import native_error_sites
from graphs.control_error.slope_cli import build_argument_parser, config_from_args
from graphs.control_error.slope_sweep import (
    SlopeSweepConfig,
    guaranteed_harmless_x,
    run_slope_sweep,
)
from shor_common.classical_post import EkeraPostprocessingConfig


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "graphs/control_error/plot_initial_slope_vs_control_qubits.py"


def config(**kwargs):
    return SlopeSweepConfig(
        21, 4, (4,), kitaev_models=("expanded", "compiled"), **kwargs
    )


def full_compiled_probabilities(evaluator, t, faults):
    probabilities = np.zeros(2**t)
    bits = [None] * t

    def visit(j, work, label):
        if j == 0:
            probabilities[label] = float(np.vdot(work, work).real)
            return
        state = compiled_kitaev_round_state(
            work, evaluator.power_factory(2 ** (j - 1)), j, t, bits, faults
        )
        for bit in (0, 1):
            bits[j - 1] = bit
            visit(j - 1, state[bit], label | (bit << (t - j)))
        bits[j - 1] = None

    visit(t, evaluator.work, 0)
    return probabilities


def full_success(evaluator, t, algorithm, model, faults):
    probabilities = (
        full_compiled_probabilities(evaluator, t, faults)
        if algorithm == "kitaev" and model == "compiled"
        else evaluator.probabilities(algorithm, faults)
    )
    return math.fsum(
        float(p) for y, p in enumerate(probabilities) if evaluator.is_success(y)
    )


@pytest.mark.parametrize("a,t", [(4, 4), (11, 5)])
@pytest.mark.parametrize("pauli", ["X", "Y", "Z", "all"])
def test_every_single_fault_loss_matches_full_modular_work_circuits(a, t, pauli):
    cfg = replace(config(), a=a, t_values=(t,), pauli=pauli)
    result = run_slope_sweep(cfg)
    evaluator = RecoveryEvaluator(SweepConfig(21, a, t, 3))
    baseline = full_success(evaluator, t, "standard", "", ())
    paulis = ("X", "Y", "Z") if pauli == "all" else (pauli,)
    for algorithm, model in (
        ("standard", ""),
        ("kitaev", "expanded"),
        ("kitaev", "compiled"),
    ):
        point = cfg.point_config(t, model or "expanded")
        expected = []
        for site in native_error_sites(point, algorithm):
            for operator in paulis:
                value = full_success(
                    evaluator, t, algorithm, model, (replace(site, pauli=operator),)
                )
                expected.append((baseline - value) / len(paulis))
        actual = [
            row
            for row in result.site_rows
            if row["algorithm"] == algorithm and row["kitaev_model"] == model
        ]
        np.testing.assert_allclose(
            [row["weighted_loss_contribution"] for row in actual], expected, atol=2e-13
        )
        for comparison in result.rows:
            if algorithm == "standard" or comparison["kitaev_model"] == model:
                assert comparison[f"{algorithm}_loss_rate"] == pytest.approx(
                    math.fsum(expected), abs=5e-12
                )
                assert comparison[f"{algorithm}_initial_slope"] == pytest.approx(
                    -math.fsum(expected), abs=5e-12
                )


def test_exact_derivative_matches_exhaustive_noisy_circuit_polynomial():
    cfg = replace(config(), t_values=(5,), cases=(2,))
    result = run_slope_sweep(cfg)
    evaluator = RecoveryEvaluator(SweepConfig(21, 4, 5, 2))
    p = 1e-6
    for algorithm, model in (
        ("standard", "expanded"),
        ("kitaev", "expanded"),
        ("kitaev", "compiled"),
    ):
        sites = native_error_sites(cfg.point_config(5, model), algorithm)
        values = []
        for mask in range(2 ** len(sites)):
            faults = tuple(site for i, site in enumerate(sites) if (mask >> i) & 1)
            success = full_success(evaluator, 5, algorithm, model, faults)
            values.append(
                success * p ** len(faults) * (1 - p) ** (len(sites) - len(faults))
            )
        baseline = full_success(evaluator, 5, algorithm, model, ())
        derivative = (math.fsum(values) - baseline) / p
        row = next(row for row in result.rows if row["kitaev_model"] == model)
        assert derivative == pytest.approx(row[f"{algorithm}_initial_slope"], abs=5e-5)


@pytest.mark.parametrize("t", [2, 4, 11])
def test_x_counting_reference_counts_are_consistent_with_both_models(t):
    cfg = replace(config(), t_values=(t,))
    for model in cfg.kitaev_models:
        point = cfg.point_config(t, model)
        candidates = {}
        for algorithm in ("standard", "kitaev"):
            sites = native_error_sites(point, algorithm)
            candidates[algorithm] = sum(
                not guaranteed_harmless_x(site, t) for site in sites
            )
        assert candidates["standard"] == t * t - 1
        expected = t * t - 1 if model == "expanded" else t - 1
        assert candidates["kitaev"] == expected
        ratio = 1 if model == "expanded" else t + 1
        assert candidates["standard"] / candidates["kitaev"] == pytest.approx(ratio)


def test_known_t11_x_slopes_match_existing_exact_location_scans():
    cfg = replace(
        config(),
        a=11,
        t_values=(11,),
        postprocess_mode="ekera",
        ekera_config=EkeraPostprocessingConfig(0, 1),
    )
    result = run_slope_sweep(cfg)
    expanded, compiled = result.rows
    assert expanded["standard_loss_rate"] == pytest.approx(42.38956081359057, abs=2e-10)
    assert expanded["kitaev_loss_rate"] == pytest.approx(43.795433904152944, abs=2e-10)
    assert compiled["kitaev_loss_rate"] == pytest.approx(3.238760354591207, abs=2e-10)
    assert compiled["standard_loss_rate"] == expanded["standard_loss_rate"]
    assert expanded["counting_reference_ratio"] == 1
    assert compiled["counting_reference_ratio"] == 12
    assert expanded["noise_model_version"] == 2
    assert compiled["noise_model_version"] == 3


def test_base_average_averages_slopes_before_dividing_and_records_region_contributions():
    cfg = replace(config(), a=None, base_mode="all", t_values=(5, 6))
    result = run_slope_sweep(cfg)
    assert result.metadata["bases"] == [2, 4, 5, 8, 10, 11, 13, 16, 17, 19]
    assert result.metadata["method"] == "exact"
    for row in result.rows:
        members = [
            item
            for item in result.base_rows
            if item["num_phase_bits"] == row["num_phase_bits"]
            and item["kitaev_model"] == row["kitaev_model"]
        ]
        standard = math.fsum(item["standard_loss_rate"] for item in members) / 10
        kitaev = math.fsum(item["kitaev_loss_rate"] for item in members) / 10
        assert row["standard_loss_rate"] == pytest.approx(standard)
        assert row["kitaev_loss_rate"] == pytest.approx(kitaev)
        assert row["slope_ratio"] == pytest.approx(standard / kitaev)
        assert row["base_count"] == 10
        assert row["a"] is None and row["true_order"] is None
        for algorithm in ("standard", "kitaev"):
            assert sum(
                row[f"{algorithm}_case{region}_loss_rate"]
                for region in ("1", "2", "3A", "3B")
            ) == pytest.approx(row[f"{algorithm}_loss_rate"])
    # The primary case label attributes compiled shared gaps to case 2.
    assert all(
        abs(row["kitaev_case3A_loss_rate"]) < 1e-12
        for row in result.rows
        if row["kitaev_model"] == "compiled"
    )


def test_mixed_channel_slopes_are_mean_of_x_y_z_and_have_no_x_reference():
    mixed = run_slope_sweep(replace(config(), pauli="all"))
    pure = [
        run_slope_sweep(replace(config(), pauli=operator))
        for operator in ("X", "Y", "Z")
    ]
    for i, row in enumerate(mixed.rows):
        assert row["counting_reference_ratio"] is None
        for algorithm in ("standard", "kitaev"):
            assert row[f"{algorithm}_loss_rate"] == pytest.approx(
                math.fsum(result.rows[i][f"{algorithm}_loss_rate"] for result in pure)
                / 3,
                abs=1e-12,
            )


def test_zero_slopes_have_undefined_ratios_and_are_deterministic_without_rng(
    monkeypatch,
):
    def forbidden(*args, **kwargs):
        raise AssertionError("exact slope calculation must not sample")

    monkeypatch.setattr(np.random, "default_rng", forbidden)
    cfg = replace(config(), t_values=(1, 2, 3), cases=(1,))
    first = run_slope_sweep(cfg)
    second = run_slope_sweep(cfg)
    assert first.rows == second.rows and first.site_rows == second.site_rows
    assert all(
        row["standard_loss_rate"] == 0 and row["kitaev_loss_rate"] == 0
        for row in first.rows
    )
    assert all(
        row["slope_ratio"] is None and not row["ratio_defined"] for row in first.rows
    )
    assert all(row["counting_reference_ratio"] is None for row in first.rows)


def test_case3_only_reference_uses_selected_sites_not_all_case_formula():
    cfg = replace(config(), cases=(3,))
    result = run_slope_sweep(cfg)
    expanded, compiled = result.rows
    assert expanded["counting_reference_ratio"] == 1
    assert compiled["counting_reference_ratio"] == 4
    only_b = run_slope_sweep(replace(cfg, region="3B"))
    for row in only_b.rows:
        assert row["kitaev_loss_rate"] == row["kitaev_case3B_loss_rate"]
        assert row["kitaev_eligible_sites"] == (
            6 if row["kitaev_model"] == "expanded" else 0
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"t_values": ()},
        {"t_values": (0,)},
        {"t_values": (True,)},
        {"kitaev_models": ()},
        {"kitaev_models": ("other",)},
        {"max_exact_outcomes": 4},
        {"max_statevector_amplitudes": 4},
        {"zero_slope_tolerance": -1},
        {"zero_slope_tolerance": float("nan")},
        {"zero_slope_tolerance": True},
        {"base_mode": "all"},
        {"t_values": (1, 3), "region": "3B"},
    ],
)
def test_invalid_slope_configurations_rejected(changes):
    with pytest.raises(ValueError):
        replace(config(), **changes)


def test_cli_range_defaults_explicit_values_and_no_sampling_arguments():
    parser = build_argument_parser()
    cfg = config_from_args(parser.parse_args(["21", "--base-mode", "all"]))
    assert cfg.t_values == tuple(range(6, 13))
    assert cfg.kitaev_models == ("expanded",)
    cfg = config_from_args(
        parser.parse_args(
            [
                "21",
                "--a",
                "11",
                "--min-bits",
                "4",
                "--max-bits",
                "8",
                "--bits-step",
                "2",
                "--kitaev-model",
                "expanded",
                "compiled",
            ]
        )
    )
    assert cfg.t_values == (4, 6, 8)
    assert cfg.kitaev_models == ("expanded", "compiled")
    cfg = config_from_args(
        parser.parse_args(["21", "--a", "11", "--bits-values", "6", "3", "6"])
    )
    assert cfg.t_values == (3, 6)
    help_text = parser.format_help()
    assert "--trials" not in help_text and "--seed" not in help_text
    assert "--min-p" not in help_text and "--max-p" not in help_text


@pytest.mark.parametrize(
    "extra",
    [
        ["--min-bits", "5", "--max-bits", "4"],
        ["--bits-step", "0"],
        ["--bits-values", "4", "--min-bits", "3"],
    ],
)
def test_invalid_cli_bit_ranges_rejected(extra):
    args = build_argument_parser().parse_args(["21", "--a", "11", *extra])
    with pytest.raises(ValueError):
        config_from_args(args)


@pytest.mark.parametrize("selection", [["--a", "4"], ["--base-mode", "all"]])
def test_cli_exports_both_models_exact_slopes_and_auditable_contributions(
    tmp_path, selection
):
    figure, data, by_base, sites, metadata = (
        tmp_path / name
        for name in ("slope.png", "data.csv", "bases.csv", "sites.csv", "meta.json")
    )
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "21",
            *selection,
            "--bits-values",
            "3",
            "4",
            "--kitaev-model",
            "expanded",
            "compiled",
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
            "--base-data-output",
            str(by_base),
            "--site-data-output",
            str(sites),
            "--metadata-output",
            str(metadata),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert figure.read_bytes().startswith(b"\x89PNG")
    meta = json.loads(metadata.read_text())
    assert meta["method"] == "exact" and meta["evaluation_point"] == "p=0"
    assert meta["t_values"] == [3, 4]
    assert meta["kitaev_models"] == ["expanded", "compiled"]
    assert meta["ekera_config"]["frequency_search_bound"] == 0
    with data.open() as handle:
        rows = list(csv.DictReader(handle))
    with by_base.open() as handle:
        base_rows = list(csv.DictReader(handle))
    assert len(rows) == 4 and len(base_rows) == 4 * meta["base_count"]
    assert sites.stat().st_size > 100
    assert "time_taken_seconds:" in completed.stdout
    assert "no sampling" in completed.stdout


def test_output_collision_rejected_before_calculations(tmp_path):
    output = tmp_path / "same.csv"
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "21",
            "--a",
            "11",
            "--data-output",
            str(output),
            "--site-data-output",
            str(output),
        ],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 2
    assert "paths must be different" in completed.stderr
    assert not output.exists()
