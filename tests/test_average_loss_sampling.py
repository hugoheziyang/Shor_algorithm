"""Order reuse, paired uncertainty, large-t trajectories, and Monte Carlo exports."""

from collections import Counter
from dataclasses import replace
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from graphs.control_error.average_loss_ratio import run_average_loss_ratio_sweep
from graphs.control_error.average_loss_sampling import (
    AverageLossSamplingConfig,
    _uncertainty,
)
from graphs.control_error.plot_average_loss_ratio_vs_control_qubits import (
    build_argument_parser,
    config_from_args,
)
import graphs.control_error.slope_sweep as slopes
from shor_common.classical_post import EkeraPostprocessingConfig


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "graphs/control_error/plot_average_loss_ratio_vs_control_qubits.py"


def config(**kwargs):
    return AverageLossSamplingConfig(
        21,
        11,
        (6,),
        trials=20_000,
        seed=123,
        postprocess_mode="ekera",
        ekera_config=EkeraPostprocessingConfig(0, 1),
        **kwargs,
    )


@pytest.mark.parametrize("all_bases", [False, True])
def test_monte_carlo_means_and_ratio_agree_with_exact_values(all_bases):
    cfg = config()
    if all_bases:
        cfg = replace(cfg, a=None, base_mode="all")
    actual = run_average_loss_ratio_sweep(cfg)
    reference = run_average_loss_ratio_sweep(
        slopes.SlopeSweepConfig(
            cfg.N,
            cfg.a,
            cfg.t_values,
            base_mode=cfg.base_mode,
            kitaev_models=("compiled",),
            postprocess_mode=cfg.postprocess_mode,
            ekera_config=cfg.ekera_config,
        )
    )
    row, truth = actual.rows[0], reference.rows[0]
    for algorithm in ("standard", "kitaev"):
        error = abs(
            row[f"{algorithm}_mean_loss_per_site"]
            - truth[f"{algorithm}_mean_loss_per_site"]
        )
        assert error <= 5 * row[f"{algorithm}_mean_loss_standard_error"]
    assert row["q_ci95_low"] < truth["q"] < row["q_ci95_high"]
    assert row["slope_ratio"] == pytest.approx(7 * row["q"])
    assert row["positive_kitaev_loss_supported"] is True
    assert actual.metadata["quantum_base_reuse"] is True


def test_shared_order_samples_have_correct_covariance_and_base_weights():
    cfg = replace(config(), a=None, base_mode="all", trials=5000)
    result = run_average_loss_ratio_sweep(cfg)
    averaged = result.rows[0]
    for algorithm in ("standard", "kitaev"):
        mean = (
            sum(row[f"{algorithm}_mean_loss_per_site"] for row in result.base_rows) / 10
        )
        assert averaged[f"{algorithm}_mean_loss_per_site"] == pytest.approx(mean)
    expected_variance = 0
    for group in result.metadata["quantum_order_groups"]:
        members = [
            row for row in result.base_rows if row["true_order"] == group["true_order"]
        ]
        # The concrete postprocessor has the same success mask for these
        # same-order bases, so their reused trajectories are fully correlated.
        assert all(
            row["kitaev_mean_loss_standard_error"]
            == members[0]["kitaev_mean_loss_standard_error"]
            for row in members
        )
        expected_variance += (len(members) / 10) ** 2 * members[0][
            "kitaev_mean_loss_standard_error"
        ] ** 2
    assert averaged["kitaev_mean_loss_standard_error"] ** 2 == pytest.approx(
        expected_variance
    )
    incorrect_independent_variance = (
        sum(row["kitaev_mean_loss_standard_error"] ** 2 for row in result.base_rows)
        / 100
    )
    assert expected_variance > incorrect_independent_variance
    assert result.metadata["sampled_quantum_paths"] == 3 * cfg.trials * 3
    assert len(result.base_rows) == 10


def test_site_sampling_is_uniform_over_native_candidates_and_preserves_3b():
    cfg = replace(config(), a=None, base_mode="all", trials=2000)
    result = run_average_loss_ratio_sweep(cfg)
    totals = Counter()
    for row in result.site_rows:
        totals[(row["true_order"], row["algorithm"])] += row["sampled_trials"]
        count = 35 if row["algorithm"] == "standard" else 5
        assert row["site_sampling_probability"] == 1 / count
        if row["algorithm"] == "standard":
            assert row["l"] != 6 - row["k"] + 1
        else:
            assert row["gap"] == "before_feedback" and 1 <= row["kitaev_round"] < 6
    assert len(totals) == 6 and set(totals.values()) == {cfg.trials}
    assert {
        row["region"] for row in result.site_rows if row["algorithm"] == "standard"
    } == {"2", "3A", "3B"}


def test_reproducible_optional_seed_and_fresh_default_entropy():
    cfg = replace(config(), trials=500)
    first = run_average_loss_ratio_sweep(cfg)
    second = run_average_loss_ratio_sweep(cfg)
    assert first.rows == second.rows and first.site_rows == second.site_rows
    first = run_average_loss_ratio_sweep(replace(cfg, seed=None))
    second = run_average_loss_ratio_sweep(replace(cfg, seed=None))
    assert first.metadata["seed"] is second.metadata["seed"] is None
    assert first.metadata["seed_entropy"] != second.metadata["seed_entropy"]


def test_large_t_never_calls_statevector_and_handles_labels_beyond_64_bits(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Monte Carlo must not allocate a coherent statevector")

    monkeypatch.setattr(slopes, "standard_eigenphase_probabilities", forbidden)
    result = run_average_loss_ratio_sweep(
        replace(config(), t_values=(25, 80), trials=400, batch_size=73)
    )
    assert len(result.rows) == 2
    assert all(row["method"] == "monte-carlo" for row in result.rows)
    assert result.metadata["sampled_quantum_paths"] == 3 * 2 * 400
    json.dumps(result.metadata, allow_nan=False)


def test_fieller_uses_covariance_and_reports_unbounded_intervals():
    row = {
        "q_defined": True,
        "q": 1.2,
        "standard_candidate_x_sites": 35,
        "kitaev_candidate_x_sites": 5,
    }
    covariance = np.array([[0.0001, 0.00005], [0.00005, 0.0001]])
    actual = _uncertainty(dict(row), np.array([0.3, 0.25]), covariance)
    assert actual["q_ci95_low"] < 1.2 < actual["q_ci95_high"]
    assert actual["q_standard_error"] == pytest.approx(
        math.sqrt(0.0001 + 1.2**2 * 0.0001 - 2 * 1.2 * 0.00005) / 0.25
    )
    uncertain = _uncertainty(dict(row), np.array([0.0012, 0.001]), covariance)
    assert uncertain["q_ci_bounded"] is False
    assert uncertain["q_ci95_low"] is uncertain["q_ci95_high"] is None
    assert "includes zero" in uncertain["q_ci_undefined_reason"]


def test_t1_has_no_fault_samples_and_finite_undefined_result():
    result = run_average_loss_ratio_sweep(replace(config(), t_values=(1,), trials=10))
    assert result.rows[0]["q"] is None
    assert result.site_rows == []
    assert result.metadata["sampled_quantum_paths"] == 10
    json.dumps(result.rows, allow_nan=False)


@pytest.mark.parametrize(
    "changes",
    [
        {"trials": 1},
        {"seed": -1},
        {"batch_size": 0},
        {"zero_slope_tolerance": -1},
        {"t_values": ()},
        {"a": 3},
    ],
)
def test_invalid_sampling_config_rejected(changes):
    with pytest.raises(ValueError):
        replace(config(), **changes)


def test_parser_selects_monte_carlo_without_exact_caps_and_rejects_mixed_options():
    parser = build_argument_parser()
    args = parser.parse_args(
        [
            "21",
            "--a",
            "11",
            "--bits-values",
            "40",
            "--method",
            "monte-carlo",
            "--max-exact-outcomes",
            "1",
            "--max-statevector-amplitudes",
            "1",
        ]
    )
    cfg = config_from_args(args)
    assert cfg.t_values == (40,) and cfg.seed is None and cfg.trials == 10_000
    with pytest.raises(ValueError, match="require --method monte-carlo"):
        config_from_args(parser.parse_args(["21", "--a", "11", "--trials", "1000"]))


@pytest.mark.parametrize("pauli", ["X", "Y", "Z", "all"])
def test_exact_order_reuse_preserves_each_base_and_reduces_quantum_work(
    monkeypatch, pauli
):
    cfg = slopes.SlopeSweepConfig(
        21, None, (5,), base_mode="all", kitaev_models=("compiled",), pauli=pauli
    )
    observed = []
    original = slopes.standard_eigenphase_probabilities

    def record(s, order, t, errors=()):
        observed.append((s, order, t, errors))
        return original(s, order, t, errors)

    monkeypatch.setattr(slopes, "standard_eigenphase_probabilities", record)
    shared = slopes.run_slope_sweep(cfg)
    assert len(observed) == len(set(observed))
    assert shared.metadata[
        "statevector_evaluations_without_base_reuse"
    ] / shared.metadata["evaluated_conditional_statevectors"] == pytest.approx(46 / 11)
    for row in shared.base_rows:
        fixed = slopes.run_slope_sweep(replace(cfg, a=row["a"], base_mode="fixed"))
        assert row == fixed.base_rows[0]


@pytest.mark.parametrize("t", [1, 20])
def test_cli_monte_carlo_exports_intervals_seed_and_elapsed_time(tmp_path, t):
    figure, data = tmp_path / "plot.png", tmp_path / "samples.csv"
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "21",
            "--base-mode",
            "all",
            "--bits-values",
            str(t),
            "--method",
            "monte-carlo",
            "--trials",
            "1000",
            "--seed",
            "39",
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
        ],
        capture_output=True,
        text=True,
        check=True,
        cwd=tmp_path,
    )
    assert figure.read_bytes().startswith(b"\x89PNG")
    metadata = json.loads(data.with_suffix(".json").read_text())
    assert metadata["method"] == "monte-carlo" and metadata["seed"] == 39
    assert metadata["quantum_base_reuse"] is True
    with data.open() as handle:
        row = next(csv.DictReader(handle))
    assert "q_ci95_low" in row and "q_standard_error" in row
    assert data.with_name(data.stem + "_sites.csv").exists()
    assert "time_taken_seconds:" in completed.stdout
