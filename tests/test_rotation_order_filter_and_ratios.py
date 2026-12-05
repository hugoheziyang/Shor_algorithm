from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from graphs.coherent_error.base_sampling import (
    RandomBaseSchedule,
    validate_base_selection,
)
from graphs.coherent_error.order_filters import (
    eligible_base_count,
    sample_filtered_bases,
)
from graphs.coherent_error.rotation_experiments import (
    TrajectoryConfig,
    TrialPopulation,
    mean_loss_ratio,
    run_slopes,
    slope_summary,
)
from graphs.control_error.order_oracle import ExactOrderOracle


DIRECTORY = Path(__file__).resolve().parents[1] / "graphs/coherent_error"


@pytest.mark.parametrize("N", (15, 21, 30, 33, 51, 55, 87))
def test_filtered_population_counts_match_exhaustive_orders(N):
    oracle = ExactOrderOracle(N)
    bases = [a for a in range(2, N - 1) if math.gcd(a, N) == 1]
    selected = [a for a in bases if oracle.order(a) & (oracle.order(a) - 1)]
    assert eligible_base_count(oracle) == len(bases)
    assert eligible_base_count(oracle, "non-power-of-two") == len(selected)


def test_filtered_draws_are_uniform_over_bases_with_correct_order_multiplicity():
    oracle = ExactOrderOracle(21)
    eligible = {
        a
        for a in range(2, 20)
        if math.gcd(a, 21) == 1 and oracle.order(a) & (oracle.order(a) - 1)
    }
    bases = sample_filtered_bases(oracle, 40000, np.random.default_rng(123))
    counts = Counter(bases)
    assert set(counts) == eligible
    expected = len(bases) / len(eligible)
    deviation = np.sqrt(expected * (1 - 1 / len(eligible)))
    assert all(abs(n - expected) < 6 * deviation for n in counts.values())
    order_counts = Counter(oracle.order(int(a)) for a in bases)
    assert abs(order_counts[3] / len(bases) - 0.25) < 0.02
    assert abs(order_counts[6] / len(bases) - 0.75) < 0.02
    config = TrajectoryConfig(
        21, 7, trials=500, seed=8, order_filter="non-power-of-two"
    )
    population = TrialPopulation(config, 8)
    assert set(population.bases) == eligible
    metadata = population.metadata()
    assert metadata["order_filter"] == "non-power-of-two"
    assert metadata["eligible_base_count"] == 8 and metadata["excluded_base_count"] == 2


def test_order_filter_checks_order_not_the_numerical_base():
    # a=2 is allowed because its order is six; a=13 is excluded because its order is two.
    assert validate_base_selection(21, 2, 7, "fixed", "non-power-of-two") == 2
    with pytest.raises(ValueError, match="power-of-two order 2"):
        validate_base_selection(21, 13, 7, "fixed", "non-power-of-two")
    with pytest.raises(ValueError, match="no eligible coprime bases"):
        TrajectoryConfig(51, 13, order_filter="non-power-of-two")
    with pytest.raises(ValueError, match="no eligible coprime bases"):
        RandomBaseSchedule.sample(85, 12, order_filter="non-power-of-two")
    first = RandomBaseSchedule.sample(21, 100, seed=4, order_filter="non-power-of-two")
    second = RandomBaseSchedule.sample(21, 100, seed=4, order_filter="non-power-of-two")
    np.testing.assert_array_equal(first.bases, second.bases)
    assert all(r & (r - 1) for r in first.true_orders.values())


def test_mean_loss_ratio_scales_point_estimate_and_fieller_limits_without_clipping():
    original = {
        "value": 4.0,
        "ci95_low": 3.0,
        "ci95_high": 5.0,
        "ci_bounded": True,
        "reason": "",
    }
    q = mean_loss_ratio(original, 8)
    assert [q[key] for key in ("value", "ci95_low", "ci95_high")] == [1.0, 0.75, 1.25]
    assert original["value"] == 4
    assert mean_loss_ratio(original, 1)["value"] is None
    mean = np.array([0.8, -5.0, 2.0])
    summary = slope_summary(mean, np.eye(3) * 0.001, 6)
    assert np.isclose(
        summary["mean_loss_ratio"]["value"], (mean[1] / 15) / (mean[2] / 5)
    )
    assert summary["mean_loss_ratio"]["value"] < 0
    for key in ("ci95_low", "ci95_high"):
        assert np.isclose(summary["mean_loss_ratio"][key], summary["ratio"][key] / 3)


@pytest.mark.parametrize(
    "script, noise_args",
    [
        ("plot_order_recovery_success_vs_gaussian_angle_error.py", ["--sigma", ".1"]),
        ("plot_order_recovery_success_vs_overrotation.py", ["--overrotation", ".1"]),
        ("plot_phase_estimation_distribution.py", ["--overrotation", ".1"]),
    ],
)
def test_order_filter_reaches_every_existing_statevector_workflow(
    tmp_path, script, noise_args
):
    data, output = tmp_path / "data.csv", tmp_path / "plot.png"
    subprocess.run(
        [
            sys.executable,
            str(DIRECTORY / script),
            "21",
            "--bits",
            "5",
            "--trials",
            "16",
            "--seed",
            "4",
            "--base-mode",
            "random",
            "--order-filter",
            "non-power-of-two",
            *noise_args,
            "--output",
            str(output),
            "--data-output",
            str(data),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    metadata = json.loads((tmp_path / "data_bases.json").read_text())
    assert metadata["order_filter"] == "non-power-of-two"
    assert metadata["eligible_base_count"] == 8
    assert all(
        r["true_order"] & (r["true_order"] - 1) for r in metadata["base_records"]
    )
    assert {r["order_filter"] for r in csv.DictReader(data.open())} == {
        "non-power-of-two"
    }


@pytest.mark.parametrize("kind", ("baseline", "slopes"))
def test_filtered_trajectory_cli_exports_its_population_and_ratio(tmp_path, kind):
    script = (
        "plot_rotation_noise_baselines.py"
        if kind == "baseline"
        else "plot_rotation_initial_slopes_vs_control_qubits.py"
    )
    extra = (
        ["--sigma", "0", ".1"]
        if kind == "baseline"
        else ["--ratio", "mean-loss", "--normalization", "per-gate"]
    )
    data, output, meta = (
        tmp_path / name for name in ("data.csv", "plot.png", "metadata.json")
    )
    subprocess.run(
        [
            sys.executable,
            str(DIRECTORY / script),
            "21",
            "--bits",
            "7",
            "--trials",
            "150",
            "--base-mode",
            "random",
            "--order-filter",
            "non-power-of-two",
            "--seed",
            "42",
            *extra,
            "--output",
            str(output),
            "--data-output",
            str(data),
            "--metadata-output",
            str(meta),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    saved = json.loads(meta.read_text())
    assert saved["metadata"]["order_filter"] == "non-power-of-two"
    base_records = (
        saved["metadata"]["base_records"]
        if kind == "baseline"
        else saved["number_rows"][0]["metadata"]["base_records"]
    )
    assert all(r["true_order"] & (r["true_order"] - 1) for r in base_records)
    rows = list(csv.DictReader(data.open()))
    assert all(r["order_filter"] == "non-power-of-two" for r in rows)
    if kind == "slopes":
        assert saved["metadata"]["ratio_kind"] == "mean-loss"
        summary = saved["rows"][0]["summary"]
        assert np.isclose(
            summary["mean_loss_ratio"]["value"], 2 * summary["ratio"]["value"] / 7
        )
        assert (
            float(rows[0]["mean_loss_ratio_value"])
            == summary["mean_loss_ratio"]["value"]
        )


def saved_slope_fixture(path):
    config = TrajectoryConfig(
        21, 7, trials=200, seed=5, order_filter="non-power-of-two"
    )
    record = run_slopes(config)
    summary = slope_summary(record["mean"], record["covariance"], 7)
    record["summary"] = summary
    aggregate = {key: value for key, value in record.items() if key != "metadata"}
    aggregate["number_count"] = 1
    saved = {
        "rows": [aggregate],
        "number_rows": [record],
        "metadata": {
            "numbers": [21],
            "trials_per_N_per_t": 200,
            "order_filter": "non-power-of-two",
            "postprocess_mode": "one_shot",
            "ekera_config": config.ekera_config.to_dict(),
            "normalization": "none",
            "x_axis": "t",
            "base_mode": "random",
        },
    }
    path.write_text(json.dumps(saved))
    return saved


def test_replot_reuses_saved_moments_preserves_source_and_exports_mean_loss_ratio(
    tmp_path,
):
    source = tmp_path / "original.json"
    original = saved_slope_fixture(source)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    data, output, meta = (
        tmp_path / name for name in ("data.csv", "plot.png", "metadata.json")
    )
    completed = subprocess.run(
        [
            sys.executable,
            str(DIRECTORY / "plot_rotation_initial_slopes_vs_control_qubits.py"),
            "--load-data",
            str(source),
            "--ratio",
            "mean-loss",
            "--normalization",
            "per-gate",
            "--output",
            str(output),
            "--data-output",
            str(data),
            "--metadata-output",
            str(meta),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    saved = json.loads(meta.read_text())
    assert (
        "no new trajectories" in completed.stdout and "Instance" not in completed.stdout
    )
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
    assert saved["rows"][0]["mean"] == original["rows"][0]["mean"]
    assert saved["rows"][0]["covariance"] == original["rows"][0]["covariance"]
    assert saved["metadata"]["ratio_kind"] == "mean-loss"
    assert saved["metadata"]["order_filter"] == "non-power-of-two"
    assert (
        saved["rows"][0]["summary"]["mean_loss_ratio"]
        == original["rows"][0]["summary"]["mean_loss_ratio"]
    )
    assert output.read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize(
    "extra",
    [
        ["--order-filter", "all"],
        ["--postprocess", "ekera"],
        ["--trials", "1000"],
    ],
)
def test_replot_rejects_changes_that_require_new_simulations(tmp_path, extra):
    source = tmp_path / "source.json"
    saved_slope_fixture(source)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    completed = subprocess.run(
        [
            sys.executable,
            str(DIRECTORY / "plot_rotation_initial_slopes_vs_control_qubits.py"),
            "--load-data",
            str(source),
            *extra,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 2 and "requires new simulations" in completed.stderr
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
