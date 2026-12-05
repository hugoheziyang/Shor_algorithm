import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from graphs.coherent_error.rotation_experiments import (
    TrajectoryConfig,
    run_baselines,
    run_slopes,
    slope_summary,
)


ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "graphs/coherent_error"


def invoke(tmp_path, script, arguments):
    output, data, metadata = (
        tmp_path / name for name in ("plot.png", "data.csv", "metadata.json")
    )
    completed = subprocess.run(
        [
            sys.executable,
            str(DIRECTORY / script),
            *arguments,
            "--output",
            str(output),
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
    assert output.read_bytes().startswith(b"\x89PNG")
    assert "total_elapsed_seconds:" in completed.stdout
    return (
        json.loads(metadata.read_text()),
        list(csv.DictReader(data.open())),
        completed,
    )


@pytest.mark.parametrize(
    "script, extra",
    [
        ("plot_rotation_noise_baselines.py", []),
        (
            "plot_order_recovery_success_vs_gaussian_angle_error.py",
            ["--backend", "trajectory", "--noise-representation", "compare"],
        ),
    ],
)
@pytest.mark.parametrize("mode", ("fixed", "random"))
def test_baseline_cli_matches_engine_and_exports_paired_difference(
    tmp_path, script, extra, mode
):
    arguments = [
        "21",
        "--bits",
        "7",
        "--trials",
        "200",
        "--seed",
        "123",
        "--sigma",
        "0",
        ".2",
        "--base-mode",
        mode,
        *extra,
    ]
    if mode == "fixed":
        arguments += ["--a", "11"]
    result, rows, completed = invoke(tmp_path, script, arguments)
    expected = run_baselines(
        TrajectoryConfig(21, 7, 11 if mode == "fixed" else None, mode, 200, seed=123),
        (0, 0.2),
        algorithms=("kitaev", "standard"),
    )
    assert result["rows"] == expected["rows"]
    assert result["differences"] == expected["differences"]
    assert result["metadata"]["base_records"] == expected["metadata"]["base_records"]
    assert result["metadata"]["site_counts"] == {"standard": 21, "kitaev": 6}
    assert len(rows) == 8
    assert "Standard=21, Kitaev=6" in completed.stdout


def test_discrete_p_axis_and_large_t_bypass_statevector_limit(tmp_path):
    result, rows, _ = invoke(
        tmp_path,
        "plot_rotation_noise_baselines.py",
        [
            "21",
            "--a",
            "11",
            "--bits",
            "65",
            "--trials",
            "40",
            "--seed",
            "3",
            "--max-statevector-amplitudes",
            "1",
            "--noise-representation",
            "discrete",
            "--x-axis",
            "p",
            "--probabilities",
            "0",
            ".8",
            "--postprocess",
            "ekera",
            "--ekera-frequency-bound",
            "0",
            "--ekera-smoothness-multiplier",
            "1",
        ],
    )
    assert len(rows) == 4
    assert result["metadata"]["num_bits"] == 65
    assert all(
        r["sigma_radians"] is None
        for r in result["rows"]
        if r["fault_probability"] == 0.8
    )
    assert result["metadata"]["ekera_config"]["frequency_search_bound"] == 0


def test_scaling_cli_averages_slopes_before_ratios_with_correct_covariance(tmp_path):
    result, rows, _ = invoke(
        tmp_path,
        "plot_rotation_initial_slopes_vs_control_qubits.py",
        [
            "--numbers",
            "21",
            "35",
            "55",
            "--trials",
            "200",
            "--seed",
            "46",
            "--batch-size",
            "128",
            "--normalization",
            "per-gate",
            "--show-individual-n",
        ],
    )
    assert [r["t"] for r in result["rows"]] == [11, 13]
    assert [r["number_count"] for r in result["rows"]] == [1, 2]
    expected_records = [
        run_slopes(
            TrajectoryConfig(
                N, 2 * (N - 1).bit_length() + 1, trials=200, batch_size=128, seed=46
            )
        )
        for N in (21, 35, 55)
    ]
    for actual, expected in zip(result["number_rows"], expected_records, strict=True):
        assert actual["mean"] == expected["mean"]
        assert actual["covariance"] == expected["covariance"]
    expected_mean = np.mean([r["mean"] for r in expected_records[1:]], axis=0)
    expected_covariance = (
        np.sum([r["covariance"] for r in expected_records[1:]], axis=0) / 4
    )
    np.testing.assert_allclose(result["rows"][1]["mean"], expected_mean)
    np.testing.assert_allclose(result["rows"][1]["covariance"], expected_covariance)
    assert result["rows"][1]["summary"] == slope_summary(
        expected_mean, expected_covariance, 13, "per-gate"
    )
    assert len(rows) == 2
    per_number = list(csv.DictReader((tmp_path / "data_by_number.csv").open()))
    assert len(per_number) == 3


@pytest.mark.parametrize("normalization", ("none", "p0"))
def test_fixed_number_t_sweep_and_ekera_options(tmp_path, normalization):
    result, rows, _ = invoke(
        tmp_path,
        "plot_rotation_initial_slopes_vs_control_qubits.py",
        [
            "21",
            "--a",
            "11",
            "--min-bits",
            "5",
            "--max-bits",
            "9",
            "--bits-step",
            "2",
            "--trials",
            "100",
            "--seed",
            "12",
            "--normalization",
            normalization,
            "--postprocess",
            "ekera",
            "--ekera-frequency-bound",
            "0",
            "--ekera-smoothness-multiplier",
            "1",
            "--ekera-cutoff-exponent",
            ".65",
        ],
    )
    assert [r["t"] for r in result["rows"]] == [5, 7, 9]
    assert result["metadata"]["base_mode"] == "fixed"
    assert result["metadata"]["ekera_config"]["cutoff_exponent"] == 0.65
    assert len(rows) == 3


def test_numbers_file_L_axis_log_view_and_zero_slopes_are_supported(tmp_path):
    numbers = tmp_path / "numbers.json"
    numbers.write_text(json.dumps({"numbers": [21, 35, 55]}))
    result, rows, _ = invoke(
        tmp_path,
        "plot_rotation_initial_slopes_vs_control_qubits.py",
        [
            "--numbers-file",
            str(numbers),
            "--min-L",
            "6",
            "--max-L",
            "6",
            "--trials",
            "30",
            "--seed",
            "1",
            "--x-axis",
            "L",
            "--log-log",
            "--postprocess",
            "ekera",
            "--ekera-cutoff-exponent",
            "0",
        ],
    )
    assert result["metadata"]["numbers"] == [35, 55]
    assert len(rows) == 1
    assert result["rows"][0]["summary"]["ratio"]["value"] is None


@pytest.mark.parametrize(
    "script, arguments, message",
    [
        (
            "plot_rotation_noise_baselines.py",
            ["21", "--x-axis", "p", "--p", ".5"],
            "p < 1/2",
        ),
        ("plot_rotation_noise_baselines.py", ["21", "--sigma", "nan"], "sigma"),
        (
            "plot_rotation_noise_baselines.py",
            ["21", "--base-mode", "random", "--a", "11"],
            "omit --a",
        ),
        (
            "plot_rotation_initial_slopes_vs_control_qubits.py",
            ["21", "--bits", "0"],
            "bits",
        ),
        (
            "plot_rotation_initial_slopes_vs_control_qubits.py",
            ["21", "--min-bits", "5"],
            "both",
        ),
    ],
)
def test_invalid_inputs_fail_before_outputs(tmp_path, script, arguments, message):
    output = tmp_path / "plot.png"
    completed = subprocess.run(
        [sys.executable, str(DIRECTORY / script), *arguments, "--output", str(output)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 2
    assert message in completed.stderr
    assert not output.exists()
