"""Exact base means, equal-N weighting, fits, and executable plot exports."""

import csv
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from graphs.control_error.order_oracle import ExactOrderOracle
from graphs.measurement_error.plot_mean_log_order_vs_work_bits import (
    DEFAULT_NUMBERS_FILE,
    average_within_work_bits,
    fit_linear,
    load_numbers_file,
    number_statistics,
    validate_numbers,
)


ROOT = Path(__file__).resolve().parents[1]


def naive_base_values(N, order_filter, definition):
    values = []
    for a in range(2, N - 1):
        if math.gcd(a, N) != 1:
            continue
        r, power = 1, a % N
        while power != 1:
            power = power * a % N
            r += 1
        if order_filter == "non-power-of-two" and r & (r - 1) == 0:
            continue
        values.append(math.log2(r) if definition == "log2" else math.ceil(math.log2(r)))
    return np.asarray(values)


@pytest.mark.parametrize("N", [21, 55])
@pytest.mark.parametrize("order_filter", ["all", "non-power-of-two"])
@pytest.mark.parametrize("definition", ["log2", "ceil"])
def test_exact_base_mean_matches_independent_order_enumeration(
    N, order_filter, definition
):
    expected = naive_base_values(N, order_filter, definition)
    actual = number_statistics(
        ExactOrderOracle(N), order_filter=order_filter, m_definition=definition
    )
    assert actual["mean_m"] == pytest.approx(expected.mean())
    assert actual["base_standard_deviation"] == pytest.approx(expected.std())
    assert actual["bases_evaluated"] == actual["base_population"] == len(expected)
    assert actual["mean_m_standard_error"] is None


def test_N_values_have_equal_weight_even_when_base_populations_differ():
    members = [number_statistics(ExactOrderOracle(N)) for N in [33, 55]]
    [row] = average_within_work_bits(members)
    means = [member["mean_m"] for member in members]
    assert row["number_count"] == 2
    assert row["mean_m"] == pytest.approx(np.mean(means))
    assert row["between_number_standard_deviation"] == pytest.approx(
        np.std(means, ddof=1)
    )
    pooled = np.average(
        means, weights=[member["base_population"] for member in members]
    )
    assert row["mean_m"] != pytest.approx(pooled)


@pytest.mark.parametrize("order_filter", ["all", "non-power-of-two"])
def test_random_base_mean_and_uncertainty_agree_with_exact_and_reproduce(order_filter):
    exact = number_statistics(ExactOrderOracle(55), order_filter=order_filter)
    kwargs = dict(base_mode="random", trials=5000, seed=123, order_filter=order_filter)
    sampled = number_statistics(ExactOrderOracle(55), **kwargs)
    assert sampled == number_statistics(ExactOrderOracle(55), **kwargs)
    assert (
        abs(sampled["mean_m"] - exact["mean_m"]) <= 5 * sampled["mean_m_standard_error"]
    )
    [group] = average_within_work_bits([sampled, {**sampled, "N": 57}])
    assert group["mean_m_standard_error"] == pytest.approx(
        sampled["mean_m_standard_error"] / math.sqrt(2)
    )


def test_affine_and_origin_fits_recover_known_slopes_and_report_residuals():
    rows = [{"L": L, "mean_m": 0.8 * L - 2} for L in range(6, 17)]
    fit = fit_linear(rows)
    assert fit["alpha"] == pytest.approx(0.8)
    assert fit["beta"] == pytest.approx(-2)
    assert fit["r_squared"] == pytest.approx(1)
    assert fit["rmse"] < 1e-12
    origin_fit = fit_linear([{"L": L, "mean_m": 0.7 * L} for L in range(6, 17)], True)
    assert origin_fit["alpha"] == pytest.approx(0.7)
    assert origin_fit["beta"] == 0
    constrained = fit_linear(rows, True)
    assert constrained["rmse"] > fit["rmse"]
    assert (
        fit_linear([{"L": 6, "mean_m": 3}, {"L": 7, "mean_m": 3}])["r_squared"] is None
    )


def test_example_covers_five_N_values_at_every_L_and_inputs_are_checked():
    oracles = validate_numbers(load_numbers_file(DEFAULT_NUMBERS_FILE))
    assert len(oracles) == 55
    assert all(
        sum((N - 1).bit_length() == L for N in oracles) == 5 for L in range(6, 17)
    )
    for numbers in [(9, 33), (11, 33), (32, 33), (33, 33), (33, 35)]:
        with pytest.raises(ValueError):
            validate_numbers(numbers)
    with pytest.raises(ValueError, match="no bases"):
        validate_numbers((33, 51, 69), "non-power-of-two")


@pytest.mark.parametrize("mode", ["all", "random"])
def test_cli_saves_figure_group_data_number_data_and_fit_metadata(tmp_path, mode):
    numbers = tmp_path / "numbers.json"
    numbers.write_text(json.dumps({"numbers": [33, 35, 69, 87]}))
    figure, data = tmp_path / "mean.png", tmp_path / "mean.csv"
    command = [
        sys.executable,
        str(ROOT / "graphs/measurement_error/plot_mean_log_order_vs_work_bits.py"),
        "--numbers-file",
        str(numbers),
        "--base-mode",
        mode,
        "--show-individual-n",
        "--output",
        str(figure),
        "--data-output",
        str(data),
    ]
    if mode == "random":
        command += ["--trials", "1000", "--seed", "123"]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert figure.stat().st_size > 1000
    with data.open() as handle:
        rows = list(csv.DictReader(handle))
    with data.with_name("mean_by_number.csv").open() as handle:
        number_rows = list(csv.DictReader(handle))
    metadata = json.loads(data.with_suffix(".json").read_text())
    assert [int(row["L"]) for row in rows] == [6, 7]
    assert len(number_rows) == 4
    assert metadata["m_definition"] == "log2"
    assert metadata["base_mode"] == mode
    assert math.isfinite(metadata["fit"]["alpha"])
    for row in rows:
        selected = [member for member in number_rows if member["L"] == row["L"]]
        assert float(row["mean_m"]) == pytest.approx(
            np.mean([float(member["mean_m"]) for member in selected])
        )
