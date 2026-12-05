"""Nested base/N averaging, fixed cumulative cutoffs, and work-bit exports."""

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

from graphs.control_error.order_oracle import ExactOrderOracle
from graphs.measurement_error.cumulative_difference_sweep import (
    DEFAULT_NUMBERS_FILE,
    CumulativeDifferenceSweepConfig,
    average_within_work_bits,
    build_tasks,
    load_numbers_file,
    run_cumulative_difference_sweep,
)
from graphs.measurement_error.position_loss import run_position_loss
from shor_common.classical_post import EkeraPostprocessingConfig


ROOT = Path(__file__).resolve().parents[1]


def config(**changes):
    return replace(
        CumulativeDifferenceSweepConfig(
            (33, 35, 55, 133),
            base_mode="all",
            method="exact",
            bits=8,
            cumulative_limit=5,
            postprocess_mode="ekera",
            ekera_config=EkeraPostprocessingConfig(0, 1),
        ),
        **changes,
    )


def test_cutoff_and_phase_precision_are_separate_policies():
    base = CumulativeDifferenceSweepConfig((33, 133), seed=123)
    tasks = build_tasks(base, 123)
    assert [
        (task.L, task.config.t_values[0], task.cumulative_limit) for task in tasks
    ] == [(6, 13, 13), (8, 17, 17)]
    extra = build_tasks(replace(base, extra_bits=5), 123)
    assert [(task.config.t_values[0], task.cumulative_limit) for task in extra] == [
        (18, 13),
        (22, 17),
    ]
    fixed = build_tasks(replace(base, bits=25, cumulative_limit=9), 123)
    assert [(task.config.t_values[0], task.cumulative_limit) for task in fixed] == [
        (25, 9),
        (25, 9),
    ]
    # Changing cutoff alone keeps the same per-N sample stream.
    assert [task.config.seed for task in tasks] == [task.config.seed for task in fixed]
    assert len({task.config.seed for task in tasks}) == 2


def test_equal_N_weights_and_MC_variance_are_not_pooled_over_base_counts():
    rows = [
        {
            "N": N,
            "L": 6,
            "base_count": count,
            "num_phase_bits": 13,
            "cumulative_limit": 13,
            "standard_cumulative_loss": 1.0,
            "kitaev_cumulative_loss": 1.0 + difference,
            "cumulative_difference": difference,
            "cumulative_difference_standard_error": se,
        }
        for N, count, difference, se in (
            (33, 2, 1.0, 1.0),
            (35, 50, 3.0, 2.0),
            (55, 500, 5.0, 3.0),
        )
    ]
    result = average_within_work_bits(rows)[0]
    assert result["number_count"] == 3
    assert result["cumulative_difference"] == 3
    assert result["cumulative_difference_standard_error"] == pytest.approx(
        math.sqrt(14) / 3
    )
    assert result["between_number_difference_std"] == 2
    assert result["kitaev_cumulative_loss"] - result["standard_cumulative_loss"] == 3
    assert result["cumulative_difference"] != pytest.approx(
        sum(row["base_count"] * row["cumulative_difference"] for row in rows)
        / sum(row["base_count"] for row in rows)
    )


def test_exact_sweep_extracts_the_designated_prefix_then_averages_over_N():
    cfg = config()
    result = run_cumulative_difference_sweep(cfg)
    tasks = build_tasks(cfg)
    for task, row in zip(tasks, result.number_rows, strict=True):
        full = run_position_loss(task.config)
        selected = next(
            site
            for site in full.site_rows
            if site["algorithm"] == "kitaev" and site["bit_position"] == 5
        )
        assert row["cumulative_difference"] == pytest.approx(
            selected["cumulative_difference"]
        )
        assert row["cumulative_difference_standard_error"] is None
        assert row["num_phase_bits"] == 8
        assert row["cumulative_limit"] == 5
    assert [row["L"] for row in result.rows] == [6, 8]
    assert [row["number_count"] for row in result.rows] == [3, 1]
    assert result.rows[0]["cumulative_difference"] == pytest.approx(
        np.mean([row["cumulative_difference"] for row in result.number_rows[:3]])
    )
    assert result.rows[1]["between_number_difference_std"] is None
    assert all(
        "base_records" not in record["audit"]
        for record in result.metadata["number_records"]
    )


def test_sampled_sweep_is_reproducible_and_uses_independent_N_streams():
    cfg = config(
        numbers=(33, 35), base_mode="random", method="monte-carlo", trials=500, seed=8
    )
    first, second = (
        run_cumulative_difference_sweep(cfg),
        run_cumulative_difference_sweep(cfg),
    )
    assert first.rows == second.rows and first.number_rows == second.number_rows
    assert len({row["seed"] for row in first.number_rows}) == 2
    truth = run_cumulative_difference_sweep(
        replace(cfg, base_mode="all", method="exact", seed=None)
    )
    for actual, exact in zip(first.rows, truth.rows, strict=True):
        assert (
            abs(actual["cumulative_difference"] - exact["cumulative_difference"])
            <= 5 * actual["cumulative_difference_standard_error"] + 1e-12
        )


def test_example_has_five_valid_moduli_per_L_and_nonempty_filtered_populations():
    numbers = load_numbers_file(DEFAULT_NUMBERS_FILE)
    assert Counter((N - 1).bit_length() for N in numbers) == {
        L: 5 for L in range(6, 17)
    }
    assert len(build_tasks(CumulativeDifferenceSweepConfig(numbers))) == 55
    for N in numbers:
        oracle = ExactOrderOracle(N)
        assert N % 2 == 1 and len(oracle.factors) == 2
        assert math.gcd(*oracle.factors.values()) == 1
        assert oracle.group_exponent & (oracle.group_exponent - 1)


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"numbers": (33, 33)}, "distinct"),
        ({"numbers": (32,)}, "odd composite"),
        ({"numbers": (37,)}, "odd composite"),
        ({"numbers": (225,)}, "non-perfect-power"),
        ({"numbers": (51,)}, "N=51.*power of two"),
        ({"bits": 4, "cumulative_limit": 5}, "exceeds QPE precision"),
        ({"bits": 19}, "max-exact-outcomes"),
    ],
)
def test_invalid_sweep_inputs_fail_preflight(changes, match):
    with pytest.raises(ValueError, match=match):
        build_tasks(config(**changes))


@pytest.mark.parametrize(
    "payload",
    [{"Ns": [33]}, {"numbers": []}, {"numbers": [True]}, {"numbers": [33, 33]}],
)
def test_numbers_file_validation(tmp_path, payload):
    path = tmp_path / "numbers.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        load_numbers_file(path)


def test_cli_writes_grouped_curve_per_N_values_and_precision_audit(tmp_path):
    source, figure, data = (
        tmp_path / "numbers.json",
        tmp_path / "curve.png",
        tmp_path / "curve.csv",
    )
    source.write_text(json.dumps({"numbers": [33, 35, 133, 143]}))
    command = [
        sys.executable,
        str(
            ROOT / "graphs/measurement_error/plot_cumulative_difference_vs_work_bits.py"
        ),
        "--numbers-file",
        str(source),
        "--extra-bits",
        "3",
        "--trials",
        "100",
        "--seed",
        "123",
        "--postprocess",
        "ekera",
        "--ekera-frequency-bound",
        "0",
        "--ekera-smoothness-multiplier",
        "1",
        "--show-individual-n",
        "--difference-y-min",
        "-1",
        "--difference-y-max",
        "1",
        "--output",
        str(figure),
        "--data-output",
        str(data),
    ]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert figure.stat().st_size > 1000
    with data.open() as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row["number_count"]) for row in rows] == [2, 2]
    assert [
        (int(row["num_phase_bits"]), int(row["cumulative_limit"])) for row in rows
    ] == [(16, 13), (20, 17)]
    with data.with_name(data.stem + "_by_number.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 4
    metadata = json.loads(data.with_suffix(".json").read_text())
    assert metadata["phase_bits_rule"] == "t=2L+1+3"
    assert metadata["cumulative_limit_rule"] == "n=2L+1"
    assert len(metadata["number_records"]) == 4
