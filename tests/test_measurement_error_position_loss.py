"""Fixed-t single-position losses, cumulative uncertainty, and CLI exports."""

from dataclasses import replace
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from graphs.measurement_error.initial_slope import (
    MeasurementSlopeConfig,
    run_measurement_slope_sweep,
)
from graphs.measurement_error.position_loss import _PositionMoments, run_position_loss
from shor_common.classical_post import EkeraPostprocessingConfig


ROOT = Path(__file__).resolve().parents[1]


def config(**kwargs):
    return replace(
        MeasurementSlopeConfig(
            21,
            11,
            (8,),
            postprocess_mode="ekera",
            ekera_config=EkeraPostprocessingConfig(0, 1),
        ),
        **kwargs,
    )


def test_exact_profile_uses_fixed_t_and_matches_the_full_slope():
    cfg = config()
    reference = run_measurement_slope_sweep(cfg)
    result = run_position_loss(cfg)
    assert result.rows == reference.rows
    for algorithm in ("standard", "kitaev"):
        rows = [row for row in result.site_rows if row["algorithm"] == algorithm]
        expected = [row for row in reference.site_rows if row["algorithm"] == algorithm]
        np.testing.assert_allclose(
            [row["cumulative_loss"] for row in rows],
            np.cumsum([row["loss_contribution"] for row in expected]),
        )
        assert {row["num_phase_bits"] for row in rows} == {8}
        assert rows[-1]["cumulative_loss"] == pytest.approx(
            result.rows[0][f"{algorithm}_loss_rate"]
        )
        assert all(row["loss_standard_error"] is None for row in rows)
    standard = [row for row in result.site_rows if row["algorithm"] == "standard"]
    kitaev = [row for row in result.site_rows if row["algorithm"] == "kitaev"]
    for std, kit in zip(standard, kitaev, strict=True):
        assert kit["cumulative_difference"] == pytest.approx(
            kit["cumulative_loss"] - std["cumulative_loss"]
        )
        assert kit["cumulative_difference_standard_error"] is None


@pytest.mark.parametrize(
    "mode,cutoff_exponent",
    [("one_shot", 0.5), ("ekera", 0.5), ("ekera", 0.3), ("ekera", 0.8),
     ("ekera", 0), ("ekera", 1)],
)
def test_every_sampled_position_and_cumulative_sum_agree_with_exact(mode, cutoff_exponent):
    cfg = config(
        postprocess_mode=mode,
        ekera_config=EkeraPostprocessingConfig(0, 1, cutoff_exponent=cutoff_exponent),
    )
    reference = run_position_loss(cfg)
    result = run_position_loss(
        replace(cfg, method="monte-carlo", trials=12000, seed=91)
    )
    for row, expected in zip(result.site_rows, reference.site_rows, strict=True):
        assert row["sampled_trials"] == 12000
        assert row["loss_contribution"] == pytest.approx(
            row["clean_success_probability"] - row["single_flip_success_probability"]
        )
        assert (
            abs(row["loss_contribution"] - expected["loss_contribution"])
            <= 5 * row["loss_standard_error"] + 1e-12
        )
        assert (
            abs(row["cumulative_loss"] - expected["cumulative_loss"])
            <= 5 * row["cumulative_loss_standard_error"] + 1e-12
        )
        assert (
            abs(row["cumulative_difference"] - expected["cumulative_difference"])
            <= 5 * row["cumulative_difference_standard_error"] + 1e-12
        )
    for algorithm in ("standard", "kitaev"):
        endpoint = [row for row in result.site_rows if row["algorithm"] == algorithm][
            -1
        ]
        assert endpoint["cumulative_loss"] == pytest.approx(
            result.rows[0][f"{algorithm}_loss_rate"]
        )
        assert endpoint["cumulative_loss_standard_error"] == pytest.approx(
            result.rows[0][f"{algorithm}_loss_rate_standard_error"]
        )
        assert endpoint["cumulative_difference"] == pytest.approx(
            result.rows[0]["difference_initial_slope"]
        )
        assert endpoint["cumulative_difference_standard_error"] == pytest.approx(
            result.rows[0]["difference_initial_slope_standard_error"]
        )


def test_cumulative_variance_retains_correlations_and_negative_losses():
    # Fully correlated positions: the sum's SE is three times one site's SE.
    single = np.array([-1.0, 0.0, 1.0, 1.0])
    losses = np.broadcast_to(single[:, None, None], (4, 2, 3)).copy()
    moments = _PositionMoments(3)
    moments.add(losses[:2])
    moments.add(losses[2:])
    means, se, cumulative, cumulative_se = moments.finish()
    expected_se = single.std(ddof=1) / 2
    np.testing.assert_allclose(se, expected_se)
    np.testing.assert_allclose(cumulative_se[:, -1], 3 * expected_se)
    np.testing.assert_allclose(cumulative[:, -1], 3 * means[:, 0])
    difference, difference_se = moments.difference_estimates()
    np.testing.assert_array_equal(difference, 0)
    np.testing.assert_array_equal(difference_se, 0)
    # Opposite algorithm losses add, rather than cancel, their shared noise.
    losses[:, 1] *= -1
    opposite = _PositionMoments(3)
    opposite.add(losses)
    np.testing.assert_allclose(opposite.difference_estimates()[1][-1], 6 * expected_se)
    losses[:, 1] *= -1
    losses *= -1
    moments = _PositionMoments(3)
    moments.add(losses)
    assert np.all(moments.finish()[0] < 0)


def test_multiple_phase_precisions_are_rejected():
    with pytest.raises(ValueError, match="exactly one fixed"):
        run_position_loss(config(t_values=(6, 8)))


@pytest.mark.parametrize("method", ["exact", "monte-carlo"])
@pytest.mark.parametrize("cutoff_exponent", [0, 0.3, 0.5, 1])
def test_cli_plots_and_exports_every_position_and_cumulative_endpoint(
    tmp_path, method, cutoff_exponent
):
    output, data = tmp_path / "positions.png", tmp_path / "positions.csv"
    command = [
        sys.executable,
        str(ROOT / "graphs/measurement_error/plot_position_loss_and_cumulative.py"),
        "21",
        "--a",
        "11",
        "--bits",
        "8",
        "--method",
        method,
        "--postprocess",
        "ekera",
        "--ekera-frequency-bound",
        "0",
        "--ekera-smoothness-multiplier",
        "1",
        "--ekera-cutoff-exponent",
        str(cutoff_exponent),
        "--output",
        str(output),
        "--data-output",
        str(data),
        "--loss-y-min",
        "-0.1",
        "--cumulative-y-max",
        "5",
        "--difference-y-min",
        "-0.1",
        "--difference-y-max",
        "1",
    ]
    if method == "monte-carlo":
        command += ["--trials", "1000", "--seed", "1"]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert output.stat().st_size > 1000
    with data.with_name(data.stem + "_sites.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 16
    with data.open() as handle:
        summary = next(csv.DictReader(handle))
    for algorithm in ("standard", "kitaev"):
        last = [row for row in rows if row["algorithm"] == algorithm][-1]
        assert float(last["cumulative_loss"]) == pytest.approx(
            float(summary[f"{algorithm}_loss_rate"])
        )
        assert float(last["cumulative_difference"]) == pytest.approx(
            float(summary["difference_initial_slope"])
        )
    metadata = json.loads(data.with_suffix(".json").read_text())
    assert metadata["designated_phase_bits"] == 8
    assert metadata["position_sampling"] == "exhaustive"
    assert metadata["conventional_phase_bits"] == 11
    assert metadata["model_version"] == 3
    assert metadata["ekera_config"]["cutoff_exponent"] == cutoff_exponent
