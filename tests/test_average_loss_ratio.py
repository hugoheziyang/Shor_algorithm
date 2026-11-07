"""Per-site loss ratios, base weights, undefined values, and plot exports."""

import csv
from dataclasses import replace
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from graphs.control_error.average_loss_ratio import (
    run_average_loss_ratio_sweep,
    summarize_average_loss_ratio,
)
from graphs.control_error.plot_average_loss_ratio_vs_control_qubits import (
    build_argument_parser,
    output_paths,
    plot_average_loss_ratio,
)
from graphs.control_error.slope_cli import config_from_args
from graphs.control_error.slope_sweep import (
    SlopeSweepConfig,
    SlopeSweepResult,
    run_slope_sweep,
)
from shor_common.classical_post import EkeraPostprocessingConfig


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "graphs/control_error/plot_average_loss_ratio_vs_control_qubits.py"


def config():
    return SlopeSweepConfig(
        21,
        11,
        (4, 6),
        kitaev_models=("compiled",),
        postprocess_mode="ekera",
        ekera_config=EkeraPostprocessingConfig(0, 1),
    )


@pytest.mark.parametrize("all_bases", [False, True])
def test_q_matches_exact_slopes_and_site_count_identity(all_bases, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Q must use exact probabilities without sampling")

    monkeypatch.setattr(np.random, "default_rng", forbidden)
    cfg = config()
    if all_bases:
        cfg = replace(cfg, a=None, base_mode="all")
    reference = run_slope_sweep(cfg)
    actual = run_average_loss_ratio_sweep(cfg)
    for row, expected in zip(actual.rows, reference.rows, strict=True):
        t = row["num_phase_bits"]
        assert row["standard_candidate_x_sites"] == t * t - 1
        assert row["kitaev_candidate_x_sites"] == t - 1
        assert row["standard_loss_rate"] == expected["standard_loss_rate"]
        assert row["kitaev_loss_rate"] == expected["kitaev_loss_rate"]
        assert row["standard_mean_loss_per_site"] == pytest.approx(
            expected["standard_loss_rate"] / (t * t - 1)
        )
        assert row["kitaev_mean_loss_per_site"] == pytest.approx(
            expected["kitaev_loss_rate"] / (t - 1)
        )
        assert row["q_defined"] == expected["ratio_defined"]
        if row["q_defined"]:
            assert row["q"] == pytest.approx(expected["slope_ratio"] / (t + 1))
            assert row["slope_ratio_from_q"] == pytest.approx(expected["slope_ratio"])
            p0 = row["clean_success_probability"]
            assert row["q"] == pytest.approx(
                (row["standard_mean_loss_per_site"] / p0)
                / (row["kitaev_mean_loss_per_site"] / p0)
            )
        else:
            assert row["q"] is None
    assert {row["algorithm"] for row in actual.site_rows} == {"standard", "kitaev"}
    assert actual.metadata["method"] == "exact"
    assert actual.metadata["compiled_measurement_gap"] == "excluded"
    assert actual.metadata["minimum_over_plotted_t"] == min(
        row["q"] for row in actual.rows if row["q_defined"]
    )


def test_base_averaging_includes_bases_with_undefined_individual_ratios():
    result = run_average_loss_ratio_sweep(
        replace(config(), a=None, base_mode="all", t_values=(6,))
    )
    averaged = result.rows[0]
    assert averaged["base_count"] == len(result.base_rows) == 10
    assert any(not row["q_defined"] for row in result.base_rows)
    standard = math.fsum(row["standard_loss_rate"] for row in result.base_rows) / 10
    kitaev = math.fsum(row["kitaev_loss_rate"] for row in result.base_rows) / 10
    assert averaged["standard_loss_rate"] == pytest.approx(standard)
    assert averaged["kitaev_loss_rate"] == pytest.approx(kitaev)
    assert averaged["q"] == pytest.approx((standard / 35) / (kitaev / 5))


def synthetic_result(standard_loss, kitaev_loss, t=11):
    cfg = replace(config(), t_values=(t,))
    row = {
        "num_phase_bits": t,
        "standard_candidate_x_sites": t * t - 1,
        "kitaev_candidate_x_sites": t - 1,
        "standard_loss_rate": standard_loss,
        "kitaev_loss_rate": kitaev_loss,
    }
    return SlopeSweepResult(cfg, [row], [dict(row)], [], {})


@pytest.mark.parametrize(
    "standard_loss,kitaev_loss,expected",
    [(0, 2, 0), (12, 2, 0.5), (-12, 2, -0.5), (12, -2, -0.5)],
)
def test_zero_numerator_and_signed_losses_are_preserved(
    standard_loss, kitaev_loss, expected
):
    original = synthetic_result(standard_loss, kitaev_loss)
    actual = summarize_average_loss_ratio(original)
    assert actual.rows[0]["q"] == pytest.approx(expected)
    assert actual.rows[0]["q_defined"] is True
    assert actual.rows[0]["positive_kitaev_loss_rate"] is (kitaev_loss > 0)
    assert "q" not in original.rows[0]
    assert original.metadata == {}


@pytest.mark.parametrize("loss", [0, 1e-11, -1e-11])
def test_zero_kitaev_loss_is_undefined_with_finite_json_metadata(loss):
    result = summarize_average_loss_ratio(synthetic_result(12, loss))
    assert result.rows[0]["q"] is None
    assert result.rows[0]["q_defined"] is False
    assert result.metadata["minimum_over_plotted_t"] is None
    json.dumps(result.metadata, allow_nan=False)


def test_tolerance_uses_total_loss_consistently_with_slope_engine():
    result = summarize_average_loss_ratio(synthetic_result(12, 5e-10))
    assert result.rows[0]["kitaev_mean_loss_per_site"] < config().zero_slope_tolerance
    assert result.rows[0]["q_defined"] is True


def test_t1_has_no_candidate_sites_and_zero_loss_points_have_gaps():
    result = run_average_loss_ratio_sweep(replace(config(), t_values=(1, 4)))
    first, second = result.rows
    assert first["standard_mean_loss_per_site"] is None
    assert first["kitaev_mean_loss_per_site"] is None
    assert first["q_undefined_reason"] == "t=1 has no candidate X sites"
    assert first["q"] is second["q"] is None
    assert result.metadata["minimum_over_plotted_t"] is None


@pytest.mark.parametrize(
    "changes",
    [
        {"kitaev_models": ("expanded",)},
        {"pauli": "Y"},
        {"cases": (3,)},
        {"region": "3A"},
    ],
)
def test_rejects_domains_without_the_required_candidate_counts(changes):
    with pytest.raises(ValueError, match="requires compiled Kitaev, X noise"):
        run_average_loss_ratio_sweep(replace(config(), **changes))


def test_rejects_inconsistent_saved_site_counts():
    original = synthetic_result(12, 2)
    original.rows[0]["standard_candidate_x_sites"] -= 1
    with pytest.raises(ValueError, match="candidate-site counts"):
        summarize_average_loss_ratio(original)


def test_parser_preserves_base_bit_range_and_postprocessing_options():
    parser = build_argument_parser()
    cfg = config_from_args(
        parser.parse_args(
            [
                "21",
                "--base-mode",
                "all",
                "--min-bits",
                "5",
                "--max-bits",
                "11",
                "--bits-step",
                "2",
                "--postprocess",
                "ekera",
                "--ekera-frequency-bound",
                "0",
                "--ekera-smoothness-multiplier",
                "1",
            ]
        )
    )
    assert cfg.t_values == (5, 7, 9, 11)
    assert cfg.kitaev_models == ("compiled",) and cfg.pauli == "X"
    assert cfg.cases == (1, 2, 3) and cfg.region == "all"
    assert cfg.postprocess_mode == "ekera"
    assert cfg.ekera_config == EkeraPostprocessingConfig(0, 1)
    cfg = config_from_args(
        parser.parse_args(["21", "--a", "11", "--bits-values", "6", "3", "6"])
    )
    assert cfg.t_values == (3, 6)
    help_text = parser.format_help()
    assert all(flag not in help_text for flag in ("--min-p", "--normalize-p0"))
    assert "--method" in help_text and "--trials" in help_text and "--seed" in help_text


def test_output_names_encode_reference_and_tolerance_and_use_new_prefix():
    parser = build_argument_parser()
    baseline = parser.parse_args(["21", "--a", "11"])
    alternate = parser.parse_args(
        ["21", "--a", "11", "--reference-c", "0.5", "--zero-slope-tolerance", "1e-8"]
    )
    first = output_paths(baseline, config_from_args(baseline))
    second = output_paths(alternate, config_from_args(alternate))
    assert all(path.name.startswith("average_loss_ratio_") for path in first)
    assert all(left != right for left, right in zip(first, second, strict=True))


def test_plot_uses_q_including_gaps_and_has_no_version_label(tmp_path, monkeypatch):
    from graphs.control_error.plotting import plt

    result = run_average_loss_ratio_sweep(replace(config(), t_values=(1, 4, 6)))
    captured = []
    monkeypatch.setattr(
        plt.Figure, "savefig", lambda figure, *args, **kwargs: captured.append(figure)
    )
    plot_average_loss_ratio(result, tmp_path / "plot.png", 0.5)
    figure = captured[0]
    assert "Model v" not in figure._suptitle.get_text()
    axis = figure.axes[0]
    values = axis.lines[0].get_ydata()
    assert math.isnan(values[0]) and math.isnan(values[1])
    assert values[2] == result.rows[2]["q"]
    assert "Q(t)" in axis.get_ylabel()
    assert list(axis.lines[-1].get_ydata()) == [0.5, 0.5]


@pytest.mark.parametrize("selection", [["--a", "11"], ["--base-mode", "all"]])
def test_cli_creates_plot_exact_ratios_and_auditable_data(tmp_path, selection):
    figure, data, by_base, sites, metadata = (
        tmp_path / name
        for name in ("plot.png", "data.csv", "bases.csv", "sites.csv", "meta.json")
    )
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "21",
            *selection,
            "--bits-values",
            "4",
            "6",
            "--reference-c",
            "0.5",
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
    assert meta["reference_c"] == 0.5
    assert meta["method"] == "exact" and meta["kitaev_models"] == ["compiled"]
    assert "(t+1)*Q(t)" in meta["slope_ratio_relation"]
    with data.open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    for row in rows:
        if row["q"]:
            assert float(row["q"]) == pytest.approx(
                float(row["standard_mean_loss_per_site"])
                / float(row["kitaev_mean_loss_per_site"])
            )
            assert float(row["slope_ratio"]) == pytest.approx(
                (int(row["num_phase_bits"]) + 1) * float(row["q"])
            )
    with by_base.open() as handle:
        assert len(list(csv.DictReader(handle))) == 2 * meta["base_count"]
    with sites.open() as handle:
        assert {row["algorithm"] for row in csv.DictReader(handle)} == {
            "standard",
            "kitaev",
        }
    assert "time_taken_seconds:" in completed.stdout
    assert "Common P0 normalization cancels" in completed.stdout
    assert "Q=" in completed.stdout


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_invalid_reference_rejected_before_computation(tmp_path, value):
    figure = tmp_path / "unused.png"
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "21",
            "--a",
            "11",
            f"--reference-c={value}",
            "--output",
            str(figure),
        ],
        text=True,
        capture_output=True,
    )
    assert completed.returncode == 2
    assert "--reference-c must be finite and positive" in completed.stderr
    assert not figure.exists()


def test_output_collisions_rejected_before_computation(tmp_path):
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
        text=True,
        capture_output=True,
    )
    assert completed.returncode == 2
    assert "paths must be different" in completed.stderr
    assert not output.exists()
