"""Periodic smoothing, statistical propagation, and unchanged raw data exports."""

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from graphs.control_error.distribution_plotting import plot_phase_distribution
from graphs.control_error.distribution_axes import PhaseAxisView
from graphs.control_error.distribution_smoothing import (
    circular_gaussian_kernel,
    smooth_phase_masses,
    smoothed_mass_estimate,
)
from graphs.control_error.phase_distribution import (
    PhaseDistributionConfig,
    run_phase_distribution,
)
from graphs.control_error.plot_phase_estimation_distribution import (
    build_argument_parser,
    config_from_args,
    output_paths,
    save_distribution_csv,
)
from graphs.control_error.plotting import COLORS, plt


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "graphs/control_error/plot_phase_estimation_distribution.py"


@pytest.mark.parametrize("bins", [1, 2, 13, 64])
@pytest.mark.parametrize("sigma", [0.05, 0.8, 2.0, 20.0])
def test_kernel_matches_periodic_images_of_an_integer_gaussian(bins, sigma):
    offsets = np.arange(-math.ceil(10 * sigma), math.ceil(10 * sigma) + 1)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    expected = np.bincount(offsets % bins, weights=weights, minlength=bins)
    expected /= expected.sum()
    actual = circular_gaussian_kernel(bins, sigma)
    np.testing.assert_allclose(actual, expected, atol=3e-15, rtol=3e-13)
    assert actual.sum() == pytest.approx(1)
    assert np.all(actual >= 0)


def test_smoothing_wraps_phase_boundary_preserves_mass_and_signed_linearity():
    impulse = np.zeros(31)
    impulse[0] = 1
    actual = smooth_phase_masses(impulse, 2)
    assert actual[1] == pytest.approx(actual[-1])
    assert actual[-1] > 0.1 and actual[0] == actual.max()
    shifted = smooth_phase_masses(np.roll(impulse, 7), 2)
    np.testing.assert_allclose(shifted, np.roll(actual, 7), atol=1e-15)
    other = np.roll(impulse, 13)
    delta = smooth_phase_masses(impulse - other, 2)
    np.testing.assert_allclose(
        delta, actual - smooth_phase_masses(other, 2), atol=1e-15
    )
    assert delta.min() < 0 and delta.max() > 0
    assert actual.sum() == pytest.approx(1) and abs(delta.sum()) < 1e-15
    np.testing.assert_array_equal(impulse, np.eye(1, 31)[0])


def test_extreme_widths_and_single_bin_remain_finite():
    values = np.array([0.1, 0.2, 0.3, 0.4])
    np.testing.assert_allclose(smooth_phase_masses(values, 1e-300), values, atol=1e-15)
    np.testing.assert_allclose(
        smooth_phase_masses(values, 1e300), np.full(4, 0.25), atol=1e-15
    )
    np.testing.assert_array_equal(smooth_phase_masses([1.0], 2), [1.0])


def test_smoothed_variance_matches_individual_kernel_weighted_observations():
    counts = np.array([4, 0, 2, 3, 1])
    kernel = circular_gaussian_kernel(5, 0.8)
    observations = np.array(
        [np.roll(kernel, outcome) for outcome in np.repeat(np.arange(5), counts)]
    )
    mean, variance, low, high = smoothed_mass_estimate(counts, int(counts.sum()), 0.8)
    np.testing.assert_allclose(mean, observations.mean(axis=0), atol=1e-15)
    np.testing.assert_allclose(
        variance, observations.var(axis=0, ddof=1) / len(observations), atol=1e-15
    )
    assert np.all(low <= mean) and np.all(high >= mean)


@pytest.mark.parametrize("style", ["raw", "smooth", "both"])
@pytest.mark.parametrize("phase_window", [(0.1, 0.5), (-0.05, 1.05)])
def test_display_modes_preserve_raw_data_colors_and_difference(
    tmp_path, monkeypatch, style, phase_window
):
    result = run_phase_distribution(
        PhaseDistributionConfig(21, 11, 5, trials=500, seed=89, bins=13)
    )
    raw = tmp_path / "before.csv"
    save_distribution_csv(raw, result)
    counts = {key: value.copy() for key, value in result.counts.items()}
    reference = result.reference.copy()
    captured = []
    monkeypatch.setattr(
        plt.Figure, "savefig", lambda fig, *args, **kwargs: captured.append(fig)
    )
    plot_phase_distribution(
        result,
        0.01,
        tmp_path / "plot.png",
        phase_window=phase_window,
        confidence_bands=True,
        distribution_style=style,
        smooth_sigma_bins=1.7,
    )
    figure = captured[0]
    for index, pauli in enumerate(("X", "Z")):
        main, difference = figure.axes[index * 2 : index * 2 + 2]
        assert len(main.patches) == (0 if style == "smooth" else 3)
        assert main.get_xlim() == pytest.approx(phase_window)
        if style != "raw":
            lines = {line.get_label(): line for line in main.lines}
            suffix = " (smoothed)" if style == "both" else ""
            standard, kitaev = (
                lines["Standard" + suffix],
                lines["Compiled Kitaev" + suffix],
            )
            assert standard.get_color() == COLORS["standard"]
            assert kitaev.get_color() == COLORS["kitaev"]
            delta = next(
                line
                for line in difference.lines
                if line.get_label().endswith("(smoothed)")
            )
            np.testing.assert_allclose(
                delta.get_ydata(), standard.get_ydata() - kitaev.get_ydata(), atol=1e-15
            )
            np.testing.assert_allclose(
                standard.get_ydata()[1:-1],
                np.tile(
                    smooth_phase_masses(
                        result.counts[pauli, 0.01, "standard"] / 500, 1.7
                    ),
                    math.ceil(phase_window[1]) - math.floor(phase_window[0]),
                ),
                atol=1e-15,
            )
    after = tmp_path / "after.csv"
    save_distribution_csv(after, result)
    assert raw.read_bytes() == after.read_bytes()
    for key in counts:
        np.testing.assert_array_equal(result.counts[key], counts[key])
    np.testing.assert_array_equal(result.reference, reference)


def test_plot_names_encode_style_and_width_and_default_raw_is_compatible():
    parser = build_argument_parser()
    prefix = ["21", "--a", "11"]
    default = parser.parse_args(prefix)
    raw = parser.parse_args(prefix + ["--distribution-style", "raw"])
    smooth = parser.parse_args(
        prefix + ["--distribution-style", "smooth", "--smooth-sigma-bins", "3"]
    )
    both = parser.parse_args(prefix + ["--distribution-style", "both"])
    configs = [config_from_args(args) for args in (default, raw, smooth, both)]
    assert all(config == configs[0] for config in configs)
    paths = [
        output_paths(args, config, 91)
        for args, config in zip((default, raw, smooth, both), configs, strict=True)
    ]
    assert paths[0] == paths[1]
    assert paths[0] != paths[2] != paths[3]
    assert "_smooth_s3p0" in paths[2][1].name
    assert (
        parser.parse_args(
            prefix + ["--distribution-style", "smoothed"]
        ).distribution_style
        == "smooth"
    )
    assert (
        parser.parse_args(prefix + ["--distribution-style", "stems"]).distribution_style
        == "raw"
    )
    shifted = parser.parse_args(prefix + ["--phase-window", "-0.05", "1.05"])
    shifted_paths = output_paths(shifted, config_from_args(shifted), 91)
    assert shifted_paths != paths[0]
    assert "_windowm0p05-1p05" in shifted_paths[1].name


def test_periodic_axis_places_zero_inside_and_repeats_original_outcomes():
    edges = np.arange(9) / 8
    centers = np.arange(8) / 8
    view = PhaseAxisView(edges, centers, (-0.05, 1.05))
    values = np.array([0.5, 0.2, 0.1, 0.05, 0.05, 0.04, 0.03, 0.03])
    repeated = view.repeat(values)
    zero_bin = np.flatnonzero(view.edges[:-1] == 0)[0]
    assert 0 < zero_bin < len(repeated) - 1
    assert repeated[zero_bin] == values[0]
    assert repeated[zero_bin - 1] == values[-1]
    assert repeated[zero_bin + 1] == values[1]
    assert view.edges[0] == -1 and view.edges[-1] == 2
    assert len(view.edges) == len(repeated) + 1
    wrapped = view.wrap(values)
    assert wrapped[np.flatnonzero(view.smooth_x == -0.125)[0]] == values[-1]
    assert wrapped[np.flatnonzero(view.smooth_x == 0)[0]] == values[0]
    np.testing.assert_array_equal(values, [0.5, 0.2, 0.1, 0.05, 0.05, 0.04, 0.03, 0.03])


@pytest.mark.parametrize("sigma", [0, -1, float("nan"), float("inf")])
def test_invalid_width_rejected_before_sampling_or_writing(tmp_path, sigma):
    output = tmp_path / "unused.png"
    done = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "21",
            "--a",
            "11",
            "--smooth-sigma-bins",
            str(sigma),
            "--output",
            str(output),
        ],
        text=True,
        capture_output=True,
    )
    assert done.returncode == 2 and "finite and positive" in done.stderr
    assert not output.exists()


def test_cli_smoothed_and_raw_runs_export_identical_seeded_csv(tmp_path):
    for style in ("raw", "both", "smooth"):
        done = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "21",
                "--a",
                "11",
                "--bits",
                "5",
                "--trials",
                "500",
                "--seed",
                "27",
                "--bins",
                "13",
                "--pauli",
                "X",
                "Z",
                "--distribution-style",
                style,
                "--smooth-sigma-bins",
                "2.5",
                "--confidence-bands",
                "--phase-window",
                "-0.05",
                "1.05",
                "--output",
                str(tmp_path / (style + ".png")),
                "--data-output",
                str(tmp_path / (style + ".csv")),
            ],
            cwd=tmp_path,
            text=True,
            capture_output=True,
            check=True,
        )
        assert (tmp_path / (style + ".png")).read_bytes().startswith(b"\x89PNG")
        meta = json.loads((tmp_path / (style + ".json")).read_text())
        assert meta["distribution_style"] == style
        assert meta["phase_window"] == [-0.05, 1.05]
        assert meta["smooth_sigma_bins"] == (None if style == "raw" else 2.5)
        assert "time_taken_seconds:" in done.stdout
    assert (
        (tmp_path / "raw.csv").read_bytes()
        == (tmp_path / "both.csv").read_bytes()
        == (tmp_path / "smooth.csv").read_bytes()
    )


def test_smoothed_confidence_bands_require_two_trials(tmp_path):
    output = tmp_path / "unused.png"
    done = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "21",
            "--a",
            "11",
            "--trials",
            "1",
            "--distribution-style",
            "smooth",
            "--confidence-bands",
            "--output",
            str(output),
        ],
        text=True,
        capture_output=True,
    )
    assert done.returncode == 2 and "at least two trials" in done.stderr
    assert not output.exists()
