import json
from pathlib import Path
import sys

import numpy as np
import pytest

from graphs.measurement_error import (
    plot_base_averaged_order_recovery_vs_work_bits_or_number as plotting_module,
)
from graphs.measurement_error.plot_base_averaged_order_recovery_difference_heatmap_by_number import (
    build_number_sweep_inputs,
    simulate_number_sweep,
)
from graphs.measurement_error.plot_base_averaged_order_recovery_vs_work_bits_or_number import (
    NUMBER_AXIS,
    WORK_BITS_AXIS,
    aggregated_curve_points,
    build_argument_parser,
    maximum_recovery_curve_arrays,
    plot_recovery_vs_work_bits_or_number,
    recovery_curve_arrays,
    validate_and_sort_sweep_inputs,
    work_bits_for_input,
    write_data_summary,
)
from shor_common.classical_post import EkeraPostprocessingConfig


def test_L_axis_requires_one_number_per_distinct_work_size_and_sorts():
    inputs = build_number_sweep_inputs([35, 15, 21])

    ordered = validate_and_sort_sweep_inputs(inputs, WORK_BITS_AXIS)

    assert [sweep_input.N for sweep_input in ordered] == [15, 21, 35]
    assert [work_bits_for_input(sweep_input) for sweep_input in ordered] == [4, 5, 6]

    duplicate_L = build_number_sweep_inputs([21, 25])
    with pytest.raises(ValueError, match=r"L=5"):
        validate_and_sort_sweep_inputs(duplicate_L, WORK_BITS_AXIS)


def test_N_axis_requires_common_work_size_and_sorts():
    inputs = build_number_sweep_inputs([77, 65, 69])

    ordered = validate_and_sort_sweep_inputs(inputs, NUMBER_AXIS)

    assert [sweep_input.N for sweep_input in ordered] == [65, 69, 77]
    assert {work_bits_for_input(sweep_input) for sweep_input in ordered} == {7}

    mixed_L = build_number_sweep_inputs([21, 35])
    with pytest.raises(ValueError, match="same L"):
        validate_and_sort_sweep_inputs(mixed_L, NUMBER_AXIS)


def test_argument_parser_accepts_both_axis_and_sampling_options():
    args = build_argument_parser().parse_args(
        [
            "--numbers-file",
            "numbers.json",
            "--x-axis",
            "L",
            "--p",
            "0.05",
            "--base-mode",
            "random",
            "--trials",
            "250",
            "--postprocess",
            "one_shot",
            "ekera",
            "--maximize-over-p",
            "--average-n-within-L",
            "--min-p",
            "0",
            "--max-p",
            "0.2",
            "--num-points",
            "5",
        ]
    )

    assert args.x_axis == WORK_BITS_AXIS
    assert args.p == 0.05
    assert args.trials_per_probability == 250
    assert args.postprocess == ["one_shot", "ekera"]
    assert args.maximize_over_p
    assert args.average_n_within_L
    assert args.min_p == 0.0
    assert args.max_p == 0.2
    assert args.num_points == 5


@pytest.mark.parametrize(
    "config_name",
    ["order_recovery_numbers_five_per_work_bits_example.json", "测" * 70 + ".json"],
)
def test_main_saves_long_default_names_with_overlay_and_axis_limits(
    tmp_path, monkeypatch, config_name
):
    numbers_file = tmp_path / config_name
    numbers_file.write_text(json.dumps({"numbers": [33, 35]}))
    script = tmp_path / "plot_base_averaged_order_recovery_vs_work_bits_or_number.py"
    monkeypatch.setattr(plotting_module, "__file__", str(script))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script), "--numbers-file", str(numbers_file),
            "--x-axis", "L", "--average-n-within-L",
            "--maximize-over-p", "--min-p", "0", "--max-p", "0.1",
            "--num-points", "21", "--base-mode", "random", "--trials", "2",
            "--standard-backend", "eigenphase", "--kitaev-backend", "eigenphase",
            "--postprocess", "ekera", "--ekera-frequency-bound", "0",
            "--ekera-smoothness-multiplier", "1", "--show-individual-n",
            "--difference-y-min", "-0.01", "--difference-y-max", "0.03",
            "--seed", "123",
        ],
    )
    render = plotting_module.plot_recovery_vs_work_bits_or_number

    def render_after_summary(**kwargs):
        [summary] = (tmp_path / "data").glob("*.txt")
        assert "Per-N probability data:" in summary.read_text()
        render(**kwargs)

    monkeypatch.setattr(
        plotting_module, "plot_recovery_vs_work_bits_or_number", render_after_summary
    )
    plotting_module.main()

    [figure] = (tmp_path / "figures").glob("*.png")
    [summary] = (tmp_path / "data").glob("*.txt")
    assert figure.stem == summary.stem
    for path in (figure, summary):
        assert len(path.name.encode("utf-8")) <= 244
        assert path.stat().st_size > 0


def test_curve_arrays_and_plot_cover_both_algorithms(tmp_path):
    sweep_inputs = validate_and_sort_sweep_inputs(
        build_number_sweep_inputs([15, 21, 35]),
        WORK_BITS_AXIS,
    )
    results = simulate_number_sweep(
        sweep_inputs=sweep_inputs,
        probability_values=[0.1],
        rng=np.random.default_rng(123),
        base_mode="random",
        trials_per_base=2,
        trials_per_probability=8,
        postprocess_modes=["one_shot", "ekera"],
        ekera_config=EkeraPostprocessingConfig(
            frequency_search_bound=1,
            smoothness_multiplier=2,
        ),
        standard_backend="eigenphase",
        analytic_window=20,
        kitaev_backend="eigenphase",
    )

    x_values, standard, kitaev, standard_errors, ordered = recovery_curve_arrays(
        results=results,
        postprocess_mode="one_shot",
        x_axis=WORK_BITS_AXIS,
    )
    assert x_values.tolist() == [4.0, 5.0, 6.0]
    assert standard.shape == kitaev.shape == standard_errors.shape == (3,)
    assert np.all(np.isfinite(standard_errors))
    assert [result.sweep_input.N for result in ordered] == [15, 21, 35]

    output_path = Path(tmp_path) / "recovery_vs_L.png"
    plot_recovery_vs_work_bits_or_number(
        output_path=output_path,
        results=results,
        postprocess_mode="one_shot",
        ekera_config=EkeraPostprocessingConfig(),
        x_axis=WORK_BITS_AXIS,
        measurement_error_probability=0.1,
        base_mode="random",
        trials_per_base=2,
        trials_per_probability=8,
        fixed_num_phase_bits=None,
        success_y_max=0.9,
        difference_y_min=-0.2,
        difference_y_max=0.3,
    )

    assert output_path.exists()


def test_peak_mode_selects_maximum_difference_and_records_full_grid(tmp_path):
    probabilities = [0.0, 0.1, 0.2]
    sweep_inputs = build_number_sweep_inputs(
        [15, 21],
        enumerate_all_bases=False,
    )
    results = simulate_number_sweep(
        sweep_inputs=sweep_inputs,
        probability_values=probabilities,
        rng=np.random.default_rng(987),
        base_mode="random",
        trials_per_base=2,
        trials_per_probability=12,
        postprocess_modes=["one_shot"],
        ekera_config=EkeraPostprocessingConfig(),
        standard_backend="eigenphase",
        analytic_window=20,
        kitaev_backend="eigenphase",
    )

    (
        x_values,
        standard,
        kitaev,
        standard_errors,
        selected_probabilities,
        ordered,
        selected_points,
    ) = maximum_recovery_curve_arrays(
        results=results,
        postprocess_mode="one_shot",
        x_axis=WORK_BITS_AXIS,
        probability_values=probabilities,
    )

    assert x_values.tolist() == [4.0, 5.0]
    assert np.allclose(standard - kitaev, [point.difference for point in selected_points])
    assert np.all(np.isfinite(standard_errors))
    assert set(selected_probabilities).issubset(probabilities)
    for result, point in zip(ordered, selected_points, strict=True):
        assert point.difference == max(
            candidate.difference
            for candidate in result.points
            if candidate.postprocess_mode == "one_shot"
        )

    figure_path = Path(tmp_path) / "peak_vs_L.png"
    summary_path = Path(tmp_path) / "peak_vs_L.txt"
    plot_recovery_vs_work_bits_or_number(
        output_path=figure_path,
        results=results,
        postprocess_mode="one_shot",
        ekera_config=EkeraPostprocessingConfig(),
        x_axis=WORK_BITS_AXIS,
        measurement_error_probability=0.1,
        base_mode="random",
        trials_per_base=2,
        trials_per_probability=12,
        fixed_num_phase_bits=None,
        maximize_over_p=True,
        probability_values=probabilities,
    )
    write_data_summary(
        output_path=summary_path,
        results=results,
        numbers_file=Path("numbers.json"),
        postprocess_mode="one_shot",
        ekera_config=EkeraPostprocessingConfig(),
        x_axis=WORK_BITS_AXIS,
        measurement_error_probability=0.1,
        base_mode="random",
        trials_per_base=2,
        trials_per_probability=12,
        fixed_num_phase_bits=None,
        standard_backend="eigenphase",
        kitaev_backend="eigenphase",
        seed=987,
        maximize_over_p=True,
        probability_values=probabilities,
    )

    assert figure_path.exists()
    summary = summary_path.read_text(encoding="utf-8")
    assert "Per-N probability data:" in summary
    assert "selected p" in summary


def test_average_n_within_L_uses_equal_number_weights_before_peak_selection():
    probabilities = [0.0, 0.1]
    sweep_inputs = build_number_sweep_inputs(
        [33, 35, 133, 143],
        enumerate_all_bases=False,
    )
    validate_and_sort_sweep_inputs(
        sweep_inputs,
        WORK_BITS_AXIS,
        average_n_within_L=True,
    )
    with pytest.raises(ValueError, match="requires --x-axis L"):
        validate_and_sort_sweep_inputs(
            sweep_inputs,
            NUMBER_AXIS,
            average_n_within_L=True,
        )
    results = simulate_number_sweep(
        sweep_inputs=sweep_inputs,
        probability_values=probabilities,
        rng=np.random.default_rng(246),
        base_mode="random",
        trials_per_base=2,
        trials_per_probability=20,
        postprocess_modes=["one_shot"],
        ekera_config=EkeraPostprocessingConfig(),
        standard_backend="eigenphase",
        analytic_window=20,
        kitaev_backend="eigenphase",
    )

    curve_points = aggregated_curve_points(
        results=results,
        postprocess_mode="one_shot",
        x_axis=WORK_BITS_AXIS,
        probability_values=probabilities,
        maximize_over_p=True,
        average_n_within_L=True,
    )

    assert [point.x_value for point in curve_points] == [6.0, 8.0]
    assert all(len(point.results) == 2 for point in curve_points)
    for curve_point in curve_points:
        assert curve_point.difference == pytest.approx(
            np.mean([point.difference for point in curve_point.source_points])
        )
        group_results = curve_point.results
        means_by_p = []
        for probability in probabilities:
            means_by_p.append(
                np.mean(
                    [
                        next(
                            point.difference
                            for point in result.points
                            if point.measurement_error_probability == probability
                            and point.postprocess_mode == "one_shot"
                        )
                        for result in group_results
                    ]
                )
            )
        assert curve_point.difference == pytest.approx(max(means_by_p))
