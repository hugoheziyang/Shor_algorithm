import json
from pathlib import Path

import numpy as np
import pytest

from graphs.measurement_error.plot_base_averaged_order_recovery_difference_heatmap_by_number import (
    build_argument_parser,
    build_number_sweep_inputs,
    load_numbers_file,
    number_heatmap_matrices,
    plot_number_order_recovery_heatmaps,
    simulate_number_sweep,
    validate_ekera_bound_for_sweep_inputs,
)
from shor_common.classical_post import EkeraPostprocessingConfig


def _write_json(path: Path, payload) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_numbers_file_requires_named_numbers_list_and_preserves_order(tmp_path):
    numbers_file = _write_json(
        Path(tmp_path) / "numbers.json",
        {"numbers": [21, 15, 33]},
    )

    assert load_numbers_file(numbers_file) == [21, 15, 33]

    bare_list = _write_json(Path(tmp_path) / "bare.json", [15, 21])
    with pytest.raises(ValueError, match='"numbers"'):
        load_numbers_file(bare_list)

    duplicate = _write_json(
        Path(tmp_path) / "duplicate.json",
        {"numbers": [15, 15]},
    )
    with pytest.raises(ValueError, match="duplicates"):
        load_numbers_file(duplicate)


def test_number_inputs_use_per_number_default_bits_or_common_override():
    per_number = build_number_sweep_inputs([15, 21])
    fixed = build_number_sweep_inputs([15, 21], fixed_num_phase_bits=13)

    assert [sweep_input.N for sweep_input in per_number] == [15, 21]
    assert [sweep_input.num_phase_bits for sweep_input in per_number] == [9, 11]
    assert [sweep_input.num_phase_bits for sweep_input in fixed] == [13, 13]
    assert [len(sweep_input.instances) for sweep_input in per_number] == [6, 10]


def test_random_inputs_do_not_enumerate_large_coprime_base_sets():
    sweep_inputs = build_number_sweep_inputs(
        [15, 541687],
        enumerate_all_bases=False,
    )

    assert all(not sweep_input.instances for sweep_input in sweep_inputs)
    assert [sweep_input.eligible_base_count for sweep_input in sweep_inputs] == [
        6,
        540214,
    ]
    results = simulate_number_sweep(
        sweep_inputs=sweep_inputs,
        probability_values=[0.1],
        rng=np.random.default_rng(321),
        base_mode="random",
        trials_per_base=2,
        trials_per_probability=3,
        postprocess_modes=["one_shot"],
        ekera_config=EkeraPostprocessingConfig(),
        standard_backend="eigenphase",
        analytic_window=20,
        kitaev_backend="eigenphase",
    )

    assert all(result.points[0].paired_trials == 3 for result in results)
    validate_ekera_bound_for_sweep_inputs(
        sweep_inputs,
        EkeraPostprocessingConfig(order_bit_bound=20),
    )


def test_parser_accepts_required_numbers_file_and_heatmap_options():
    args = build_argument_parser().parse_args(
        [
            "--numbers-file",
            "numbers.json",
            "--base-mode",
            "all",
            "--trials-per-base",
            "7",
            "--postprocess",
            "one_shot",
            "ekera",
            "--difference-color-max",
            "0.2",
        ]
    )

    assert args.numbers_file == Path("numbers.json")
    assert args.base_mode == "all"
    assert args.trials_per_base == 7
    assert args.postprocess == ["one_shot", "ekera"]
    assert args.difference_color_max == 0.2


def test_simulation_and_matrices_cover_every_number_probability_and_mode():
    sweep_inputs = build_number_sweep_inputs([15, 21])
    probabilities = [0.0, 0.1]
    results = simulate_number_sweep(
        sweep_inputs=sweep_inputs,
        probability_values=probabilities,
        rng=np.random.default_rng(123),
        base_mode="random",
        trials_per_base=2,
        trials_per_probability=5,
        postprocess_modes=["one_shot", "ekera"],
        ekera_config=EkeraPostprocessingConfig(
            frequency_search_bound=1,
            smoothness_multiplier=2,
        ),
        standard_backend="eigenphase",
        analytic_window=20,
        kitaev_backend="eigenphase",
    )

    assert [result.sweep_input.N for result in results] == [15, 21]
    assert all(len(result.points) == 4 for result in results)
    standard, kitaev, differences, standard_errors = number_heatmap_matrices(
        results=results,
        probability_values=probabilities,
        postprocess_mode="one_shot",
    )
    assert standard.shape == (2, 2)
    assert kitaev.shape == (2, 2)
    assert differences == pytest.approx(standard - kitaev)
    assert np.all(np.isfinite(standard_errors))


def test_plot_writes_three_panel_number_heatmap(tmp_path):
    sweep_inputs = build_number_sweep_inputs([15, 21])
    probabilities = [0.0, 0.1]
    results = simulate_number_sweep(
        sweep_inputs=sweep_inputs,
        probability_values=probabilities,
        rng=np.random.default_rng(456),
        base_mode="all",
        trials_per_base=2,
        trials_per_probability=5,
        postprocess_modes=["one_shot"],
        ekera_config=EkeraPostprocessingConfig(),
        standard_backend="eigenphase",
        analytic_window=20,
        kitaev_backend="eigenphase",
    )
    output_path = Path(tmp_path) / "number_heatmap.png"

    plot_number_order_recovery_heatmaps(
        output_path=output_path,
        results=results,
        probability_values=probabilities,
        postprocess_mode="one_shot",
        ekera_config=EkeraPostprocessingConfig(),
        base_mode="all",
        trials_per_base=2,
        trials_per_probability=5,
        fixed_num_phase_bits=None,
        difference_color_max=0.5,
    )

    assert output_path.exists()
