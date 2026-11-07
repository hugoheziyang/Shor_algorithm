from pathlib import Path

import numpy as np
import pytest

from graphs.measurement_error.plot_nearest_peak_decimal_distance_vs_error_probability import (
    build_fixed_instance,
)
from graphs.measurement_error.plot_order_recovery_success_difference_heatmap import (
    OrderRecoveryDifferenceCell,
    build_argument_parser,
    heatmap_matrices,
    normalize_postprocess_modes,
    output_filename_segment,
    plot_order_recovery_success_difference_heatmaps,
    simulate_order_recovery_difference_heatmap,
    validate_ekera_order_bit_bound_for_instances,
)
from shor_common.classical_post import EkeraPostprocessingConfig
from shor_standard.backends import ANALYTIC_STANDARD_BACKEND


def test_normalize_postprocess_modes_preserves_order_and_removes_duplicates():
    assert normalize_postprocess_modes(["ekera", "one_shot", "ekera"]) == (
        "ekera",
        "one_shot",
    )
    with pytest.raises(ValueError, match="one_shot, ekera"):
        normalize_postprocess_modes(["rescue"])


def test_difference_cell_probabilities_and_standard_error():
    cell = OrderRecoveryDifferenceCell(
        instance=build_fixed_instance(15, 2),
        measurement_error_probability=0.1,
        postprocess_mode="one_shot",
        standard_successful_trials=8,
        kitaev_successful_trials=5,
        trials_per_algorithm=10,
    )

    assert cell.standard_success_probability == 0.8
    assert cell.kitaev_success_probability == 0.5
    assert cell.simulated_difference == pytest.approx(0.3)
    assert cell.standard_error == pytest.approx(
        np.sqrt((0.8 * 0.2 / 10) + (0.5 * 0.5 / 10))
    )


def test_heatmap_matrices_preserve_probability_and_order_axes():
    low_order = build_fixed_instance(15, 2)
    high_order = build_fixed_instance(21, 2)
    instances = [high_order, low_order]
    probabilities = [0.0, 0.1]
    cells = []
    for probability in probabilities:
        for instance in instances:
            cells.append(
                OrderRecoveryDifferenceCell(
                    instance=instance,
                    measurement_error_probability=probability,
                    postprocess_mode="ekera",
                    standard_successful_trials=8,
                    kitaev_successful_trials=(
                        6 if instance.true_order == low_order.true_order else 4
                    ),
                    trials_per_algorithm=10,
                )
            )

    standard, kitaev, differences, standard_errors = heatmap_matrices(
        cells=cells,
        instances=instances,
        probability_values=probabilities,
        postprocess_mode="ekera",
    )

    assert standard.shape == (2, 2)
    assert standard[0] == pytest.approx([0.8, 0.8])
    assert kitaev[0] == pytest.approx([0.6, 0.4])
    assert differences[0] == pytest.approx([0.2, 0.4])
    assert np.all(standard_errors >= 0.0)


def test_argument_parser_accepts_both_postprocessors_and_ekera_parameters():
    args = build_argument_parser().parse_args(
        [
            "--postprocess",
            "one_shot",
            "ekera",
            "--ekera-frequency-bound",
            "4",
            "--ekera-smoothness-multiplier",
            "6",
            "--trials-per-cell",
            "200",
        ]
    )

    assert args.postprocess == ["one_shot", "ekera"]
    assert args.ekera_frequency_bound == 4
    assert args.ekera_smoothness_multiplier == 6
    assert args.trials_per_cell == 200


def test_explicit_ekera_bound_uses_true_order_instead_of_n():
    instance = build_fixed_instance(15, 2)

    validate_ekera_order_bit_bound_for_instances(
        [instance],
        EkeraPostprocessingConfig(order_bit_bound=3),
    )
    with pytest.raises(ValueError, match=r"2\*\*M > r"):
        validate_ekera_order_bit_bound_for_instances(
            [instance],
            EkeraPostprocessingConfig(order_bit_bound=2),
        )


def test_simulation_reuses_samples_for_both_postprocessors():
    instance = build_fixed_instance(15, 2)
    cells = simulate_order_recovery_difference_heatmap(
        instances=[instance],
        probability_values=[0.0, 0.1],
        num_phase_bits=8,
        trials_per_cell=3,
        rng=np.random.default_rng(123),
        postprocess_modes=["one_shot", "ekera"],
        ekera_config=EkeraPostprocessingConfig(
            frequency_search_bound=1,
            smoothness_multiplier=2,
        ),
        standard_backend=ANALYTIC_STANDARD_BACKEND,
        analytic_window=20,
    )

    assert len(cells) == 4
    assert {cell.postprocess_mode for cell in cells} == {"one_shot", "ekera"}
    assert {cell.measurement_error_probability for cell in cells} == {0.0, 0.1}
    assert all(cell.trials_per_algorithm == 3 for cell in cells)


def test_plot_writes_standard_kitaev_and_difference_panels(tmp_path):
    instance = build_fixed_instance(15, 2)
    probabilities = [0.0, 0.1]
    cells = [
        OrderRecoveryDifferenceCell(
            instance=instance,
            measurement_error_probability=probability,
            postprocess_mode="one_shot",
            standard_successful_trials=8,
            kitaev_successful_trials=6,
            trials_per_algorithm=10,
        )
        for probability in probabilities
    ]
    output_path = Path(tmp_path) / "order_recovery_difference.png"

    plot_order_recovery_success_difference_heatmaps(
        output_path=output_path,
        cells=cells,
        instances=[instance],
        probability_values=probabilities,
        postprocess_mode="one_shot",
        ekera_config=EkeraPostprocessingConfig(),
        num_phase_bits=8,
        trials_per_cell=10,
    )

    assert output_path.exists()


def test_output_filename_records_postprocessor_and_ekera_parameters():
    segment = output_filename_segment(
        instances_file=Path("instances.json"),
        standard_backend=ANALYTIC_STANDARD_BACKEND,
        kitaev_backend="eigenphase",
        num_phase_bits=29,
        probability_values=[0.0, 0.05, 0.1],
        trials_per_cell=100,
        postprocess_mode="ekera",
        ekera_config=EkeraPostprocessingConfig(
            frequency_search_bound=4,
            smoothness_multiplier=6,
        ),
    )

    assert "post_ekera_B4_c6" in segment
    assert "trials100" in segment
