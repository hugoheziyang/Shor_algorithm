from pathlib import Path

import numpy as np
import pytest

from graphs.measurement_error.plot_cf_membership_difference_heatmap import (
    CFMembershipDifferenceCell,
    SafeTailPropagationEstimate,
    analytic_baseline_bit_count,
    analytic_inside_probabilities,
    analytic_membership_difference,
    build_argument_parser,
    build_probability_values,
    coordinate_edges,
    heatmap_matrices,
    output_filename_segment,
    plot_membership_difference_heatmaps,
    safe_tail_bit_count,
    simulate_membership_difference_heatmap,
    simulate_safe_tail_propagation,
)
from graphs.measurement_error.plot_nearest_peak_decimal_distance_vs_error_probability import (
    build_fixed_instance,
)
from shor_standard.backends import ANALYTIC_STANDARD_BACKEND


def test_build_probability_values_includes_both_endpoints():
    assert build_probability_values(0.0, 0.1, 3) == pytest.approx([0.0, 0.05, 0.1])
    assert build_probability_values(0.001, 0.1, 3, log_p_grid=True) == pytest.approx(
        [0.001, 0.01, 0.1]
    )


def test_log_probability_grid_rejects_zero_lower_bound():
    with pytest.raises(ValueError, match="min-p > 0"):
        build_probability_values(0.0, 0.1, 3, log_p_grid=True)


def test_analytic_model_uses_shared_baseline_and_kitaev_safe_tail_term():
    assert analytic_baseline_bit_count(4) == 2
    assert analytic_baseline_bit_count(6) == 6
    assert safe_tail_bit_count(num_phase_bits=8, true_order=4) == 4

    standard_inside, kitaev_inside = analytic_inside_probabilities(
        true_order=4,
        measurement_error_probability=0.1,
        num_phase_bits=8,
        safe_tail_probability=0.25,
    )
    assert standard_inside == pytest.approx(np.exp(-0.2))
    assert kitaev_inside == pytest.approx(np.exp(-0.3))
    assert analytic_membership_difference(
        true_order=4,
        measurement_error_probability=0.1,
        num_phase_bits=8,
        safe_tail_probability=0.25,
    ) == pytest.approx(np.exp(-0.2) - np.exp(-0.3))


def test_analytic_difference_vanishes_without_safe_tail_propagation():
    assert (
        analytic_membership_difference(
            true_order=6,
            measurement_error_probability=0.1,
            num_phase_bits=10,
            safe_tail_probability=0.0,
        )
        == 0.0
    )
    assert (
        analytic_membership_difference(
            true_order=6,
            measurement_error_probability=0.0,
            num_phase_bits=10,
            safe_tail_probability=0.75,
        )
        == 0.0
    )


def test_membership_difference_cell_probability_and_standard_error():
    cell = CFMembershipDifferenceCell(
        instance=build_fixed_instance(15, 2),
        measurement_error_probability=0.1,
        standard_inside_trials=8,
        kitaev_inside_trials=5,
        trials_per_algorithm=10,
    )

    assert cell.standard_inside_probability == 0.8
    assert cell.kitaev_inside_probability == 0.5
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
                CFMembershipDifferenceCell(
                    instance=instance,
                    measurement_error_probability=probability,
                    standard_inside_trials=8,
                    kitaev_inside_trials=(
                        6 if instance.true_order == low_order.true_order else 4
                    ),
                    trials_per_algorithm=10,
                )
            )

    safe_tail_estimates = [
        SafeTailPropagationEstimate(
            instance=low_order,
            outside_trials=5,
            trials=10,
        ),
        SafeTailPropagationEstimate(
            instance=high_order,
            outside_trials=2,
            trials=10,
        ),
    ]
    simulated, analytic, residual, standard_errors = heatmap_matrices(
        cells=cells,
        instances=instances,
        probability_values=probabilities,
        safe_tail_estimates=safe_tail_estimates,
        num_phase_bits=8,
    )

    assert simulated.shape == (2, 2)
    assert simulated[0] == pytest.approx([0.2, 0.4])
    assert analytic[0] == pytest.approx([0.0, 0.0])
    assert residual == pytest.approx(simulated - analytic)
    assert np.all(standard_errors >= 0.0)


def test_coordinate_edges_use_numeric_spacing_and_bounds():
    assert coordinate_edges([2, 4, 10]) == pytest.approx([1, 3, 7, 13])
    assert coordinate_edges(
        [0.0, 0.1], lower_bound=0.0, upper_bound=1.0
    ) == pytest.approx([0.0, 0.05, 0.15])
    assert coordinate_edges([1, 4, 16], logarithmic=True) == pytest.approx(
        [0.5, 2.0, 8.0, 32.0]
    )


def test_argument_parser_accepts_heatmap_grid_options():
    args = build_argument_parser().parse_args(
        [
            "--min-p",
            "0.001",
            "--max-p",
            "0.1",
            "--num-points",
            "21",
            "--log-p-grid",
            "--trials-per-cell",
            "200",
            "--rho-trials-per-order",
            "300",
            "--log-r",
        ]
    )

    assert args.min_p == 0.001
    assert args.max_p == 0.1
    assert args.num_points == 21
    assert args.log_p_grid
    assert args.trials_per_cell == 200
    assert args.safe_tail_trials_per_order == 300
    assert args.log_r


def test_simulate_membership_difference_heatmap_runs_both_algorithms():
    instance = build_fixed_instance(15, 2)
    cells = simulate_membership_difference_heatmap(
        instances=[instance],
        probability_values=[0.0, 0.1],
        num_phase_bits=8,
        trials_per_cell=3,
        rng=np.random.default_rng(123),
        standard_backend=ANALYTIC_STANDARD_BACKEND,
        analytic_window=20,
    )

    assert len(cells) == 2
    assert {cell.measurement_error_probability for cell in cells} == {0.0, 0.1}
    assert all(cell.trials_per_algorithm == 3 for cell in cells)


def test_simulate_safe_tail_propagation_uses_one_auxiliary_run_per_order():
    instance = build_fixed_instance(15, 2)
    estimates = simulate_safe_tail_propagation(
        instances=[instance],
        num_phase_bits=8,
        trials_per_order=5,
        rng=np.random.default_rng(321),
    )

    assert len(estimates) == 1
    assert estimates[0].instance == instance
    assert estimates[0].trials == 5
    assert 0 <= estimates[0].outside_trials <= 5
    assert 0.0 <= estimates[0].probability <= 1.0


def test_plot_membership_difference_heatmaps_writes_file(tmp_path):
    instance = build_fixed_instance(15, 2)
    probabilities = [0.0, 0.1]
    cells = [
        CFMembershipDifferenceCell(
            instance=instance,
            measurement_error_probability=probability,
            standard_inside_trials=8,
            kitaev_inside_trials=6,
            trials_per_algorithm=10,
        )
        for probability in probabilities
    ]
    output_path = Path(tmp_path) / "membership_difference_heatmap.png"

    plot_membership_difference_heatmaps(
        output_path=output_path,
        cells=cells,
        instances=[instance],
        probability_values=probabilities,
        num_phase_bits=8,
        trials_per_cell=10,
        safe_tail_estimates=[
            SafeTailPropagationEstimate(
                instance=instance,
                outside_trials=4,
                trials=10,
            )
        ],
    )

    assert output_path.exists()


def test_output_filename_segment_records_grid_and_model():
    segment = output_filename_segment(
        instances_file=Path("instances.json"),
        standard_backend=ANALYTIC_STANDARD_BACKEND,
        num_phase_bits=29,
        probability_values=[0.0, 0.05, 0.1],
        trials_per_cell=100,
        safe_tail_trials_per_order=1000,
        log_r=True,
    )

    assert "p_0e0_1em1_n3" in segment
    assert "trials100" in segment
    assert "safe_tail_rho_trials1000" in segment
    assert segment.endswith("_logr")
