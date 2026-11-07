from pathlib import Path

import numpy as np
import pytest

from graphs.measurement_error.plot_base_averaged_order_recovery_difference_vs_error_probability import (
    ALL_BASES_MODE,
    RANDOM_BASES_MODE,
    BaseAveragedRecoveryPoint,
    BaseRecoveryCounts,
    build_argument_parser,
    build_coprime_base_instances,
    plot_base_averaged_order_recovery_difference,
    simulate_base_averaged_order_recovery,
)
from shor_common.classical_post import EkeraPostprocessingConfig


def test_fixed_n_instances_include_every_eligible_base_and_exact_order():
    instances = build_coprime_base_instances(15)

    assert [(instance.a, instance.true_order) for instance in instances] == [
        (2, 4),
        (4, 2),
        (7, 4),
        (8, 4),
        (11, 2),
        (13, 4),
    ]
    with pytest.raises(ValueError, match=r"N=13.*composite"):
        build_coprime_base_instances(13)


def test_fixed_n_instances_accept_even_composites_for_order_diagnostics():
    instances = build_coprime_base_instances(22)

    assert [instance.a for instance in instances] == [3, 5, 7, 9, 13, 15, 17, 19]
    assert all(instance.N == 22 for instance in instances)


def test_argument_parser_supports_both_base_estimators_and_postprocessors():
    args = build_argument_parser().parse_args(
        [
            "15",
            "--base-mode",
            "all",
            "--trials-per-base",
            "12",
            "--trials",
            "90",
            "--postprocess",
            "one_shot",
            "ekera",
            "--success-y-max",
            "0.8",
            "--difference-y-max",
            "0.2",
            "--difference-y-min",
            "-0.1",
        ]
    )

    assert args.N == 15
    assert args.base_mode == ALL_BASES_MODE
    assert args.trials_per_base == 12
    assert args.trials_per_probability == 90
    assert args.postprocess == ["one_shot", "ekera"]
    assert args.success_y_max == 0.8
    assert args.difference_y_max == 0.2
    assert args.difference_y_min == -0.1


def test_all_mode_uses_equal_trials_for_every_base():
    instances = build_coprime_base_instances(15)
    points = simulate_base_averaged_order_recovery(
        instances=instances,
        probability_values=[0.0],
        num_phase_bits=9,
        rng=np.random.default_rng(123),
        base_mode=ALL_BASES_MODE,
        trials_per_base=2,
    )

    [point] = points
    assert point.paired_trials == 2 * len(instances)
    assert all(count.paired_trials == 2 for count in point.base_counts)


def test_random_mode_samples_one_shared_base_per_paired_trial():
    instances = build_coprime_base_instances(15)
    points = simulate_base_averaged_order_recovery(
        instances=instances,
        probability_values=[0.0, 0.1],
        num_phase_bits=9,
        rng=np.random.default_rng(456),
        base_mode=RANDOM_BASES_MODE,
        trials_per_probability=17,
        postprocess_modes=["one_shot", "ekera"],
        ekera_config=EkeraPostprocessingConfig(
            frequency_search_bound=1,
            smoothness_multiplier=2,
        ),
    )

    assert len(points) == 4
    assert {point.postprocess_mode for point in points} == {"one_shot", "ekera"}
    assert all(point.paired_trials == 17 for point in points)
    assert all(
        sum(count.paired_trials for count in point.base_counts) == 17
        for point in points
    )


def test_paired_standard_error_matches_each_base_sampling_design():
    base_counts = (
        BaseRecoveryCounts(
            a=2,
            true_order=4,
            paired_trials=2,
            standard_successful_trials=1,
            kitaev_successful_trials=1,
            discordant_trials=2,
        ),
        BaseRecoveryCounts(
            a=4,
            true_order=2,
            paired_trials=2,
            standard_successful_trials=1,
            kitaev_successful_trials=1,
            discordant_trials=0,
        ),
    )
    common = dict(
        measurement_error_probability=0.1,
        postprocess_mode="one_shot",
        paired_trials=4,
        standard_successful_trials=2,
        kitaev_successful_trials=2,
        discordant_trials=2,
        base_counts=base_counts,
    )

    exhaustive = BaseAveragedRecoveryPoint(
        base_mode=ALL_BASES_MODE,
        **common,
    )
    random = BaseAveragedRecoveryPoint(
        base_mode=RANDOM_BASES_MODE,
        **common,
    )

    assert exhaustive.difference_standard_error == pytest.approx(0.5)
    assert random.difference_standard_error == pytest.approx(np.sqrt(1 / 6))


def test_plot_writes_two_panel_figure(tmp_path):
    counts = BaseRecoveryCounts(
        a=2,
        true_order=4,
        paired_trials=10,
        standard_successful_trials=7,
        kitaev_successful_trials=5,
        discordant_trials=4,
    )
    points = [
        BaseAveragedRecoveryPoint(
            measurement_error_probability=probability,
            postprocess_mode="one_shot",
            base_mode=ALL_BASES_MODE,
            paired_trials=10,
            standard_successful_trials=7,
            kitaev_successful_trials=5,
            discordant_trials=4,
            base_counts=(counts,),
        )
        for probability in (0.0, 0.1)
    ]
    output_path = Path(tmp_path) / "fixed_n_difference.png"

    plot_base_averaged_order_recovery_difference(
        output_path=output_path,
        points=points,
        probability_values=[0.0, 0.1],
        N=15,
        num_bases=1,
        num_phase_bits=9,
        postprocess_mode="one_shot",
        ekera_config=EkeraPostprocessingConfig(),
        base_mode=ALL_BASES_MODE,
        trials_per_base=10,
        trials_per_probability=10,
        success_y_max=0.8,
        difference_y_max=0.3,
        difference_y_min=-0.1,
    )

    assert output_path.exists()
