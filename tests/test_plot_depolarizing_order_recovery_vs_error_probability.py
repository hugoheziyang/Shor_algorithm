import numpy as np
import pytest

import graphs.depolarizing_error.plot_order_recovery_success_vs_error_probability as module
from graphs.depolarizing_error.plot_hamming_distance_vs_error_probability import (
    BLOCK_DEPOLARIZING_MODEL,
)
from graphs.depolarizing_error.plot_order_recovery_success_vs_error_probability import (
    build_argument_parser,
    clone_random_generator,
    estimate_order_recovery_probability,
    normalize_depolarizing_pauli_selections,
    normalize_extra_work_qubit_selections,
    normalize_padding_phase_selections,
    order_recovery_curve_color,
    simulate_order_recovery_sweep,
    wrap_plot_description_rows,
)
from graphs.depolarizing_error.plot_order_recovery_success_vs_order import (
    KITAEV_ALGORITHM,
    OrderRecoveryInstance,
)
from shor_common.modular_unitaries import MODULAR_BLOCKS_WORK_UNITARY_EXTENSION
from shor_common.classical_post import EkeraPostprocessingConfig


def test_fixed_instance_parser_defaults_to_uniform_random_paulis_and_zero_padding():
    args = build_argument_parser().parse_args(["21", "--a", "11"])

    assert args.algorithm == ["kitaev", "standard"]
    assert args.depolarizing_pauli == ["random"]
    assert args.padding_phase_radians == ["0"]
    assert args.random_padding_phase_samples == 10
    assert args.bits is None
    assert args.extra_work_qubits is None
    assert args.work_unitary_extension == "identity"
    assert args.depolarizing_work_qubits == "all"
    assert args.postprocess == ["one_shot"]
    assert args.ekera_frequency_bound == 10
    assert args.ekera_smoothness_multiplier == 10.0


def test_parser_accepts_extended_modular_block_register():
    args = build_argument_parser().parse_args(
        [
            "21",
            "--a",
            "11",
            "--extra-work-qubits",
            "2",
            "--work-unitary-extension",
            MODULAR_BLOCKS_WORK_UNITARY_EXTENSION,
        ]
    )

    assert args.extra_work_qubits == [2]
    assert args.work_unitary_extension == MODULAR_BLOCKS_WORK_UNITARY_EXTENSION


def test_parser_accepts_multiple_extra_work_qubit_curves():
    args = build_argument_parser().parse_args(
        ["21", "--a", "11", "--extra-work-qubits", "0", "1", "2"]
    )

    assert args.extra_work_qubits == [0, 1, 2]
    assert normalize_extra_work_qubit_selections(args.extra_work_qubits) == [
        0,
        1,
        2,
    ]


def test_extra_work_qubit_curves_must_be_distinct_and_nonnegative():
    with pytest.raises(ValueError, match="distinct"):
        normalize_extra_work_qubit_selections([1, 1])
    with pytest.raises(ValueError, match=">= 0"):
        normalize_extra_work_qubit_selections([0, -1])


def test_random_generator_clone_replays_without_advancing_source():
    source = np.random.default_rng(123)
    first_clone = clone_random_generator(source)
    second_clone = clone_random_generator(source)

    np.testing.assert_array_equal(
        first_clone.integers(0, 100, size=20),
        second_clone.integers(0, 100, size=20),
    )
    np.testing.assert_array_equal(
        source.integers(0, 100, size=20),
        np.random.default_rng(123).integers(0, 100, size=20),
    )


def test_single_algorithm_uses_distinct_colors_for_extra_qubit_curves():
    colors = [
        order_recovery_curve_color(
            algorithm=KITAEV_ALGORITHM,
            num_algorithms=1,
            extra_work_qubit_index=index,
            num_extra_work_qubit_selections=3,
        )
        for index in range(3)
    ]

    assert len(set(colors)) == 3


def test_two_algorithms_keep_algorithm_color_across_extra_qubit_curves():
    colors = [
        order_recovery_curve_color(
            algorithm=KITAEV_ALGORITHM,
            num_algorithms=2,
            extra_work_qubit_index=index,
            num_extra_work_qubit_selections=3,
        )
        for index in range(3)
    ]

    assert len(set(colors)) == 1


def test_plot_description_wraps_long_rows_without_losing_text():
    logical_rows = [
        "trials per fixed phase or random phase draw = 1000",
        "padding phases = " + ", ".join(f"theta={index}" for index in range(12)),
    ]

    wrapped_rows = wrap_plot_description_rows(logical_rows, width=48)

    assert len(wrapped_rows) > len(logical_rows)
    assert all(len(row) <= 48 for row in wrapped_rows)
    assert " ".join(wrapped_rows).split() == " ".join(logical_rows).split()


def test_parser_accepts_multiple_pauli_comparison_curves():
    args = build_argument_parser().parse_args(
        ["21", "--a", "11", "--depolarizing-pauli", "X", "Z"]
    )

    assert args.depolarizing_pauli == ["X", "Z"]
    assert normalize_depolarizing_pauli_selections(args.depolarizing_pauli) == [
        ("X",),
        ("Z",),
    ]


def test_parser_accepts_one_shot_and_ekera_comparison():
    args = build_argument_parser().parse_args(
        [
            "21",
            "--a",
            "11",
            "--postprocess",
            "one_shot",
            "ekera",
            "--ekera-frequency-bound",
            "3",
            "--ekera-smoothness-multiplier",
            "4.5",
        ]
    )

    assert args.postprocess == ["one_shot", "ekera"]
    assert args.ekera_frequency_bound == 3
    assert args.ekera_smoothness_multiplier == 4.5


def test_ekera_filename_segment_records_B_and_c_only_for_ekera():
    config = EkeraPostprocessingConfig(
        frequency_search_bound=3,
        smoothness_multiplier=4.5,
    )

    assert module.ekera_config_filename_segment(["one_shot"], config) == ""
    assert (
        module.ekera_config_filename_segment(["one_shot", "ekera"], config)
        == "_B3_c4.5"
    )


def test_parser_accepts_british_depolarising_pauli_alias():
    args = build_argument_parser().parse_args(
        ["21", "--a", "11", "--depolarising-pauli", "X", "Z"]
    )

    assert args.depolarizing_pauli == ["X", "Z"]


def test_parser_accepts_original_work_qubits_noise_mode():
    args = build_argument_parser().parse_args(
        [
            "21",
            "--a",
            "11",
            "--depolarising-work-qubits",
            "original",
        ]
    )

    assert args.depolarizing_work_qubits == "original"


def test_compared_paulis_have_distinct_line_styles():
    assert module.PAULI_LINE_STYLES["X"] != module.PAULI_LINE_STYLES["Z"]
    assert len(set(module.PAULI_LINE_STYLES.values())) == len(
        module.PAULI_LINE_STYLES
    )


def test_parser_accepts_multiple_padding_phase_comparison_curves():
    args = build_argument_parser().parse_args(
        ["21", "--a", "11", "--padding-phase", "0", str(np.pi / 2)]
    )

    assert [float(value) for value in args.padding_phase_radians] == pytest.approx(
        [0.0, np.pi / 2]
    )
    assert normalize_padding_phase_selections(
        args.padding_phase_radians
    ) == pytest.approx([0.0, np.pi / 2])


def test_padding_phases_must_be_distinct_modulo_two_pi():
    with pytest.raises(ValueError, match="distinct"):
        normalize_padding_phase_selections([0.0, 2 * np.pi])


def test_random_padding_phase_automatically_adds_zero_baseline():
    args = build_argument_parser().parse_args(
        [
            "21",
            "--a",
            "11",
            "--padding-phase",
            "random",
            "--random-padding-phase-samples",
            "7",
        ]
    )

    assert normalize_padding_phase_selections(args.padding_phase_radians) == [
        0.0,
        "random",
    ]
    assert args.random_padding_phase_samples == 7


def test_estimate_order_recovery_passes_padding_phase_and_pauli_config(monkeypatch):
    calls = []

    def fake_kitaev_order_attempt(**kwargs):
        calls.append(kwargs)
        return {"order": 4}

    monkeypatch.setattr(module, "kitaev_order_attempt", fake_kitaev_order_attempt)
    point = estimate_order_recovery_probability(
        instance=OrderRecoveryInstance(N=15, a=2, true_order=4),
        algorithm=KITAEV_ALGORITHM,
        num_phase_bits=8,
        error_model=BLOCK_DEPOLARIZING_MODEL,
        error_probability=0.2,
        trials=3,
        rng=np.random.default_rng(123),
        depolarizing_paulis=("X",),
        padding_phase_radians=np.pi / 2,
        work_unitary_extension=MODULAR_BLOCKS_WORK_UNITARY_EXTENSION,
        num_work_qubits=6,
        extra_work_qubits=2,
        depolarizing_work_qubits="original",
    )

    assert point.successful_trials == 3
    assert point.success_probability == 1.0
    assert len(calls) == 3
    assert all(call["padding_phase_radians"] == pytest.approx(np.pi / 2) for call in calls)
    assert all(
        call["work_unitary_extension"] == MODULAR_BLOCKS_WORK_UNITARY_EXTENSION
        for call in calls
    )
    assert point.extra_work_qubits == 2
    assert point.num_work_qubits == 6
    assert all(
        call[
            "error_config"
        ].controlled_unitary_depolarizing_num_work_qubits
        == 4
        for call in calls
    )
    assert all(
        call["error_config"].controlled_unitary_depolarizing_paulis == ("X",)
        for call in calls
    )


def test_estimate_order_recovery_passes_ekera_config(monkeypatch):
    calls = []

    def fake_kitaev_order_attempt(**kwargs):
        calls.append(kwargs)
        return {"order": 4}

    monkeypatch.setattr(module, "kitaev_order_attempt", fake_kitaev_order_attempt)
    config = EkeraPostprocessingConfig(frequency_search_bound=3)
    point = estimate_order_recovery_probability(
        instance=OrderRecoveryInstance(N=15, a=2, true_order=4),
        algorithm=KITAEV_ALGORITHM,
        num_phase_bits=8,
        error_model=BLOCK_DEPOLARIZING_MODEL,
        error_probability=0.0,
        trials=2,
        rng=np.random.default_rng(123),
        postprocess_mode="ekera",
        ekera_config=config,
    )

    assert point.postprocess_mode == "ekera"
    assert all(call["postprocess_mode"] == "ekera" for call in calls)
    assert all(call["ekera_config"] == config for call in calls)


def test_sweep_uses_independent_rng_for_each_probability(monkeypatch):
    first_draws = []

    def fake_estimate(**kwargs):
        first_draws.append(kwargs["rng"].random())
        return module.OrderRecoveryProbabilityPoint(
            algorithm=kwargs["algorithm"],
            error_probability=kwargs["error_probability"],
            successful_trials=0,
            trials=kwargs["trials"],
            depolarizing_paulis=kwargs["depolarizing_paulis"],
            padding_phase_radians=kwargs["padding_phase_radians"],
        )

    monkeypatch.setattr(module, "estimate_order_recovery_probability", fake_estimate)
    points = simulate_order_recovery_sweep(
        instance=OrderRecoveryInstance(N=15, a=2, true_order=4),
        algorithms=[KITAEV_ALGORITHM],
        num_phase_bits=8,
        error_model=BLOCK_DEPOLARIZING_MODEL,
        error_probabilities=[0.0, 0.1],
        trials=3,
        master_rng=np.random.default_rng(123),
    )

    assert len(points) == 2
    assert len(set(first_draws)) == 2


def test_sweep_matches_rng_streams_across_postprocessors(monkeypatch):
    first_draws = {}

    def fake_estimate(**kwargs):
        mode = kwargs["postprocess_mode"]
        first_draws[mode] = kwargs["rng"].random()
        return module.OrderRecoveryProbabilityPoint(
            algorithm=kwargs["algorithm"],
            postprocess_mode=mode,
            error_probability=kwargs["error_probability"],
            successful_trials=0,
            trials=kwargs["trials"],
            depolarizing_paulis=kwargs["depolarizing_paulis"],
            padding_phase_radians=kwargs["padding_phase_radians"],
        )

    monkeypatch.setattr(module, "estimate_order_recovery_probability", fake_estimate)
    points = simulate_order_recovery_sweep(
        instance=OrderRecoveryInstance(N=15, a=2, true_order=4),
        algorithms=[KITAEV_ALGORITHM],
        num_phase_bits=8,
        error_model=BLOCK_DEPOLARIZING_MODEL,
        error_probabilities=[0.1],
        trials=3,
        master_rng=np.random.default_rng(123),
        postprocess_modes=["one_shot", "ekera"],
    )

    assert [point.postprocess_mode for point in points] == ["one_shot", "ekera"]
    assert first_draws["one_shot"] == first_draws["ekera"]


def test_sweep_builds_one_curve_per_algorithm_and_pauli(monkeypatch):
    def fake_estimate(**kwargs):
        return module.OrderRecoveryProbabilityPoint(
            algorithm=kwargs["algorithm"],
            error_probability=kwargs["error_probability"],
            successful_trials=0,
            trials=kwargs["trials"],
            depolarizing_paulis=kwargs["depolarizing_paulis"],
            padding_phase_radians=kwargs["padding_phase_radians"],
        )

    monkeypatch.setattr(module, "estimate_order_recovery_probability", fake_estimate)
    points = simulate_order_recovery_sweep(
        instance=OrderRecoveryInstance(N=15, a=2, true_order=4),
        algorithms=[KITAEV_ALGORITHM],
        num_phase_bits=8,
        error_model=BLOCK_DEPOLARIZING_MODEL,
        error_probabilities=[0.0, 0.1],
        trials=3,
        master_rng=np.random.default_rng(123),
        depolarizing_pauli_specs=[("X",), ("Z",)],
    )

    assert len(points) == 4
    assert {point.depolarizing_paulis for point in points} == {("X",), ("Z",)}


def test_sweep_builds_one_curve_per_padding_phase(monkeypatch):
    def fake_estimate(**kwargs):
        return module.OrderRecoveryProbabilityPoint(
            algorithm=kwargs["algorithm"],
            error_probability=kwargs["error_probability"],
            successful_trials=0,
            trials=kwargs["trials"],
            depolarizing_paulis=kwargs["depolarizing_paulis"],
            padding_phase_radians=kwargs["padding_phase_radians"],
        )

    monkeypatch.setattr(module, "estimate_order_recovery_probability", fake_estimate)
    points = simulate_order_recovery_sweep(
        instance=OrderRecoveryInstance(N=15, a=2, true_order=4),
        algorithms=[KITAEV_ALGORITHM],
        num_phase_bits=8,
        error_model=BLOCK_DEPOLARIZING_MODEL,
        error_probabilities=[0.0, 0.1],
        trials=3,
        master_rng=np.random.default_rng(123),
        padding_phase_radians=[0.0, np.pi / 2],
    )

    assert len(points) == 4
    assert sorted({point.padding_phase_radians for point in points}) == pytest.approx(
        [0.0, np.pi / 2]
    )


def test_random_padding_phase_averages_designated_number_of_phase_runs(monkeypatch):
    sampled_phases = []

    def fake_estimate(**kwargs):
        sampled_phases.append(kwargs["padding_phase_radians"])
        return module.OrderRecoveryProbabilityPoint(
            algorithm=kwargs["algorithm"],
            error_probability=kwargs["error_probability"],
            successful_trials=1,
            trials=kwargs["trials"],
            depolarizing_paulis=kwargs["depolarizing_paulis"],
            padding_phase_radians=kwargs["padding_phase_radians"],
        )

    monkeypatch.setattr(module, "estimate_order_recovery_probability", fake_estimate)
    points = simulate_order_recovery_sweep(
        instance=OrderRecoveryInstance(N=15, a=2, true_order=4),
        algorithms=[KITAEV_ALGORITHM],
        num_phase_bits=8,
        error_model=BLOCK_DEPOLARIZING_MODEL,
        error_probabilities=[0.1],
        trials=2,
        master_rng=np.random.default_rng(123),
        padding_phase_radians=["random"],
        random_padding_phase_samples=3,
    )

    assert len(points) == 2
    fixed_point, random_point = points
    assert fixed_point.padding_phase_radians == 0.0
    assert random_point.padding_phase_radians == "random"
    assert random_point.padding_phase_sample_count == 3
    assert random_point.trials == 6
    assert random_point.success_probability == pytest.approx(0.5)
    assert sampled_phases[0] == 0.0
    assert len(sampled_phases[1:]) == 3
    assert all(0.0 <= phase < 2.0 * np.pi for phase in sampled_phases[1:])


def test_main_writes_fixed_instance_figure_and_summary(tmp_path, monkeypatch):
    figure_path = tmp_path / "success.png"
    monkeypatch.setattr(module, "DEFAULT_DATA_DIR", tmp_path)
    monkeypatch.setattr(
        "sys.argv",
        [
            "plot_order_recovery_success_vs_error_probability.py",
            "15",
            "--a",
            "2",
            "--algorithm",
            "kitaev",
            "--bits",
            "4",
            "--trials",
            "2",
            "--error-probabilities",
            "0",
            "--padding-phase",
            str(np.pi / 2),
            "--output",
            str(figure_path),
            "--seed",
            "123",
        ],
    )

    module.main()

    summaries = list(
        tmp_path.glob("order_recovery_success_vs_error_probability_summary_*.txt")
    )
    assert figure_path.exists()
    assert len(summaries) == 1
    summary = summaries[0].read_text(encoding="utf-8")
    assert "True order r = 4" in summary
    assert "Depolarizing Pauli curves = uniform random X/Y/Z" in summary
    assert "Padded-state extensions = theta=1.5708 rad" in summary
    assert "one-shot postprocessor returned the exact true order" in summary


def test_main_overlays_multiple_extra_work_qubit_curves(tmp_path, monkeypatch):
    figure_path = tmp_path / "multi_d.png"
    monkeypatch.setattr(module, "DEFAULT_DATA_DIR", tmp_path)
    monkeypatch.setattr(
        "sys.argv",
        [
            "plot_order_recovery_success_vs_error_probability.py",
            "15",
            "--a",
            "2",
            "--algorithm",
            "kitaev",
            "--bits",
            "4",
            "--trials",
            "1",
            "--error-probabilities",
            "0",
            "--extra-work-qubits",
            "0",
            "1",
            "--work-unitary-extension",
            MODULAR_BLOCKS_WORK_UNITARY_EXTENSION,
            "--depolarizing-work-qubits",
            "original",
            "--output",
            str(figure_path),
            "--seed",
            "123",
        ],
    )

    module.main()

    summaries = list(
        tmp_path.glob(
            "order_recovery_success_vs_error_probability_summary_*Ds_0_1*.txt"
        )
    )
    assert figure_path.exists()
    assert len(summaries) == 1
    summary = summaries[0].read_text(encoding="utf-8")
    assert "D | work_qubits_L" in summary
    assert "Kitaev | uniform random X/Y/Z | 0 | 4" in summary
    assert "Kitaev | uniform random X/Y/Z | 1 | 5" in summary
    assert (
        "Depolarizing work-qubit targets = original L = ceil(log2 N) qubits only"
        in summary
    )
