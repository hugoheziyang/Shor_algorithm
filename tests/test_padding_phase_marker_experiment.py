import numpy as np
import pytest

import graphs.depolarizing_error.plot_padding_phase_marker_experiment as marker_module
from graphs.depolarizing_error.plot_hamming_distance_vs_error_probability import (
    BLOCK_DEPOLARIZING_MODEL,
)
from graphs.depolarizing_error.plot_padding_phase_marker_experiment import (
    INDEPENDENT_RANDOM_STREAM_MODE,
    MATCHED_RANDOM_STREAM_MODE,
    exact_clean_phase_distribution,
    marker_distance_to_order_phases,
    marker_phase_radians,
    marker_window_excess,
    random_marker_bins,
    simulate_padding_marker_experiment,
    validate_marker_bins,
)
from graphs.depolarizing_error.plot_order_recovery_success_vs_order import (
    KITAEV_ALGORITHM,
)
from graphs.depolarizing_error.plot_phase_estimation_distribution import (
    PhaseDistributionSample,
    PhaseOutcomeRow,
    validate_stem_linewidth,
)
from shor_standard.backends import STATEVECTOR_STANDARD_BACKEND
from shor_common.work_register_frames import HADAMARD_WORK_REGISTER_FRAME


def test_random_marker_bins_are_distinct_nonzero_and_reproducible():
    marker_bins = random_marker_bins(
        num_phase_bits=11,
        rng=np.random.default_rng(123),
        marker_count=3,
    )
    repeated_bins = random_marker_bins(
        num_phase_bits=11,
        rng=np.random.default_rng(123),
        marker_count=3,
    )

    assert marker_bins == repeated_bins
    assert len(marker_bins) == len(set(marker_bins)) == 3
    assert all(0 < marker_bin < 2048 for marker_bin in marker_bins)


def test_random_marker_bins_reject_too_many_markers():
    with pytest.raises(ValueError, match="not enough nonzero phase bins"):
        random_marker_bins(
            num_phase_bits=2,
            rng=np.random.default_rng(123),
            marker_count=4,
        )


def test_marker_distance_to_order_phases_is_report_only_diagnostic():
    assert marker_distance_to_order_phases(171, 2048, 6) == pytest.approx(
        1.0 / 12.0,
        abs=1.0 / 2048.0,
    )


def test_validate_marker_bins_rejects_duplicates_and_endpoints():
    with pytest.raises(ValueError, match="distinct"):
        validate_marker_bins([3, 3], num_phase_bits=4)
    with pytest.raises(ValueError, match="0 < p < Q"):
        validate_marker_bins([0, 3], num_phase_bits=4)
    with pytest.raises(ValueError, match="0 < p < Q"):
        validate_marker_bins([3, 16], num_phase_bits=4)


def test_marker_phase_is_exact_selected_bin():
    theta = marker_phase_radians(marker_bin=13, num_phase_bits=5)
    assert theta / (2.0 * np.pi) == pytest.approx(13.0 / 32.0)


def test_exact_clean_distribution_has_no_shot_noise_for_power_of_two_order():
    sample = exact_clean_phase_distribution(
        algorithm=KITAEV_ALGORITHM,
        true_order=4,
        num_phase_bits=4,
        num_work_qubits=4,
    )

    assert sample.sampling_mode == "exact"
    assert sample.trials is None
    assert [row.outcome_integer for row in sample.rows] == [0, 4, 8, 12]
    assert all(row.count is None for row in sample.rows)
    assert [row.probability for row in sample.rows] == pytest.approx([0.25] * 4)


def test_exact_clean_distribution_matches_direct_qpe_sum_for_order_six():
    true_order = 6
    num_phase_bits = 4
    num_bins = 1 << num_phase_bits
    sample = exact_clean_phase_distribution(
        algorithm=KITAEV_ALGORITHM,
        true_order=true_order,
        num_phase_bits=num_phase_bits,
        num_work_qubits=5,
    )

    observed = np.zeros(num_bins, dtype=float)
    for row in sample.rows:
        observed[row.outcome_integer] = row.probability

    x_values = np.arange(num_bins)
    expected = np.zeros(num_bins, dtype=float)
    for numerator in range(true_order):
        eigenphase = numerator / true_order
        for outcome in range(num_bins):
            phase_offset = eigenphase - (outcome / num_bins)
            amplitude = np.sum(
                np.exp(2.0j * np.pi * x_values * phase_offset)
            ) / num_bins
            expected[outcome] += abs(amplitude) ** 2 / true_order

    np.testing.assert_allclose(observed, expected, atol=2e-14)
    assert np.sum(observed) == pytest.approx(1.0)


def test_exact_clean_distribution_enforces_bin_budget():
    with pytest.raises(ValueError, match="exact clean distribution"):
        exact_clean_phase_distribution(
            algorithm=KITAEV_ALGORITHM,
            true_order=4,
            num_phase_bits=5,
            num_work_qubits=4,
            max_exact_bins=16,
        )


def test_validate_stem_linewidth_accepts_positive_values_only():
    assert validate_stem_linewidth(None) is None
    assert validate_stem_linewidth(2) == 2.0
    with pytest.raises(ValueError, match="stem-linewidth must be > 0"):
        validate_stem_linewidth(0)


def test_noisy_marker_runs_reuse_each_trial_random_stream(monkeypatch):
    calls = []

    def fake_run_phase_trial(**kwargs):
        random_value = kwargs["rng"].random()
        calls.append((kwargs["padding_phase_radians"], random_value))
        return [0, 0, 0, 0]

    monkeypatch.setattr(marker_module, "run_phase_trial", fake_run_phase_trial)

    experiments = simulate_padding_marker_experiment(
        N=15,
        a=2,
        algorithms=[KITAEV_ALGORITHM],
        num_phase_bits=4,
        trials=2,
        error_model=BLOCK_DEPOLARIZING_MODEL,
        error_probability=0.1,
        marker_bins=[1, 5],
        rng=np.random.default_rng(123),
        true_order=4,
        standard_backend=STATEVECTOR_STANDARD_BACKEND,
        random_stream_mode=MATCHED_RANDOM_STREAM_MODE,
    )

    assert len(experiments) == 1
    assert len(calls) == 6
    for trial_start in (0, 3):
        noisy_draws = [calls[index][1] for index in range(trial_start, trial_start + 3)]
        assert noisy_draws[0] == noisy_draws[1] == noisy_draws[2]


def test_noisy_marker_runs_use_independent_streams_by_default(monkeypatch):
    calls = []

    def fake_run_phase_trial(**kwargs):
        random_value = kwargs["rng"].random()
        calls.append((kwargs["padding_phase_radians"], random_value))
        return [0, 0, 0, 0]

    monkeypatch.setattr(marker_module, "run_phase_trial", fake_run_phase_trial)

    simulate_padding_marker_experiment(
        N=15,
        a=2,
        algorithms=[KITAEV_ALGORITHM],
        num_phase_bits=4,
        trials=2,
        error_model=BLOCK_DEPOLARIZING_MODEL,
        error_probability=0.1,
        marker_bins=[1, 5],
        rng=np.random.default_rng(123),
        true_order=4,
        standard_backend=STATEVECTOR_STANDARD_BACKEND,
        random_stream_mode=INDEPENDENT_RANDOM_STREAM_MODE,
    )

    assert len(calls) == 6
    for trial_start in (0, 3):
        noisy_draws = [calls[index][1] for index in range(trial_start, trial_start + 3)]
        assert len(set(noisy_draws)) == 3


def test_marker_simulation_passes_hadamard_frame_to_every_noisy_trial(monkeypatch):
    frames = []

    def fake_run_phase_trial(**kwargs):
        frames.append(kwargs["work_register_frame"])
        return [0, 0, 0, 0]

    monkeypatch.setattr(marker_module, "run_phase_trial", fake_run_phase_trial)
    simulate_padding_marker_experiment(
        N=15,
        a=2,
        algorithms=[KITAEV_ALGORITHM],
        num_phase_bits=4,
        trials=2,
        error_model=BLOCK_DEPOLARIZING_MODEL,
        error_probability=0.1,
        marker_bins=[1, 5],
        rng=np.random.default_rng(123),
        true_order=4,
        work_register_frame=HADAMARD_WORK_REGISTER_FRAME,
    )

    assert frames == [HADAMARD_WORK_REGISTER_FRAME] * 6


def test_marker_window_excess_uses_marker_minus_identity():
    marker = PhaseDistributionSample(
        algorithm=KITAEV_ALGORITHM,
        noise_label="marker",
        rows=[PhaseOutcomeRow("0011", 3, 3 / 16, 7, 0.7)],
        trials=10,
        num_phase_bits=4,
        num_work_qubits=4,
    )
    identity = PhaseDistributionSample(
        algorithm=KITAEV_ALGORITHM,
        noise_label="identity",
        rows=[PhaseOutcomeRow("0011", 3, 3 / 16, 2, 0.2)],
        trials=10,
        num_phase_bits=4,
        num_work_qubits=4,
    )

    assert marker_window_excess(marker, identity, 3, 0) == pytest.approx(0.5)


def test_padding_marker_main_writes_figure_and_summary(tmp_path, monkeypatch):
    figure_path = tmp_path / "markers.png"
    monkeypatch.setattr(marker_module, "DEFAULT_DATA_DIR", tmp_path)
    monkeypatch.setattr(
        "sys.argv",
        [
            "plot_padding_phase_marker_experiment.py",
            "15",
            "--a",
            "2",
            "--algorithm",
            "kitaev",
            "--bits",
            "4",
            "--trials",
            "2",
            "--p",
            "0",
            "--marker-bins",
            "1",
            "5",
            "--output",
            str(figure_path),
            "--seed",
            "123",
        ],
    )

    marker_module.main()

    summaries = list(tmp_path.glob("padding_phase_marker_experiment_summary_*.txt"))
    assert figure_path.exists()
    assert len(summaries) == 1
    summary_text = summaries[0].read_text(encoding="utf-8")
    assert "True order r = 4" in summary_text
    assert "Marker source = explicit --marker-bins" in summary_text
    assert "Random stream mode = independent" in summary_text
    assert "Clean distribution = exact ideal probability mass" in summary_text
    assert "Work-register frame = computational" in summary_text
    assert "Probability differences are marker noisy minus theta=0 noisy" in summary_text
