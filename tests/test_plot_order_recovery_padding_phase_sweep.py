import numpy as np
import pytest

import graphs.depolarizing_error.plot_order_recovery_padding_phase_sweep as module
from graphs.depolarizing_error.plot_hamming_distance_vs_error_probability import (
    BLOCK_DEPOLARIZING_MODEL,
)
from graphs.depolarizing_error.plot_order_recovery_success_vs_order import (
    KITAEV_ALGORITHM,
    OrderRecoveryInstance,
)


def test_phase_grid_includes_zero_and_exact_coprime_order_phases():
    phase_fractions = module.build_phase_fraction_grid(10, true_order=6)

    assert 0.0 in phase_fractions
    assert 1.0 / 6.0 in phase_fractions
    assert 5.0 / 6.0 in phase_fractions
    assert 1.0 not in phase_fractions


def test_matched_sweep_replays_each_trial_stream_for_every_phase(monkeypatch):
    draws_by_phase = {}

    def fake_sample_phase_bits(**kwargs):
        phase_fraction = kwargs["padding_phase_radians"] / (2.0 * np.pi)
        draws_by_phase.setdefault(round(phase_fraction, 12), []).append(
            kwargs["rng"].random()
        )
        return [int(phase_fraction > 0.0)]

    def fake_recover_order(bits, a, N, postprocess_mode, ekera_config=None):
        del a, N, ekera_config
        if postprocess_mode == "ekera":
            return 4
        return 4 if bits == [1] else None

    monkeypatch.setattr(module, "sample_phase_bits", fake_sample_phase_bits)
    monkeypatch.setattr(module, "recover_order_with_mode", fake_recover_order)
    points = module.simulate_matched_padding_phase_sweep(
        instance=OrderRecoveryInstance(N=15, a=2, true_order=4),
        algorithms=[KITAEV_ALGORITHM],
        num_phase_bits=8,
        error_model=BLOCK_DEPOLARIZING_MODEL,
        error_probability=0.1,
        phase_fractions=[0.0, 0.25],
        trials=4,
        master_rng=np.random.default_rng(123),
        depolarizing_pauli_specs=[("X",)],
        postprocess_modes=["one_shot", "ekera"],
    )

    assert len(points) == 4
    assert draws_by_phase[0.0] == draws_by_phase[0.25]
    assert len(draws_by_phase[0.0]) == 4
    by_mode_and_phase = {
        (point.postprocess_mode, point.phase_fraction): point for point in points
    }
    one_shot_quarter = by_mode_and_phase[("one_shot", 0.25)]
    assert one_shot_quarter.success_probability == 1.0
    assert one_shot_quarter.baseline_probability == 0.0
    assert one_shot_quarter.excess_success_probability == 1.0
    assert one_shot_quarter.paired_standard_error == 0.0
    ekera_quarter = by_mode_and_phase[("ekera", 0.25)]
    assert ekera_quarter.success_probability == 1.0
    assert ekera_quarter.baseline_probability == 1.0
    assert ekera_quarter.excess_success_probability == 0.0


def test_paired_standard_error_uses_trialwise_differences():
    point = module.PaddingPhaseSweepPoint(
        algorithm=KITAEV_ALGORITHM,
        depolarizing_paulis=("X",),
        phase_fraction=0.25,
        successes=2,
        baseline_successes=1,
        trials=4,
        paired_difference_sum_squares=3,
    )

    differences = np.asarray([1.0, 1.0, -1.0, 0.0])
    assert point.excess_success_probability == pytest.approx(0.25)
    assert point.success_standard_error == pytest.approx(
        np.sqrt(0.5 * 0.5 / 4)
    )
    assert point.paired_standard_error == pytest.approx(
        differences.std(ddof=1) / np.sqrt(len(differences))
    )


def test_output_filename_distinguishes_ekera_absolute_metric():
    suffix = module.output_filename_segment(
        instance=OrderRecoveryInstance(N=15, a=2, true_order=4),
        algorithms=[KITAEV_ALGORITHM],
        num_phase_bits=8,
        error_model=BLOCK_DEPOLARIZING_MODEL,
        error_probability=0.1,
        phase_grid_size=20,
        postprocess_modes=["ekera"],
        plot_metric="absolute",
        ekera_config=module.EkeraPostprocessingConfig(
            frequency_search_bound=3,
            smoothness_multiplier=4.5,
        ),
    )

    assert "_post_ekera_absolute_" in suffix
    assert suffix.endswith("_B3_c4.5")


def test_main_writes_phase_sweep_figure_and_summary(tmp_path, monkeypatch):
    figure_path = tmp_path / "phase_sweep.png"
    monkeypatch.setattr(module, "DEFAULT_DATA_DIR", tmp_path)
    monkeypatch.setattr(
        "sys.argv",
        [
            "plot_order_recovery_padding_phase_sweep.py",
            "15",
            "--a",
            "2",
            "--algorithm",
            "kitaev",
            "--postprocess",
            "one_shot",
            "ekera",
            "--ekera-frequency-bound",
            "3",
            "--ekera-smoothness-multiplier",
            "4",
            "--bits",
            "4",
            "--trials",
            "2",
            "--phase-grid-size",
            "4",
            "--p",
            "0.1",
            "--depolarizing-pauli",
            "X",
            "--plot-metric",
            "absolute",
            "--output",
            str(figure_path),
            "--seed",
            "123",
        ],
    )

    module.main()

    summaries = list(
        tmp_path.glob("dp_order_recovery_padding_phase_sweep_summary_*.txt")
    )
    assert figure_path.exists()
    assert len(summaries) == 1
    summary = summaries[0].read_text(encoding="utf-8")
    assert "True order r = 4" in summary
    assert "Coprime order phases s/r = 1/4, 3/4" in summary
    assert "same per-trial RNG seeds as theta = 0" in summary
    assert "Postprocessing modes = one-shot CF, Ekera CF" in summary
    assert "Plotted metric = absolute" in summary
    assert "Ekera frequency-search bound B = 3" in summary
    assert "Ekera smoothness multiplier c = 4" in summary
    assert "postprocessing" in summary
    assert "success_standard_error" in summary
    assert "paired_standard_error" in summary
