import json

import numpy as np
import pytest

import graphs.depolarizing_error.plot_ekera_d1_vs_d0_heatmaps as module
from graphs.depolarizing_error.plot_hamming_distance_vs_error_probability import (
    PER_QUBIT_DEPOLARIZING_MODEL,
)
from graphs.depolarizing_error.plot_order_recovery_success_vs_error_probability import (
    DEPOLARIZING_WORK_QUBITS_ALL,
)
from graphs.depolarizing_error.plot_order_recovery_success_vs_order import (
    KITAEV_ALGORITHM,
    OrderRecoveryInstance,
)
from shor_standard.backends import STATEVECTOR_STANDARD_BACKEND


def write_config(path, *, smoothness_bounds=None, expected_order=4):
    path.write_text(
        json.dumps(
            {
                "description": "test grid",
                "fixed_B": 1,
                "fixed_smoothness_bound": 8,
                "smoothness_bounds": smoothness_bounds or [4, 8],
                "B_values": [0, 1],
                "instances": [{"N": 15, "a": 2, "r": expected_order}],
            }
        ),
        encoding="utf-8",
    )


def test_load_heatmap_config_validates_orders_and_sorts_grids(tmp_path):
    config_path = tmp_path / "config.json"
    write_config(config_path, smoothness_bounds=[8, 4])

    config = module.load_heatmap_config(config_path)

    assert config.fixed_frequency_bound == 1
    assert config.fixed_smoothness_bound == 8
    assert config.smoothness_bounds == (4, 8)
    assert config.frequency_bounds == (0, 1)
    assert config.instances[0].true_order == 4


def test_load_heatmap_config_rejects_wrong_order_and_too_small_S(tmp_path):
    wrong_order_path = tmp_path / "wrong_order.json"
    write_config(wrong_order_path, expected_order=5)
    with pytest.raises(ValueError, match="computed r=4"):
        module.load_heatmap_config(wrong_order_path)

    small_bound_path = tmp_path / "small_bound.json"
    write_config(small_bound_path, smoothness_bounds=[3, 8])
    with pytest.raises(ValueError, match="c=S/m >= 1"):
        module.load_heatmap_config(small_bound_path)


@pytest.mark.parametrize(
    ("smoothness_bound", "order_bit_bound"),
    [(4, 4), (10, 6), (40, 6), (60, 7)],
)
def test_smoothness_multiplier_reaches_exact_integer_bound(
    smoothness_bound,
    order_bit_bound,
):
    multiplier = module.smoothness_multiplier_for_bound(
        smoothness_bound,
        order_bit_bound,
    )

    assert multiplier >= 1.0
    assert np.floor(multiplier * order_bit_bound) == smoothness_bound


def test_logarithmic_cell_edges_use_geometric_midpoints():
    edges = module.logarithmic_cell_edges([4, 16, 64])

    assert edges[1] == pytest.approx(8.0)
    assert edges[2] == pytest.approx(32.0)
    assert np.all(np.diff(edges) > 0.0)


def test_quantum_sampling_count_does_not_depend_on_ekera_grid(monkeypatch):
    config = module.EkeraHeatmapConfig(
        description="test",
        fixed_frequency_bound=1,
        fixed_smoothness_bound=8,
        smoothness_bounds=(4, 8, 12),
        frequency_bounds=(0, 1, 2, 3),
        instances=(OrderRecoveryInstance(N=15, a=2, true_order=4),),
    )
    calls = []

    def fake_sample_phase_bits(**kwargs):
        calls.append((kwargs["num_work_qubits"], kwargs["rng"].random()))
        return (0, 0, 0, 0)

    monkeypatch.setattr(module, "sample_phase_bits", fake_sample_phase_bits)
    samples = module.sample_matched_d0_d1_bits(
        config=config,
        algorithm=KITAEV_ALGORITHM,
        error_model=PER_QUBIT_DEPOLARIZING_MODEL,
        error_probability=0.1,
        trials_per_instance=3,
        master_rng=np.random.default_rng(123),
        standard_backend=STATEVECTOR_STANDARD_BACKEND,
        fixed_num_phase_bits=4,
        depolarizing_region=None,
        depolarizing_paulis=("X",),
        depolarizing_work_qubits=DEPOLARIZING_WORK_QUBITS_ALL,
        padding_phase_radians=0.0,
    )

    assert len(samples) == 1
    assert len(calls) == 2 * 3
    assert [draw for _, draw in calls[:3]] == [draw for _, draw in calls[3:]]


def test_grid_evaluation_reuses_overlapping_B_S_configuration(monkeypatch):
    config = module.EkeraHeatmapConfig(
        description="test",
        fixed_frequency_bound=1,
        fixed_smoothness_bound=8,
        smoothness_bounds=(4, 8),
        frequency_bounds=(0, 1),
        instances=(OrderRecoveryInstance(N=15, a=2, true_order=4),),
    )
    samples = [
        module.InstanceQuantumSamples(
            instance=config.instances[0],
            order_bit_bound=4,
            num_phase_bits=4,
            d0_bits=((0,), (0,)),
            d1_bits=((1,), (1,)),
        )
    ]
    calls = []

    def fake_ekera_outcomes(**kwargs):
        calls.append(
            (kwargs["frequency_bound"], kwargs["smoothness_bound"], kwargs["bit_samples"])
        )
        return tuple(bool(bits[0]) for bits in kwargs["bit_samples"])

    monkeypatch.setattr(module, "_ekera_outcomes", fake_ekera_outcomes)
    cells = module.evaluate_ekera_heatmap_cells(config, samples)

    assert len(cells) == 4
    assert len(calls) == 6
    assert all(cell.probability_difference == 1.0 for cell in cells)


def test_main_writes_both_heatmaps_and_summary(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    smoothness_output = tmp_path / "smoothness.png"
    frequency_output = tmp_path / "frequency.png"
    summary_output = tmp_path / "summary.txt"
    write_config(config_path, smoothness_bounds=[4])
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    payload["fixed_smoothness_bound"] = 4
    payload["B_values"] = [0]
    payload["fixed_B"] = 0
    config_path.write_text(json.dumps(payload), encoding="utf-8")

    monkeypatch.setattr(
        "sys.argv",
        [
            "plot_ekera_d1_vs_d0_heatmaps.py",
            "--config",
            str(config_path),
            "--algorithm",
            "kitaev",
            "--p",
            "0",
            "--bits",
            "4",
            "--trials-per-instance",
            "2",
            "--log-r",
            "--smoothness-output",
            str(smoothness_output),
            "--frequency-output",
            str(frequency_output),
            "--summary-output",
            str(summary_output),
            "--seed",
            "123",
        ],
    )

    module.main()

    assert smoothness_output.exists()
    assert frequency_output.exists()
    assert summary_output.exists()
    summary = summary_output.read_text(encoding="utf-8")
    assert "Fixed B for S sweep = 0" in summary
    assert "Fixed S=cm for B sweep = 4" in summary
    assert "Phase-estimation bits t = 4 for every instance" in summary
    assert "Order-axis scale = logarithmic" in summary
    assert "delta_D1_minus_D0" in summary
