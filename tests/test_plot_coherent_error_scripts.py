import csv
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import graphs.coherent_error.common as common
import graphs.coherent_error.plot_order_recovery_success_vs_gaussian_angle_error as gaussian_plot
import graphs.coherent_error.plot_order_recovery_success_vs_overrotation as order_plot
import graphs.coherent_error.plot_phase_estimation_distribution as distribution_plot
from shor_common.classical_post import (
    EkeraPostprocessingConfig,
    recover_order_from_bits_ekera,
)
from shor_common.errors import ErrorConfig


COHERENT_PLOTS = (distribution_plot, order_plot, gaussian_plot)
CUSTOM_EKERA_CONFIG = EkeraPostprocessingConfig(
    frequency_search_bound=2,
    smoothness_multiplier=1.5,
    order_bit_bound=3,
    cutoff_exponent=0.65,
)
CUSTOM_EKERA_ARGUMENTS = [
    "--postprocess",
    "ekera",
    "--ekera-frequency-bound",
    "2",
    "--ekera-smoothness-multiplier",
    "1.5",
    "--ekera-order-bit-bound",
    "3",
    "--ekera-cutoff-exponent",
    "0.65",
]


def test_coherent_error_config_sets_only_inverse_qft_error():
    config = common.coherent_error_config(0.125)

    assert config == ErrorConfig(inverse_qft_coherent_overrotation=0.125)


def test_normalize_algorithms_defaults_to_both_and_deduplicates():
    assert common.normalize_algorithms(None) == ["kitaev", "standard"]
    assert common.normalize_algorithms(["standard", "standard"]) == ["standard"]


def test_build_overrotation_values_accepts_explicit_or_even_grid():
    assert order_plot.build_overrotation_values(
        [0.2, -0.1],
        -1.0,
        1.0,
        5,
    ) == [0.2, -0.1]
    np.testing.assert_allclose(
        order_plot.build_overrotation_values(None, -0.1, 0.1, 3),
        [-0.1, 0.0, 0.1],
    )


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_validate_overrotations_rejects_nonfinite_values(value):
    with pytest.raises(ValueError, match="finite"):
        common.validate_overrotations([value])


def test_sample_phase_distribution_counts_bit_strings(monkeypatch):
    outcomes = iter(([0, 0], [0, 1], [0, 1], [1, 1]))

    def fake_attempt(**kwargs):
        return {"bits": list(next(outcomes))}

    monkeypatch.setattr(distribution_plot, "run_order_attempt", fake_attempt)

    probabilities = distribution_plot.sample_phase_distribution(
        algorithm="kitaev",
        N=15,
        a=2,
        num_phase_bits=2,
        overrotation=0.1,
        trials=4,
        rng=np.random.default_rng(1),
    )

    np.testing.assert_allclose(probabilities, [0.25, 0.5, 0.0, 0.25])


def test_exact_order_success_uses_exact_true_order(monkeypatch):
    recovered_orders = iter((4, 8, None, 4))

    def fake_attempt(**kwargs):
        return {"order": next(recovered_orders)}

    monkeypatch.setattr(order_plot, "run_order_attempt", fake_attempt)

    successes, probability, standard_error = order_plot.estimate_exact_order_success(
        algorithm="standard",
        N=15,
        a=2,
        true_order=4,
        num_phase_bits=3,
        overrotation=0.1,
        trials=4,
        rng=np.random.default_rng(1),
    )

    assert successes == 2
    assert probability == 0.5
    assert np.isclose(standard_error, 0.25)


@pytest.mark.parametrize(
    ("algorithm", "expected_keyword"),
    [("kitaev", "num_phase_bits"), ("standard", "num_control_qubits")],
)
def test_run_order_attempt_dispatches_with_coherent_config(
    monkeypatch,
    algorithm,
    expected_keyword,
):
    calls = []

    def fake_attempt(**kwargs):
        calls.append(kwargs)
        return {"bits": [0, 0], "order": None}

    monkeypatch.setattr(common, f"{algorithm}_order_attempt", fake_attempt)

    common.run_order_attempt(
        algorithm=algorithm,
        N=15,
        a=2,
        num_phase_bits=2,
        overrotation=-0.2,
        rng=np.random.default_rng(1),
    )

    assert calls[0][expected_keyword] == 2
    assert calls[0]["error_config"] == ErrorConfig(
        inverse_qft_coherent_overrotation=-0.2
    )
    if algorithm == "standard":
        assert calls[0]["standard_backend"] == "statevector"


def test_coherent_plot_seed_defaults_to_fresh_randomness():
    assert distribution_plot.build_argument_parser().parse_args(["15"]).seed is None
    assert order_plot.build_argument_parser().parse_args(["15"]).seed is None
    assert gaussian_plot.build_argument_parser().parse_args(["15"]).seed is None


@pytest.mark.parametrize(
    ("algorithm", "expected_config"),
    [
        (
            "kitaev",
            ErrorConfig(inverse_qft_single_qubit_angle_error_stddev=0.125),
        ),
        (
            "standard",
            ErrorConfig(inverse_qft_two_qubit_angle_error_stddev=0.125),
        ),
    ],
)
def test_gaussian_angle_error_config_is_algorithm_specific(
    algorithm,
    expected_config,
):
    assert common.gaussian_angle_error_config(algorithm, 0.125) == expected_config


def test_build_angle_error_stddev_values_accepts_explicit_or_even_grid():
    assert gaussian_plot.build_angle_error_stddev_values(
        [0.2, 0.1],
        0.0,
        1.0,
        5,
    ) == [0.2, 0.1]
    np.testing.assert_allclose(
        gaussian_plot.build_angle_error_stddev_values(None, 0.0, 0.1, 3),
        [0.0, 0.05, 0.1],
    )


@pytest.mark.parametrize("value", [-0.1, np.nan, np.inf])
def test_validate_angle_error_stddevs_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="finite and >= 0"):
        common.validate_angle_error_stddevs([value])


def test_gaussian_plot_records_physical_location_counts():
    assert gaussian_plot.inverse_qft_angle_error_location_count("kitaev", 5) == 4
    assert gaussian_plot.inverse_qft_angle_error_location_count("standard", 5) == 10


@pytest.mark.parametrize(
    ("algorithm", "expected_keyword", "expected_field"),
    [
        ("kitaev", "num_phase_bits", "inverse_qft_single_qubit_angle_error_stddev"),
        ("standard", "num_control_qubits", "inverse_qft_two_qubit_angle_error_stddev"),
    ],
)
def test_run_gaussian_angle_error_attempt_dispatches_physical_model(
    monkeypatch,
    algorithm,
    expected_keyword,
    expected_field,
):
    calls = []

    def fake_attempt(**kwargs):
        calls.append(kwargs)
        return {"bits": [0, 0], "order": None}

    monkeypatch.setattr(common, f"{algorithm}_order_attempt", fake_attempt)
    common.run_gaussian_angle_error_order_attempt(
        algorithm=algorithm,
        N=15,
        a=2,
        num_phase_bits=4,
        angle_error_stddev=0.125,
        rng=np.random.default_rng(1),
    )

    assert calls[0][expected_keyword] == 4
    assert getattr(calls[0]["error_config"], expected_field) == 0.125
    if algorithm == "standard":
        assert calls[0]["standard_backend"] == "statevector"


@pytest.mark.parametrize("module", COHERENT_PLOTS)
def test_postprocessing_defaults_and_explicit_ekera_config(module):
    parser = module.build_argument_parser()
    defaults = parser.parse_args(["21"])
    assert defaults.postprocess == "one_shot"
    assert defaults.seed is None
    assert common.ekera_config_from_arguments(defaults) is None

    args = parser.parse_args(["21", "--postprocess", "ekera"])
    assert common.ekera_config_from_arguments(args) == EkeraPostprocessingConfig()
    args = parser.parse_args(["21", *CUSTOM_EKERA_ARGUMENTS])
    assert common.ekera_config_from_arguments(args) == CUSTOM_EKERA_CONFIG


@pytest.mark.parametrize("algorithm", ("standard", "kitaev"))
@pytest.mark.parametrize("gaussian", (False, True))
def test_ekera_recovery_preserves_noisy_quantum_trajectory(algorithm, gaussian):
    runner = (
        common.run_gaussian_angle_error_order_attempt
        if gaussian
        else common.run_order_attempt
    )
    kwargs = {"angle_error_stddev" if gaussian else "overrotation": 0.15}
    ordinary_rng = np.random.default_rng(90210)
    ekera_rng = np.random.default_rng(90210)
    changed_orders = 0
    for _ in range(20):
        ordinary = runner(algorithm, 21, 11, 6, rng=ordinary_rng, **kwargs)
        ekera = runner(
            algorithm,
            21,
            11,
            6,
            rng=ekera_rng,
            postprocess_mode="ekera",
            ekera_config=CUSTOM_EKERA_CONFIG,
            **kwargs,
        )
        assert ordinary["bits"] == ekera["bits"]
        assert ordinary["phase_estimate"] == ekera["phase_estimate"]
        np.testing.assert_array_equal(
            ordinary["final_work_state"], ekera["final_work_state"]
        )
        assert ordinary_rng.bit_generator.state == ekera_rng.bit_generator.state
        assert ekera["ekera_config"] == CUSTOM_EKERA_CONFIG.to_dict()
        assert ekera["order"] == recover_order_from_bits_ekera(
            ordinary["bits"], a=11, N=21, config=CUSTOM_EKERA_CONFIG
        )
        changed_orders += ordinary["order"] != ekera["order"]
    assert changed_orders > 0


@pytest.mark.parametrize("algorithm", ("standard", "kitaev"))
@pytest.mark.parametrize("gaussian", (False, True))
def test_ekera_sweep_estimates_match_direct_classical_recovery(algorithm, gaussian):
    module = gaussian_plot if gaussian else order_plot
    runner = (
        common.run_gaussian_angle_error_order_attempt
        if gaussian
        else common.run_order_attempt
    )
    noise = {"angle_error_stddev" if gaussian else "overrotation": 0.15}
    rng = np.random.default_rng(12345)
    trials = 32
    successes = 0
    for _ in range(trials):
        bits = runner(algorithm, 21, 11, 6, rng=rng, **noise)["bits"]
        successes += (
            recover_order_from_bits_ekera(bits, a=11, N=21, config=CUSTOM_EKERA_CONFIG)
            == 6
        )

    actual = module.estimate_exact_order_success(
        algorithm=algorithm,
        N=21,
        a=11,
        true_order=6,
        num_phase_bits=6,
        trials=trials,
        rng=np.random.default_rng(12345),
        postprocess_mode="ekera",
        ekera_config=CUSTOM_EKERA_CONFIG,
        **noise,
    )
    probability = successes / trials
    assert actual == (
        successes,
        probability,
        np.sqrt(probability * (1 - probability) / trials),
    )


def test_postprocessing_filenames_distinguish_modes_and_all_ekera_parameters():
    assert common.postprocessing_filename_suffix() == ""
    assert common.postprocessing_filename_suffix("rescue") == "_rescue"
    assert common.postprocessing_filename_suffix("ekera", CUSTOM_EKERA_CONFIG) == (
        "_ekera_B2_c1.5_m3_cut0.65"
    )
    configs = [
        CUSTOM_EKERA_CONFIG,
        replace(CUSTOM_EKERA_CONFIG, frequency_search_bound=0),
        replace(CUSTOM_EKERA_CONFIG, smoothness_multiplier=1.50000001),
        replace(CUSTOM_EKERA_CONFIG, order_bit_bound=None),
        replace(CUSTOM_EKERA_CONFIG, cutoff_exponent=0.65000001),
    ]
    assert len(
        {common.postprocessing_filename_suffix("ekera", c) for c in configs}
    ) == len(configs)


@pytest.mark.parametrize("module", COHERENT_PLOTS)
@pytest.mark.parametrize("mode", ("one_shot", "ekera"))
def test_cli_exports_postprocessing_settings_from_external_directory(
    tmp_path, module, mode
):
    script = Path(module.__file__).resolve()
    output = tmp_path / "plot.png"
    data_output = tmp_path / "results.csv"
    noise_flag = "--sigma" if module is gaussian_plot else "--overrotation"
    postprocess_args = CUSTOM_EKERA_ARGUMENTS if mode == "ekera" else []
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "21",
            "--a",
            "11",
            "--bits",
            "6",
            noise_flag,
            "0.15",
            "--trials",
            "12",
            "--seed",
            "314159",
            *postprocess_args,
            "--output",
            str(output),
            "--data-output",
            str(data_output),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert output.read_bytes().startswith(b"\x89PNG")
    assert "total_elapsed_seconds:" in completed.stdout
    with data_output.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["algorithm"] for row in rows} == {"standard", "kitaev"}
    assert {row["postprocess_mode"] for row in rows} == {mode}
    for row in rows:
        if mode == "ekera":
            assert row["ekera_frequency_bound"] == "2"
            assert row["ekera_smoothness_multiplier"] == "1.5"
            assert row["ekera_order_bit_bound"] == "3"
            assert row["ekera_cutoff_exponent"] == "0.65"
        else:
            assert all(
                row[name] == "" for name in common.POSTPROCESSING_DATA_FIELDS[1:]
            )
    if module is distribution_plot:
        seed_rng = np.random.default_rng(314159)
        for algorithm in ("kitaev", "standard"):
            expected = distribution_plot.sample_phase_distribution(
                algorithm,
                21,
                11,
                6,
                0.15,
                12,
                np.random.default_rng(int(seed_rng.integers(0, 2**63 - 1))),
            )
            selected = [row for row in rows if row["algorithm"] == algorithm]
            assert len(selected) == 64
            np.testing.assert_array_equal(
                [float(row["probability"]) for row in selected], expected
            )
            assert sum(int(row["count"]) for row in selected) == 12
    else:
        assert len(rows) == 2
        assert all(row["true_order"] == "6" and row["trials"] == "12" for row in rows)


@pytest.mark.parametrize("module", COHERENT_PLOTS)
@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--ekera-frequency-bound", "-1"),
        ("--ekera-smoothness-multiplier", "0.5"),
        ("--ekera-smoothness-multiplier", "inf"),
        ("--ekera-order-bit-bound", "0"),
        ("--ekera-cutoff-exponent", "1.1"),
        ("--ekera-cutoff-exponent", "nan"),
    ],
)
def test_invalid_ekera_cli_options_fail_before_simulation(
    monkeypatch, module, flag, value
):
    def forbidden_simulation(*args, **kwargs):
        pytest.fail("invalid Ekera settings must be rejected before simulation")

    monkeypatch.setattr(
        module,
        "sample_phase_distribution"
        if module is distribution_plot
        else "estimate_exact_order_success",
        forbidden_simulation,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["plot.py", "21", "--a", "11", "--postprocess", "ekera", flag, value],
    )
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 2
