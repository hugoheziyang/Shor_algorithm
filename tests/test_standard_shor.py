import numpy as np
import pytest

from shor_common.errors import ErrorConfig
from shor_common.modular_unitaries import (
    IDENTITY_WORK_UNITARY_EXTENSION,
    MODULAR_BLOCKS_WORK_UNITARY_EXTENSION,
)
from shor_common.work_register_frames import (
    HADAMARD_WORK_REGISTER_FRAME,
    apply_work_register_hadamards,
)
from shor_standard.backends import (
    ANALYTIC_STANDARD_BACKEND,
    EIGENPHASE_STANDARD_BACKEND,
)
import shor_standard.shor as standard_shor_module
from shor_standard.shor import (
    default_num_control_qubits,
    shor_attempt,
    shor_factor,
    shor_order_finding_attempt,
)


def test_default_num_control_qubits_matches_textbook_precision_choice():
    assert default_num_control_qubits(15) == 9


def test_standard_order_finding_attempt_returns_expected_keys():
    result = shor_order_finding_attempt(
        N=15,
        a=2,
        num_control_qubits=8,
        rng=np.random.default_rng(1234),
        postprocess_mode="rescue",
    )

    assert result["algorithm"] == "standard"
    assert result["a"] == 2
    assert result["num_control_qubits"] == 8
    assert result["num_work_qubits"] == 4
    assert isinstance(result["bits"], list)
    assert len(result["bits"]) == 8
    assert "phase_estimate" in result
    assert "order" in result
    assert result["postprocess_mode"] == "rescue"
    assert "final_work_state" in result


def test_standard_order_finding_attempt_accepts_fixed_work_register_size():
    result = shor_order_finding_attempt(
        N=15,
        a=2,
        num_control_qubits=8,
        num_work_qubits=5,
        rng=np.random.default_rng(1234),
    )

    assert result["num_work_qubits"] == 5
    assert result["final_work_state"].shape == (32,)


def test_standard_order_finding_attempt_accepts_modular_block_extension():
    result = shor_order_finding_attempt(
        N=15,
        a=2,
        num_control_qubits=4,
        num_work_qubits=5,
        work_unitary_extension=MODULAR_BLOCKS_WORK_UNITARY_EXTENSION,
        rng=np.random.default_rng(1234),
    )

    assert result["num_work_qubits"] == 5
    assert result["final_work_state"].shape == (32,)
    assert result["work_unitary_extension"] == MODULAR_BLOCKS_WORK_UNITARY_EXTENSION


def test_standard_hadamard_frame_clean_distribution_matches_computational_frame():
    for seed in range(6):
        computational = shor_order_finding_attempt(
            N=15,
            a=2,
            num_control_qubits=5,
            rng=np.random.default_rng(seed),
        )
        hadamard = shor_order_finding_attempt(
            N=15,
            a=2,
            num_control_qubits=5,
            work_register_frame=HADAMARD_WORK_REGISTER_FRAME,
            rng=np.random.default_rng(seed),
        )

        assert hadamard["bits"] == computational["bits"]
        np.testing.assert_allclose(
            hadamard["final_work_state"],
            apply_work_register_hadamards(computational["final_work_state"]),
            atol=2e-12,
        )


def test_standard_hadamard_z_trajectory_matches_computational_x_trajectory():
    computational_error = ErrorConfig(
        controlled_unitary_per_qubit_depolarizing_probability=0.3,
        controlled_unitary_depolarizing_paulis=("X",),
    )
    hadamard_error = ErrorConfig(
        controlled_unitary_per_qubit_depolarizing_probability=0.3,
        controlled_unitary_depolarizing_paulis=("Z",),
    )

    for seed in range(6):
        computational = shor_order_finding_attempt(
            N=15,
            a=2,
            num_control_qubits=5,
            error_config=computational_error,
            rng=np.random.default_rng(seed),
        )
        hadamard = shor_order_finding_attempt(
            N=15,
            a=2,
            num_control_qubits=5,
            error_config=hadamard_error,
            work_register_frame=HADAMARD_WORK_REGISTER_FRAME,
            rng=np.random.default_rng(seed),
        )

        assert hadamard["bits"] == computational["bits"]
        np.testing.assert_allclose(
            hadamard["final_work_state"],
            apply_work_register_hadamards(computational["final_work_state"]),
            atol=3e-12,
        )


def test_standard_added_idle_qubit_is_neutral_with_original_qubit_noise():
    error_config = ErrorConfig(
        controlled_unitary_per_qubit_depolarizing_probability=0.2,
        controlled_unitary_depolarizing_paulis=("X",),
        controlled_unitary_depolarizing_num_work_qubits=5,
    )

    for seed in range(10):
        baseline = shor_order_finding_attempt(
            N=21,
            a=11,
            num_control_qubits=7,
            num_work_qubits=5,
            work_unitary_extension=MODULAR_BLOCKS_WORK_UNITARY_EXTENSION,
            error_config=error_config,
            rng=np.random.default_rng(seed),
        )
        extended_identity = shor_order_finding_attempt(
            N=21,
            a=11,
            num_control_qubits=7,
            num_work_qubits=6,
            work_unitary_extension=IDENTITY_WORK_UNITARY_EXTENSION,
            error_config=error_config,
            rng=np.random.default_rng(seed),
        )

        assert baseline["bits"] == extended_identity["bits"]


def test_standard_analytic_backend_rejects_fixed_work_register_size():
    with pytest.raises(ValueError, match="statevector"):
        shor_order_finding_attempt(
            N=15,
            a=2,
            num_control_qubits=8,
            num_work_qubits=5,
            standard_backend=ANALYTIC_STANDARD_BACKEND,
            rng=np.random.default_rng(1234),
        )


def test_standard_analytic_backend_rejects_padded_state_phase():
    with pytest.raises(ValueError, match="statevector"):
        shor_order_finding_attempt(
            N=15,
            a=2,
            num_control_qubits=8,
            padding_phase_radians=np.pi / 2.0,
            standard_backend=ANALYTIC_STANDARD_BACKEND,
            rng=np.random.default_rng(1234),
        )


def test_standard_analytic_backend_rejects_modular_block_extension():
    with pytest.raises(ValueError, match="statevector"):
        shor_order_finding_attempt(
            N=15,
            a=2,
            num_control_qubits=8,
            work_unitary_extension=MODULAR_BLOCKS_WORK_UNITARY_EXTENSION,
            standard_backend=ANALYTIC_STANDARD_BACKEND,
            rng=np.random.default_rng(1234),
        )


def test_standard_analytic_backend_rejects_hadamard_work_frame():
    with pytest.raises(ValueError, match="statevector"):
        shor_order_finding_attempt(
            N=15,
            a=2,
            num_control_qubits=8,
            work_register_frame=HADAMARD_WORK_REGISTER_FRAME,
            standard_backend=ANALYTIC_STANDARD_BACKEND,
            rng=np.random.default_rng(1234),
        )


def test_standard_order_finding_attempt_passes_error_config(monkeypatch):
    captured = {}

    def fake_standard_phase_estimation(
        initial_work_state,
        controlled_power_factory,
        num_control_qubits,
        rng=None,
        error_config=None,
    ):
        captured["num_control_qubits"] = num_control_qubits
        captured["error_config"] = error_config
        return [0, 1, 0, 0], 0.25, np.array([1.0 + 0.0j])

    monkeypatch.setattr(
        standard_shor_module,
        "standard_phase_estimation",
        fake_standard_phase_estimation,
    )
    monkeypatch.setattr(
        standard_shor_module,
        "recover_order_with_mode",
        lambda bits, a, N, postprocess_mode: 4,
    )

    error_config = ErrorConfig(measurement_bitflip=True)
    result = shor_order_finding_attempt(
        N=15,
        a=2,
        num_control_qubits=4,
        postprocess_mode="one_shot",
        rng=np.random.default_rng(1234),
        error_config=error_config,
    )

    assert captured["num_control_qubits"] == 4
    assert captured["error_config"] == error_config
    assert result["order"] == 4
    assert result["error_config"] == {"measurement_bitflip": True}


def test_standard_shor_attempt_factors_15_with_fixed_base():
    result = shor_attempt(
        N=15,
        a=2,
        num_control_qubits=8,
        rng=np.random.default_rng(2),
        postprocess_mode="one_shot",
    )

    assert result["success"] is True
    assert result["algorithm"] == "standard"
    assert result["factors"] in [(3, 5), (5, 3)]
    assert result["num_control_qubits"] == 8
    assert result["num_work_qubits"] == 4


def test_standard_shor_attempt_supports_analytic_backend():
    result = shor_attempt(
        N=15,
        a=2,
        num_control_qubits=8,
        rng=np.random.default_rng(2),
        postprocess_mode="rescue",
        standard_backend=ANALYTIC_STANDARD_BACKEND,
        analytic_window=20,
    )

    assert result["standard_backend"] == ANALYTIC_STANDARD_BACKEND
    assert result["analytic_window"] == 20
    assert result["sampling_order"] == 4
    assert len(result["bits"]) == 8


def test_standard_shor_attempt_supports_eigenphase_backend():
    result = shor_attempt(
        N=15,
        a=2,
        num_control_qubits=8,
        rng=np.random.default_rng(2),
        postprocess_mode="rescue",
        standard_backend=EIGENPHASE_STANDARD_BACKEND,
    )

    assert result["standard_backend"] == EIGENPHASE_STANDARD_BACKEND
    assert result["sampling_order"] == 4
    assert "analytic_window" not in result
    assert len(result["bits"]) == 8


def test_standard_analytic_backend_supports_ekera_postprocessing():
    from shor_common.classical_post import EkeraPostprocessingConfig

    config = EkeraPostprocessingConfig(frequency_search_bound=2)
    result = shor_order_finding_attempt(
        N=15,
        a=2,
        num_control_qubits=8,
        rng=np.random.default_rng(2),
        postprocess_mode="ekera",
        ekera_config=config,
        standard_backend=ANALYTIC_STANDARD_BACKEND,
        analytic_window=20,
    )

    assert result["order"] == 4
    assert result["ekera_config"] == config.to_dict()


def test_standard_even_number_shortcuts_immediately():
    result = shor_attempt(N=12, rng=np.random.default_rng(123))
    assert result["success"] is True
    assert result["factors"] == (2, 6)
    assert result["algorithm"] == "standard"


def test_standard_perfect_power_shortcuts_before_quantum_step():
    result = shor_attempt(N=49, rng=np.random.default_rng(123))
    assert result["success"] is True
    assert result["factors"] == (7, 7)


def test_standard_nontrivial_gcd_shortcuts_before_quantum_step():
    result = shor_attempt(N=15, a=3, rng=np.random.default_rng(123))
    assert result["success"] is True
    assert result["factors"] in [(3, 5), (5, 3)]


def test_standard_shor_attempt_rejects_invalid_postprocess_mode():
    with pytest.raises(ValueError, match="postprocess_mode"):
        shor_attempt(N=15, postprocess_mode="invalid", rng=np.random.default_rng(123))


def test_standard_shor_factor_one_shot_defaults_to_single_attempt(monkeypatch):
    calls = []

    def fake_shor_attempt(
        N,
        a=None,
        num_control_qubits=None,
        rng=None,
        postprocess_mode="one_shot",
        error_config=None,
        standard_backend="statevector",
        analytic_window=100,
        num_work_qubits=None,
    ):
        calls.append((postprocess_mode, error_config, standard_backend, analytic_window))
        return {
            "algorithm": "standard",
            "N": N,
            "postprocess_mode": postprocess_mode,
            "error_config": {"measurement_bitflip": False},
            "success": False,
            "reason": "order/factor extraction failed",
        }

    monkeypatch.setattr(standard_shor_module, "shor_attempt", fake_shor_attempt)

    result = shor_factor(N=21, postprocess_mode="one_shot", rng=np.random.default_rng(123))

    assert result["success"] is False
    assert result["algorithm"] == "standard"
    assert len(calls) == 1
    assert calls[0][0] == "one_shot"
    assert calls[0][1] == ErrorConfig()
    assert calls[0][2] == "statevector"
    assert calls[0][3] == 100
