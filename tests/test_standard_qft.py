import numpy as np
import pytest

from shor_standard.qft import (
    apply_inverse_qft_gatewise_to_control,
    apply_inverse_qft_to_control,
    apply_qft_to_control,
    inverse_qft_rotation_locations,
    inverse_qft_matrix,
    qft_matrix,
)


def test_qft_matrix_is_unitary():
    qft = qft_matrix(3)
    np.testing.assert_allclose(qft.conj().T @ qft, np.eye(8), atol=1e-12)


def test_inverse_qft_matrix_undoes_qft_matrix():
    qft = qft_matrix(2)
    inv_qft = inverse_qft_matrix(2)

    np.testing.assert_allclose(inv_qft @ qft, np.eye(4), atol=1e-12)


def test_apply_qft_and_inverse_qft_round_trip_control_axis():
    psi = np.array(
        [
            [1.0 + 0.0j, 0.0 + 0.0j],
            [0.0 + 1.0j, 1.0 + 0.0j],
            [0.5 + 0.0j, 0.0 - 0.5j],
            [0.25 + 0.0j, 0.25 + 0.0j],
        ],
        dtype=complex,
    )

    out = apply_inverse_qft_to_control(apply_qft_to_control(psi, 2), 2)
    np.testing.assert_allclose(out, psi, atol=1e-12)


def test_inverse_qft_maps_exact_phase_state_to_integer_label():
    num_control_qubits = 3
    Q = 2**num_control_qubits
    target_label = 3
    labels = np.arange(Q)
    phase_state = np.exp(2j * np.pi * labels * target_label / Q) / np.sqrt(Q)

    out = apply_inverse_qft_to_control(phase_state, num_control_qubits)

    expected = np.zeros(Q, dtype=complex)
    expected[target_label] = 1.0
    np.testing.assert_allclose(out, expected, atol=1e-12)


def test_qft_rejects_nonpositive_qubit_count():
    with pytest.raises(ValueError, match="num_qubits"):
        qft_matrix(0)


def test_apply_inverse_qft_rejects_wrong_control_dimension():
    with pytest.raises(ValueError, match="first dimension"):
        apply_inverse_qft_to_control(np.zeros((3, 2), dtype=complex), 2)


def test_inverse_qft_rotation_locations_have_expected_count_and_scaling():
    ideal = inverse_qft_rotation_locations(4)
    overrotated = inverse_qft_rotation_locations(
        4,
        coherent_overrotation=0.2,
    )

    assert len(ideal) == 4 * 3 // 2
    assert [(target, control) for target, control, _ in ideal] == [
        (2, 3),
        (1, 3),
        (1, 2),
        (0, 3),
        (0, 2),
        (0, 1),
    ]
    np.testing.assert_allclose(
        [angle for _, _, angle in overrotated],
        1.2 * np.array([angle for _, _, angle in ideal]),
    )


def test_gatewise_inverse_qft_matches_fast_ideal_path_at_zero_error():
    rng = np.random.default_rng(123)
    psi = rng.normal(size=(16, 3)) + 1j * rng.normal(size=(16, 3))

    expected = apply_inverse_qft_to_control(psi, 4)
    actual = apply_inverse_qft_gatewise_to_control(
        psi,
        4,
        coherent_overrotation=0.0,
    )

    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_gatewise_inverse_qft_coherent_error_changes_state_but_preserves_norm():
    rng = np.random.default_rng(321)
    psi = rng.normal(size=8) + 1j * rng.normal(size=8)
    psi /= np.linalg.norm(psi)

    ideal = apply_inverse_qft_gatewise_to_control(psi, 3)
    noisy = apply_inverse_qft_gatewise_to_control(
        psi,
        3,
        coherent_overrotation=0.15,
    )

    assert not np.allclose(noisy, ideal)
    assert np.isclose(np.linalg.norm(noisy), 1.0)


def test_inverse_qft_rotation_locations_reject_nonfinite_error():
    with pytest.raises(ValueError, match="finite"):
        inverse_qft_rotation_locations(3, coherent_overrotation=np.nan)


class ZeroNormalRng:
    def __init__(self):
        self.calls = []

    def normal(self, location, scale):
        self.calls.append((location, scale))
        return 0.0


def test_gatewise_inverse_qft_samples_one_gaussian_error_per_controlled_rotation():
    num_control_qubits = 4
    sigma = 0.125
    rng = ZeroNormalRng()
    state_rng = np.random.default_rng(456)
    psi = state_rng.normal(size=16) + 1j * state_rng.normal(size=16)
    psi /= np.linalg.norm(psi)

    expected = apply_inverse_qft_gatewise_to_control(psi, num_control_qubits)
    actual = apply_inverse_qft_gatewise_to_control(
        psi,
        num_control_qubits,
        two_qubit_angle_error_stddev=sigma,
        rng=rng,
    )

    assert rng.calls == [(0.0, sigma)] * (
        num_control_qubits * (num_control_qubits - 1) // 2
    )
    np.testing.assert_allclose(actual, expected, atol=1e-12)


@pytest.mark.parametrize("value", [-0.1, np.nan, np.inf])
def test_gatewise_inverse_qft_rejects_invalid_gaussian_angle_stddev(value):
    with pytest.raises(ValueError, match="two_qubit_angle_error_stddev"):
        apply_inverse_qft_gatewise_to_control(
            np.ones(4, dtype=complex) / 2.0,
            2,
            two_qubit_angle_error_stddev=value,
        )
