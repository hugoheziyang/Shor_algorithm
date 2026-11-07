import numpy as np
import pytest

from shor_common.modular_unitaries import (
    MODULAR_BLOCKS_WORK_UNITARY_EXTENSION,
    register_size,
    validate_work_register_size,
    work_dim,
    validate_multiplier,
    modmul_label,
    modmul_power_label,
    apply_modmul_state,
    apply_modmul_power_state,
    modular_block_layout,
    modmul_permutation,
)


def basis_state(index: int, dim: int) -> np.ndarray:
    psi = np.zeros(dim, dtype=complex)
    psi[index] = 1.0
    return psi


def test_register_size_and_work_dim_for_15():
    assert register_size(15) == 4
    assert work_dim(15) == 16


def test_register_size_and_work_dim_for_21():
    assert register_size(21) == 5
    assert work_dim(21) == 32


def test_work_dim_accepts_padded_work_register():
    assert validate_work_register_size(21, 6) == 6
    assert work_dim(21, num_work_qubits=6) == 64


def test_work_dim_rejects_too_small_work_register():
    with pytest.raises(ValueError, match="ceil"):
        work_dim(21, num_work_qubits=4)


def test_validate_multiplier_accepts_coprime():
    validate_multiplier(2, 15)


def test_validate_multiplier_rejects_non_coprime():
    with pytest.raises(ValueError):
        validate_multiplier(3, 15)


def test_modmul_label_basic_orbit_for_N15_a2():
    assert modmul_label(1, 2, 15) == 2
    assert modmul_label(2, 2, 15) == 4
    assert modmul_label(4, 2, 15) == 8
    assert modmul_label(8, 2, 15) == 1


def test_modmul_label_leaves_unused_state_fixed():
    # For N=15 the work dimension is 16, so |15> is unused and should be fixed.
    assert modmul_label(15, 2, 15) == 15


def test_modmul_label_leaves_padded_fixed_work_states_fixed():
    assert modmul_label(40, 2, 21, num_work_qubits=6) == 40


def test_modmul_power_label_matches_expected_power():
    # 2^2 mod 15 = 4, so U_2^2 should act like multiplication by 4 mod 15.
    assert modmul_power_label(1, 2, 2, 15) == 4
    assert modmul_power_label(2, 2, 2, 15) == 8


def test_apply_modmul_state_on_basis_state():
    M = work_dim(15)
    psi = basis_state(1, M)
    out = apply_modmul_state(psi, 2, 15)

    expected = basis_state(2, M)
    np.testing.assert_allclose(out, expected)


def test_apply_modmul_power_state_on_basis_state():
    M = work_dim(15)
    psi = basis_state(1, M)

    # U_2^2 |1> = |4>
    out = apply_modmul_power_state(psi, a=2, power=2, N=15)
    expected = basis_state(4, M)

    np.testing.assert_allclose(out, expected)


def test_apply_modmul_power_matches_repeated_application():
    M = work_dim(15)
    psi = basis_state(1, M)

    repeated = apply_modmul_state(apply_modmul_state(psi, 2, 15), 2, 15)
    powered = apply_modmul_power_state(psi, a=2, power=2, N=15)

    np.testing.assert_allclose(powered, repeated)


def test_apply_modmul_state_uses_padded_work_dimension():
    M = work_dim(21, num_work_qubits=6)
    psi = basis_state(1, M)
    out = apply_modmul_state(psi, 2, 21, num_work_qubits=6)

    expected = basis_state(2, M)
    np.testing.assert_allclose(out, expected)


def test_apply_modmul_state_applies_phase_only_to_padded_states():
    M = work_dim(15, num_work_qubits=5)
    psi = (basis_state(1, M) + basis_state(20, M)) / np.sqrt(2.0)

    out = apply_modmul_state(
        psi,
        a=2,
        N=15,
        num_work_qubits=5,
        padding_phase_radians=np.pi / 2.0,
    )

    expected = (
        basis_state(2, M) + (1j * basis_state(20, M))
    ) / np.sqrt(2.0)
    np.testing.assert_allclose(out, expected)


def test_apply_modmul_power_scales_padded_phase_by_power():
    M = work_dim(15, num_work_qubits=5)
    psi = basis_state(20, M)

    out = apply_modmul_power_state(
        psi,
        a=2,
        power=3,
        N=15,
        num_work_qubits=5,
        padding_phase_radians=np.pi / 2.0,
    )

    np.testing.assert_allclose(out, -1j * psi)


def test_phased_padding_power_matches_repeated_base_unitary():
    M = work_dim(15, num_work_qubits=5)
    psi = (basis_state(1, M) + basis_state(20, M)) / np.sqrt(2.0)
    theta = 0.37

    repeated = apply_modmul_state(
        apply_modmul_state(
            psi,
            a=2,
            N=15,
            num_work_qubits=5,
            padding_phase_radians=theta,
        ),
        a=2,
        N=15,
        num_work_qubits=5,
        padding_phase_radians=theta,
    )
    powered = apply_modmul_power_state(
        psi,
        a=2,
        power=2,
        N=15,
        num_work_qubits=5,
        padding_phase_radians=theta,
    )

    np.testing.assert_allclose(powered, repeated)


def test_modular_block_layout_reports_complete_blocks_and_tail():
    assert modular_block_layout(21, num_work_qubits=6) == (3, 1)


def test_modular_block_extension_preserves_block_and_multiplies_residue():
    extension = MODULAR_BLOCKS_WORK_UNITARY_EXTENSION

    assert modmul_label(
        48,
        11,
        21,
        num_work_qubits=6,
        work_unitary_extension=extension,
    ) == 45
    assert modmul_label(
        27,
        11,
        21,
        num_work_qubits=6,
        work_unitary_extension=extension,
    ) == 24
    assert modmul_label(
        63,
        11,
        21,
        num_work_qubits=6,
        work_unitary_extension=extension,
    ) == 63


def test_modular_block_extension_is_a_permutation():
    permutation = modmul_permutation(
        11,
        21,
        num_work_qubits=6,
        work_unitary_extension=MODULAR_BLOCKS_WORK_UNITARY_EXTENSION,
    )

    np.testing.assert_array_equal(np.sort(permutation), np.arange(64))


def test_modular_block_extension_phases_only_residual_tail():
    M = work_dim(21, num_work_qubits=6)
    psi = (
        basis_state(48, M) + basis_state(63, M)
    ) / np.sqrt(2.0)

    out = apply_modmul_state(
        psi,
        a=11,
        N=21,
        num_work_qubits=6,
        padding_phase_radians=np.pi / 2.0,
        work_unitary_extension=MODULAR_BLOCKS_WORK_UNITARY_EXTENSION,
    )

    expected = (
        basis_state(45, M) + 1j * basis_state(63, M)
    ) / np.sqrt(2.0)
    np.testing.assert_allclose(out, expected)


def test_modular_block_power_matches_repeated_base_unitary():
    M = work_dim(21, num_work_qubits=6)
    psi = (
        basis_state(27, M) + basis_state(48, M) + basis_state(63, M)
    ) / np.sqrt(3.0)
    theta = 0.37
    kwargs = dict(
        a=11,
        N=21,
        num_work_qubits=6,
        padding_phase_radians=theta,
        work_unitary_extension=MODULAR_BLOCKS_WORK_UNITARY_EXTENSION,
    )

    repeated = apply_modmul_state(apply_modmul_state(psi, **kwargs), **kwargs)
    powered = apply_modmul_power_state(psi, power=2, **kwargs)

    np.testing.assert_allclose(powered, repeated)


def test_modular_block_extension_matches_identity_extension_when_D_is_zero():
    M = work_dim(21)
    rng = np.random.default_rng(123)
    psi = rng.normal(size=M) + 1j * rng.normal(size=M)
    psi /= np.linalg.norm(psi)

    identity_out = apply_modmul_state(
        psi,
        a=11,
        N=21,
        padding_phase_radians=0.41,
    )
    modular_blocks_out = apply_modmul_state(
        psi,
        a=11,
        N=21,
        padding_phase_radians=0.41,
        work_unitary_extension=MODULAR_BLOCKS_WORK_UNITARY_EXTENSION,
    )

    np.testing.assert_allclose(modular_blocks_out, identity_out)
