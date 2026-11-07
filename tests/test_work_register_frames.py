import numpy as np
import pytest

from shor_common.work_register_frames import (
    COMPUTATIONAL_WORK_REGISTER_FRAME,
    HADAMARD_WORK_REGISTER_FRAME,
    apply_work_register_frame,
    apply_work_register_hadamards,
    validate_work_register_frame,
)


def test_work_register_hadamards_map_basis_state_and_are_self_inverse():
    state = np.array([0.0, 1.0, 0.0, 0.0], dtype=complex)
    transformed = apply_work_register_hadamards(state)

    np.testing.assert_allclose(
        transformed,
        np.array([1.0, -1.0, 1.0, -1.0], dtype=complex) / 2.0,
    )
    np.testing.assert_allclose(
        apply_work_register_hadamards(transformed),
        state,
        atol=1e-12,
    )


def test_apply_work_register_frame_preserves_computational_state():
    state = np.array([1.0, 2.0j], dtype=complex)
    transformed = apply_work_register_frame(
        state,
        COMPUTATIONAL_WORK_REGISTER_FRAME,
    )

    np.testing.assert_array_equal(transformed, state)
    assert transformed is not state


def test_validate_work_register_frame_rejects_unknown_frame():
    assert validate_work_register_frame(HADAMARD_WORK_REGISTER_FRAME) == "hadamard"
    with pytest.raises(ValueError, match="work_register_frame"):
        validate_work_register_frame("fourier")


@pytest.mark.parametrize("dimension", [0, 3, 6])
def test_work_register_hadamards_require_power_of_two_dimension(dimension):
    with pytest.raises(ValueError, match="power of two"):
        apply_work_register_hadamards(np.zeros(dimension, dtype=complex))
