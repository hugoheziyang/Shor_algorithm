"""Work-register basis frames used by the statevector simulators."""

from __future__ import annotations

import numpy as np


COMPUTATIONAL_WORK_REGISTER_FRAME = "computational"
HADAMARD_WORK_REGISTER_FRAME = "hadamard"
WORK_REGISTER_FRAME_CHOICES = (
    COMPUTATIONAL_WORK_REGISTER_FRAME,
    HADAMARD_WORK_REGISTER_FRAME,
)


def validate_work_register_frame(work_register_frame: str) -> str:
    frame = str(work_register_frame)
    if frame not in WORK_REGISTER_FRAME_CHOICES:
        choices = ", ".join(WORK_REGISTER_FRAME_CHOICES)
        raise ValueError(f"work_register_frame must be one of: {choices}")
    return frame


def apply_work_register_hadamards(state: np.ndarray) -> np.ndarray:
    """Apply H tensor ... tensor H without constructing a dense matrix."""
    state = np.asarray(state, dtype=complex)
    if state.ndim != 1:
        raise ValueError("work-register state must be a 1D array")
    dimension = state.shape[0]
    if dimension < 1 or (dimension & (dimension - 1)) != 0:
        raise ValueError("work-register dimension must be a positive power of two")

    out = state.copy()
    block_size = 2
    inverse_sqrt_two = 1.0 / np.sqrt(2.0)
    while block_size <= dimension:
        half = block_size // 2
        blocks = out.reshape(-1, block_size)
        lower = blocks[:, :half].copy()
        upper = blocks[:, half:].copy()
        blocks[:, :half] = (lower + upper) * inverse_sqrt_two
        blocks[:, half:] = (lower - upper) * inverse_sqrt_two
        block_size *= 2
    return out


def apply_work_register_frame(
    state: np.ndarray,
    work_register_frame: str = COMPUTATIONAL_WORK_REGISTER_FRAME,
) -> np.ndarray:
    """Transform a work state into or out of the selected self-inverse frame."""
    frame = validate_work_register_frame(work_register_frame)
    state = np.asarray(state, dtype=complex)
    if state.ndim != 1:
        raise ValueError("work-register state must be a 1D array")
    if frame == COMPUTATIONAL_WORK_REGISTER_FRAME:
        return state.copy()
    return apply_work_register_hadamards(state)
