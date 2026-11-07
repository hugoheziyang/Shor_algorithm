"""Shared utilities for the Shor simulators."""

from .errors import ErrorConfig
from .control_errors import ControlError, control_error_location, control_error_locations
from .modular_unitaries import register_size, work_dim
from .shor_utils import default_num_phase_bits
from .work_register_frames import (
    COMPUTATIONAL_WORK_REGISTER_FRAME,
    HADAMARD_WORK_REGISTER_FRAME,
    WORK_REGISTER_FRAME_CHOICES,
    apply_work_register_frame,
    apply_work_register_hadamards,
    validate_work_register_frame,
)

__all__ = [
    "ErrorConfig",
    "ControlError",
    "control_error_location",
    "control_error_locations",
    "COMPUTATIONAL_WORK_REGISTER_FRAME",
    "HADAMARD_WORK_REGISTER_FRAME",
    "WORK_REGISTER_FRAME_CHOICES",
    "apply_work_register_frame",
    "apply_work_register_hadamards",
    "default_num_phase_bits",
    "register_size",
    "validate_work_register_frame",
    "work_dim",
]
