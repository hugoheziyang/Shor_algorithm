from __future__ import annotations

import argparse
from collections.abc import Iterable

from shor_common.modular_unitaries import (
    IDENTITY_WORK_UNITARY_EXTENSION,
    MODULAR_BLOCKS_WORK_UNITARY_EXTENSION,
    WORK_UNITARY_EXTENSION_CHOICES,
    modular_block_layout,
    register_size,
    validate_work_register_size,
    validate_work_unitary_extension,
)
from shor_common.work_register_frames import (
    COMPUTATIONAL_WORK_REGISTER_FRAME,
    HADAMARD_WORK_REGISTER_FRAME,
    WORK_REGISTER_FRAME_CHOICES,
    validate_work_register_frame,
)


def _extract_N_values(instances_or_N_values: Iterable[object]) -> list[int]:
    N_values = [
        int(getattr(item, "N", item))
        for item in instances_or_N_values
    ]
    if not N_values:
        raise ValueError("at least one modulus N is required")
    return N_values


def max_required_work_qubits(instances_or_N_values: Iterable[object]) -> int:
    """
    Return the smallest common work-register size covering every supplied N.
    """
    return max(register_size(N) for N in _extract_N_values(instances_or_N_values))


def resolve_work_qubits(
    instances_or_N_values: Iterable[object],
    requested_work_qubits: int | None = None,
    fixed_work_register: bool = False,
    extra_work_qubits: int | None = None,
) -> int | None:
    """
    Resolve the work-register mode for a depolarizing-error sweep.

    Returning None means each instance uses its own minimal ceil(log2 N) work
    register. Returning an integer means every instance uses that common L.
    """
    N_values = _extract_N_values(instances_or_N_values)
    if extra_work_qubits is not None:
        if requested_work_qubits is not None or fixed_work_register:
            raise ValueError(
                "extra_work_qubits cannot be combined with work_qubits or "
                "fixed_work_register"
            )
        extra = int(extra_work_qubits)
        if extra < 0:
            raise ValueError("extra_work_qubits must be >= 0")
        return max(register_size(N) for N in N_values) + extra

    if requested_work_qubits is None and not fixed_work_register:
        return None

    num_work_qubits = (
        max(register_size(N) for N in N_values)
        if requested_work_qubits is None
        else int(requested_work_qubits)
    )
    for N in N_values:
        validate_work_register_size(N, num_work_qubits)
    return num_work_qubits


def effective_work_qubits_for_N(
    N: int,
    num_work_qubits: int | None = None,
) -> int:
    return validate_work_register_size(N, num_work_qubits)


def work_register_display_label(num_work_qubits: int | None) -> str:
    if num_work_qubits is None:
        return "minimal L = ceil(log2 N) per instance"
    return f"fixed L = {num_work_qubits} work qubits"


def work_register_filename_segment(num_work_qubits: int | None) -> str:
    if num_work_qubits is None:
        return ""
    return f"_fixed_work_L{num_work_qubits}"


def work_register_frame_display_label(work_register_frame: str) -> str:
    frame = validate_work_register_frame(work_register_frame)
    if frame == HADAMARD_WORK_REGISTER_FRAME:
        return "Hadamard frame: H^(tensor n) U^m H^(tensor n)"
    return "computational work-register frame"


def work_register_frame_filename_segment(work_register_frame: str) -> str:
    frame = validate_work_register_frame(work_register_frame)
    return "" if frame == COMPUTATIONAL_WORK_REGISTER_FRAME else "_frame_hadamard"


def add_work_register_frame_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--work-register-frame",
        choices=WORK_REGISTER_FRAME_CHOICES,
        default=COMPUTATIONAL_WORK_REGISTER_FRAME,
        help=(
            "Use the existing computational frame or initialize H^(tensor n)|1> "
            "and apply explicit H^(tensor n) U^m H^(tensor n) controlled blocks."
        ),
    )


def work_unitary_extension_display_label(
    N: int,
    num_work_qubits: int | None,
    work_unitary_extension: str,
    extra_work_qubits: int | None = None,
) -> str:
    extension = validate_work_unitary_extension(work_unitary_extension)
    effective_qubits = effective_work_qubits_for_N(N, num_work_qubits)
    extra = effective_qubits - register_size(N)
    if extension == IDENTITY_WORK_UNITARY_EXTENSION:
        return f"identity padding extension (D = {extra})"
    complete_blocks, residual_size = modular_block_layout(N, effective_qubits)
    return (
        "modular-block extension "
        f"(D = {extra}, K = {complete_blocks}, R = {residual_size})"
    )


def work_unitary_extension_filename_segment(
    work_unitary_extension: str,
    extra_work_qubits: int | None = None,
) -> str:
    extension = validate_work_unitary_extension(work_unitary_extension)
    mode_segment = (
        "_modblocks"
        if extension == MODULAR_BLOCKS_WORK_UNITARY_EXTENSION
        else ""
    )
    extra_segment = (
        "" if extra_work_qubits is None else f"_D{int(extra_work_qubits)}"
    )
    return mode_segment + extra_segment


def add_work_unitary_extension_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--work-unitary-extension",
        choices=WORK_UNITARY_EXTENSION_CHOICES,
        default=IDENTITY_WORK_UNITARY_EXTENSION,
        help=(
            "How modular multiplication extends beyond the first N labels. "
            "'identity' phases every label y >= N; 'modular-blocks' applies "
            "modular multiplication in every complete N-state block and "
            "phases only the final incomplete tail."
        ),
    )


def add_work_register_arguments(
    parser: argparse.ArgumentParser,
    include_extra_work_qubits: bool = False,
    extra_work_qubits_nargs: str | int | None = None,
) -> None:
    parser.add_argument(
        "--work-qubits",
        type=int,
        default=None,
        help=(
            "Use a fixed work-register size L for every instance. "
            "L must satisfy 2^L >= N for all analyzed moduli."
        ),
    )
    parser.add_argument(
        "--fixed-work-register",
        action="store_true",
        help=(
            "Use one common work register sized by the largest analyzed N. "
            "Ignored when --work-qubits is supplied."
        ),
    )
    if include_extra_work_qubits:
        parser.add_argument(
            "--extra-work-qubits",
            type=int,
            nargs=extra_work_qubits_nargs,
            default=None,
            help=(
                "Use ceil(log2(N)) + D work qubits. Some plots accept more "
                "than one D for overlaid curves. Cannot be combined with "
                "--work-qubits or --fixed-work-register."
            ),
        )
