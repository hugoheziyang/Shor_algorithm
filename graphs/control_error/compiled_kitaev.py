"""Compiled-feedback circuits for probability and initial-slope diagnostics.

Each round has H_prep, CU, one feedback phase (except the first executed
round), and H_final. A retained zero-angle phase has the same two neighboring
gaps as a nonzero phase. The final H and ideal Z measurement represent an
ideal X-basis measurement, with no intervening error opportunity.
"""

from dataclasses import dataclass

import numpy as np

from shor_common.control_errors import apply_control_pauli
from shor_one_qubit.gates import H, phase
from shor_one_qubit.kitaev_pe import feedback_angle
from shor_one_qubit.state_ops import (
    apply_control_gate,
    apply_controlled_work_operator,
    make_joint_state,
    measure_control,
)

from .common import _integer


GAPS = ("before_cu", "before_feedback", "before_h")
POSITIONS = {
    "before_cu": "after preparation H, before CU",
    "before_feedback": "after CU, before the single compiled feedback rotation",
    "before_h": "before final H (after compiled feedback, or directly after CU in round t)",
}


@dataclass(frozen=True)
class CompiledKitaevSite:
    round_index: int
    gap: str
    regions: tuple[str, ...]
    pauli: str = "X"

    def __post_init__(self):
        object.__setattr__(
            self, "round_index", _integer(self.round_index, "round_index")
        )
        if self.gap not in GAPS:
            raise ValueError("unknown compiled Kitaev gap")
        if not self.regions or any(
            region not in ("1", "2", "3A") for region in self.regions
        ):
            raise ValueError("compiled Kitaev sites require region 1, 2, or 3A")
        pauli = str(self.pauli).upper()
        if pauli not in ("X", "Y", "Z"):
            raise ValueError("pauli must be X, Y, or Z")
        object.__setattr__(self, "pauli", pauli)

    def location(self):
        return {
            "site_label": f"round{self.round_index}:{self.gap}",
            "kitaev_round": self.round_index,
            "gap": self.gap,
            "region": self.regions[0],
            "region_aliases": list(self.regions),
            "kitaev_position": POSITIONS[self.gap],
        }


def compiled_kitaev_sites(config):
    """Select the union of case-labelled gaps, never duplicating a shared gap.

    Cases 2 and 3A share the CU-to-feedback gap, or CU-to-H in round t.
    If both are selected, counts attribute that gap to case 2. Case 3A adds
    the feedback-to-H gap in each remaining round.
    There are no compiled 3B sites: the final measurement has no post-H noise.
    """
    feedback_enabled = 3 in config.cases and config.region in ("all", "3A")
    shared_regions = tuple(
        region
        for region, enabled in (("2", 2 in config.cases), ("3A", feedback_enabled))
        if enabled
    )
    sites = []
    for j in range(config.num_bits, 0, -1):
        if 1 in config.cases:
            sites.append(CompiledKitaevSite(j, "before_cu", ("1",)))
        if shared_regions:
            gap = "before_h" if j == config.num_bits else "before_feedback"
            sites.append(CompiledKitaevSite(j, gap, shared_regions))
        if feedback_enabled and j < config.num_bits:
            sites.append(CompiledKitaevSite(j, "before_h", ("3A",)))
    return tuple(sites)


def compiled_kitaev_round_state(
    work, power_op, j, num_bits, bits, errors=(), *, work_noise=None
):
    """Return the premeasurement state, with optional work noise after CU."""
    if not 1 <= j <= num_bits or len(bits) != num_bits:
        raise ValueError("invalid round or bit-history length")

    def insert(state, gap):
        for error in errors:
            if error.round_index == j and error.gap == gap:
                state = apply_control_pauli(state, 0, error.pauli, 1)
        return state

    state = apply_control_gate(make_joint_state(work), H())
    state = insert(state, "before_cu")
    state = apply_controlled_work_operator(state, power_op)
    if work_noise is not None:
        state = work_noise(state)
    if j < num_bits:
        state = insert(state, "before_feedback")
        state = apply_control_gate(state, phase(feedback_angle(bits, j)))
    state = insert(state, "before_h")
    return apply_control_gate(state, H())


def sample_compiled_kitaev_outcome(
    power_factory, num_bits, errors, rng, *, initial_work_state=None, work_noise=None
):
    """Sample compiled QPE, defaulting to a one-dimensional eigenphase state."""
    for error in errors:
        if error.round_index > num_bits:
            raise ValueError("compiled error round exceeds num_bits")
        if error.round_index == num_bits and error.gap == "before_feedback":
            raise ValueError("round t has no feedback rotation")
    bits = [None] * num_bits
    work = (
        np.ones(1, dtype=complex) if initial_work_state is None else initial_work_state
    )
    for j in range(num_bits, 0, -1):
        state = compiled_kitaev_round_state(
            work,
            power_factory(2 ** (j - 1)),
            j,
            num_bits,
            bits,
            errors,
            work_noise=work_noise,
        )
        bit, collapsed = measure_control(state, rng=rng)
        bits[j - 1] = bit
        work = collapsed[bit].copy()
    return sum(bit << (num_bits - 1 - i) for i, bit in enumerate(bits))
