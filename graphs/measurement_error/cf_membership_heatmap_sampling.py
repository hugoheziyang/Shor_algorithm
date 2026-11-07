from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from graphs.measurement_error.kitaev_eigenphase_sampling import (
    KITAEV_BACKEND_CHOICES as KITAEV_BACKEND_CHOICES,
    KITAEV_EIGENPHASE_BACKEND as KITAEV_EIGENPHASE_BACKEND,
    KITAEV_STATEVECTOR_BACKEND as KITAEV_STATEVECTOR_BACKEND,
    simulate_kitaev_cf_membership_from_order,
)
from graphs.measurement_error.plot_noisy_cf_membership_vs_order import (
    simulate_noisy_cf_membership_vs_order,
)
from graphs.measurement_error.plot_order_recovery_success_vs_order import (
    STANDARD_ALGORITHM,
    OrderRecoveryInstance,
)
from shor_common.errors import format_measurement_bitflip_probability
from shor_standard.backends import ANALYTIC_STANDARD_BACKEND


@dataclass(frozen=True)
class MembershipDifferenceCounts:
    instance: OrderRecoveryInstance
    measurement_error_probability: float
    standard_inside_trials: int
    kitaev_inside_trials: int


def simulate_eigenphase_membership_difference_counts(
    instances: list[OrderRecoveryInstance],
    probability_values: list[float],
    num_phase_bits: int,
    trials_per_cell: int,
    rng: np.random.Generator,
    standard_backend: str = ANALYTIC_STANDARD_BACKEND,
    analytic_window: int = 100,
    show_progress: bool = False,
) -> list[MembershipDifferenceCounts]:
    """Simulate standard membership and fast eigenphase-level Kitaev membership."""
    counts = []
    for probability_index, probability in enumerate(probability_values, start=1):
        if show_progress:
            print(
                "Simulating p="
                f"{format_measurement_bitflip_probability(probability)} "
                f"({probability_index}/{len(probability_values)})...",
                flush=True,
            )
        probability_rng = np.random.default_rng(int(rng.integers(0, 2**63 - 1)))
        standard_results = simulate_noisy_cf_membership_vs_order(
            instances=instances,
            algorithms=[STANDARD_ALGORITHM],
            num_phase_bits=num_phase_bits,
            measurement_error_probability=probability,
            trials_per_instance=trials_per_cell,
            rng=np.random.default_rng(int(probability_rng.integers(0, 2**63 - 1))),
            standard_backend=standard_backend,
            analytic_window=analytic_window,
        )
        standard_by_order = {
            result.instance.true_order: result for result in standard_results
        }
        for instance in instances:
            kitaev_inside_trials = simulate_kitaev_cf_membership_from_order(
                order=instance.true_order,
                num_phase_bits=num_phase_bits,
                measurement_error_probability=probability,
                trials=trials_per_cell,
                rng=np.random.default_rng(int(probability_rng.integers(0, 2**63 - 1))),
            )
            counts.append(
                MembershipDifferenceCounts(
                    instance=instance,
                    measurement_error_probability=probability,
                    standard_inside_trials=standard_by_order[
                        instance.true_order
                    ].inside_trials,
                    kitaev_inside_trials=kitaev_inside_trials,
                )
            )
    return counts
