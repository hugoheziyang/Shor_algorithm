from __future__ import annotations

# ruff: noqa: E402

import argparse
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

MPLCONFIGDIR = Path("/tmp/matplotlib-shor")
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from graphs.measurement_error.kitaev_eigenphase_sampling import (
    KITAEV_BACKEND_CHOICES,
    KITAEV_EIGENPHASE_BACKEND,
)
from graphs.control_error.order_oracle import ExactOrderOracle, sample_coprime_bases
from graphs.measurement_error.plot_cf_membership_difference_heatmap import (
    build_probability_values,
    probability_filename_token,
)
from graphs.measurement_error.plot_order_recovery_success_difference_heatmap import (
    POSTPROCESS_CHOICES,
    _recovered_true_order,
    _sample_kitaev_noisy_bits,
    _sample_standard_noisy_bits,
    normalize_postprocess_modes,
    postprocess_display_label,
    validate_ekera_order_bit_bound_for_instances,
)
from graphs.measurement_error.plot_order_recovery_success_vs_order import (
    KITAEV_ALGORITHM,
    STANDARD_ALGORITHM,
    DEFAULT_MAX_STATEVECTOR_AMPLITUDES,
    OrderRecoveryInstance,
    validate_statevector_budget,
)
from shor_common.classical_post import (
    DEFAULT_EKERA_FREQUENCY_SEARCH_BOUND,
    DEFAULT_EKERA_SMOOTHNESS_MULTIPLIER,
    EkeraPostprocessingConfig,
    validate_ekera_postprocessing_config,
)
from shor_common.errors import format_measurement_bitflip_probability
from shor_common.modular_unitaries import register_size
from shor_common.shor_utils import default_num_phase_bits
from shor_standard.backends import (
    EIGENPHASE_STANDARD_BACKEND,
    STANDARD_BACKEND_CHOICES,
)


ALL_BASES_MODE = "all"
RANDOM_BASES_MODE = "random"
BASE_MODE_CHOICES = (ALL_BASES_MODE, RANDOM_BASES_MODE)
DEFAULT_MIN_PROBABILITY = 0.0
DEFAULT_MAX_PROBABILITY = 0.1
DEFAULT_NUM_PROBABILITY_POINTS = 11
DEFAULT_TRIALS_PER_BASE = 100
DEFAULT_TRIALS_PER_PROBABILITY = 1000


@dataclass(frozen=True)
class BaseRecoveryCounts:
    """Paired standard/Kitaev exact-order counts for one base."""

    a: int
    true_order: int
    paired_trials: int
    standard_successful_trials: int
    kitaev_successful_trials: int
    discordant_trials: int

    @property
    def standard_success_probability(self) -> float:
        if self.paired_trials == 0:
            return math.nan
        return self.standard_successful_trials / self.paired_trials

    @property
    def kitaev_success_probability(self) -> float:
        if self.paired_trials == 0:
            return math.nan
        return self.kitaev_successful_trials / self.paired_trials

    @property
    def difference(self) -> float:
        if self.paired_trials == 0:
            return math.nan
        return (
            self.standard_successful_trials - self.kitaev_successful_trials
        ) / self.paired_trials

    @property
    def difference_sum(self) -> int:
        return self.standard_successful_trials - self.kitaev_successful_trials


@dataclass(frozen=True)
class BaseAveragedRecoveryPoint:
    """One base-averaged comparison at a fixed measurement error probability."""

    measurement_error_probability: float
    postprocess_mode: str
    base_mode: str
    paired_trials: int
    standard_successful_trials: int
    kitaev_successful_trials: int
    discordant_trials: int
    base_counts: tuple[BaseRecoveryCounts, ...]

    @property
    def standard_success_probability(self) -> float:
        return self.standard_successful_trials / self.paired_trials

    @property
    def kitaev_success_probability(self) -> float:
        return self.kitaev_successful_trials / self.paired_trials

    @property
    def difference(self) -> float:
        return (
            self.standard_successful_trials - self.kitaev_successful_trials
        ) / self.paired_trials

    @property
    def difference_standard_error(self) -> float:
        """Return the paired Monte Carlo SE for the requested base average.

        Random-base mode includes randomness from selecting the base.  All-base
        mode conditions on the complete finite base set and combines only the
        within-base Monte Carlo variances.
        """
        if self.base_mode == RANDOM_BASES_MODE:
            return _sample_mean_standard_error(
                difference_sum=(
                    self.standard_successful_trials
                    - self.kitaev_successful_trials
                ),
                square_sum=self.discordant_trials,
                trials=self.paired_trials,
            )
        if self.base_mode == ALL_BASES_MODE:
            if not self.base_counts:
                return math.nan
            base_mean_variance = 0.0
            for counts in self.base_counts:
                standard_error = _sample_mean_standard_error(
                    difference_sum=counts.difference_sum,
                    square_sum=counts.discordant_trials,
                    trials=counts.paired_trials,
                )
                if not math.isfinite(standard_error):
                    return math.nan
                base_mean_variance += standard_error**2
            return math.sqrt(base_mean_variance) / len(self.base_counts)
        raise ValueError("unknown base mode")


def _sample_mean_standard_error(
    difference_sum: int,
    square_sum: int,
    trials: int,
) -> float:
    """Estimate the SE of a mean of paired differences in {-1, 0, 1}."""
    if trials < 2:
        return math.nan
    sample_variance = (
        square_sum - (difference_sum * difference_sum / trials)
    ) / (trials - 1)
    return math.sqrt(max(0.0, sample_variance) / trials)


def is_composite(n: int) -> bool:
    """Return whether n is a composite integer."""
    if n < 4:
        return False
    if n % 2 == 0:
        return True
    return any(n % factor == 0 for factor in range(3, math.isqrt(n) + 1, 2))


def build_coprime_base_instances(N: int) -> list[OrderRecoveryInstance]:
    """Build every eligible order-finding instance for one fixed modulus."""
    if not is_composite(N):
        raise ValueError(f"N={N} must be a composite integer >= 4")

    num_work_qubits = register_size(N)
    default_phase_bits = default_num_phase_bits(N)
    order_oracle = ExactOrderOracle(N)
    instances = [
        OrderRecoveryInstance(
            N=N,
            a=a,
            true_order=order_oracle.order(a),
            num_work_qubits=num_work_qubits,
            default_phase_bits=default_phase_bits,
        )
        for a in range(2, N - 1)
        if math.gcd(a, N) == 1
    ]
    if not instances:
        raise ValueError(
            f"N={N} has no eligible coprime bases satisfying 2 <= a <= N - 2"
        )
    return instances


def _new_mutable_counts(
    instances: list[OrderRecoveryInstance],
) -> dict[int, list[int]]:
    # Values are [trials, standard successes, Kitaev successes, discordances].
    return {instance.a: [0, 0, 0, 0] for instance in instances}


def _record_outcomes(
    mutable_counts: list[int],
    standard_success: bool,
    kitaev_success: bool,
) -> None:
    mutable_counts[0] += 1
    mutable_counts[1] += int(standard_success)
    mutable_counts[2] += int(kitaev_success)
    mutable_counts[3] += int(standard_success != kitaev_success)


def _freeze_base_counts(
    instances: list[OrderRecoveryInstance],
    mutable_counts: dict[int, list[int]],
) -> tuple[BaseRecoveryCounts, ...]:
    return tuple(
        BaseRecoveryCounts(
            a=instance.a,
            true_order=instance.true_order,
            paired_trials=mutable_counts[instance.a][0],
            standard_successful_trials=mutable_counts[instance.a][1],
            kitaev_successful_trials=mutable_counts[instance.a][2],
            discordant_trials=mutable_counts[instance.a][3],
        )
        for instance in instances
    )


def _sample_paired_bits(
    instance: OrderRecoveryInstance,
    num_phase_bits: int,
    measurement_error_probability: float,
    probability_rng: np.random.Generator,
    standard_backend: str,
    analytic_window: int,
    kitaev_backend: str,
) -> tuple[list[int], list[int]]:
    """Sample independent algorithm outcomes for the same selected base."""
    standard_rng = np.random.default_rng(
        int(probability_rng.integers(0, 2**63 - 1))
    )
    kitaev_rng = np.random.default_rng(
        int(probability_rng.integers(0, 2**63 - 1))
    )
    standard_bits = _sample_standard_noisy_bits(
        instance=instance,
        num_phase_bits=num_phase_bits,
        measurement_error_probability=measurement_error_probability,
        rng=standard_rng,
        standard_backend=standard_backend,
        analytic_window=analytic_window,
    )
    kitaev_bits = _sample_kitaev_noisy_bits(
        instance=instance,
        num_phase_bits=num_phase_bits,
        measurement_error_probability=measurement_error_probability,
        rng=kitaev_rng,
        kitaev_backend=kitaev_backend,
    )
    return standard_bits, kitaev_bits


def simulate_base_averaged_order_recovery(
    instances: list[OrderRecoveryInstance],
    probability_values: list[float],
    num_phase_bits: int,
    rng: np.random.Generator,
    base_mode: str = RANDOM_BASES_MODE,
    trials_per_base: int = DEFAULT_TRIALS_PER_BASE,
    trials_per_probability: int = DEFAULT_TRIALS_PER_PROBABILITY,
    postprocess_modes: list[str] | tuple[str, ...] | str | None = None,
    ekera_config: EkeraPostprocessingConfig | None = None,
    standard_backend: str = EIGENPHASE_STANDARD_BACKEND,
    analytic_window: int = 100,
    kitaev_backend: str = KITAEV_EIGENPHASE_BACKEND,
    show_progress: bool = False,
) -> list[BaseAveragedRecoveryPoint]:
    """Estimate standard and Kitaev exact-order success averaged over bases."""
    if not instances:
        raise ValueError("instances must be nonempty")
    if not probability_values:
        raise ValueError("probability_values must be nonempty")
    if num_phase_bits < 1:
        raise ValueError("num_phase_bits must be >= 1")
    if base_mode not in BASE_MODE_CHOICES:
        raise ValueError("unknown base mode")
    if trials_per_base < 1:
        raise ValueError("trials_per_base must be >= 1")
    if trials_per_probability < 1:
        raise ValueError("trials_per_probability must be >= 1")
    if standard_backend not in STANDARD_BACKEND_CHOICES:
        raise ValueError("unknown standard backend")
    if kitaev_backend not in KITAEV_BACKEND_CHOICES:
        raise ValueError("unknown Kitaev backend")
    if analytic_window < 0:
        raise ValueError("analytic_window must be >= 0")

    modes = normalize_postprocess_modes(postprocess_modes)
    ekera_config = validate_ekera_postprocessing_config(ekera_config)
    probabilities = [float(probability) for probability in probability_values]
    if len(set(probabilities)) != len(probabilities):
        raise ValueError("probability_values must be distinct")
    if len({instance.N for instance in instances}) != 1:
        raise ValueError("all instances must use the same N")
    if len({instance.a for instance in instances}) != len(instances):
        raise ValueError("instances must have distinct bases")

    points = []
    for probability_index, probability in enumerate(probabilities, start=1):
        if show_progress:
            print(
                "Simulating p="
                f"{format_measurement_bitflip_probability(probability)} "
                f"({probability_index}/{len(probabilities)})...",
                flush=True,
            )
        probability_rng = np.random.default_rng(int(rng.integers(0, 2**63 - 1)))
        counts_by_mode = {
            mode: _new_mutable_counts(instances) for mode in modes
        }

        if base_mode == ALL_BASES_MODE:
            selected_instances = (
                instance
                for instance in instances
                for _ in range(trials_per_base)
            )
        else:
            selected_instances = (
                instances[int(probability_rng.integers(0, len(instances)))]
                for _ in range(trials_per_probability)
            )

        for instance in selected_instances:
            standard_bits, kitaev_bits = _sample_paired_bits(
                instance=instance,
                num_phase_bits=num_phase_bits,
                measurement_error_probability=probability,
                probability_rng=probability_rng,
                standard_backend=standard_backend,
                analytic_window=analytic_window,
                kitaev_backend=kitaev_backend,
            )
            for mode in modes:
                standard_success = _recovered_true_order(
                    standard_bits,
                    instance,
                    mode,
                    ekera_config,
                )
                kitaev_success = _recovered_true_order(
                    kitaev_bits,
                    instance,
                    mode,
                    ekera_config,
                )
                _record_outcomes(
                    counts_by_mode[mode][instance.a],
                    standard_success,
                    kitaev_success,
                )

        for mode in modes:
            base_counts = _freeze_base_counts(instances, counts_by_mode[mode])
            points.append(
                BaseAveragedRecoveryPoint(
                    measurement_error_probability=probability,
                    postprocess_mode=mode,
                    base_mode=base_mode,
                    paired_trials=sum(count.paired_trials for count in base_counts),
                    standard_successful_trials=sum(
                        count.standard_successful_trials for count in base_counts
                    ),
                    kitaev_successful_trials=sum(
                        count.kitaev_successful_trials for count in base_counts
                    ),
                    discordant_trials=sum(
                        count.discordant_trials for count in base_counts
                    ),
                    base_counts=base_counts,
                )
            )
    return points


def simulate_random_base_averaged_order_recovery_for_number(
    N: int,
    probability_values: list[float],
    num_phase_bits: int,
    trials_per_probability: int,
    rng: np.random.Generator,
    postprocess_modes: list[str] | tuple[str, ...] | str | None = None,
    ekera_config: EkeraPostprocessingConfig | None = None,
    standard_backend: str = EIGENPHASE_STANDARD_BACKEND,
    analytic_window: int = 100,
    kitaev_backend: str = KITAEV_EIGENPHASE_BACKEND,
    show_progress: bool = False,
) -> list[BaseAveragedRecoveryPoint]:
    """Random-base estimator without enumerating every coprime base of N."""
    if not is_composite(N):
        raise ValueError(f"N={N} must be a composite integer >= 4")
    if not probability_values:
        raise ValueError("probability_values must be nonempty")
    if num_phase_bits < 1:
        raise ValueError("num_phase_bits must be >= 1")
    if trials_per_probability < 1:
        raise ValueError("trials_per_probability must be >= 1")
    if standard_backend not in STANDARD_BACKEND_CHOICES:
        raise ValueError("unknown standard backend")
    if kitaev_backend not in KITAEV_BACKEND_CHOICES:
        raise ValueError("unknown Kitaev backend")
    if analytic_window < 0:
        raise ValueError("analytic_window must be >= 0")

    modes = normalize_postprocess_modes(postprocess_modes)
    ekera_config = validate_ekera_postprocessing_config(ekera_config)
    probabilities = [float(probability) for probability in probability_values]
    if len(set(probabilities)) != len(probabilities):
        raise ValueError("probability_values must be distinct")

    order_oracle = ExactOrderOracle(N)
    num_work_qubits = register_size(N)
    instance_cache: dict[int, OrderRecoveryInstance] = {}
    points = []
    for probability_index, probability in enumerate(probabilities, start=1):
        if show_progress:
            print(
                "Simulating p="
                f"{format_measurement_bitflip_probability(probability)} "
                f"({probability_index}/{len(probabilities)})...",
                flush=True,
            )
        probability_rng = np.random.default_rng(int(rng.integers(0, 2**63 - 1)))
        sampled_bases = sample_coprime_bases(
            N,
            trials_per_probability,
            probability_rng,
        )
        counts_by_mode: dict[str, dict[int, list[int]]] = {
            mode: {} for mode in modes
        }
        for sampled_base in sampled_bases:
            a = int(sampled_base)
            if a not in instance_cache:
                instance_cache[a] = OrderRecoveryInstance(
                    N=N,
                    a=a,
                    true_order=order_oracle.order(a),
                    num_work_qubits=num_work_qubits,
                    default_phase_bits=default_num_phase_bits(N),
                )
            instance = instance_cache[a]
            standard_bits, kitaev_bits = _sample_paired_bits(
                instance=instance,
                num_phase_bits=num_phase_bits,
                measurement_error_probability=probability,
                probability_rng=probability_rng,
                standard_backend=standard_backend,
                analytic_window=analytic_window,
                kitaev_backend=kitaev_backend,
            )
            for mode in modes:
                standard_success = _recovered_true_order(
                    standard_bits,
                    instance,
                    mode,
                    ekera_config,
                )
                kitaev_success = _recovered_true_order(
                    kitaev_bits,
                    instance,
                    mode,
                    ekera_config,
                )
                mutable_counts = counts_by_mode[mode].setdefault(a, [0, 0, 0, 0])
                _record_outcomes(
                    mutable_counts,
                    standard_success,
                    kitaev_success,
                )

        for mode in modes:
            base_counts = tuple(
                BaseRecoveryCounts(
                    a=a,
                    true_order=instance_cache[a].true_order,
                    paired_trials=counts[0],
                    standard_successful_trials=counts[1],
                    kitaev_successful_trials=counts[2],
                    discordant_trials=counts[3],
                )
                for a, counts in sorted(counts_by_mode[mode].items())
            )
            points.append(
                BaseAveragedRecoveryPoint(
                    measurement_error_probability=probability,
                    postprocess_mode=mode,
                    base_mode=RANDOM_BASES_MODE,
                    paired_trials=trials_per_probability,
                    standard_successful_trials=sum(
                        count.standard_successful_trials for count in base_counts
                    ),
                    kitaev_successful_trials=sum(
                        count.kitaev_successful_trials for count in base_counts
                    ),
                    discordant_trials=sum(
                        count.discordant_trials for count in base_counts
                    ),
                    base_counts=base_counts,
                )
            )
    return points


def _points_for_mode(
    points: list[BaseAveragedRecoveryPoint],
    probability_values: list[float],
    postprocess_mode: str,
) -> list[BaseAveragedRecoveryPoint]:
    selected = {
        point.measurement_error_probability: point
        for point in points
        if point.postprocess_mode == postprocess_mode
    }
    if len(selected) != len(probability_values):
        raise ValueError("points do not form a complete unique probability grid")
    try:
        return [selected[float(probability)] for probability in probability_values]
    except KeyError as exc:
        raise ValueError(
            "points do not form a complete unique probability grid"
        ) from exc


def _sampling_display_label(
    base_mode: str,
    num_bases: int,
    trials_per_base: int,
    trials_per_probability: int,
) -> str:
    if base_mode == ALL_BASES_MODE:
        return f"all {num_bases} bases, {trials_per_base} trials per base and p"
    return (
        f"one uniform random base per paired trial from {num_bases} bases, "
        f"{trials_per_probability} trials per p"
    )


def plot_base_averaged_order_recovery_difference(
    output_path: Path,
    points: list[BaseAveragedRecoveryPoint],
    probability_values: list[float],
    N: int,
    num_bases: int,
    num_phase_bits: int,
    postprocess_mode: str,
    ekera_config: EkeraPostprocessingConfig,
    base_mode: str,
    trials_per_base: int,
    trials_per_probability: int,
    log_p_grid: bool = False,
    success_y_max: float | None = None,
    difference_y_max: float | None = None,
    difference_y_min: float | None = None,
) -> None:
    """Save absolute success curves and their standard-minus-Kitaev difference."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected = _points_for_mode(points, probability_values, postprocess_mode)
    probabilities = np.asarray(probability_values, dtype=float)
    standard = np.asarray(
        [point.standard_success_probability for point in selected], dtype=float
    )
    kitaev = np.asarray(
        [point.kitaev_success_probability for point in selected], dtype=float
    )
    differences = standard - kitaev
    standard_errors = np.asarray(
        [point.difference_standard_error for point in selected], dtype=float
    )
    half_widths = 1.96 * standard_errors

    fig, (success_ax, difference_ax) = plt.subplots(
        2,
        1,
        figsize=(10.5, 8.5),
        sharex=True,
        gridspec_kw={"height_ratios": [1.15, 1.0]},
        constrained_layout=True,
    )
    success_ax.plot(
        probabilities,
        standard,
        color="#A23B2A",
        marker="s",
        linewidth=1.8,
        markersize=5,
        label="Standard Shor",
    )
    success_ax.plot(
        probabilities,
        kitaev,
        color="#207F78",
        marker="o",
        linewidth=1.8,
        markersize=5,
        label="Kitaev",
    )
    success_ax.set_ylabel("Probability of recovering exact order r")
    success_ax.set_ylim(-0.03, 1.03 if success_y_max is None else success_y_max)
    success_ax.grid(True, alpha=0.25)
    success_ax.legend()

    difference_ax.axhline(0.0, color="#505050", linewidth=1.0, linestyle="--")
    difference_ax.plot(
        probabilities,
        differences,
        color="#5B3C88",
        marker="D",
        linewidth=1.8,
        markersize=4.5,
        label=r"$\Delta P_R=P_{\rm std}-P_{\rm Kit}$",
    )
    difference_ax.fill_between(
        probabilities,
        differences - half_widths,
        differences + half_widths,
        color="#5B3C88",
        alpha=0.18,
        label="95% Monte Carlo interval",
    )
    finite_extent = np.abs(differences) + np.nan_to_num(half_widths, nan=0.0)
    difference_limit = (
        max(0.05, min(1.0, 1.08 * float(np.max(finite_extent))))
        if difference_y_max is None
        else difference_y_max
    )
    difference_ax.set_ylim(
        -difference_limit if difference_y_min is None else difference_y_min,
        difference_limit,
    )
    difference_ax.set_xlabel("Independent measurement bit-flip probability p")
    difference_ax.set_ylabel(r"$\Delta P_R$")
    difference_ax.grid(True, alpha=0.25)
    difference_ax.legend()
    if log_p_grid:
        difference_ax.set_xscale("log")

    fig.suptitle(
        f"Base-Averaged Exact-Order Recovery for N={N}\n"
        f"{postprocess_display_label(postprocess_mode, ekera_config)}, "
        f"t={num_phase_bits}; "
        + _sampling_display_label(
            base_mode,
            num_bases,
            trials_per_base,
            trials_per_probability,
        ),
        fontsize=13,
    )
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _number_filename_token(value: float) -> str:
    return f"{value:.12g}".replace("-", "m").replace("+", "").replace(".", "p")


def output_filename_segment(
    N: int,
    standard_backend: str,
    kitaev_backend: str,
    num_phase_bits: int,
    probability_values: list[float],
    base_mode: str,
    trials_per_base: int,
    trials_per_probability: int,
    postprocess_mode: str,
    ekera_config: EkeraPostprocessingConfig,
    log_p_grid: bool = False,
    success_y_max: float | None = None,
    difference_y_max: float | None = None,
    difference_y_min: float | None = None,
) -> str:
    """Return a filename-safe description of a fixed-N comparison."""
    if not probability_values:
        raise ValueError("probability_values must be nonempty")
    trial_segment = (
        f"all_tpb{trials_per_base}"
        if base_mode == ALL_BASES_MODE
        else f"random_trials{trials_per_probability}"
    )
    ekera_segment = ""
    if postprocess_mode == "ekera":
        ekera_segment = (
            f"_B{ekera_config.frequency_search_bound}"
            f"_c{_number_filename_token(ekera_config.smoothness_multiplier)}"
            + (
                f"_m{ekera_config.order_bit_bound}"
                if ekera_config.order_bit_bound is not None
                else ""
            )
        )
    return (
        f"N{N}_standard_{standard_backend}_kitaev_{kitaev_backend}"
        f"_t{num_phase_bits}"
        f"_p_{probability_filename_token(probability_values[0])}"
        f"_{probability_filename_token(probability_values[-1])}"
        f"_n{len(probability_values)}_{trial_segment}"
        f"_post_{postprocess_mode}{ekera_segment}"
        f"{'_logp' if log_p_grid else ''}"
        + (
            f"_ymax{_number_filename_token(success_y_max)}"
            if success_y_max is not None
            else ""
        )
        + (
            f"_dymax{_number_filename_token(difference_y_max)}"
            if difference_y_max is not None
            else ""
        )
        + (
            f"_dymin{_number_filename_token(difference_y_min)}"
            if difference_y_min is not None
            else ""
        )
    )


def _format_optional_probability(value: float) -> str:
    return "nan" if not math.isfinite(value) else f"{value:.6f}"


def write_data_summary(
    output_path: Path,
    points: list[BaseAveragedRecoveryPoint],
    probability_values: list[float],
    instances: list[OrderRecoveryInstance],
    num_phase_bits: int,
    postprocess_mode: str,
    ekera_config: EkeraPostprocessingConfig,
    base_mode: str,
    trials_per_base: int,
    trials_per_probability: int,
    standard_backend: str,
    kitaev_backend: str,
    seed: int | None,
    log_p_grid: bool = False,
    success_y_max: float | None = None,
    difference_y_max: float | None = None,
    difference_y_min: float | None = None,
) -> None:
    """Write metadata, aggregate comparisons, and per-base counts."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    selected = _points_for_mode(points, probability_values, postprocess_mode)
    N = instances[0].N
    lines = [
        "Base-Averaged Standard-vs-Kitaev Exact-Order Recovery Summary",
        f"N = {N}",
        f"Eligible coprime bases = {len(instances)}",
        "Base range = 2 <= a <= N - 2, conditioned on gcd(a,N) = 1",
        f"Base sampling mode = {base_mode}",
        "Base target distribution = uniform over the eligible finite base set",
        "Sampling = "
        + _sampling_display_label(
            base_mode,
            len(instances),
            trials_per_base,
            trials_per_probability,
        ),
        f"Standard backend = {standard_backend}",
        f"Kitaev backend = {kitaev_backend}",
        f"Postprocessing = {postprocess_mode}",
        f"Fixed phase-estimation bits = {num_phase_bits}",
        f"Probability grid = {'logarithmic' if log_p_grid else 'linear'}",
        "Success-panel y maximum = "
        f"{success_y_max if success_y_max is not None else 'automatic (1.03)'}",
        "Difference-panel symmetric y maximum = "
        f"{difference_y_max if difference_y_max is not None else 'automatic'}",
        "Difference-panel y minimum = "
        f"{difference_y_min if difference_y_min is not None else 'negative of its y maximum'}",
        "Probability values = "
        + ", ".join(f"{probability:.12g}" for probability in probability_values),
        f"Seed = {'random' if seed is None else seed}",
    ]
    if postprocess_mode == "ekera":
        lines.extend(
            [
                f"Ekera frequency-search bound B = {ekera_config.frequency_search_bound}",
                "Ekera smoothness multiplier c = "
                f"{ekera_config.smoothness_multiplier:.12g}",
                "Ekera order-bit bound m = "
                f"{ekera_config.order_bit_bound if ekera_config.order_bit_bound is not None else 'derived separately from N'}",
            ]
        )
    lines.extend(
        [
            "",
            "Definitions:",
            "  Success means the postprocessor returned the exact true multiplicative order r.",
            "  This is order-recovery success, not factorization success.",
            "  Delta P_R = Pr_std(recover r) - Pr_Kitaev(recover r).",
            "  Each paired trial gives both algorithms the same selected base a,",
            "  but their quantum measurement samples and error masks are independent.",
            "  The 95% interval is Delta P_R +/- 1.96 paired Monte Carlo SE.",
            "  In all mode the SE conditions on the complete base set and combines",
            "  within-base sampling variance; in random mode it also includes base selection.",
            "",
            "Eligible bases and exact orders:",
            "  base a | true order r",
        ]
    )
    for instance in instances:
        lines.append(f"  {instance.a:>6} | {instance.true_order:>12}")

    lines.extend(
        [
            "",
            "Aggregate data:",
            "  p | Pr_std | Pr_Kitaev | Delta P_R | paired SE | CI lower | CI upper | std successes | Kitaev successes | paired trials | sampled bases",
        ]
    )
    for point in selected:
        standard_error = point.difference_standard_error
        lower = point.difference - 1.96 * standard_error
        upper = point.difference + 1.96 * standard_error
        sampled_bases = sum(count.paired_trials > 0 for count in point.base_counts)
        lines.append(
            f"  {point.measurement_error_probability:>8.6f} |"
            f" {point.standard_success_probability:>7.6f} |"
            f" {point.kitaev_success_probability:>9.6f} |"
            f" {point.difference:>9.6f} |"
            f" {_format_optional_probability(standard_error):>9} |"
            f" {_format_optional_probability(lower):>8} |"
            f" {_format_optional_probability(upper):>8} |"
            f" {point.standard_successful_trials:>13} |"
            f" {point.kitaev_successful_trials:>16} |"
            f" {point.paired_trials:>13} |"
            f" {sampled_bases:>13}"
        )

    lines.extend(
        [
            "",
            "Per-base data:",
            "  p | base a | true r | selected trials | Pr_std | Pr_Kitaev | Delta P_R | discordant trials",
        ]
    )
    for point in selected:
        for counts in point.base_counts:
            lines.append(
                f"  {point.measurement_error_probability:>8.6f} |"
                f" {counts.a:>6} |"
                f" {counts.true_order:>6} |"
                f" {counts.paired_trials:>15} |"
                f" {_format_optional_probability(counts.standard_success_probability):>7} |"
                f" {_format_optional_probability(counts.kitaev_success_probability):>9} |"
                f" {_format_optional_probability(counts.difference):>9} |"
                f" {counts.discordant_trials:>17}"
            )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _mode_specific_custom_path(
    path: Path,
    postprocess_mode: str,
    multiple_modes: bool,
) -> Path:
    if not multiple_modes:
        return path
    return path.with_name(f"{path.stem}_post_{postprocess_mode}{path.suffix}")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "For one fixed N, plot base-averaged standard and Kitaev "
            "exact-order recovery, and their difference, versus independent "
            "measurement bit-flip probability."
        )
    )
    parser.add_argument("N", type=int, help="Composite modulus")
    parser.add_argument(
        "--base-mode",
        choices=BASE_MODE_CHOICES,
        default=RANDOM_BASES_MODE,
        help=(
            "all gives every eligible base equal trials; random samples one "
            "uniform eligible base on every paired trial"
        ),
    )
    parser.add_argument(
        "--trials-per-base",
        type=int,
        default=DEFAULT_TRIALS_PER_BASE,
        help="Trials for every base and p in --base-mode all",
    )
    parser.add_argument(
        "--trials-per-probability",
        "--trials",
        dest="trials_per_probability",
        type=int,
        default=DEFAULT_TRIALS_PER_PROBABILITY,
        help="Total paired trials per p in --base-mode random",
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=None,
        help="Phase-estimation bits; default is 2*ceil(log2(N))+1",
    )
    parser.add_argument("--min-p", type=float, default=DEFAULT_MIN_PROBABILITY)
    parser.add_argument("--max-p", type=float, default=DEFAULT_MAX_PROBABILITY)
    parser.add_argument(
        "--num-points",
        type=int,
        default=DEFAULT_NUM_PROBABILITY_POINTS,
        help="Number of p values including both endpoints",
    )
    parser.add_argument(
        "--log-p-grid",
        action="store_true",
        help="Use logarithmic p spacing; requires min-p > 0",
    )
    parser.add_argument(
        "--postprocess",
        nargs="+",
        choices=POSTPROCESS_CHOICES,
        default=["one_shot"],
        help=(
            "Postprocessors to evaluate on the same bitstrings; one figure "
            "and summary are written per mode"
        ),
    )
    parser.add_argument(
        "--ekera-frequency-bound",
        type=int,
        default=DEFAULT_EKERA_FREQUENCY_SEARCH_BOUND,
        metavar="B",
    )
    parser.add_argument(
        "--ekera-smoothness-multiplier",
        type=float,
        default=DEFAULT_EKERA_SMOOTHNESS_MULTIPLIER,
        metavar="C",
    )
    parser.add_argument(
        "--ekera-order-bit-bound",
        type=int,
        default=None,
        metavar="M",
        help="Optional m satisfying 2**m > r for every eligible base",
    )
    parser.add_argument(
        "--standard-backend",
        choices=STANDARD_BACKEND_CHOICES,
        default=EIGENPHASE_STANDARD_BACKEND,
        help="eigenphase samples the full standard-QPE distribution in O(t)",
    )
    parser.add_argument(
        "--kitaev-backend",
        choices=KITAEV_BACKEND_CHOICES,
        default=KITAEV_EIGENPHASE_BACKEND,
        help=(
            "eigenphase preserves adaptive measurement-error propagation "
            "without evolving the work register"
        ),
    )
    parser.add_argument("--analytic-window", type=int, default=100)
    parser.add_argument(
        "--max-statevector-amplitudes",
        type=int,
        default=DEFAULT_MAX_STATEVECTOR_AMPLITUDES,
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--success-y-max",
        "--y-max",
        dest="success_y_max",
        type=float,
        default=None,
        help="Upper y limit of the absolute-success panel; default 1.03",
    )
    parser.add_argument(
        "--difference-y-max",
        type=float,
        default=None,
        help=(
            "Upper y limit of the Delta P_R panel; without --difference-y-min "
            "the lower limit is its negative"
        ),
    )
    parser.add_argument(
        "--difference-y-min",
        type=float,
        default=None,
        help=(
            "Lower y limit of the Delta P_R panel; default is the negative "
            "of its upper limit"
        ),
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--summary-output", type=Path, default=None)
    return parser


def main() -> None:
    start_time = time.perf_counter()
    parser = build_argument_parser()
    args = parser.parse_args()

    if args.trials_per_base < 1:
        parser.error("trials-per-base must be >= 1")
    if args.trials_per_probability < 1:
        parser.error("trials-per-probability must be >= 1")
    if args.analytic_window < 0:
        parser.error("analytic-window must be >= 0")
    if args.success_y_max is not None and args.success_y_max <= 0.0:
        parser.error("success-y-max must be > 0")
    if args.difference_y_max is not None and args.difference_y_max <= 0.0:
        parser.error("difference-y-max must be > 0")
    if args.difference_y_min is not None and args.difference_y_min >= 0.0:
        parser.error("difference-y-min must be < 0")
    if (
        args.difference_y_min is not None
        and args.difference_y_max is not None
        and args.difference_y_min >= args.difference_y_max
    ):
        parser.error("difference-y-min must be less than difference-y-max")

    try:
        instances = build_coprime_base_instances(args.N)
        num_phase_bits = (
            default_num_phase_bits(args.N) if args.bits is None else args.bits
        )
        if num_phase_bits < 1:
            raise ValueError("bits must be >= 1")
        postprocess_modes = normalize_postprocess_modes(args.postprocess)
        ekera_config = validate_ekera_postprocessing_config(
            EkeraPostprocessingConfig(
                frequency_search_bound=args.ekera_frequency_bound,
                smoothness_multiplier=args.ekera_smoothness_multiplier,
                order_bit_bound=args.ekera_order_bit_bound,
            )
        )
        if "ekera" in postprocess_modes:
            validate_ekera_order_bit_bound_for_instances(instances, ekera_config)
        probability_values = build_probability_values(
            min_probability=args.min_p,
            max_probability=args.max_p,
            num_points=args.num_points,
            log_p_grid=args.log_p_grid,
        )
        validate_statevector_budget(
            algorithms=[KITAEV_ALGORITHM, STANDARD_ALGORITHM],
            standard_backend=args.standard_backend,
            num_phase_bits=num_phase_bits,
            max_N=args.N,
            max_statevector_amplitudes=args.max_statevector_amplitudes,
        )
    except ValueError as exc:
        parser.error(str(exc))

    points = simulate_base_averaged_order_recovery(
        instances=instances,
        probability_values=probability_values,
        num_phase_bits=num_phase_bits,
        rng=np.random.default_rng(args.seed),
        base_mode=args.base_mode,
        trials_per_base=args.trials_per_base,
        trials_per_probability=args.trials_per_probability,
        postprocess_modes=postprocess_modes,
        ekera_config=ekera_config,
        standard_backend=args.standard_backend,
        analytic_window=args.analytic_window,
        kitaev_backend=args.kitaev_backend,
        show_progress=True,
    )

    multiple_modes = len(postprocess_modes) > 1
    for postprocess_mode in postprocess_modes:
        suffix = output_filename_segment(
            N=args.N,
            standard_backend=args.standard_backend,
            kitaev_backend=args.kitaev_backend,
            num_phase_bits=num_phase_bits,
            probability_values=probability_values,
            base_mode=args.base_mode,
            trials_per_base=args.trials_per_base,
            trials_per_probability=args.trials_per_probability,
            postprocess_mode=postprocess_mode,
            ekera_config=ekera_config,
            log_p_grid=args.log_p_grid,
            success_y_max=args.success_y_max,
            difference_y_max=args.difference_y_max,
            difference_y_min=args.difference_y_min,
        )
        figure_output_path = (
            _mode_specific_custom_path(
                args.output,
                postprocess_mode,
                multiple_modes,
            )
            if args.output is not None
            else Path(__file__).resolve().parent
            / "figures"
            / f"base_averaged_order_recovery_difference_vs_error_{suffix}.png"
        )
        summary_output_path = (
            _mode_specific_custom_path(
                args.summary_output,
                postprocess_mode,
                multiple_modes,
            )
            if args.summary_output is not None
            else Path(__file__).resolve().parent
            / "data"
            / f"base_averaged_order_recovery_difference_vs_error_{suffix}.txt"
        )
        plot_base_averaged_order_recovery_difference(
            output_path=figure_output_path,
            points=points,
            probability_values=probability_values,
            N=args.N,
            num_bases=len(instances),
            num_phase_bits=num_phase_bits,
            postprocess_mode=postprocess_mode,
            ekera_config=ekera_config,
            base_mode=args.base_mode,
            trials_per_base=args.trials_per_base,
            trials_per_probability=args.trials_per_probability,
            log_p_grid=args.log_p_grid,
            success_y_max=args.success_y_max,
            difference_y_max=args.difference_y_max,
            difference_y_min=args.difference_y_min,
        )
        write_data_summary(
            output_path=summary_output_path,
            points=points,
            probability_values=probability_values,
            instances=instances,
            num_phase_bits=num_phase_bits,
            postprocess_mode=postprocess_mode,
            ekera_config=ekera_config,
            base_mode=args.base_mode,
            trials_per_base=args.trials_per_base,
            trials_per_probability=args.trials_per_probability,
            standard_backend=args.standard_backend,
            kitaev_backend=args.kitaev_backend,
            seed=args.seed,
            log_p_grid=args.log_p_grid,
            success_y_max=args.success_y_max,
            difference_y_max=args.difference_y_max,
            difference_y_min=args.difference_y_min,
        )
        print(f"Saved {postprocess_mode} figure to: {figure_output_path}")
        print(f"Saved {postprocess_mode} data summary to: {summary_output_path}")

    print(f"N: {args.N}")
    print(f"Eligible coprime bases: {len(instances)}")
    print(f"Base mode: {args.base_mode}")
    if args.base_mode == ALL_BASES_MODE:
        print(f"Trials per base and p: {args.trials_per_base}")
    else:
        print(f"Paired trials per p: {args.trials_per_probability}")
    print(f"Phase-estimation bits: {num_phase_bits}")
    print(f"Postprocessing: {', '.join(postprocess_modes)}")
    print(f"Standard backend: {args.standard_backend}")
    print(f"Kitaev backend: {args.kitaev_backend}")
    print(f"Seed: {'random' if args.seed is None else args.seed}")
    print(f"Elapsed time: {time.perf_counter() - start_time:.2f} s")


if __name__ == "__main__":
    main()
