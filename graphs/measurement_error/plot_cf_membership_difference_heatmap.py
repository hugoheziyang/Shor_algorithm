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
from matplotlib.colors import TwoSlopeNorm
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from graphs.measurement_error.cf_membership_heatmap_sampling import (
    KITAEV_BACKEND_CHOICES,
    KITAEV_EIGENPHASE_BACKEND,
    simulate_eigenphase_membership_difference_counts,
)
from graphs.measurement_error.kitaev_eigenphase_sampling import (
    simulate_kitaev_cf_membership_from_order,
)
from graphs.measurement_error.phase_distance_vs_order_common import (
    DEFAULT_INSTANCES_FILE,
    DEFAULT_NUM_PHASE_BITS,
    SINGLE_BITFLIP_SAFE_TAIL_RANGE,
    order_resolution_bits,
    single_measurement_bitflip_bit_numbers,
    validate_measurement_error_probability,
)
from graphs.measurement_error.plot_noisy_cf_membership_vs_order import (
    simulate_noisy_cf_membership_vs_order,
)
from graphs.measurement_error.plot_order_recovery_success_vs_order import (
    DEFAULT_MAX_STATEVECTOR_AMPLITUDES,
    KITAEV_ALGORITHM,
    STANDARD_ALGORITHM,
    OrderRecoveryInstance,
    analytic_window_diagnostics_console_label,
    analytic_window_diagnostics_summary_lines,
    analytic_window_mass_diagnostics_for_instances,
    instances_file_filename_segment,
    load_order_recovery_instances_from_file,
    standard_backend_filename_segment,
    standard_statevector_allows_subdefault_phase_bits,
    validate_statevector_budget,
)
from shor_common.errors import format_measurement_bitflip_probability
from shor_standard.analytic_sampling import QPEWindowMassDiagnostics
from shor_standard.backends import (
    ANALYTIC_STANDARD_BACKEND,
    STANDARD_BACKEND_CHOICES,
)


DEFAULT_MIN_PROBABILITY = 0.0
DEFAULT_MAX_PROBABILITY = 0.1
DEFAULT_NUM_PROBABILITY_POINTS = 11
DEFAULT_TRIALS_PER_CELL = 100
DEFAULT_SAFE_TAIL_TRIALS_PER_ORDER = 1000


@dataclass(frozen=True)
class CFMembershipDifferenceCell:
    instance: OrderRecoveryInstance
    measurement_error_probability: float
    standard_inside_trials: int
    kitaev_inside_trials: int
    trials_per_algorithm: int

    @property
    def standard_inside_probability(self) -> float:
        return self.standard_inside_trials / self.trials_per_algorithm

    @property
    def kitaev_inside_probability(self) -> float:
        return self.kitaev_inside_trials / self.trials_per_algorithm

    @property
    def simulated_difference(self) -> float:
        return self.standard_inside_probability - self.kitaev_inside_probability

    @property
    def standard_error(self) -> float:
        standard_probability = self.standard_inside_probability
        kitaev_probability = self.kitaev_inside_probability
        return math.sqrt(
            (
                standard_probability
                * (1.0 - standard_probability)
                / self.trials_per_algorithm
            )
            + (
                kitaev_probability
                * (1.0 - kitaev_probability)
                / self.trials_per_algorithm
            )
        )


@dataclass(frozen=True)
class SafeTailPropagationEstimate:
    """Empirical Kitaev rho_tail for one true order."""

    instance: OrderRecoveryInstance
    outside_trials: int
    trials: int

    @property
    def probability(self) -> float:
        if self.trials == 0:
            return 0.0
        return self.outside_trials / self.trials

    @property
    def standard_error(self) -> float:
        if self.trials == 0:
            return 0.0
        probability = self.probability
        return math.sqrt(probability * (1.0 - probability) / self.trials)


def validate_probability_sweep(
    min_probability: float,
    max_probability: float,
    num_points: int,
) -> None:
    """Validate a bounded measurement-error probability grid."""
    validate_measurement_error_probability(min_probability)
    validate_measurement_error_probability(max_probability)
    if min_probability > max_probability:
        raise ValueError("min-p must be <= max-p")
    if num_points < 1:
        raise ValueError("num-points must be >= 1")


def build_probability_values(
    min_probability: float,
    max_probability: float,
    num_points: int,
    log_p_grid: bool = False,
) -> list[float]:
    """Return a linear or logarithmic grid including both requested endpoints."""
    validate_probability_sweep(min_probability, max_probability, num_points)
    if log_p_grid and min_probability <= 0.0:
        raise ValueError("--log-p-grid requires --min-p > 0")
    if num_points == 1:
        return [float(min_probability)]
    grid = (
        np.geomspace(min_probability, max_probability, num_points)
        if log_p_grid
        else np.linspace(min_probability, max_probability, num_points)
    )
    return [float(value) for value in grid]


def validate_safe_tail_probability(value: float) -> float:
    """Validate an empirical rho_tail probability."""
    probability = float(value)
    if not math.isfinite(probability) or not (0.0 <= probability <= 1.0):
        raise ValueError("safe-tail probability must satisfy 0 <= rho_tail <= 1")
    return probability


def is_power_of_two_order(true_order: int) -> bool:
    """Return whether r is exactly a positive power of two."""
    if true_order < 1:
        raise ValueError("true_order must be >= 1")
    return (true_order & (true_order - 1)) == 0


def analytic_baseline_bit_count(true_order: int) -> int:
    """Return m for r=2^m and 2m otherwise, as in equations (47)-(48)."""
    m = order_resolution_bits(true_order)
    return m if is_power_of_two_order(true_order) else 2 * m


def safe_tail_bit_count(num_phase_bits: int, true_order: int) -> int:
    """Return the number of positions in the safe tail 2m+1,...,t."""
    if num_phase_bits < 1:
        raise ValueError("num_phase_bits must be >= 1")
    return max(0, num_phase_bits - (2 * order_resolution_bits(true_order)))


def analytic_inside_probabilities(
    true_order: int,
    measurement_error_probability: float,
    num_phase_bits: int,
    safe_tail_probability: float,
) -> tuple[float, float]:
    """Return the report's small-p standard and Kitaev Pr(tilde b in S)."""
    probability = validate_measurement_error_probability(measurement_error_probability)
    rho_tail = validate_safe_tail_probability(safe_tail_probability)
    baseline_exponent = analytic_baseline_bit_count(true_order) * probability
    tail_exponent = (
        probability * safe_tail_bit_count(num_phase_bits, true_order) * rho_tail
    )
    standard_inside = math.exp(-baseline_exponent)
    kitaev_inside = math.exp(-baseline_exponent - tail_exponent)
    return standard_inside, kitaev_inside


def analytic_membership_difference(
    true_order: int,
    measurement_error_probability: float,
    num_phase_bits: int,
    safe_tail_probability: float,
) -> float:
    """Return the report's semi-analytic Pr_std(S)-Pr_Kitaev(S)."""
    standard_inside, kitaev_inside = analytic_inside_probabilities(
        true_order=true_order,
        measurement_error_probability=measurement_error_probability,
        num_phase_bits=num_phase_bits,
        safe_tail_probability=safe_tail_probability,
    )
    return standard_inside - kitaev_inside


def simulate_membership_difference_heatmap(
    instances: list[OrderRecoveryInstance],
    probability_values: list[float],
    num_phase_bits: int,
    trials_per_cell: int,
    rng: np.random.Generator,
    standard_backend: str = ANALYTIC_STANDARD_BACKEND,
    analytic_window: int = 100,
    kitaev_backend: str = KITAEV_EIGENPHASE_BACKEND,
    show_progress: bool = False,
) -> list[CFMembershipDifferenceCell]:
    """Simulate Pr_std(S)-Pr_Kitaev(S) on the configured (r,p) grid."""
    if not instances:
        raise ValueError("instances must be nonempty")
    if not probability_values:
        raise ValueError("probability_values must be nonempty")
    if num_phase_bits < 1:
        raise ValueError("num_phase_bits must be >= 1")
    if trials_per_cell < 1:
        raise ValueError("trials_per_cell must be >= 1")
    if analytic_window < 0:
        raise ValueError("analytic_window must be >= 0")
    if kitaev_backend not in KITAEV_BACKEND_CHOICES:
        raise ValueError("unknown Kitaev backend")
    probabilities = [
        validate_measurement_error_probability(probability)
        for probability in probability_values
    ]
    if len(set(probabilities)) != len(probabilities):
        raise ValueError("probability_values must be distinct")

    if kitaev_backend == KITAEV_EIGENPHASE_BACKEND:
        counts = simulate_eigenphase_membership_difference_counts(
            instances=instances,
            probability_values=probabilities,
            num_phase_bits=num_phase_bits,
            trials_per_cell=trials_per_cell,
            rng=rng,
            standard_backend=standard_backend,
            analytic_window=analytic_window,
            show_progress=show_progress,
        )
        return [
            CFMembershipDifferenceCell(
                instance=count.instance,
                measurement_error_probability=count.measurement_error_probability,
                standard_inside_trials=count.standard_inside_trials,
                kitaev_inside_trials=count.kitaev_inside_trials,
                trials_per_algorithm=trials_per_cell,
            )
            for count in counts
        ]

    cells = []
    algorithms = [KITAEV_ALGORITHM, STANDARD_ALGORITHM]
    for probability_index, probability in enumerate(probabilities, start=1):
        if show_progress:
            print(
                "Simulating p="
                f"{format_measurement_bitflip_probability(probability)} "
                f"({probability_index}/{len(probabilities)})...",
                flush=True,
            )
        probability_seed = int(rng.integers(0, 2**63 - 1))
        results = simulate_noisy_cf_membership_vs_order(
            instances=instances,
            algorithms=algorithms,
            num_phase_bits=num_phase_bits,
            measurement_error_probability=probability,
            trials_per_instance=trials_per_cell,
            rng=np.random.default_rng(probability_seed),
            standard_backend=standard_backend,
            analytic_window=analytic_window,
        )
        by_key = {
            (result.algorithm, result.instance.true_order): result for result in results
        }
        for instance in instances:
            standard_result = by_key[(STANDARD_ALGORITHM, instance.true_order)]
            kitaev_result = by_key[(KITAEV_ALGORITHM, instance.true_order)]
            cells.append(
                CFMembershipDifferenceCell(
                    instance=instance,
                    measurement_error_probability=probability,
                    standard_inside_trials=standard_result.inside_trials,
                    kitaev_inside_trials=kitaev_result.inside_trials,
                    trials_per_algorithm=trials_per_cell,
                )
            )
    return cells


def simulate_safe_tail_propagation(
    instances: list[OrderRecoveryInstance],
    num_phase_bits: int,
    trials_per_order: int,
    rng: np.random.Generator,
    kitaev_backend: str = KITAEV_EIGENPHASE_BACKEND,
    show_progress: bool = False,
) -> list[SafeTailPropagationEstimate]:
    """Estimate rho_tail(r) using one forced uniform safe-tail flip per trial."""
    if not instances:
        raise ValueError("instances must be nonempty")
    if num_phase_bits < 1:
        raise ValueError("num_phase_bits must be >= 1")
    if trials_per_order < 1:
        raise ValueError("trials_per_order must be >= 1")
    if kitaev_backend not in KITAEV_BACKEND_CHOICES:
        raise ValueError("unknown Kitaev backend")

    estimates = []
    for index, instance in enumerate(instances, start=1):
        tail_count = safe_tail_bit_count(
            num_phase_bits=num_phase_bits,
            true_order=instance.true_order,
        )
        if show_progress:
            print(
                "Estimating safe-tail rho for "
                f"r={instance.true_order} ({index}/{len(instances)})...",
                flush=True,
            )
        if tail_count == 0:
            estimates.append(
                SafeTailPropagationEstimate(
                    instance=instance,
                    outside_trials=0,
                    trials=0,
                )
            )
            continue

        bit_numbers = single_measurement_bitflip_bit_numbers(
            num_phase_bits=num_phase_bits,
            true_order=instance.true_order,
            range_name=SINGLE_BITFLIP_SAFE_TAIL_RANGE,
        )
        instance_rng = np.random.default_rng(int(rng.integers(0, 2**63 - 1)))
        if kitaev_backend == KITAEV_EIGENPHASE_BACKEND:
            inside_trials = simulate_kitaev_cf_membership_from_order(
                order=instance.true_order,
                num_phase_bits=num_phase_bits,
                measurement_error_probability=0.0,
                trials=trials_per_order,
                rng=instance_rng,
                single_measurement_bitflip_bits=bit_numbers,
            )
        else:
            result = simulate_noisy_cf_membership_vs_order(
                instances=[instance],
                algorithms=[KITAEV_ALGORITHM],
                num_phase_bits=num_phase_bits,
                measurement_error_probability=0.0,
                trials_per_instance=trials_per_order,
                rng=instance_rng,
                single_measurement_bitflip_range=SINGLE_BITFLIP_SAFE_TAIL_RANGE,
            )[0]
            inside_trials = result.inside_trials
        estimates.append(
            SafeTailPropagationEstimate(
                instance=instance,
                outside_trials=trials_per_order - inside_trials,
                trials=trials_per_order,
            )
        )
    return estimates


def heatmap_matrices(
    cells: list[CFMembershipDifferenceCell],
    instances: list[OrderRecoveryInstance],
    probability_values: list[float],
    safe_tail_estimates: list[SafeTailPropagationEstimate],
    num_phase_bits: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return simulated, semi-analytic, residual, and standard-error arrays."""
    sorted_instances = sorted(instances, key=lambda instance: instance.true_order)
    probabilities = list(probability_values)
    lookup = {
        (cell.measurement_error_probability, cell.instance.true_order): cell
        for cell in cells
    }
    expected_size = len(sorted_instances) * len(probabilities)
    if len(lookup) != expected_size:
        raise ValueError("cells do not form a complete unique (r,p) grid")

    rho_lookup = {
        estimate.instance.true_order: estimate for estimate in safe_tail_estimates
    }
    expected_orders = {instance.true_order for instance in sorted_instances}
    if (
        len(rho_lookup) != len(safe_tail_estimates)
        or set(rho_lookup) != expected_orders
    ):
        raise ValueError("safe-tail estimates must contain one entry per order")
    for estimate in safe_tail_estimates:
        if (
            estimate.trials < 0
            or estimate.outside_trials < 0
            or estimate.outside_trials > estimate.trials
        ):
            raise ValueError("safe-tail trial counts are inconsistent")

    shape = (len(probabilities), len(sorted_instances))
    simulated = np.empty(shape, dtype=float)
    analytic = np.empty(shape, dtype=float)
    standard_errors = np.empty(shape, dtype=float)
    for probability_index, probability in enumerate(probabilities):
        for order_index, instance in enumerate(sorted_instances):
            try:
                cell = lookup[(probability, instance.true_order)]
            except KeyError as exc:
                raise ValueError("cells do not form a complete (r,p) grid") from exc
            simulated[probability_index, order_index] = cell.simulated_difference
            analytic[probability_index, order_index] = analytic_membership_difference(
                true_order=instance.true_order,
                measurement_error_probability=probability,
                num_phase_bits=num_phase_bits,
                safe_tail_probability=rho_lookup[instance.true_order].probability,
            )
            standard_errors[probability_index, order_index] = cell.standard_error
    return simulated, analytic, simulated - analytic, standard_errors


def coordinate_edges(
    values: list[float] | np.ndarray,
    logarithmic: bool = False,
    lower_bound: float | None = None,
    upper_bound: float | None = None,
) -> np.ndarray:
    """Convert strictly increasing cell centers to pcolormesh cell edges."""
    centers = np.asarray(values, dtype=float)
    if centers.ndim != 1 or centers.size == 0:
        raise ValueError("coordinate values must be a nonempty one-dimensional array")
    if not np.all(np.isfinite(centers)):
        raise ValueError("coordinate values must be finite")
    if centers.size > 1 and not np.all(np.diff(centers) > 0.0):
        raise ValueError("coordinate values must be strictly increasing")
    if logarithmic and np.any(centers <= 0.0):
        raise ValueError("logarithmic coordinates must be positive")

    if centers.size == 1:
        if logarithmic:
            edges = np.array([centers[0] / math.sqrt(2.0), centers[0] * math.sqrt(2.0)])
        else:
            half_width = max(0.5, abs(centers[0]) * 0.05)
            edges = np.array([centers[0] - half_width, centers[0] + half_width])
    elif logarithmic:
        middle = np.sqrt(centers[:-1] * centers[1:])
        edges = np.concatenate(
            (
                [centers[0] * centers[0] / middle[0]],
                middle,
                [centers[-1] * centers[-1] / middle[-1]],
            )
        )
    else:
        middle = (centers[:-1] + centers[1:]) / 2.0
        edges = np.concatenate(
            (
                [centers[0] - (middle[0] - centers[0])],
                middle,
                [centers[-1] + (centers[-1] - middle[-1])],
            )
        )

    if lower_bound is not None:
        edges[0] = max(edges[0], lower_bound)
    if upper_bound is not None:
        edges[-1] = min(edges[-1], upper_bound)
    if not np.all(np.diff(edges) > 0.0):
        raise ValueError("coordinate bounds produce non-increasing cell edges")
    return edges


def symmetric_color_limit(*arrays: np.ndarray) -> float:
    """Return a nonzero symmetric magnitude spanning all finite array values."""
    finite_values = [
        np.abs(array[np.isfinite(array)])
        for array in arrays
        if np.any(np.isfinite(array))
    ]
    if not finite_values:
        return 1.0
    maximum = max(float(np.max(values)) for values in finite_values)
    return maximum if maximum > 0.0 else 1.0


def plot_membership_difference_heatmaps(
    output_path: Path,
    cells: list[CFMembershipDifferenceCell],
    instances: list[OrderRecoveryInstance],
    probability_values: list[float],
    num_phase_bits: int,
    trials_per_cell: int,
    safe_tail_estimates: list[SafeTailPropagationEstimate],
    log_r: bool = False,
    log_p_grid: bool = False,
) -> None:
    """Save simulated, semi-analytic, and residual difference heatmaps."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_instances = sorted(instances, key=lambda instance: instance.true_order)
    orders = [instance.true_order for instance in sorted_instances]
    probabilities = list(probability_values)
    simulated, analytic, residual, _ = heatmap_matrices(
        cells=cells,
        instances=sorted_instances,
        probability_values=probabilities,
        safe_tail_estimates=safe_tail_estimates,
        num_phase_bits=num_phase_bits,
    )

    order_edges = coordinate_edges(orders, logarithmic=log_r, lower_bound=0.5)
    probability_edges = coordinate_edges(
        probabilities,
        logarithmic=log_p_grid,
        lower_bound=0.0,
        upper_bound=1.0,
    )
    comparison_limit = symmetric_color_limit(simulated, analytic)
    residual_limit = symmetric_color_limit(residual)
    comparison_norm = TwoSlopeNorm(
        vmin=-comparison_limit,
        vcenter=0.0,
        vmax=comparison_limit,
    )
    residual_norm = TwoSlopeNorm(
        vmin=-residual_limit,
        vcenter=0.0,
        vmax=residual_limit,
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(19, 6.2),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    titles = (
        "Simulation",
        "Semi-analytic safe-tail model\nEquations (47)-(48)",
        "Residual: simulation - semi-analytic",
    )
    matrices = (simulated, analytic, residual)
    meshes = []
    for index, (ax, title, matrix) in enumerate(zip(axes, titles, matrices)):
        mesh = ax.pcolormesh(
            order_edges,
            probability_edges,
            matrix,
            cmap="coolwarm",
            norm=comparison_norm if index < 2 else residual_norm,
            shading="flat",
            rasterized=True,
        )
        meshes.append(mesh)
        ax.set_title(title)
        ax.set_xlabel("True multiplicative order r")
        if log_r:
            ax.set_xscale("log", base=2)
        if log_p_grid:
            ax.set_yscale("log")
        ax.set_xlim(order_edges[0], order_edges[-1])
        ax.set_ylim(probability_edges[0], probability_edges[-1])

    axes[0].set_ylabel("Measurement bit-flip probability p")
    comparison_colorbar = fig.colorbar(
        meshes[0],
        ax=list(axes[:2]),
        location="bottom",
        shrink=0.82,
        pad=0.08,
    )
    comparison_colorbar.set_label("Delta P_S = Pr_std(b in S) - Pr_Kitaev(b in S)")
    residual_colorbar = fig.colorbar(
        meshes[2],
        ax=axes[2],
        location="bottom",
        shrink=0.82,
        pad=0.08,
    )
    residual_colorbar.set_label("Delta P_S(simulation) - Delta P_S(semi-analytic)")
    fig.suptitle(
        "Standard-vs-Kitaev CF-Membership Difference\n"
        f"t={num_phase_bits}, {trials_per_cell} trials per algorithm and cell",
        fontsize=14,
    )
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def probability_filename_token(probability: float) -> str:
    return format_measurement_bitflip_probability(probability).replace("-", "m")


def output_filename_segment(
    instances_file: Path,
    standard_backend: str,
    num_phase_bits: int,
    probability_values: list[float],
    trials_per_cell: int,
    safe_tail_trials_per_order: int,
    log_p_grid: bool = False,
    kitaev_backend: str = KITAEV_EIGENPHASE_BACKEND,
    log_r: bool = False,
) -> str:
    """Return a filename-safe description of a heatmap run."""
    if not probability_values:
        raise ValueError("probability_values must be nonempty")
    algorithms = [KITAEV_ALGORITHM, STANDARD_ALGORITHM]
    return (
        f"compare_algorithms"
        f"{standard_backend_filename_segment(algorithms, standard_backend)}"
        f"_kitaev_{kitaev_backend}"
        f"{instances_file_filename_segment(instances_file)}"
        f"t{num_phase_bits}"
        f"_p_{probability_filename_token(probability_values[0])}"
        f"_{probability_filename_token(probability_values[-1])}"
        f"_n{len(probability_values)}"
        f"_trials{trials_per_cell}"
        f"_safe_tail_rho_trials{safe_tail_trials_per_order}"
        f"{'_logp' if log_p_grid else ''}"
        f"{'_logr' if log_r else ''}"
    )


def write_data_summary(
    output_path: Path,
    cells: list[CFMembershipDifferenceCell],
    instances: list[OrderRecoveryInstance],
    probability_values: list[float],
    instances_file: Path,
    standard_backend: str,
    num_phase_bits: int,
    trials_per_cell: int,
    safe_tail_estimates: list[SafeTailPropagationEstimate],
    safe_tail_trials_per_order: int,
    seed: int | None,
    analytic_window_diagnostics: list[QPEWindowMassDiagnostics] | None = None,
    kitaev_backend: str = KITAEV_EIGENPHASE_BACKEND,
    log_p_grid: bool = False,
) -> None:
    """Write metadata and every simulated/semi-analytic heatmap cell."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    simulated, analytic, residual, standard_errors = heatmap_matrices(
        cells=cells,
        instances=instances,
        probability_values=probability_values,
        safe_tail_estimates=safe_tail_estimates,
        num_phase_bits=num_phase_bits,
    )
    sorted_instances = sorted(instances, key=lambda instance: instance.true_order)
    lookup = {
        (cell.measurement_error_probability, cell.instance.true_order): cell
        for cell in cells
    }
    rho_lookup = {
        estimate.instance.true_order: estimate for estimate in safe_tail_estimates
    }
    lines = [
        "Standard-vs-Kitaev CF-Membership Difference Heatmap Summary",
        f"Instances file = {instances_file}",
        f"Standard backend = {standard_backend}",
        f"Kitaev backend = {kitaev_backend}",
        f"Fixed phase-estimation bits = {num_phase_bits}",
        f"Probability grid = {'logarithmic' if log_p_grid else 'linear'}",
        "Probability values = "
        + ", ".join(
            format_measurement_bitflip_probability(probability)
            for probability in probability_values
        ),
        f"Trials per algorithm and (r,p) cell = {trials_per_cell}",
        f"Safe-tail rho trials per order = {safe_tail_trials_per_order}",
        f"Seed = {'random' if seed is None else seed}",
        "",
        *analytic_window_diagnostics_summary_lines(analytic_window_diagnostics),
        *([""] if analytic_window_diagnostics else []),
        "Definitions:",
        "  Delta P_S = Pr_std(tilde b in S) - Pr_Kitaev(tilde b in S).",
        "  Equivalently, Delta P_S = Pr_Kitaev(tilde b in S^c) - Pr_std(tilde b in S^c).",
        "  m = ceil(log2(r)); q(r) = m for r=2^m and q(r) = 2m otherwise.",
        "  rho_tail(r) = Pr_Kitaev(S^c | one uniform safe-tail flip).",
        "  Sum_{k=2m+1}^t rho_k = (t-2m)*rho_tail(r).",
        "  Semi-analytic Pr_std(S) = exp(-q(r)*p).",
        "  Semi-analytic Pr_Kitaev(S) = exp(-q(r)*p - p*(t-2m)*rho_tail(r)).",
        "  Semi-analytic Delta P_S = exp(-q(r)*p)*[1-exp(-p*(t-2m)*rho_tail(r))].",
        "  The exponential equations assume small p and small p*rho_k.",
        "  Standard error assumes independent standard and Kitaev binomial estimates.",
    ]
    lines.extend(
        [
            "",
            "Per-order safe-tail data:",
            "  true r | m | q(r) | safe-tail bits | rho_tail | rho SE | S^c count | trials | sum rho_k",
        ]
    )
    for instance in sorted_instances:
        estimate = rho_lookup[instance.true_order]
        m = order_resolution_bits(instance.true_order)
        tail_count = safe_tail_bit_count(num_phase_bits, instance.true_order)
        lines.append(
            f"  {instance.true_order:>6} |"
            f" {m:>2} |"
            f" {analytic_baseline_bit_count(instance.true_order):>4} |"
            f" {tail_count:>14} |"
            f" {estimate.probability:>8.6f} |"
            f" {estimate.standard_error:>6.4f} |"
            f" {estimate.outside_trials:>9} |"
            f" {estimate.trials:>6} |"
            f" {tail_count * estimate.probability:>9.6f}"
        )
    lines.extend(
        [
            "",
            "Per-cell data:",
            "  p | true r | m | N | a | Pr_std(S) | std S count | Pr_Kitaev(S) | Kitaev S count | Delta simulated | standard error | Delta semi-analytic | residual | residual/SE | trials each",
        ]
    )
    for probability_index, probability in enumerate(probability_values):
        for order_index, instance in enumerate(sorted_instances):
            cell = lookup[(probability, instance.true_order)]
            standard_error = standard_errors[probability_index, order_index]
            residual_value = residual[probability_index, order_index]
            residual_z = (
                residual_value / standard_error if standard_error > 0.0 else math.nan
            )
            lines.append(
                f"  {probability:>8.6f} |"
                f" {instance.true_order:>6} |"
                f" {order_resolution_bits(instance.true_order):>2} |"
                f" {instance.N:>5} |"
                f" {instance.a:>5} |"
                f" {cell.standard_inside_probability:>9.6f} |"
                f" {cell.standard_inside_trials:>11} |"
                f" {cell.kitaev_inside_probability:>12.6f} |"
                f" {cell.kitaev_inside_trials:>14} |"
                f" {simulated[probability_index, order_index]:>15.6f} |"
                f" {standard_error:>14.6f} |"
                f" {analytic[probability_index, order_index]:>14.6f} |"
                f" {residual_value:>8.6f} |"
                f" {residual_z:>11.4f} |"
                f" {cell.trials_per_algorithm:>11}"
            )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plot simulated, semi-analytic, and residual heatmaps of "
            "Pr_std(b in S)-Pr_Kitaev(b in S) over true order r and "
            "measurement-error probability p."
        )
    )
    parser.add_argument(
        "--instances-file",
        type=Path,
        default=DEFAULT_INSTANCES_FILE,
        help="JSON file containing one representative (N,a) pair per true order",
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=DEFAULT_NUM_PHASE_BITS,
        help="Fixed number t of phase-estimation bits/control qubits",
    )
    parser.add_argument(
        "--min-p",
        type=float,
        default=DEFAULT_MIN_PROBABILITY,
        help="Minimum independent per-bit measurement flip probability",
    )
    parser.add_argument(
        "--max-p",
        type=float,
        default=DEFAULT_MAX_PROBABILITY,
        help="Maximum independent per-bit measurement flip probability",
    )
    parser.add_argument(
        "--num-points",
        type=int,
        default=DEFAULT_NUM_PROBABILITY_POINTS,
        help="Number of p values including both min-p and max-p",
    )
    parser.add_argument(
        "--log-p-grid",
        action="store_true",
        help="Use logarithmic p spacing; requires min-p > 0",
    )
    parser.add_argument(
        "--trials-per-cell",
        "--trials-per-instance",
        dest="trials_per_cell",
        type=int,
        default=DEFAULT_TRIALS_PER_CELL,
        help="Trials per algorithm for every (r,p) cell",
    )
    parser.add_argument(
        "--safe-tail-trials-per-order",
        "--rho-trials-per-order",
        dest="safe_tail_trials_per_order",
        type=int,
        default=DEFAULT_SAFE_TAIL_TRIALS_PER_ORDER,
        help=(
            "Auxiliary Kitaev trials per order used to estimate rho_tail with "
            "one uniformly sampled safe-tail flip"
        ),
    )
    parser.add_argument(
        "--standard-backend",
        choices=STANDARD_BACKEND_CHOICES,
        default=ANALYTIC_STANDARD_BACKEND,
        help=(
            "Backend used for standard Shor membership simulations. "
            "eigenphase samples the full ideal QPE distribution in O(t) "
            "without a sampling window."
        ),
    )
    parser.add_argument(
        "--kitaev-backend",
        choices=KITAEV_BACKEND_CHOICES,
        default=KITAEV_EIGENPHASE_BACKEND,
        help=(
            "Backend used for Kitaev membership simulations. The eigenphase "
            "backend preserves adaptive bit-flip propagation without evolving "
            "the work-register state."
        ),
    )
    parser.add_argument(
        "--analytic-window-diagnostics",
        action="store_true",
        help=(
            "Compute exhaustive captured-mass diagnostics over every "
            "eigenphase numerator; this can be slow for large orders."
        ),
    )
    parser.add_argument(
        "--analytic-window",
        type=int,
        default=100,
        help="Analytic standard-QPE local window half-width",
    )
    parser.add_argument(
        "--max-statevector-amplitudes",
        type=int,
        default=DEFAULT_MAX_STATEVECTOR_AMPLITUDES,
        help="Safety limit for standard statevector backend allocations",
    )
    parser.add_argument(
        "--log-r",
        action="store_true",
        help="Use a base-2 logarithmic true-order axis",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional master RNG seed for reproducible simulations",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional custom figure path",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=None,
        help="Optional custom text-summary path",
    )
    return parser


def main() -> None:
    start_time = time.perf_counter()
    parser = build_argument_parser()
    args = parser.parse_args()
    algorithms = [KITAEV_ALGORITHM, STANDARD_ALGORITHM]

    if args.bits < 1:
        parser.error("bits must be >= 1")
    if args.trials_per_cell < 1:
        parser.error("trials-per-cell must be >= 1")
    if args.safe_tail_trials_per_order < 1:
        parser.error("safe-tail-trials-per-order must be >= 1")
    if args.analytic_window < 0:
        parser.error("analytic-window must be >= 0")
    try:
        probability_values = build_probability_values(
            min_probability=args.min_p,
            max_probability=args.max_p,
            num_points=args.num_points,
            log_p_grid=args.log_p_grid,
        )
        instances = load_order_recovery_instances_from_file(
            instances_file=args.instances_file,
            num_phase_bits=args.bits,
            enforce_default_phase_bits=not standard_statevector_allows_subdefault_phase_bits(
                algorithms,
                args.standard_backend,
            ),
        )
        validate_statevector_budget(
            algorithms=algorithms,
            standard_backend=args.standard_backend,
            num_phase_bits=args.bits,
            max_N=max(instance.N for instance in instances),
            max_statevector_amplitudes=args.max_statevector_amplitudes,
        )
    except ValueError as exc:
        parser.error(str(exc))

    analytic_window_diagnostics = None
    if (
        args.analytic_window_diagnostics
        and args.standard_backend == ANALYTIC_STANDARD_BACKEND
    ):
        analytic_window_diagnostics = analytic_window_mass_diagnostics_for_instances(
            instances=instances,
            num_phase_bits=args.bits,
            analytic_window=args.analytic_window,
        )

    master_rng = np.random.default_rng(args.seed)
    simulation_rng = np.random.default_rng(int(master_rng.integers(0, 2**63 - 1)))
    safe_tail_rng = np.random.default_rng(int(master_rng.integers(0, 2**63 - 1)))
    cells = simulate_membership_difference_heatmap(
        instances=instances,
        probability_values=probability_values,
        num_phase_bits=args.bits,
        trials_per_cell=args.trials_per_cell,
        rng=simulation_rng,
        standard_backend=args.standard_backend,
        analytic_window=args.analytic_window,
        kitaev_backend=args.kitaev_backend,
        show_progress=True,
    )
    safe_tail_estimates = simulate_safe_tail_propagation(
        instances=instances,
        num_phase_bits=args.bits,
        trials_per_order=args.safe_tail_trials_per_order,
        rng=safe_tail_rng,
        kitaev_backend=args.kitaev_backend,
        show_progress=True,
    )
    suffix = output_filename_segment(
        instances_file=args.instances_file,
        standard_backend=args.standard_backend,
        num_phase_bits=args.bits,
        probability_values=probability_values,
        trials_per_cell=args.trials_per_cell,
        safe_tail_trials_per_order=args.safe_tail_trials_per_order,
        log_p_grid=args.log_p_grid,
        kitaev_backend=args.kitaev_backend,
        log_r=args.log_r,
    )
    figure_output_path = (
        args.output
        if args.output is not None
        else Path(__file__).resolve().parent
        / "figures"
        / f"cf_membership_difference_heatmap_{suffix}.png"
    )
    summary_output_path = (
        args.summary_output
        if args.summary_output is not None
        else Path(__file__).resolve().parent
        / "data"
        / f"cf_membership_difference_heatmap_summary_{suffix}.txt"
    )
    plot_membership_difference_heatmaps(
        output_path=figure_output_path,
        cells=cells,
        instances=instances,
        probability_values=probability_values,
        num_phase_bits=args.bits,
        trials_per_cell=args.trials_per_cell,
        safe_tail_estimates=safe_tail_estimates,
        log_r=args.log_r,
        log_p_grid=args.log_p_grid,
    )
    write_data_summary(
        output_path=summary_output_path,
        cells=cells,
        instances=instances,
        probability_values=probability_values,
        instances_file=args.instances_file,
        standard_backend=args.standard_backend,
        num_phase_bits=args.bits,
        trials_per_cell=args.trials_per_cell,
        safe_tail_estimates=safe_tail_estimates,
        safe_tail_trials_per_order=args.safe_tail_trials_per_order,
        seed=args.seed,
        analytic_window_diagnostics=analytic_window_diagnostics,
        kitaev_backend=args.kitaev_backend,
        log_p_grid=args.log_p_grid,
    )

    print(f"Saved figure to: {figure_output_path}")
    print(f"Saved data summary to: {summary_output_path}")
    print(f"Instances file: {args.instances_file}")
    print(f"Orders: {len(instances)}")
    print(f"Probability values: {len(probability_values)}")
    print(f"Trials per algorithm and cell: {args.trials_per_cell}")
    print(f"Standard backend: {args.standard_backend}")
    print(f"Kitaev backend: {args.kitaev_backend}")
    if args.standard_backend == ANALYTIC_STANDARD_BACKEND:
        print(f"Analytic window: {args.analytic_window}")
        if analytic_window_diagnostics is not None:
            print(
                "Analytic window captured mass: "
                f"{analytic_window_diagnostics_console_label(analytic_window_diagnostics)}"
            )
    print(f"Safe-tail rho trials per order: {args.safe_tail_trials_per_order}")
    print("Semi-analytic model: equations (44), (47), and (48) with empirical rho_tail")
    print(f"Seed: {'random' if args.seed is None else args.seed}")
    print(f"Elapsed time: {time.perf_counter() - start_time:.2f} s")


if __name__ == "__main__":
    main()
