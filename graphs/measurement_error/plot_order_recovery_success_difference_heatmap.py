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
from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from graphs.measurement_error.kitaev_eigenphase_sampling import (
    KITAEV_BACKEND_CHOICES,
    KITAEV_EIGENPHASE_BACKEND,
    KITAEV_STATEVECTOR_BACKEND,
    sample_kitaev_phase_bits_from_order,
)
from graphs.measurement_error.phase_distance_vs_order_common import (
    DEFAULT_INSTANCES_FILE,
    DEFAULT_MAX_STATEVECTOR_AMPLITUDES,
    DEFAULT_NUM_PHASE_BITS,
    run_kitaev_phase_distance_trial,
    run_standard_phase_distance_trial,
)
from graphs.measurement_error.plot_cf_membership_difference_heatmap import (
    build_probability_values,
    coordinate_edges,
    probability_filename_token,
    symmetric_color_limit,
)
from graphs.measurement_error.plot_order_recovery_success_vs_order import (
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
from shor_common.classical_post import (
    DEFAULT_EKERA_FREQUENCY_SEARCH_BOUND,
    DEFAULT_EKERA_SMOOTHNESS_MULTIPLIER,
    EkeraPostprocessingConfig,
    validate_ekera_postprocessing_config,
)
from shor_common.errors import format_measurement_bitflip_probability
from shor_common.shor_utils import recover_order_with_mode
from shor_standard.analytic_sampling import QPEWindowMassDiagnostics
from shor_standard.backends import (
    ANALYTIC_STANDARD_BACKEND,
    STANDARD_BACKEND_CHOICES,
)


DEFAULT_MIN_PROBABILITY = 0.0
DEFAULT_MAX_PROBABILITY = 0.1
DEFAULT_NUM_PROBABILITY_POINTS = 11
DEFAULT_TRIALS_PER_CELL = 100
POSTPROCESS_CHOICES = ("one_shot", "ekera")


@dataclass(frozen=True)
class OrderRecoveryDifferenceCell:
    instance: OrderRecoveryInstance
    measurement_error_probability: float
    postprocess_mode: str
    standard_successful_trials: int
    kitaev_successful_trials: int
    trials_per_algorithm: int

    @property
    def standard_success_probability(self) -> float:
        return self.standard_successful_trials / self.trials_per_algorithm

    @property
    def kitaev_success_probability(self) -> float:
        return self.kitaev_successful_trials / self.trials_per_algorithm

    @property
    def simulated_difference(self) -> float:
        return (
            self.standard_success_probability - self.kitaev_success_probability
        )

    @property
    def standard_error(self) -> float:
        standard_probability = self.standard_success_probability
        kitaev_probability = self.kitaev_success_probability
        return math.sqrt(
            standard_probability
            * (1.0 - standard_probability)
            / self.trials_per_algorithm
            + kitaev_probability
            * (1.0 - kitaev_probability)
            / self.trials_per_algorithm
        )


def normalize_postprocess_modes(
    postprocess_modes: list[str] | tuple[str, ...] | str | None,
) -> tuple[str, ...]:
    """Return distinct supported postprocessors while preserving input order."""
    if postprocess_modes is None:
        return ("one_shot",)
    raw_modes = (
        [postprocess_modes]
        if isinstance(postprocess_modes, str)
        else list(postprocess_modes)
    )
    if not raw_modes:
        raise ValueError("postprocess modes must be nonempty")

    normalized = []
    for mode in raw_modes:
        if mode not in POSTPROCESS_CHOICES:
            choices = ", ".join(POSTPROCESS_CHOICES)
            raise ValueError(f"postprocess mode must be one of: {choices}")
        if mode not in normalized:
            normalized.append(mode)
    return tuple(normalized)


def validate_ekera_order_bit_bound_for_instances(
    instances: list[OrderRecoveryInstance],
    ekera_config: EkeraPostprocessingConfig,
) -> None:
    """Require every supplied true order to satisfy r < 2**m."""
    m = ekera_config.order_bit_bound
    if m is None:
        return

    violating_orders = sorted({
        instance.true_order
        for instance in instances
        if instance.true_order >= (1 << m)
    })
    if violating_orders:
        raise ValueError(
            "ekera-order-bit-bound must satisfy 2**M > r for every instance; "
            f"violating orders: {violating_orders}"
        )


def postprocess_display_label(
    postprocess_mode: str,
    ekera_config: EkeraPostprocessingConfig,
) -> str:
    if postprocess_mode == "one_shot":
        return "one-shot continued fractions"
    if postprocess_mode == "ekera":
        return (
            "Ekerå "
            f"(B={ekera_config.frequency_search_bound}, "
            f"c={ekera_config.smoothness_multiplier:g})"
        )
    raise ValueError("unknown postprocess mode")


def _recovered_true_order(
    bits: list[int],
    instance: OrderRecoveryInstance,
    postprocess_mode: str,
    ekera_config: EkeraPostprocessingConfig,
) -> bool:
    recovered_order = recover_order_with_mode(
        bits,
        instance.a,
        instance.N,
        postprocess_mode=postprocess_mode,
        ekera_config=ekera_config if postprocess_mode == "ekera" else None,
    )
    return recovered_order == instance.true_order


def _sample_standard_noisy_bits(
    instance: OrderRecoveryInstance,
    num_phase_bits: int,
    measurement_error_probability: float,
    rng: np.random.Generator,
    standard_backend: str,
    analytic_window: int,
) -> list[int]:
    return run_standard_phase_distance_trial(
        instance=instance,
        num_phase_bits=num_phase_bits,
        measurement_error_probability=measurement_error_probability,
        rng=rng,
        standard_backend=standard_backend,
        analytic_window=analytic_window,
    ).noisy_bits


def _sample_kitaev_noisy_bits(
    instance: OrderRecoveryInstance,
    num_phase_bits: int,
    measurement_error_probability: float,
    rng: np.random.Generator,
    kitaev_backend: str,
) -> list[int]:
    if kitaev_backend == KITAEV_EIGENPHASE_BACKEND:
        return sample_kitaev_phase_bits_from_order(
            order=instance.true_order,
            num_phase_bits=num_phase_bits,
            measurement_error_probability=measurement_error_probability,
            rng=rng,
        )
    if kitaev_backend == KITAEV_STATEVECTOR_BACKEND:
        return run_kitaev_phase_distance_trial(
            instance=instance,
            num_phase_bits=num_phase_bits,
            measurement_error_probability=measurement_error_probability,
            rng=rng,
        ).noisy_bits
    raise ValueError("unknown Kitaev backend")


def simulate_order_recovery_difference_heatmap(
    instances: list[OrderRecoveryInstance],
    probability_values: list[float],
    num_phase_bits: int,
    trials_per_cell: int,
    rng: np.random.Generator,
    postprocess_modes: list[str] | tuple[str, ...] | str | None = None,
    ekera_config: EkeraPostprocessingConfig | None = None,
    standard_backend: str = ANALYTIC_STANDARD_BACKEND,
    analytic_window: int = 100,
    kitaev_backend: str = KITAEV_EIGENPHASE_BACKEND,
    show_progress: bool = False,
) -> list[OrderRecoveryDifferenceCell]:
    """Simulate exact-order recovery for standard and Kitaev on an (r,p) grid."""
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
    if standard_backend not in STANDARD_BACKEND_CHOICES:
        raise ValueError("unknown standard backend")
    if kitaev_backend not in KITAEV_BACKEND_CHOICES:
        raise ValueError("unknown Kitaev backend")

    modes = normalize_postprocess_modes(postprocess_modes)
    ekera_config = validate_ekera_postprocessing_config(ekera_config)
    probabilities = [float(value) for value in probability_values]
    if len(set(probabilities)) != len(probabilities):
        raise ValueError("probability_values must be distinct")

    cells = []
    for probability_index, probability in enumerate(probabilities, start=1):
        if show_progress:
            print(
                "Simulating p="
                f"{format_measurement_bitflip_probability(probability)} "
                f"({probability_index}/{len(probabilities)})...",
                flush=True,
            )
        probability_rng = np.random.default_rng(int(rng.integers(0, 2**63 - 1)))
        for instance in instances:
            standard_rng = np.random.default_rng(
                int(probability_rng.integers(0, 2**63 - 1))
            )
            kitaev_rng = np.random.default_rng(
                int(probability_rng.integers(0, 2**63 - 1))
            )
            standard_counts = {mode: 0 for mode in modes}
            kitaev_counts = {mode: 0 for mode in modes}

            for _ in range(trials_per_cell):
                standard_bits = _sample_standard_noisy_bits(
                    instance=instance,
                    num_phase_bits=num_phase_bits,
                    measurement_error_probability=probability,
                    rng=standard_rng,
                    standard_backend=standard_backend,
                    analytic_window=analytic_window,
                )
                kitaev_bits = _sample_kitaev_noisy_bits(
                    instance=instance,
                    num_phase_bits=num_phase_bits,
                    measurement_error_probability=probability,
                    rng=kitaev_rng,
                    kitaev_backend=kitaev_backend,
                )
                for mode in modes:
                    standard_counts[mode] += _recovered_true_order(
                        standard_bits,
                        instance,
                        mode,
                        ekera_config,
                    )
                    kitaev_counts[mode] += _recovered_true_order(
                        kitaev_bits,
                        instance,
                        mode,
                        ekera_config,
                    )

            for mode in modes:
                cells.append(
                    OrderRecoveryDifferenceCell(
                        instance=instance,
                        measurement_error_probability=probability,
                        postprocess_mode=mode,
                        standard_successful_trials=standard_counts[mode],
                        kitaev_successful_trials=kitaev_counts[mode],
                        trials_per_algorithm=trials_per_cell,
                    )
                )
    return cells


def heatmap_matrices(
    cells: list[OrderRecoveryDifferenceCell],
    instances: list[OrderRecoveryInstance],
    probability_values: list[float],
    postprocess_mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return standard, Kitaev, difference, and standard-error arrays."""
    [mode] = normalize_postprocess_modes([postprocess_mode])
    sorted_instances = sorted(instances, key=lambda instance: instance.true_order)
    probabilities = list(probability_values)
    selected_cells = [cell for cell in cells if cell.postprocess_mode == mode]
    lookup = {
        (cell.measurement_error_probability, cell.instance.true_order): cell
        for cell in selected_cells
    }
    expected_size = len(sorted_instances) * len(probabilities)
    if len(selected_cells) != expected_size or len(lookup) != expected_size:
        raise ValueError("cells do not form a complete unique (r,p) grid")

    shape = (len(probabilities), len(sorted_instances))
    standard = np.empty(shape, dtype=float)
    kitaev = np.empty(shape, dtype=float)
    differences = np.empty(shape, dtype=float)
    standard_errors = np.empty(shape, dtype=float)
    for probability_index, probability in enumerate(probabilities):
        for order_index, instance in enumerate(sorted_instances):
            try:
                cell = lookup[(probability, instance.true_order)]
            except KeyError as exc:
                raise ValueError("cells do not form a complete (r,p) grid") from exc
            standard[probability_index, order_index] = (
                cell.standard_success_probability
            )
            kitaev[probability_index, order_index] = cell.kitaev_success_probability
            differences[probability_index, order_index] = cell.simulated_difference
            standard_errors[probability_index, order_index] = cell.standard_error
    return standard, kitaev, differences, standard_errors


def plot_order_recovery_success_difference_heatmaps(
    output_path: Path,
    cells: list[OrderRecoveryDifferenceCell],
    instances: list[OrderRecoveryInstance],
    probability_values: list[float],
    postprocess_mode: str,
    ekera_config: EkeraPostprocessingConfig,
    num_phase_bits: int,
    trials_per_cell: int,
    log_r: bool = False,
    log_p_grid: bool = False,
) -> None:
    """Save standard, Kitaev, and standard-minus-Kitaev success heatmaps."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_instances = sorted(instances, key=lambda instance: instance.true_order)
    orders = [instance.true_order for instance in sorted_instances]
    probabilities = list(probability_values)
    standard, kitaev, differences, _ = heatmap_matrices(
        cells=cells,
        instances=sorted_instances,
        probability_values=probabilities,
        postprocess_mode=postprocess_mode,
    )

    order_edges = coordinate_edges(orders, logarithmic=log_r, lower_bound=0.5)
    probability_edges = coordinate_edges(
        probabilities,
        logarithmic=log_p_grid,
        lower_bound=0.0,
        upper_bound=1.0,
    )
    success_limit = max(float(np.max(standard)), float(np.max(kitaev)))
    if success_limit <= 0.0:
        success_limit = 1.0
    success_norm = Normalize(vmin=0.0, vmax=success_limit)
    difference_limit = symmetric_color_limit(differences)
    difference_norm = TwoSlopeNorm(
        vmin=-difference_limit,
        vcenter=0.0,
        vmax=difference_limit,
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
        "Standard Shor",
        "Kitaev",
        "Difference: standard - Kitaev",
    )
    matrices = (standard, kitaev, differences)
    meshes = []
    for index, (ax, title, matrix) in enumerate(zip(axes, titles, matrices)):
        mesh = ax.pcolormesh(
            order_edges,
            probability_edges,
            matrix,
            cmap="viridis" if index < 2 else "coolwarm",
            norm=success_norm if index < 2 else difference_norm,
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
    success_colorbar = fig.colorbar(
        meshes[0],
        ax=list(axes[:2]),
        location="bottom",
        shrink=0.82,
        pad=0.08,
    )
    success_colorbar.set_label("Probability of recovering the exact order r")
    difference_colorbar = fig.colorbar(
        meshes[2],
        ax=axes[2],
        location="bottom",
        shrink=0.82,
        pad=0.08,
    )
    difference_colorbar.set_label(
        "Delta P_R = Pr_std(recover r) - Pr_Kitaev(recover r)"
    )
    fig.suptitle(
        "Noisy Exact-Order Recovery vs True Order and Measurement Error\n"
        f"{postprocess_display_label(postprocess_mode, ekera_config)}, "
        f"t={num_phase_bits}, {trials_per_cell} trials per algorithm and cell",
        fontsize=14,
    )
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _number_filename_token(value: float) -> str:
    return (
        f"{value:.12g}"
        .replace("-", "m")
        .replace("+", "")
        .replace(".", "p")
    )


def output_filename_segment(
    instances_file: Path,
    standard_backend: str,
    kitaev_backend: str,
    num_phase_bits: int,
    probability_values: list[float],
    trials_per_cell: int,
    postprocess_mode: str,
    ekera_config: EkeraPostprocessingConfig,
    log_p_grid: bool = False,
    log_r: bool = False,
) -> str:
    """Return a filename-safe description of one postprocessing heatmap."""
    if not probability_values:
        raise ValueError("probability_values must be nonempty")
    [mode] = normalize_postprocess_modes([postprocess_mode])
    algorithms = [KITAEV_ALGORITHM, STANDARD_ALGORITHM]
    ekera_segment = ""
    if mode == "ekera":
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
        "compare_algorithms"
        f"{standard_backend_filename_segment(algorithms, standard_backend)}"
        f"_kitaev_{kitaev_backend}"
        f"{instances_file_filename_segment(instances_file)}"
        f"t{num_phase_bits}"
        f"_p_{probability_filename_token(probability_values[0])}"
        f"_{probability_filename_token(probability_values[-1])}"
        f"_n{len(probability_values)}"
        f"_trials{trials_per_cell}"
        f"_post_{mode}{ekera_segment}"
        f"{'_logp' if log_p_grid else ''}"
        f"{'_logr' if log_r else ''}"
    )


def write_data_summary(
    output_path: Path,
    cells: list[OrderRecoveryDifferenceCell],
    instances: list[OrderRecoveryInstance],
    probability_values: list[float],
    instances_file: Path,
    standard_backend: str,
    kitaev_backend: str,
    num_phase_bits: int,
    trials_per_cell: int,
    postprocess_mode: str,
    ekera_config: EkeraPostprocessingConfig,
    seed: int | None,
    analytic_window_diagnostics: list[QPEWindowMassDiagnostics] | None = None,
    log_p_grid: bool = False,
) -> None:
    """Write metadata and every exact-order-recovery heatmap cell."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    standard, kitaev, differences, standard_errors = heatmap_matrices(
        cells=cells,
        instances=instances,
        probability_values=probability_values,
        postprocess_mode=postprocess_mode,
    )
    sorted_instances = sorted(instances, key=lambda instance: instance.true_order)
    lookup = {
        (cell.measurement_error_probability, cell.instance.true_order): cell
        for cell in cells
        if cell.postprocess_mode == postprocess_mode
    }
    lines = [
        "Standard-vs-Kitaev Exact-Order Recovery Heatmap Summary",
        f"Instances file = {instances_file}",
        f"Standard backend = {standard_backend}",
        f"Kitaev backend = {kitaev_backend}",
        f"Postprocessing = {postprocess_mode}",
        f"Fixed phase-estimation bits = {num_phase_bits}",
        f"Probability grid = {'logarithmic' if log_p_grid else 'linear'}",
        "Probability values = "
        + ", ".join(f"{probability:.12g}" for probability in probability_values),
        f"Trials per algorithm and (r,p) cell = {trials_per_cell}",
        f"Seed = {'random' if seed is None else seed}",
    ]
    if postprocess_mode == "ekera":
        lines.extend(
            [
                f"Ekera frequency-search bound B = {ekera_config.frequency_search_bound}",
                "Ekera smoothness multiplier c = "
                f"{ekera_config.smoothness_multiplier:.12g}",
                "Ekera order-bit bound m = "
                f"{ekera_config.order_bit_bound if ekera_config.order_bit_bound is not None else 'derived separately from each N'}",
            ]
        )
    lines.extend(
        [
            "",
            *analytic_window_diagnostics_summary_lines(analytic_window_diagnostics),
            *([""] if analytic_window_diagnostics else []),
            "Definitions:",
            "  Success means the selected postprocessor returned the exact true order r.",
            "  Delta P_R = Pr_std(recover r) - Pr_Kitaev(recover r).",
            "  Positive Delta P_R favors standard Shor; negative Delta P_R favors Kitaev.",
            "  Standard error assumes independent standard and Kitaev binomial estimates.",
            "  No CF-membership semi-analytic conversion is applied; it is not valid for Ekera postprocessing.",
            "",
            "Per-cell data:",
            "  p | true r | N | a | Pr_std(recover r) | std successes | Pr_Kitaev(recover r) | Kitaev successes | Delta simulated | standard error | Delta/SE | trials each",
        ]
    )
    for probability_index, probability in enumerate(probability_values):
        for order_index, instance in enumerate(sorted_instances):
            cell = lookup[(probability, instance.true_order)]
            standard_error = standard_errors[probability_index, order_index]
            difference = differences[probability_index, order_index]
            z_score = difference / standard_error if standard_error > 0.0 else math.nan
            lines.append(
                f"  {probability:>8.6f} |"
                f" {instance.true_order:>6} |"
                f" {instance.N:>5} |"
                f" {instance.a:>5} |"
                f" {standard[probability_index, order_index]:>17.6f} |"
                f" {cell.standard_successful_trials:>13} |"
                f" {kitaev[probability_index, order_index]:>20.6f} |"
                f" {cell.kitaev_successful_trials:>16} |"
                f" {difference:>15.6f} |"
                f" {standard_error:>14.6f} |"
                f" {z_score:>8.4f} |"
                f" {cell.trials_per_algorithm:>11}"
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
            "Plot standard, Kitaev, and standard-minus-Kitaev exact-order "
            "recovery heatmaps over true order r and measurement-error "
            "probability p."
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
    parser.add_argument("--min-p", type=float, default=DEFAULT_MIN_PROBABILITY)
    parser.add_argument("--max-p", type=float, default=DEFAULT_MAX_PROBABILITY)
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
        "--postprocess",
        nargs="+",
        choices=POSTPROCESS_CHOICES,
        default=["one_shot"],
        help=(
            "Postprocessors to evaluate on the same measured bitstrings; "
            "one figure and summary are written per mode"
        ),
    )
    parser.add_argument(
        "--ekera-frequency-bound",
        type=int,
        default=DEFAULT_EKERA_FREQUENCY_SEARCH_BOUND,
        metavar="B",
        help="For Ekera, solve measured frequencies j-B through j+B",
    )
    parser.add_argument(
        "--ekera-smoothness-multiplier",
        type=float,
        default=DEFAULT_EKERA_SMOOTHNESS_MULTIPLIER,
        metavar="C",
        help="For Ekera, use the c*m-smooth missing-factor bound",
    )
    parser.add_argument(
        "--ekera-order-bit-bound",
        type=int,
        default=None,
        metavar="M",
        help=(
            "Optional common Ekera order bound m satisfying 2**m > r for "
            "every input instance; default derives a conservative m from each N"
        ),
    )
    parser.add_argument(
        "--standard-backend",
        choices=STANDARD_BACKEND_CHOICES,
        default=ANALYTIC_STANDARD_BACKEND,
        help=(
            "Backend used for standard Shor. eigenphase samples the full "
            "ideal QPE distribution in O(t) without a sampling window."
        ),
    )
    parser.add_argument(
        "--kitaev-backend",
        choices=KITAEV_BACKEND_CHOICES,
        default=KITAEV_EIGENPHASE_BACKEND,
        help=(
            "The eigenphase backend preserves adaptive measurement-error "
            "propagation without evolving the work register"
        ),
    )
    parser.add_argument(
        "--analytic-window-diagnostics",
        action="store_true",
        help="Compute exhaustive captured-mass diagnostics for the analytic standard backend",
    )
    parser.add_argument("--analytic-window", type=int, default=100)
    parser.add_argument(
        "--max-statevector-amplitudes",
        type=int,
        default=DEFAULT_MAX_STATEVECTOR_AMPLITUDES,
    )
    parser.add_argument("--log-r", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--summary-output", type=Path, default=None)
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
    if args.analytic_window < 0:
        parser.error("analytic-window must be >= 0")

    try:
        postprocess_modes = normalize_postprocess_modes(args.postprocess)
        ekera_config = validate_ekera_postprocessing_config(
            EkeraPostprocessingConfig(
                frequency_search_bound=args.ekera_frequency_bound,
                smoothness_multiplier=args.ekera_smoothness_multiplier,
                order_bit_bound=args.ekera_order_bit_bound,
            )
        )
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
        validate_ekera_order_bit_bound_for_instances(instances, ekera_config)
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

    cells = simulate_order_recovery_difference_heatmap(
        instances=instances,
        probability_values=probability_values,
        num_phase_bits=args.bits,
        trials_per_cell=args.trials_per_cell,
        rng=np.random.default_rng(args.seed),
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
            instances_file=args.instances_file,
            standard_backend=args.standard_backend,
            kitaev_backend=args.kitaev_backend,
            num_phase_bits=args.bits,
            probability_values=probability_values,
            trials_per_cell=args.trials_per_cell,
            postprocess_mode=postprocess_mode,
            ekera_config=ekera_config,
            log_p_grid=args.log_p_grid,
            log_r=args.log_r,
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
            / f"order_recovery_success_difference_heatmap_{suffix}.png"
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
            / f"order_recovery_success_difference_heatmap_summary_{suffix}.txt"
        )
        plot_order_recovery_success_difference_heatmaps(
            output_path=figure_output_path,
            cells=cells,
            instances=instances,
            probability_values=probability_values,
            postprocess_mode=postprocess_mode,
            ekera_config=ekera_config,
            num_phase_bits=args.bits,
            trials_per_cell=args.trials_per_cell,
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
            kitaev_backend=args.kitaev_backend,
            num_phase_bits=args.bits,
            trials_per_cell=args.trials_per_cell,
            postprocess_mode=postprocess_mode,
            ekera_config=ekera_config,
            seed=args.seed,
            analytic_window_diagnostics=analytic_window_diagnostics,
            log_p_grid=args.log_p_grid,
        )
        print(f"Saved {postprocess_mode} figure to: {figure_output_path}")
        print(f"Saved {postprocess_mode} data summary to: {summary_output_path}")

    print(f"Instances file: {args.instances_file}")
    print(f"Orders: {len(instances)}")
    print(f"Probability values: {len(probability_values)}")
    print(f"Trials per algorithm and cell: {args.trials_per_cell}")
    print(f"Postprocessing: {', '.join(postprocess_modes)}")
    if "ekera" in postprocess_modes:
        print(
            "Ekera parameters: "
            f"B={ekera_config.frequency_search_bound}, "
            f"c={ekera_config.smoothness_multiplier:g}, "
            "m="
            f"{ekera_config.order_bit_bound if ekera_config.order_bit_bound is not None else 'per-instance'}"
        )
    print(f"Standard backend: {args.standard_backend}")
    print(f"Kitaev backend: {args.kitaev_backend}")
    if args.standard_backend == ANALYTIC_STANDARD_BACKEND:
        print(f"Analytic window: {args.analytic_window}")
        if analytic_window_diagnostics is not None:
            print(
                "Analytic window captured mass: "
                f"{analytic_window_diagnostics_console_label(analytic_window_diagnostics)}"
            )
    print(f"Seed: {'random' if args.seed is None else args.seed}")
    print(f"Elapsed time: {time.perf_counter() - start_time:.2f} s")


if __name__ == "__main__":
    main()
