from __future__ import annotations

# ruff: noqa: E402

import argparse
import json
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


from graphs.control_error.order_oracle import ExactOrderOracle
from graphs.measurement_error.kitaev_eigenphase_sampling import (
    KITAEV_BACKEND_CHOICES,
    KITAEV_EIGENPHASE_BACKEND,
)
from graphs.measurement_error.plot_base_averaged_order_recovery_difference_vs_error_probability import (
    ALL_BASES_MODE,
    BASE_MODE_CHOICES,
    DEFAULT_MAX_PROBABILITY,
    DEFAULT_MIN_PROBABILITY,
    DEFAULT_NUM_PROBABILITY_POINTS,
    DEFAULT_TRIALS_PER_BASE,
    DEFAULT_TRIALS_PER_PROBABILITY,
    RANDOM_BASES_MODE,
    BaseAveragedRecoveryPoint,
    build_coprime_base_instances,
    is_composite,
    simulate_base_averaged_order_recovery,
    simulate_random_base_averaged_order_recovery_for_number,
)
from graphs.measurement_error.plot_cf_membership_difference_heatmap import (
    build_probability_values,
    coordinate_edges,
    probability_filename_token,
    symmetric_color_limit,
)
from graphs.measurement_error.plot_order_recovery_success_difference_heatmap import (
    POSTPROCESS_CHOICES,
    normalize_postprocess_modes,
    postprocess_display_label,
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
from shor_common.modular_unitaries import register_size
from shor_common.shor_utils import default_num_phase_bits
from shor_standard.backends import (
    EIGENPHASE_STANDARD_BACKEND,
    STANDARD_BACKEND_CHOICES,
)


@dataclass(frozen=True)
class NumberSweepInput:
    N: int
    num_phase_bits: int
    num_work_qubits: int
    eligible_base_count: int
    instances: tuple[OrderRecoveryInstance, ...]


@dataclass(frozen=True)
class NumberSweepResult:
    sweep_input: NumberSweepInput
    points: tuple[BaseAveragedRecoveryPoint, ...]


def validate_ekera_bound_for_sweep_inputs(
    sweep_inputs: list[NumberSweepInput],
    ekera_config: EkeraPostprocessingConfig,
) -> None:
    """Require 2**m to exceed every possible order in the sweep."""
    m = ekera_config.order_bit_bound
    if m is None:
        return
    limit = 1 << m
    violations = []
    for sweep_input in sweep_inputs:
        maximum_order = (
            max(instance.true_order for instance in sweep_input.instances)
            if sweep_input.instances
            else ExactOrderOracle(sweep_input.N).group_exponent
        )
        if maximum_order >= limit:
            violations.append((sweep_input.N, maximum_order))
    if violations:
        raise ValueError(
            "ekera-order-bit-bound must satisfy 2**M > r for every eligible "
            f"base; violating (N, maximum order) values: {violations}"
        )


def load_numbers_file(numbers_file: Path) -> list[int]:
    """Load a distinct ordered list from a JSON object with a numbers field."""
    try:
        payload = json.loads(numbers_file.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"could not read numbers file: {numbers_file}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"numbers file is not valid JSON: {exc}") from exc

    if not isinstance(payload, dict) or "numbers" not in payload:
        raise ValueError(
            'numbers file must be a JSON object containing a "numbers" list'
        )
    numbers = payload["numbers"]
    if not isinstance(numbers, list) or not numbers:
        raise ValueError('the JSON "numbers" value must be a nonempty list')
    if any(isinstance(value, bool) or not isinstance(value, int) for value in numbers):
        raise ValueError('every entry in the JSON "numbers" list must be an integer')
    if len(set(numbers)) != len(numbers):
        raise ValueError('the JSON "numbers" list must not contain duplicates')
    return numbers


def build_number_sweep_inputs(
    numbers: list[int],
    fixed_num_phase_bits: int | None = None,
    enumerate_all_bases: bool = True,
) -> list[NumberSweepInput]:
    """Build all fixed-N inputs, using t(N) unless a common t is requested."""
    if not numbers:
        raise ValueError("numbers must be nonempty")
    if fixed_num_phase_bits is not None and fixed_num_phase_bits < 1:
        raise ValueError("bits must be >= 1")

    sweep_inputs = []
    for N in numbers:
        if not is_composite(N):
            raise ValueError(f"N={N} must be a composite integer >= 4")
        if enumerate_all_bases:
            instances = build_coprime_base_instances(N)
            eligible_base_count = len(instances)
        else:
            instances = []
            eligible_base_count = ExactOrderOracle(N).eligible_base_count
        sweep_inputs.append(
            NumberSweepInput(
                N=N,
                num_phase_bits=(
                    default_num_phase_bits(N)
                    if fixed_num_phase_bits is None
                    else fixed_num_phase_bits
                ),
                num_work_qubits=register_size(N),
                eligible_base_count=eligible_base_count,
                instances=tuple(instances),
            )
        )
    return sweep_inputs


def simulate_number_sweep(
    sweep_inputs: list[NumberSweepInput],
    probability_values: list[float],
    rng: np.random.Generator,
    base_mode: str,
    trials_per_base: int,
    trials_per_probability: int,
    postprocess_modes: list[str] | tuple[str, ...] | str | None,
    ekera_config: EkeraPostprocessingConfig,
    standard_backend: str,
    analytic_window: int,
    kitaev_backend: str,
    show_progress: bool = False,
) -> list[NumberSweepResult]:
    """Simulate every (N,p) cell while preserving the JSON number order."""
    if not sweep_inputs:
        raise ValueError("sweep_inputs must be nonempty")

    results = []
    for number_index, sweep_input in enumerate(sweep_inputs, start=1):
        if show_progress:
            print(
                f"N={sweep_input.N} ({number_index}/{len(sweep_inputs)}), "
                f"t={sweep_input.num_phase_bits}, "
                f"eligible bases={sweep_input.eligible_base_count}",
                flush=True,
            )
        number_rng = np.random.default_rng(int(rng.integers(0, 2**63 - 1)))
        if base_mode == RANDOM_BASES_MODE and not sweep_input.instances:
            points = simulate_random_base_averaged_order_recovery_for_number(
                N=sweep_input.N,
                probability_values=probability_values,
                num_phase_bits=sweep_input.num_phase_bits,
                trials_per_probability=trials_per_probability,
                rng=number_rng,
                postprocess_modes=postprocess_modes,
                ekera_config=ekera_config,
                standard_backend=standard_backend,
                analytic_window=analytic_window,
                kitaev_backend=kitaev_backend,
                show_progress=show_progress,
            )
        else:
            points = simulate_base_averaged_order_recovery(
                instances=list(sweep_input.instances),
                probability_values=probability_values,
                num_phase_bits=sweep_input.num_phase_bits,
                rng=number_rng,
                base_mode=base_mode,
                trials_per_base=trials_per_base,
                trials_per_probability=trials_per_probability,
                postprocess_modes=postprocess_modes,
                ekera_config=ekera_config,
                standard_backend=standard_backend,
                analytic_window=analytic_window,
                kitaev_backend=kitaev_backend,
                show_progress=show_progress,
            )
        results.append(
            NumberSweepResult(
                sweep_input=sweep_input,
                points=tuple(points),
            )
        )
    return results


def number_heatmap_matrices(
    results: list[NumberSweepResult],
    probability_values: list[float],
    postprocess_mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return standard, Kitaev, difference, and paired-SE (p,N) matrices."""
    [mode] = normalize_postprocess_modes([postprocess_mode])
    if not results:
        raise ValueError("results must be nonempty")
    probabilities = [float(probability) for probability in probability_values]
    if not probabilities:
        raise ValueError("probability_values must be nonempty")

    shape = (len(probabilities), len(results))
    standard = np.empty(shape, dtype=float)
    kitaev = np.empty(shape, dtype=float)
    differences = np.empty(shape, dtype=float)
    standard_errors = np.empty(shape, dtype=float)
    for number_index, result in enumerate(results):
        lookup = {
            point.measurement_error_probability: point
            for point in result.points
            if point.postprocess_mode == mode
        }
        if len(lookup) != len(probabilities):
            raise ValueError("results do not form a complete unique (N,p) grid")
        for probability_index, probability in enumerate(probabilities):
            try:
                point = lookup[probability]
            except KeyError as exc:
                raise ValueError(
                    "results do not form a complete unique (N,p) grid"
                ) from exc
            standard[probability_index, number_index] = (
                point.standard_success_probability
            )
            kitaev[probability_index, number_index] = (
                point.kitaev_success_probability
            )
            differences[probability_index, number_index] = point.difference
            standard_errors[probability_index, number_index] = (
                point.difference_standard_error
            )
    return standard, kitaev, differences, standard_errors


def _sampling_display_label(
    base_mode: str,
    trials_per_base: int,
    trials_per_probability: int,
) -> str:
    if base_mode == ALL_BASES_MODE:
        return f"all eligible bases, {trials_per_base} trials per base and cell"
    return (
        "one uniform base per paired trial, "
        f"{trials_per_probability} trials per cell"
    )


def plot_number_order_recovery_heatmaps(
    output_path: Path,
    results: list[NumberSweepResult],
    probability_values: list[float],
    postprocess_mode: str,
    ekera_config: EkeraPostprocessingConfig,
    base_mode: str,
    trials_per_base: int,
    trials_per_probability: int,
    fixed_num_phase_bits: int | None,
    log_p_grid: bool = False,
    difference_color_max: float | None = None,
) -> None:
    """Save absolute and standard-minus-Kitaev exact-order heatmaps."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    standard, kitaev, differences, _ = number_heatmap_matrices(
        results=results,
        probability_values=probability_values,
        postprocess_mode=postprocess_mode,
    )
    numbers = [result.sweep_input.N for result in results]
    x_edges = np.arange(len(numbers) + 1, dtype=float)
    x_centers = np.arange(len(numbers), dtype=float) + 0.5
    probability_edges = coordinate_edges(
        probability_values,
        logarithmic=log_p_grid,
        lower_bound=0.0,
        upper_bound=1.0,
    )
    difference_limit = (
        symmetric_color_limit(differences)
        if difference_color_max is None
        else difference_color_max
    )
    success_norm = Normalize(vmin=0.0, vmax=1.0)
    difference_norm = TwoSlopeNorm(
        vmin=-difference_limit,
        vcenter=0.0,
        vmax=difference_limit,
    )

    figure_width = max(16.0, min(24.0, 12.0 + 0.22 * len(numbers)))
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(figure_width, 6.6),
        sharey=True,
        constrained_layout=True,
    )
    titles = ("Standard Shor", "Kitaev", "Difference: standard - Kitaev")
    matrices = (standard, kitaev, differences)
    meshes = []
    for index, (ax, title, matrix) in enumerate(zip(axes, titles, matrices)):
        mesh = ax.pcolormesh(
            x_edges,
            probability_edges,
            matrix,
            cmap="viridis" if index < 2 else "coolwarm",
            norm=success_norm if index < 2 else difference_norm,
            shading="flat",
            rasterized=True,
        )
        meshes.append(mesh)
        ax.set_title(title)
        ax.set_xlabel("Input number N")
        ax.set_xticks(x_centers)
        ax.set_xticklabels([str(N) for N in numbers], rotation=45, ha="right")
        ax.set_xlim(x_edges[0], x_edges[-1])
        ax.set_ylim(probability_edges[0], probability_edges[-1])
        if log_p_grid:
            ax.set_yscale("log")

    axes[0].set_ylabel("Independent measurement bit-flip probability p")
    success_colorbar = fig.colorbar(
        meshes[0],
        ax=list(axes[:2]),
        location="bottom",
        shrink=0.82,
        pad=0.12,
    )
    success_colorbar.set_label("Probability of recovering the exact order r")
    difference_colorbar = fig.colorbar(
        meshes[2],
        ax=axes[2],
        location="bottom",
        shrink=0.82,
        pad=0.12,
    )
    difference_colorbar.set_label(
        "Delta P_R = Pr_std(recover r) - Pr_Kitaev(recover r)"
    )
    bit_label = (
        f"fixed t={fixed_num_phase_bits}"
        if fixed_num_phase_bits is not None
        else "per-number t(N)=2 ceil(log2 N)+1"
    )
    fig.suptitle(
        "Base-Averaged Exact-Order Recovery vs N and Measurement Error\n"
        f"{postprocess_display_label(postprocess_mode, ekera_config)}, "
        f"{bit_label}; "
        + _sampling_display_label(
            base_mode,
            trials_per_base,
            trials_per_probability,
        ),
        fontsize=14,
    )
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _number_filename_token(value: float) -> str:
    return f"{value:.12g}".replace("-", "m").replace("+", "").replace(".", "p")


def output_filename_segment(
    numbers_file: Path,
    standard_backend: str,
    kitaev_backend: str,
    fixed_num_phase_bits: int | None,
    probability_values: list[float],
    base_mode: str,
    trials_per_base: int,
    trials_per_probability: int,
    postprocess_mode: str,
    ekera_config: EkeraPostprocessingConfig,
    log_p_grid: bool = False,
    difference_color_max: float | None = None,
) -> str:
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
        f"numbers_{numbers_file.stem.lower()}"
        f"_standard_{standard_backend}_kitaev_{kitaev_backend}"
        f"_{f't{fixed_num_phase_bits}' if fixed_num_phase_bits is not None else 't_by_N'}"
        f"_p_{probability_filename_token(probability_values[0])}"
        f"_{probability_filename_token(probability_values[-1])}"
        f"_n{len(probability_values)}_{trial_segment}"
        f"_post_{postprocess_mode}{ekera_segment}"
        f"{'_logp' if log_p_grid else ''}"
        + (
            f"_dcmax{_number_filename_token(difference_color_max)}"
            if difference_color_max is not None
            else ""
        )
    )


def write_data_summary(
    output_path: Path,
    results: list[NumberSweepResult],
    probability_values: list[float],
    numbers_file: Path,
    postprocess_mode: str,
    ekera_config: EkeraPostprocessingConfig,
    base_mode: str,
    trials_per_base: int,
    trials_per_probability: int,
    fixed_num_phase_bits: int | None,
    standard_backend: str,
    kitaev_backend: str,
    seed: int | None,
    log_p_grid: bool = False,
    difference_color_max: float | None = None,
) -> None:
    """Write run metadata and every aggregate (N,p) heatmap cell."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    standard, kitaev, differences, standard_errors = number_heatmap_matrices(
        results=results,
        probability_values=probability_values,
        postprocess_mode=postprocess_mode,
    )
    lines = [
        "Base-Averaged Exact-Order Recovery Heatmap by Number",
        f"Numbers file = {numbers_file}",
        "Numbers in JSON order = "
        + ", ".join(str(result.sweep_input.N) for result in results),
        f"Base sampling mode = {base_mode}",
        "Base target distribution = uniform over 2 <= a <= N-2 with gcd(a,N)=1",
        "Sampling = "
        + _sampling_display_label(
            base_mode,
            trials_per_base,
            trials_per_probability,
        ),
        f"Standard backend = {standard_backend}",
        f"Kitaev backend = {kitaev_backend}",
        f"Postprocessing = {postprocess_mode}",
        "Phase-estimation bits = "
        + (
            str(fixed_num_phase_bits)
            if fixed_num_phase_bits is not None
            else "2*ceil(log2(N))+1 separately for each N"
        ),
        f"Probability grid = {'logarithmic' if log_p_grid else 'linear'}",
        "Probability values = "
        + ", ".join(f"{probability:.12g}" for probability in probability_values),
        "Difference color maximum = "
        f"{difference_color_max if difference_color_max is not None else 'automatic'}",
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
            "Per-number configuration:",
            "  N | phase bits t | eligible bases",
        ]
    )
    for result in results:
        lines.append(
            f"  {result.sweep_input.N:>8} |"
            f" {result.sweep_input.num_phase_bits:>12} |"
            f" {result.sweep_input.eligible_base_count:>14}"
        )

    lines.extend(
        [
            "",
            "Definitions:",
            "  Success means recovery of the exact true multiplicative order r, not factorization success.",
            "  Delta P_R = Pr_std(recover r) - Pr_Kitaev(recover r).",
            "  Each paired trial uses the same selected base for both algorithms,",
            "  with independent quantum samples and measurement-error masks.",
            "  The interval is Delta P_R +/- 1.96 paired Monte Carlo SE.",
            "  In all mode the SE conditions on the complete finite base set;",
            "  in random mode it also includes uniform base-selection randomness.",
            "",
            "Aggregate heatmap cells:",
            "  N | p | t | eligible bases | sampled bases | Pr_std | Pr_Kitaev | Delta P_R | paired SE | CI lower | CI upper | std successes | Kitaev successes | paired trials",
        ]
    )
    for number_index, result in enumerate(results):
        point_lookup = {
            point.measurement_error_probability: point
            for point in result.points
            if point.postprocess_mode == postprocess_mode
        }
        for probability_index, probability in enumerate(probability_values):
            point = point_lookup[float(probability)]
            standard_error = standard_errors[probability_index, number_index]
            lower = differences[probability_index, number_index] - 1.96 * standard_error
            upper = differences[probability_index, number_index] + 1.96 * standard_error
            sampled_bases = sum(
                count.paired_trials > 0 for count in point.base_counts
            )
            lines.append(
                f"  {result.sweep_input.N:>8} |"
                f" {probability:>8.6f} |"
                f" {result.sweep_input.num_phase_bits:>3} |"
                f" {result.sweep_input.eligible_base_count:>14} |"
                f" {sampled_bases:>13} |"
                f" {standard[probability_index, number_index]:>7.6f} |"
                f" {kitaev[probability_index, number_index]:>9.6f} |"
                f" {differences[probability_index, number_index]:>9.6f} |"
                f" {standard_error:>9.6f} |"
                f" {lower:>8.6f} |"
                f" {upper:>8.6f} |"
                f" {point.standard_successful_trials:>13} |"
                f" {point.kitaev_successful_trials:>16} |"
                f" {point.paired_trials:>13}"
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
            "Plot standard, Kitaev, and standard-minus-Kitaev base-averaged "
            "exact-order recovery heatmaps over input N and measurement-error p."
        )
    )
    parser.add_argument(
        "--numbers-file",
        type=Path,
        required=True,
        help='JSON object containing a nonempty "numbers" list',
    )
    parser.add_argument(
        "--base-mode",
        choices=BASE_MODE_CHOICES,
        default="random",
        help=(
            "all gives every eligible base equal trials; random samples one "
            "uniform eligible base on every paired trial"
        ),
    )
    parser.add_argument(
        "--trials-per-base",
        type=int,
        default=DEFAULT_TRIALS_PER_BASE,
        help="Trials for every base and (N,p) cell in --base-mode all",
    )
    parser.add_argument(
        "--trials-per-cell",
        "--trials",
        dest="trials_per_probability",
        type=int,
        default=DEFAULT_TRIALS_PER_PROBABILITY,
        help="Total paired trials per (N,p) cell in --base-mode random",
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=None,
        help=(
            "Optional common phase-bit count; default uses "
            "2*ceil(log2(N))+1 separately for each N"
        ),
    )
    parser.add_argument("--min-p", type=float, default=DEFAULT_MIN_PROBABILITY)
    parser.add_argument("--max-p", type=float, default=DEFAULT_MAX_PROBABILITY)
    parser.add_argument(
        "--num-points",
        type=int,
        default=DEFAULT_NUM_PROBABILITY_POINTS,
        help="Number of p values including both endpoints",
    )
    parser.add_argument("--log-p-grid", action="store_true")
    parser.add_argument(
        "--postprocess",
        nargs="+",
        choices=POSTPROCESS_CHOICES,
        default=["one_shot"],
        help="Write one heatmap and summary per selected postprocessor",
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
        help="Optional common m satisfying 2**m > r for every eligible base",
    )
    parser.add_argument(
        "--standard-backend",
        choices=STANDARD_BACKEND_CHOICES,
        default=EIGENPHASE_STANDARD_BACKEND,
    )
    parser.add_argument(
        "--kitaev-backend",
        choices=KITAEV_BACKEND_CHOICES,
        default=KITAEV_EIGENPHASE_BACKEND,
    )
    parser.add_argument("--analytic-window", type=int, default=100)
    parser.add_argument(
        "--max-statevector-amplitudes",
        type=int,
        default=DEFAULT_MAX_STATEVECTOR_AMPLITUDES,
    )
    parser.add_argument(
        "--difference-color-max",
        type=float,
        default=None,
        help="Set the difference color scale to symmetric +/- this value",
    )
    parser.add_argument("--seed", type=int, default=None)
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
        parser.error("trials-per-cell must be >= 1")
    if args.analytic_window < 0:
        parser.error("analytic-window must be >= 0")
    if args.difference_color_max is not None:
        if not math.isfinite(args.difference_color_max):
            parser.error("difference-color-max must be finite")
        if args.difference_color_max <= 0.0:
            parser.error("difference-color-max must be > 0")

    try:
        numbers = load_numbers_file(args.numbers_file)
        sweep_inputs = build_number_sweep_inputs(
            numbers=numbers,
            fixed_num_phase_bits=args.bits,
            enumerate_all_bases=args.base_mode == ALL_BASES_MODE,
        )
        probability_values = build_probability_values(
            min_probability=args.min_p,
            max_probability=args.max_p,
            num_points=args.num_points,
            log_p_grid=args.log_p_grid,
        )
        postprocess_modes = normalize_postprocess_modes(args.postprocess)
        ekera_config = validate_ekera_postprocessing_config(
            EkeraPostprocessingConfig(
                frequency_search_bound=args.ekera_frequency_bound,
                smoothness_multiplier=args.ekera_smoothness_multiplier,
                order_bit_bound=args.ekera_order_bit_bound,
            )
        )
        if "ekera" in postprocess_modes:
            validate_ekera_bound_for_sweep_inputs(
                sweep_inputs,
                ekera_config,
            )
        for sweep_input in sweep_inputs:
            validate_statevector_budget(
                algorithms=[KITAEV_ALGORITHM, STANDARD_ALGORITHM],
                standard_backend=args.standard_backend,
                num_phase_bits=sweep_input.num_phase_bits,
                max_N=sweep_input.N,
                max_statevector_amplitudes=args.max_statevector_amplitudes,
            )
    except ValueError as exc:
        parser.error(str(exc))

    results = simulate_number_sweep(
        sweep_inputs=sweep_inputs,
        probability_values=probability_values,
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
            numbers_file=args.numbers_file,
            standard_backend=args.standard_backend,
            kitaev_backend=args.kitaev_backend,
            fixed_num_phase_bits=args.bits,
            probability_values=probability_values,
            base_mode=args.base_mode,
            trials_per_base=args.trials_per_base,
            trials_per_probability=args.trials_per_probability,
            postprocess_mode=postprocess_mode,
            ekera_config=ekera_config,
            log_p_grid=args.log_p_grid,
            difference_color_max=args.difference_color_max,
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
            / f"base_averaged_order_recovery_heatmap_by_number_{suffix}.png"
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
            / f"base_averaged_order_recovery_heatmap_by_number_{suffix}.txt"
        )
        plot_number_order_recovery_heatmaps(
            output_path=figure_output_path,
            results=results,
            probability_values=probability_values,
            postprocess_mode=postprocess_mode,
            ekera_config=ekera_config,
            base_mode=args.base_mode,
            trials_per_base=args.trials_per_base,
            trials_per_probability=args.trials_per_probability,
            fixed_num_phase_bits=args.bits,
            log_p_grid=args.log_p_grid,
            difference_color_max=args.difference_color_max,
        )
        write_data_summary(
            output_path=summary_output_path,
            results=results,
            probability_values=probability_values,
            numbers_file=args.numbers_file,
            postprocess_mode=postprocess_mode,
            ekera_config=ekera_config,
            base_mode=args.base_mode,
            trials_per_base=args.trials_per_base,
            trials_per_probability=args.trials_per_probability,
            fixed_num_phase_bits=args.bits,
            standard_backend=args.standard_backend,
            kitaev_backend=args.kitaev_backend,
            seed=args.seed,
            log_p_grid=args.log_p_grid,
            difference_color_max=args.difference_color_max,
        )
        print(f"Saved {postprocess_mode} figure to: {figure_output_path}")
        print(f"Saved {postprocess_mode} data summary to: {summary_output_path}")

    print(f"Numbers file: {args.numbers_file}")
    print(f"Numbers: {', '.join(str(N) for N in numbers)}")
    print(f"Base mode: {args.base_mode}")
    if args.base_mode == ALL_BASES_MODE:
        print(f"Trials per base and (N,p) cell: {args.trials_per_base}")
    else:
        print(f"Paired trials per (N,p) cell: {args.trials_per_probability}")
    print(
        "Phase-estimation bits: "
        + (
            str(args.bits)
            if args.bits is not None
            else "2*ceil(log2(N))+1 per N"
        )
    )
    print(f"Postprocessing: {', '.join(postprocess_modes)}")
    print(f"Standard backend: {args.standard_backend}")
    print(f"Kitaev backend: {args.kitaev_backend}")
    print(f"Seed: {'random' if args.seed is None else args.seed}")
    print(f"Elapsed time: {time.perf_counter() - start_time:.2f} s")


if __name__ == "__main__":
    main()
