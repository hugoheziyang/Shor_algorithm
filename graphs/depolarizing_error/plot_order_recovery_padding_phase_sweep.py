from __future__ import annotations

import argparse
import math
import os
import sys
import time
from dataclasses import dataclass
from fractions import Fraction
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


from graphs.depolarizing_error.cf_common import (
    ALGORITHM_CHOICES,
    DEFAULT_DATA_DIR,
    DEFAULT_FIGURE_DIR,
    DEFAULT_MAX_STATEVECTOR_AMPLITUDES,
    KITAEV_ALGORITHM,
    STANDARD_ALGORITHM,
    algorithm_display_label,
    algorithm_filename_prefix,
    build_fixed_instance,
    validate_depolarizing_standard_backend,
    validate_statevector_budget,
)
from graphs.depolarizing_error.plot_hamming_distance_vs_error_probability import (
    BLOCK_DEPOLARIZING_MODEL,
    ERROR_MODEL_CHOICES,
    add_depolarizing_region_argument,
    depolarizing_region_display_label,
    depolarizing_region_filename_segment,
    depolarizing_region_phase_bits,
    error_config_for_model,
    error_model_display_label,
    error_model_filename_label,
    normalize_error_model,
)
from graphs.depolarizing_error.plot_order_recovery_success_vs_error_probability import (
    PAULI_LINE_STYLES,
    POSTPROCESS_MARKERS,
    RANDOM_PAULI_TOKEN,
    depolarizing_pauli_selection_token,
    depolarizing_pauli_selections_display_label,
    depolarizing_pauli_selections_filename_segment,
    ekera_config_filename_segment,
    normalize_depolarizing_pauli_selections,
    normalize_depolarizing_pauli_specs,
    normalize_postprocess_modes,
    postprocess_display_label,
    postprocess_filename_segment,
    wrap_plot_description_rows,
)
from graphs.depolarizing_error.plot_order_recovery_success_vs_order import (
    OrderRecoveryInstance,
    normalize_algorithms,
    probability_token,
    validate_error_probabilities,
)
from graphs.depolarizing_error.plot_phase_estimation_distribution import (
    depolarizing_pauli_display_label,
)
from graphs.depolarizing_error.work_register import (
    add_work_unitary_extension_argument,
    add_work_register_arguments,
    effective_work_qubits_for_N,
    resolve_work_qubits,
    work_unitary_extension_display_label,
    work_unitary_extension_filename_segment,
    work_register_display_label,
    work_register_filename_segment,
)
from shor_common.errors import (
    CONTROLLED_UNITARY_DEPOLARIZING_PAULI_CHOICES,
    ControlledUnitaryDepolarizingPauliSpec,
)
from shor_common.classical_post import (
    DEFAULT_EKERA_FREQUENCY_SEARCH_BOUND,
    DEFAULT_EKERA_SMOOTHNESS_MULTIPLIER,
    EkeraPostprocessingConfig,
    validate_ekera_postprocessing_config,
)
from shor_common.modular_unitaries import IDENTITY_WORK_UNITARY_EXTENSION
from shor_common.shor_utils import (
    VALID_POSTPROCESS_MODES,
    default_num_phase_bits,
    recover_order_with_mode,
)
from shor_one_qubit.shor import (
    shor_order_finding_attempt as kitaev_order_finding_attempt,
)
from shor_standard.shor import (
    shor_order_finding_attempt as standard_order_finding_attempt,
)
from shor_standard.backends import (
    STANDARD_BACKEND_CHOICES,
    STATEVECTOR_STANDARD_BACKEND,
)


DEFAULT_ERROR_PROBABILITY = 0.01
DEFAULT_PHASE_GRID_SIZE = 60
DEFAULT_TRIALS = 1000
Z_95 = 1.959963984540054
EXCESS_PLOT_METRIC = "excess"
ABSOLUTE_PLOT_METRIC = "absolute"
PLOT_METRIC_CHOICES = (EXCESS_PLOT_METRIC, ABSOLUTE_PLOT_METRIC)
POSTPROCESS_COLORS = {
    "one_shot": "#1F6F78",
    "rescue": "#C27A1A",
    "ekera": "#A23B2A",
}


@dataclass(frozen=True)
class PaddingPhaseSweepPoint:
    algorithm: str
    depolarizing_paulis: tuple[str, ...] | None
    phase_fraction: float
    successes: int
    baseline_successes: int
    trials: int
    paired_difference_sum_squares: int
    postprocess_mode: str = "one_shot"

    @property
    def success_probability(self) -> float:
        return self.successes / self.trials

    @property
    def baseline_probability(self) -> float:
        return self.baseline_successes / self.trials

    @property
    def excess_success_probability(self) -> float:
        return self.success_probability - self.baseline_probability

    @property
    def success_standard_error(self) -> float:
        probability = self.success_probability
        return math.sqrt(probability * (1.0 - probability) / self.trials)

    @property
    def paired_standard_error(self) -> float:
        if self.trials <= 1:
            return 0.0
        mean = self.excess_success_probability
        sample_variance = (
            self.paired_difference_sum_squares - self.trials * mean * mean
        ) / (self.trials - 1)
        return math.sqrt(max(0.0, sample_variance) / self.trials)


def coprime_order_phase_fractions(true_order: int) -> list[Fraction]:
    return [
        Fraction(numerator, true_order)
        for numerator in range(1, true_order)
        if math.gcd(numerator, true_order) == 1
    ]


def build_phase_fraction_grid(
    phase_grid_size: int,
    true_order: int,
) -> list[float]:
    if phase_grid_size < 2:
        raise ValueError("phase_grid_size must be >= 2")
    fractions = {
        Fraction(index, phase_grid_size)
        for index in range(phase_grid_size)
    }
    fractions.update(coprime_order_phase_fractions(true_order))
    return [float(value) for value in sorted(fractions)]


def sample_phase_bits(
    instance: OrderRecoveryInstance,
    algorithm: str,
    num_phase_bits: int,
    rng: np.random.Generator,
    error_config,
    standard_backend: str,
    num_work_qubits: int | None,
    padding_phase_radians: float,
    work_unitary_extension: str,
) -> list[int]:
    """Run one quantum trajectory and return its measured phase bits."""
    common_kwargs = {
        "N": instance.N,
        "a": instance.a,
        "rng": rng,
        "postprocess_mode": "one_shot",
        "error_config": error_config,
        "num_work_qubits": num_work_qubits,
        "padding_phase_radians": padding_phase_radians,
        "work_unitary_extension": work_unitary_extension,
    }
    if algorithm == KITAEV_ALGORITHM:
        result = kitaev_order_finding_attempt(
            num_phase_bits=num_phase_bits,
            **common_kwargs,
        )
    else:
        result = standard_order_finding_attempt(
            num_control_qubits=num_phase_bits,
            standard_backend=standard_backend,
            **common_kwargs,
        )
    return list(result["bits"])


def order_recovery_outcomes(
    bit_samples: tuple[list[int], ...],
    instance: OrderRecoveryInstance,
    postprocess_mode: str,
    ekera_config: EkeraPostprocessingConfig,
) -> tuple[bool, ...]:
    recover_kwargs = {}
    if postprocess_mode == "ekera":
        recover_kwargs["ekera_config"] = ekera_config
    return tuple(
        recover_order_with_mode(
            bits,
            instance.a,
            instance.N,
            postprocess_mode=postprocess_mode,
            **recover_kwargs,
        )
        == instance.true_order
        for bits in bit_samples
    )


def simulate_matched_padding_phase_sweep(
    instance: OrderRecoveryInstance,
    algorithms: list[str],
    num_phase_bits: int,
    error_model: str,
    error_probability: float,
    phase_fractions: list[float],
    trials: int,
    master_rng: np.random.Generator,
    standard_backend: str = STATEVECTOR_STANDARD_BACKEND,
    num_work_qubits: int | None = None,
    depolarizing_region=None,
    depolarizing_pauli_specs: list[ControlledUnitaryDepolarizingPauliSpec] | None = None,
    work_unitary_extension: str = IDENTITY_WORK_UNITARY_EXTENSION,
    postprocess_modes: list[str] | tuple[str, ...] | None = None,
    ekera_config: EkeraPostprocessingConfig | None = None,
) -> list[PaddingPhaseSweepPoint]:
    if trials < 1:
        raise ValueError("trials must be >= 1")
    algorithms = normalize_algorithms(algorithms)
    error_model = normalize_error_model(error_model)
    [error_probability] = validate_error_probabilities([error_probability])
    pauli_selections = normalize_depolarizing_pauli_specs(
        depolarizing_pauli_specs
    )
    postprocess_modes = normalize_postprocess_modes(postprocess_modes)
    ekera_config = validate_ekera_postprocessing_config(ekera_config)
    normalized_phase_fractions = sorted(set(float(value) for value in phase_fractions))
    if not normalized_phase_fractions:
        raise ValueError("at least one padding phase fraction is required")
    if any(value < 0.0 or value >= 1.0 for value in normalized_phase_fractions):
        raise ValueError("padding phase fractions must satisfy 0 <= phi < 1")
    if not math.isclose(normalized_phase_fractions[0], 0.0, abs_tol=1e-15):
        normalized_phase_fractions.insert(0, 0.0)

    allowed_phase_bits = depolarizing_region_phase_bits(
        num_phase_bits=num_phase_bits,
        true_order=instance.true_order,
        depolarizing_region=depolarizing_region,
    )
    max_seed = np.iinfo(np.uint64).max
    points = []
    for algorithm in algorithms:
        for depolarizing_paulis in pauli_selections:
            error_config = error_config_for_model(
                error_model=error_model,
                error_probability=error_probability,
                allowed_phase_bits=allowed_phase_bits,
                depolarizing_paulis=depolarizing_paulis,
            )
            trial_seeds = tuple(
                int(master_rng.integers(0, max_seed, dtype=np.uint64))
                for _ in range(trials)
            )
            baseline_bit_samples = tuple(
                sample_phase_bits(
                    instance=instance,
                    algorithm=algorithm,
                    num_phase_bits=num_phase_bits,
                    rng=np.random.default_rng(seed),
                    error_config=error_config,
                    standard_backend=standard_backend,
                    num_work_qubits=num_work_qubits,
                    padding_phase_radians=0.0,
                    work_unitary_extension=work_unitary_extension,
                )
                for seed in trial_seeds
            )
            baseline_outcomes_by_mode = {
                mode: order_recovery_outcomes(
                    baseline_bit_samples,
                    instance,
                    mode,
                    ekera_config,
                )
                for mode in postprocess_modes
            }

            for phase_fraction in normalized_phase_fractions:
                if math.isclose(phase_fraction, 0.0, abs_tol=1e-15):
                    bit_samples = baseline_bit_samples
                else:
                    theta = 2.0 * np.pi * phase_fraction
                    bit_samples = tuple(
                        sample_phase_bits(
                            instance=instance,
                            algorithm=algorithm,
                            num_phase_bits=num_phase_bits,
                            rng=np.random.default_rng(seed),
                            error_config=error_config,
                            standard_backend=standard_backend,
                            num_work_qubits=num_work_qubits,
                            padding_phase_radians=theta,
                            work_unitary_extension=work_unitary_extension,
                        )
                        for seed in trial_seeds
                    )
                for postprocess_mode in postprocess_modes:
                    baseline_outcomes = baseline_outcomes_by_mode[postprocess_mode]
                    outcomes = order_recovery_outcomes(
                        bit_samples,
                        instance,
                        postprocess_mode,
                        ekera_config,
                    )
                    differences = tuple(
                        int(outcome) - int(baseline)
                        for outcome, baseline in zip(outcomes, baseline_outcomes)
                    )
                    points.append(
                        PaddingPhaseSweepPoint(
                            algorithm=algorithm,
                            depolarizing_paulis=depolarizing_paulis,
                            phase_fraction=phase_fraction,
                            successes=sum(outcomes),
                            baseline_successes=sum(baseline_outcomes),
                            trials=trials,
                            paired_difference_sum_squares=sum(
                                value * value for value in differences
                            ),
                            postprocess_mode=postprocess_mode,
                        )
                    )
    return points


def output_filename_segment(
    instance: OrderRecoveryInstance,
    algorithms: list[str],
    num_phase_bits: int,
    error_model: str,
    error_probability: float,
    phase_grid_size: int,
    num_work_qubits: int | None = None,
    depolarizing_region=None,
    depolarizing_pauli_specs: list[ControlledUnitaryDepolarizingPauliSpec] | None = None,
    work_unitary_extension: str = IDENTITY_WORK_UNITARY_EXTENSION,
    extra_work_qubits: int | None = None,
    postprocess_modes: list[str] | tuple[str, ...] | None = None,
    plot_metric: str = EXCESS_PLOT_METRIC,
    ekera_config: EkeraPostprocessingConfig | None = None,
) -> str:
    if plot_metric not in PLOT_METRIC_CHOICES:
        raise ValueError(f"plot_metric must be one of: {', '.join(PLOT_METRIC_CHOICES)}")
    metric_segment = "" if plot_metric == EXCESS_PLOT_METRIC else "_absolute"
    return (
        f"{algorithm_filename_prefix(algorithms)}"
        f"N{instance.N}_a{instance.a}_t{num_phase_bits}_"
        f"{error_model_filename_label(error_model)}"
        f"{depolarizing_pauli_selections_filename_segment(depolarizing_pauli_specs)}"
        f"_p_{probability_token(error_probability)}"
        f"{depolarizing_region_filename_segment(depolarizing_region)}"
        f"{work_unitary_extension_filename_segment(work_unitary_extension, extra_work_qubits)}"
        f"{postprocess_filename_segment(postprocess_modes)}"
        f"{metric_segment}"
        f"_phasegrid{phase_grid_size}_matched"
        f"{work_register_filename_segment(num_work_qubits)}"
        f"{ekera_config_filename_segment(postprocess_modes, ekera_config)}"
    )


def plot_padding_phase_sweep(
    instance: OrderRecoveryInstance,
    points: list[PaddingPhaseSweepPoint],
    algorithms: list[str],
    depolarizing_pauli_specs: list[ControlledUnitaryDepolarizingPauliSpec],
    num_phase_bits: int,
    error_model: str,
    error_probability: float,
    output_path: Path,
    num_work_qubits: int | None = None,
    depolarizing_region=None,
    show_confidence_band: bool = True,
    y_min: float | None = None,
    y_max: float | None = None,
    work_unitary_extension: str = IDENTITY_WORK_UNITARY_EXTENSION,
    extra_work_qubits: int | None = None,
    postprocess_modes: list[str] | tuple[str, ...] | None = None,
    plot_metric: str = EXCESS_PLOT_METRIC,
    ekera_config: EkeraPostprocessingConfig | None = None,
    trials_per_phase: int | None = None,
    phase_grid_size: int | None = None,
) -> None:
    if plot_metric not in PLOT_METRIC_CHOICES:
        raise ValueError(f"plot_metric must be one of: {', '.join(PLOT_METRIC_CHOICES)}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    colors = {
        KITAEV_ALGORITHM: "#1F6F78",
        STANDARD_ALGORITHM: "#A23B2A",
    }
    pauli_selections = normalize_depolarizing_pauli_specs(
        depolarizing_pauli_specs
    )
    postprocess_modes = normalize_postprocess_modes(postprocess_modes)
    ekera_config = validate_ekera_postprocessing_config(ekera_config)

    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    order_guides = coprime_order_phase_fractions(instance.true_order)
    for index, fraction in enumerate(order_guides):
        ax.axvline(
            float(fraction),
            color="#777777",
            linestyle="--",
            linewidth=0.8,
            alpha=0.35,
            label="coprime s/r" if index == 0 else None,
            zorder=0,
        )

    for algorithm in algorithms:
        for postprocess_mode in postprocess_modes:
            for depolarizing_paulis in pauli_selections:
                selected = sorted(
                    (
                        point
                        for point in points
                        if point.algorithm == algorithm
                        and point.depolarizing_paulis == depolarizing_paulis
                        and point.postprocess_mode == postprocess_mode
                    ),
                    key=lambda point: point.phase_fraction,
                )
                if not selected:
                    continue
                x_values = [point.phase_fraction for point in selected]
                if plot_metric == EXCESS_PLOT_METRIC:
                    y_values = [
                        point.excess_success_probability for point in selected
                    ]
                    standard_errors = [
                        point.paired_standard_error for point in selected
                    ]
                    lower_bound, upper_bound = -1.0, 1.0
                else:
                    y_values = [point.success_probability for point in selected]
                    standard_errors = [
                        point.success_standard_error for point in selected
                    ]
                    lower_bound, upper_bound = 0.0, 1.0
                x_closed = [*x_values, 1.0]
                y_closed = [*y_values, y_values[0]]
                se_closed = [*standard_errors, standard_errors[0]]
                label = algorithm_display_label(algorithm)
                if len(postprocess_modes) > 1 or postprocess_mode != "one_shot":
                    label += ", " + postprocess_display_label(postprocess_mode)
                if len(pauli_selections) > 1:
                    label += ", " + depolarizing_pauli_display_label(
                        depolarizing_paulis
                    )
                if len(algorithms) == 1 and len(postprocess_modes) > 1:
                    color = POSTPROCESS_COLORS[postprocess_mode]
                else:
                    color = colors[algorithm]
                ax.plot(
                    x_closed,
                    y_closed,
                    color=color,
                    linestyle=PAULI_LINE_STYLES[
                        depolarizing_pauli_selection_token(depolarizing_paulis)
                    ],
                    linewidth=1.7,
                    marker=POSTPROCESS_MARKERS[postprocess_mode],
                    markersize=2.8,
                    label=label,
                )
                if show_confidence_band:
                    lower = np.asarray(y_closed) - Z_95 * np.asarray(se_closed)
                    upper = np.asarray(y_closed) + Z_95 * np.asarray(se_closed)
                    ax.fill_between(
                        x_closed,
                        np.maximum(lower_bound, lower),
                        np.minimum(upper_bound, upper),
                        color=color,
                        alpha=0.12,
                        linewidth=0.0,
                    )

    if plot_metric == EXCESS_PLOT_METRIC:
        ax.axhline(0.0, color="#222222", linewidth=1.0, alpha=0.8)
    ax.set_xlim(0.0, 1.0)
    if y_min is not None or y_max is not None:
        current_min, current_max = ax.get_ylim()
        ax.set_ylim(
            current_min if y_min is None else y_min,
            current_max if y_max is None else y_max,
        )
    ax.set_xlabel("Padding eigenphase phi = theta / (2 pi)")
    if plot_metric == EXCESS_PLOT_METRIC:
        ax.set_ylabel("Matched excess success probability P(phi) - P(0)")
    else:
        ax.set_ylabel("Exact-order recovery probability P(phi)")
    ax.set_title(
        "Order Recovery Probability vs Padding Phase\n"
        f"N = {instance.N}, a = {instance.a}, r = {instance.true_order}, "
        f"t = {num_phase_bits}, p = {error_probability:g}"
    )
    ax.grid(True, alpha=0.22)
    ax.legend(loc="best", frameon=True, framealpha=0.9)

    color_encoding = (
        "postprocessing"
        if len(algorithms) == 1 and len(postprocess_modes) > 1
        else "algorithm"
    )
    footer_rows = [
        " | ".join(
            [
                error_model_display_label(error_model),
                "Pauli curves = "
                f"{depolarizing_pauli_selections_display_label(pauli_selections)}",
                f"region = {depolarizing_region_display_label(depolarizing_region)}",
            ]
        ),
        " | ".join(
            [
                "postprocessing = "
                + ", ".join(
                    postprocess_display_label(mode) for mode in postprocess_modes
                ),
                f"color = {color_encoding}",
                f"metric = {plot_metric}",
                (
                    f"trials per phase = {trials_per_phase}"
                    if trials_per_phase is not None
                    else "trials per phase recorded in summary"
                ),
                (
                    f"uniform phase-grid size = {phase_grid_size}"
                    if phase_grid_size is not None
                    else "phase-grid size recorded in summary"
                ),
            ]
        ),
        " | ".join(
            [
                "matched per-trial random streams",
                work_register_display_label(num_work_qubits),
                work_unitary_extension_display_label(
                    instance.N,
                    effective_work_qubits_for_N(instance.N, num_work_qubits),
                    work_unitary_extension,
                    extra_work_qubits,
                ),
            ]
        ),
    ]
    if "ekera" in postprocess_modes:
        footer_rows.append(
            " | ".join(
                [
                    f"Ekera B = {ekera_config.frequency_search_bound}",
                    f"Ekera c = {ekera_config.smoothness_multiplier:g}",
                ]
            )
        )
    footer_lines = wrap_plot_description_rows(footer_rows)
    footer = "\n".join(footer_lines)
    footer_height = min(0.28, 0.036 + 0.026 * len(footer_lines))
    fig.text(0.5, 0.012, footer, ha="center", va="bottom", fontsize=8.5)
    fig.tight_layout(rect=(0, footer_height, 1, 1))
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def write_data_summary(
    output_path: Path,
    instance: OrderRecoveryInstance,
    points: list[PaddingPhaseSweepPoint],
    algorithms: list[str],
    depolarizing_pauli_specs: list[ControlledUnitaryDepolarizingPauliSpec],
    num_phase_bits: int,
    trials: int,
    phase_grid_size: int,
    error_model: str,
    error_probability: float,
    seed: int | None,
    standard_backend: str = STATEVECTOR_STANDARD_BACKEND,
    num_work_qubits: int | None = None,
    depolarizing_region=None,
    work_unitary_extension: str = IDENTITY_WORK_UNITARY_EXTENSION,
    extra_work_qubits: int | None = None,
    postprocess_modes: list[str] | tuple[str, ...] | None = None,
    plot_metric: str = EXCESS_PLOT_METRIC,
    ekera_config: EkeraPostprocessingConfig | None = None,
) -> None:
    if plot_metric not in PLOT_METRIC_CHOICES:
        raise ValueError(f"plot_metric must be one of: {', '.join(PLOT_METRIC_CHOICES)}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pauli_selections = normalize_depolarizing_pauli_specs(
        depolarizing_pauli_specs
    )
    postprocess_modes = normalize_postprocess_modes(postprocess_modes)
    ekera_config = validate_ekera_postprocessing_config(ekera_config)
    effective_work_qubits = effective_work_qubits_for_N(
        instance.N,
        num_work_qubits,
    )
    order_phase_label = ", ".join(
        f"{value.numerator}/{value.denominator}"
        for value in coprime_order_phase_fractions(instance.true_order)
    )
    lines = [
        "Depolarizing Order-Recovery Padding-Phase Sweep Summary",
        f"N = {instance.N}",
        f"a = {instance.a}",
        f"True order r = {instance.true_order}",
        f"Coprime order phases s/r = {order_phase_label}",
        f"Algorithms = {', '.join(algorithm_display_label(value) for value in algorithms)}",
        f"Standard backend = {standard_backend}",
        f"Phase-estimation bits t = {num_phase_bits}",
        f"Effective work-register qubits L = {effective_work_qubits}",
        "Work-unitary extension = "
        f"{work_unitary_extension_display_label(instance.N, effective_work_qubits, work_unitary_extension, extra_work_qubits)}",
        f"Trials per phase = {trials}",
        f"Uniform phase-grid size = {phase_grid_size}",
        "Coprime order phases are added exactly to the uniform phase grid.",
        f"Error model = {error_model_display_label(error_model)}",
        f"Error probability p = {error_probability:.12g}",
        "Depolarizing Pauli curves = "
        f"{depolarizing_pauli_selections_display_label(pauli_selections)}",
        f"Controlled-U depolarizing region = {depolarizing_region_display_label(depolarizing_region)}",
        "Postprocessing modes = "
        + ", ".join(postprocess_display_label(mode) for mode in postprocess_modes),
        f"Plotted metric = {plot_metric}",
        "Every padding phase replays the same per-trial RNG seeds as theta = 0.",
        "Every postprocessor is evaluated on the same measured phase-bit samples.",
        (
            "The plotted uncertainty is the paired standard error of trialwise "
            "success differences."
            if plot_metric == EXCESS_PLOT_METRIC
            else "The plotted uncertainty is the binomial standard error of P(phi)."
        ),
        f"Seed = {'random' if seed is None else seed}",
    ]
    if "ekera" in postprocess_modes:
        lines.extend(
            [
                f"Ekera frequency-search bound B = {ekera_config.frequency_search_bound}",
                f"Ekera smoothness multiplier c = {ekera_config.smoothness_multiplier:.12g}",
            ]
        )
    lines.extend(
        [
            "",
            "algorithm | postprocessing | Pauli selection | phase_fraction | theta_radians | successes | baseline_successes | trials | success_probability | success_standard_error | baseline_probability | excess_probability | paired_standard_error",
        ]
    )
    for point in sorted(
        points,
        key=lambda value: (
            value.algorithm,
            value.postprocess_mode,
            depolarizing_pauli_selection_token(value.depolarizing_paulis),
            value.phase_fraction,
        ),
    ):
        lines.append(
            f"{algorithm_display_label(point.algorithm)} | "
            f"{postprocess_display_label(point.postprocess_mode)} | "
            f"{depolarizing_pauli_display_label(point.depolarizing_paulis)} | "
            f"{point.phase_fraction:.12g} | "
            f"{2.0 * np.pi * point.phase_fraction:.12g} | "
            f"{point.successes} | {point.baseline_successes} | {point.trials} | "
            f"{point.success_probability:.8f} | "
            f"{point.success_standard_error:.8f} | "
            f"{point.baseline_probability:.8f} | "
            f"{point.excess_success_probability:.8f} | "
            f"{point.paired_standard_error:.8f}"
        )
    output_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plot exact-order recovery over a dense stationary-tail "
            "eigenphase sweep for one fixed (N, a)."
        )
    )
    parser.add_argument("N", type=int, help="Composite number to analyze")
    parser.add_argument("--a", type=int, required=True, help="Fixed coprime base")
    parser.add_argument(
        "--algorithm",
        nargs="+",
        choices=ALGORITHM_CHOICES,
        default=[KITAEV_ALGORITHM],
    )
    parser.add_argument(
        "--postprocess",
        nargs="+",
        choices=VALID_POSTPROCESS_MODES,
        default=["one_shot"],
        help="Postprocessing modes to compare using identical measured bits",
    )
    parser.add_argument(
        "--ekera-frequency-bound",
        type=int,
        default=DEFAULT_EKERA_FREQUENCY_SEARCH_BOUND,
        metavar="B",
        help="For Ekera curves, solve measured frequencies j-B through j+B",
    )
    parser.add_argument(
        "--ekera-smoothness-multiplier",
        type=float,
        default=DEFAULT_EKERA_SMOOTHNESS_MULTIPLIER,
        metavar="C",
        help="For Ekera curves, use the cm-smooth missing-factor bound",
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=None,
        help="Phase-estimation bits t (default: 2 * ceil(log2(N)) + 1)",
    )
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    parser.add_argument(
        "--phase-grid-size",
        type=int,
        default=DEFAULT_PHASE_GRID_SIZE,
        help="Number of uniform samples on [0, 1); coprime s/r points are added",
    )
    parser.add_argument(
        "--error-model",
        choices=ERROR_MODEL_CHOICES,
        default=BLOCK_DEPOLARIZING_MODEL,
    )
    parser.add_argument("--p", type=float, default=DEFAULT_ERROR_PROBABILITY)
    parser.add_argument(
        "--depolarizing-pauli",
        "--depolarising-pauli",
        nargs="+",
        choices=(RANDOM_PAULI_TOKEN, *CONTROLLED_UNITARY_DEPOLARIZING_PAULI_CHOICES),
        default=[RANDOM_PAULI_TOKEN],
    )
    add_depolarizing_region_argument(parser)
    parser.add_argument(
        "--standard-backend",
        choices=STANDARD_BACKEND_CHOICES,
        default=STATEVECTOR_STANDARD_BACKEND,
    )
    parser.add_argument(
        "--max-statevector-amplitudes",
        type=int,
        default=DEFAULT_MAX_STATEVECTOR_AMPLITUDES,
    )
    add_work_register_arguments(parser, include_extra_work_qubits=True)
    add_work_unitary_extension_argument(parser)
    parser.add_argument(
        "--plot-metric",
        choices=PLOT_METRIC_CHOICES,
        default=EXCESS_PLOT_METRIC,
        help=(
            "Plot matched P(phi)-P(0) differences or absolute exact-order "
            "recovery probabilities"
        ),
    )
    parser.add_argument("--hide-confidence-band", action="store_true")
    parser.add_argument("--y-min", type=float, default=None)
    parser.add_argument("--y-max", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main() -> None:
    start_time = time.perf_counter()
    parser = build_argument_parser()
    args = parser.parse_args()

    try:
        instance = build_fixed_instance(args.N, args.a)
        algorithms = normalize_algorithms(args.algorithm)
        postprocess_modes = normalize_postprocess_modes(args.postprocess)
        ekera_config = validate_ekera_postprocessing_config(
            EkeraPostprocessingConfig(
                frequency_search_bound=args.ekera_frequency_bound,
                smoothness_multiplier=args.ekera_smoothness_multiplier,
            )
        )
        error_model = normalize_error_model(args.error_model)
        [error_probability] = validate_error_probabilities([args.p])
        num_phase_bits = (
            default_num_phase_bits(args.N)
            if args.bits is None
            else int(args.bits)
        )
        if num_phase_bits < 1:
            raise ValueError("bits must be >= 1")
        if args.trials < 1:
            raise ValueError("trials must be >= 1")
        if args.phase_grid_size < 2:
            raise ValueError("phase-grid-size must be >= 2")
        if args.y_min is not None and args.y_max is not None:
            if args.y_min >= args.y_max:
                raise ValueError("y-min must be less than y-max")
        depolarizing_pauli_selections = normalize_depolarizing_pauli_selections(
            args.depolarizing_pauli
        )
        validate_depolarizing_standard_backend(
            algorithms,
            args.standard_backend,
        )
        num_work_qubits = resolve_work_qubits(
            [args.N],
            requested_work_qubits=args.work_qubits,
            fixed_work_register=args.fixed_work_register,
            extra_work_qubits=args.extra_work_qubits,
        )
        validate_statevector_budget(
            algorithms=algorithms,
            standard_backend=args.standard_backend,
            num_phase_bits=num_phase_bits,
            max_N=args.N,
            max_statevector_amplitudes=args.max_statevector_amplitudes,
            num_work_qubits=num_work_qubits,
        )
        phase_fractions = build_phase_fraction_grid(
            args.phase_grid_size,
            instance.true_order,
        )
    except ValueError as exc:
        parser.error(str(exc))

    points = simulate_matched_padding_phase_sweep(
        instance=instance,
        algorithms=algorithms,
        num_phase_bits=num_phase_bits,
        error_model=error_model,
        error_probability=error_probability,
        phase_fractions=phase_fractions,
        trials=args.trials,
        master_rng=np.random.default_rng(args.seed),
        standard_backend=args.standard_backend,
        num_work_qubits=num_work_qubits,
        depolarizing_region=args.depolarizing_region,
        depolarizing_pauli_specs=depolarizing_pauli_selections,
        work_unitary_extension=args.work_unitary_extension,
        postprocess_modes=postprocess_modes,
        ekera_config=ekera_config,
    )

    suffix = output_filename_segment(
        instance=instance,
        algorithms=algorithms,
        num_phase_bits=num_phase_bits,
        error_model=error_model,
        error_probability=error_probability,
        phase_grid_size=args.phase_grid_size,
        num_work_qubits=num_work_qubits,
        depolarizing_region=args.depolarizing_region,
        depolarizing_pauli_specs=depolarizing_pauli_selections,
        work_unitary_extension=args.work_unitary_extension,
        extra_work_qubits=args.extra_work_qubits,
        postprocess_modes=postprocess_modes,
        plot_metric=args.plot_metric,
        ekera_config=ekera_config,
    )
    figure_output_path = args.output or (
        DEFAULT_FIGURE_DIR / f"dp_order_recovery_padding_phase_sweep_{suffix}.png"
    )
    data_output_path = (
        DEFAULT_DATA_DIR
        / f"dp_order_recovery_padding_phase_sweep_summary_{suffix}.txt"
    )

    plot_padding_phase_sweep(
        instance=instance,
        points=points,
        algorithms=algorithms,
        depolarizing_pauli_specs=depolarizing_pauli_selections,
        num_phase_bits=num_phase_bits,
        error_model=error_model,
        error_probability=error_probability,
        output_path=figure_output_path,
        num_work_qubits=num_work_qubits,
        depolarizing_region=args.depolarizing_region,
        show_confidence_band=not args.hide_confidence_band,
        y_min=args.y_min,
        y_max=args.y_max,
        work_unitary_extension=args.work_unitary_extension,
        extra_work_qubits=args.extra_work_qubits,
        postprocess_modes=postprocess_modes,
        plot_metric=args.plot_metric,
        ekera_config=ekera_config,
        trials_per_phase=args.trials,
        phase_grid_size=args.phase_grid_size,
    )
    write_data_summary(
        output_path=data_output_path,
        instance=instance,
        points=points,
        algorithms=algorithms,
        depolarizing_pauli_specs=depolarizing_pauli_selections,
        num_phase_bits=num_phase_bits,
        trials=args.trials,
        phase_grid_size=args.phase_grid_size,
        error_model=error_model,
        error_probability=error_probability,
        seed=args.seed,
        standard_backend=args.standard_backend,
        num_work_qubits=num_work_qubits,
        depolarizing_region=args.depolarizing_region,
        work_unitary_extension=args.work_unitary_extension,
        extra_work_qubits=args.extra_work_qubits,
        postprocess_modes=postprocess_modes,
        plot_metric=args.plot_metric,
        ekera_config=ekera_config,
    )

    print(f"Saved figure to: {figure_output_path}")
    print(f"Saved data summary to: {data_output_path}")
    print(f"N = {instance.N}, a = {instance.a}, true order r = {instance.true_order}")
    print(f"Algorithms = {', '.join(algorithm_display_label(value) for value in algorithms)}")
    print(f"Phase-estimation bits t = {num_phase_bits}")
    print(
        "Postprocessing = "
        + ", ".join(postprocess_display_label(mode) for mode in postprocess_modes)
    )
    if "ekera" in postprocess_modes:
        print(
            f"Ekera parameters: B = {ekera_config.frequency_search_bound}, "
            f"c = {ekera_config.smoothness_multiplier:g}"
        )
    print(f"Plot metric = {args.plot_metric}")
    print(f"Error model: {error_model_display_label(error_model)}, p = {error_probability:g}")
    print(
        "Depolarizing Pauli curves: "
        + depolarizing_pauli_selections_display_label(
            depolarizing_pauli_selections
        )
    )
    print(
        f"Phase points = {len(phase_fractions)} "
        f"({args.phase_grid_size} uniform plus exact coprime s/r points)"
    )
    print(f"Trials per phase = {args.trials}; random streams matched to phi = 0")
    print(f"Work register: {work_register_display_label(num_work_qubits)}")
    print(
        "Work-unitary extension: "
        + work_unitary_extension_display_label(
            args.N,
            effective_work_qubits_for_N(args.N, num_work_qubits),
            args.work_unitary_extension,
            args.extra_work_qubits,
        )
    )
    print(f"Elapsed time: {time.perf_counter() - start_time:.2f} s")


if __name__ == "__main__":
    main()
