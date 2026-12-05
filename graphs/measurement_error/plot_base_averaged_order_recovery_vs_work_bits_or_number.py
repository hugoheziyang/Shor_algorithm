from __future__ import annotations

# ruff: noqa: E402

import argparse
import hashlib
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
from graphs.measurement_error.plot_base_averaged_order_recovery_difference_heatmap_by_number import (
    NumberSweepInput,
    NumberSweepResult,
    build_number_sweep_inputs,
    load_numbers_file,
    simulate_number_sweep,
    validate_ekera_bound_for_sweep_inputs,
)
from graphs.measurement_error.plot_base_averaged_order_recovery_difference_vs_error_probability import (
    ALL_BASES_MODE,
    BASE_MODE_CHOICES,
    DEFAULT_TRIALS_PER_BASE,
    DEFAULT_TRIALS_PER_PROBABILITY,
)
from graphs.measurement_error.plot_cf_membership_difference_heatmap import (
    build_probability_values,
    probability_filename_token,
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
    validate_statevector_budget,
)
from shor_common.classical_post import (
    DEFAULT_EKERA_FREQUENCY_SEARCH_BOUND,
    DEFAULT_EKERA_SMOOTHNESS_MULTIPLIER,
    EkeraPostprocessingConfig,
    validate_ekera_postprocessing_config,
)
from shor_standard.backends import (
    EIGENPHASE_STANDARD_BACKEND,
    STANDARD_BACKEND_CHOICES,
)


WORK_BITS_AXIS = "L"
NUMBER_AXIS = "N"
X_AXIS_CHOICES = (WORK_BITS_AXIS, NUMBER_AXIS)
DEFAULT_MEASUREMENT_ERROR_PROBABILITY = 0.1
DEFAULT_PEAK_MIN_PROBABILITY = 0.0
DEFAULT_PEAK_MAX_PROBABILITY = 0.2
DEFAULT_PEAK_NUM_PROBABILITY_POINTS = 21


@dataclass(frozen=True)
class AggregatedCurvePoint:
    x_value: float
    results: tuple[NumberSweepResult, ...]
    measurement_error_probability: float
    standard_success_probability: float
    kitaev_success_probability: float
    difference: float
    difference_standard_error: float
    between_number_difference_std: float
    source_points: tuple


def work_bits_for_input(sweep_input: NumberSweepInput) -> int:
    """Return the minimal work-register size L=ceil(log2(N))."""
    if not sweep_input.instances:
        return sweep_input.num_work_qubits
    work_bits = {instance.num_work_qubits for instance in sweep_input.instances}
    if len(work_bits) != 1:
        raise ValueError(f"N={sweep_input.N} has inconsistent work-register sizes")
    return next(iter(work_bits))


def validate_and_sort_sweep_inputs(
    sweep_inputs: list[NumberSweepInput],
    x_axis: str,
    average_n_within_L: bool = False,
) -> list[NumberSweepInput]:
    """Validate the requested experiment and sort it by the plotted variable."""
    if not sweep_inputs:
        raise ValueError("numbers file must contain at least one input")
    if x_axis not in X_AXIS_CHOICES:
        raise ValueError("x-axis must be L or N")
    if average_n_within_L and x_axis != WORK_BITS_AXIS:
        raise ValueError("--average-n-within-L requires --x-axis L")

    if x_axis == WORK_BITS_AXIS:
        by_work_bits: dict[int, list[int]] = {}
        for sweep_input in sweep_inputs:
            L = work_bits_for_input(sweep_input)
            by_work_bits.setdefault(L, []).append(sweep_input.N)
        duplicates = {
            L: numbers for L, numbers in by_work_bits.items() if len(numbers) > 1
        }
        if duplicates and not average_n_within_L:
            detail = ", ".join(
                f"L={L}: N={numbers}" for L, numbers in sorted(duplicates.items())
            )
            raise ValueError(
                "--x-axis L requires exactly one N for each work-register size; "
                + detail
            )
        return sorted(
            sweep_inputs,
            key=lambda sweep_input: (
                work_bits_for_input(sweep_input),
                sweep_input.N,
            ),
        )

    work_bits = {work_bits_for_input(sweep_input) for sweep_input in sweep_inputs}
    if len(work_bits) != 1:
        detail = ", ".join(
            f"N={sweep_input.N}: L={work_bits_for_input(sweep_input)}"
            for sweep_input in sorted(sweep_inputs, key=lambda value: value.N)
        )
        raise ValueError(
            "--x-axis N requires every supplied N to have the same L; " + detail
        )
    return sorted(sweep_inputs, key=lambda sweep_input: sweep_input.N)


def ordered_results(
    results: list[NumberSweepResult],
    x_axis: str,
    average_n_within_L: bool = False,
) -> list[NumberSweepResult]:
    """Validate and sort completed results using the requested x-axis."""
    ordered_inputs = validate_and_sort_sweep_inputs(
        [result.sweep_input for result in results],
        x_axis,
        average_n_within_L=average_n_within_L,
    )
    by_number = {result.sweep_input.N: result for result in results}
    if len(by_number) != len(results):
        raise ValueError("results must contain each N exactly once")
    return [by_number[sweep_input.N] for sweep_input in ordered_inputs]


def aggregated_curve_points(
    results: list[NumberSweepResult],
    postprocess_mode: str,
    x_axis: str,
    probability_values: list[float],
    maximize_over_p: bool = False,
    average_n_within_L: bool = False,
) -> list[AggregatedCurvePoint]:
    """Average equally over N within L, then optionally maximize over p."""
    [mode] = normalize_postprocess_modes([postprocess_mode])
    probabilities = [float(probability) for probability in probability_values]
    if not probabilities:
        raise ValueError("probability_values must be nonempty")
    ordered = ordered_results(
        results,
        x_axis,
        average_n_within_L=average_n_within_L,
    )
    grouped: dict[float, list[NumberSweepResult]] = {}
    for result in ordered:
        x_value = float(
            work_bits_for_input(result.sweep_input)
            if x_axis == WORK_BITS_AXIS
            else result.sweep_input.N
        )
        grouped.setdefault(x_value, []).append(result)

    aggregated = []
    for x_value, group in grouped.items():
        candidates = []
        for probability in probabilities:
            source_points = []
            for result in group:
                matches = [
                    point
                    for point in result.points
                    if point.postprocess_mode == mode
                    and point.measurement_error_probability == probability
                ]
                if len(matches) != 1:
                    raise ValueError(
                        "each N must contain the complete unique probability grid"
                    )
                source_points.append(matches[0])
            standard = float(
                np.mean(
                    [point.standard_success_probability for point in source_points]
                )
            )
            kitaev = float(
                np.mean(
                    [point.kitaev_success_probability for point in source_points]
                )
            )
            differences = np.asarray(
                [point.difference for point in source_points],
                dtype=float,
            )
            standard_errors = np.asarray(
                [point.difference_standard_error for point in source_points],
                dtype=float,
            )
            aggregate_standard_error = (
                float(np.sqrt(np.sum(standard_errors**2)) / len(source_points))
                if np.all(np.isfinite(standard_errors))
                else math.nan
            )
            candidates.append(
                AggregatedCurvePoint(
                    x_value=x_value,
                    results=tuple(group),
                    measurement_error_probability=probability,
                    standard_success_probability=standard,
                    kitaev_success_probability=kitaev,
                    difference=standard - kitaev,
                    difference_standard_error=aggregate_standard_error,
                    between_number_difference_std=(
                        float(np.std(differences, ddof=1))
                        if len(differences) > 1
                        else math.nan
                    ),
                    source_points=tuple(source_points),
                )
            )
        selected = (
            max(
                candidates,
                key=lambda point: (
                    point.difference,
                    -point.measurement_error_probability,
                ),
            )
            if maximize_over_p
            else candidates[0]
        )
        aggregated.append(selected)
    return aggregated


def recovery_curve_arrays(
    results: list[NumberSweepResult],
    postprocess_mode: str,
    x_axis: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[NumberSweepResult]]:
    """Return x, standard, Kitaev, and paired-SE arrays for one mode."""
    [mode] = normalize_postprocess_modes([postprocess_mode])
    ordered = ordered_results(results, x_axis)
    x_values = np.asarray(
        [
            work_bits_for_input(result.sweep_input)
            if x_axis == WORK_BITS_AXIS
            else result.sweep_input.N
            for result in ordered
        ],
        dtype=float,
    )
    standard = []
    kitaev = []
    standard_errors = []
    for result in ordered:
        selected = [
            point for point in result.points if point.postprocess_mode == mode
        ]
        if len(selected) != 1:
            raise ValueError(
                "each N must have exactly one probability point per postprocessor"
            )
        [point] = selected
        standard.append(point.standard_success_probability)
        kitaev.append(point.kitaev_success_probability)
        standard_errors.append(point.difference_standard_error)
    return (
        x_values,
        np.asarray(standard, dtype=float),
        np.asarray(kitaev, dtype=float),
        np.asarray(standard_errors, dtype=float),
        ordered,
    )


def maximum_recovery_curve_arrays(
    results: list[NumberSweepResult],
    postprocess_mode: str,
    x_axis: str,
    probability_values: list[float],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[NumberSweepResult],
    list,
]:
    """Select the largest simulated standard-minus-Kitaev difference per N."""
    [mode] = normalize_postprocess_modes([postprocess_mode])
    ordered = ordered_results(results, x_axis)
    probabilities = [float(probability) for probability in probability_values]
    if not probabilities:
        raise ValueError("probability_values must be nonempty")
    expected_probabilities = set(probabilities)
    x_values = np.asarray(
        [
            work_bits_for_input(result.sweep_input)
            if x_axis == WORK_BITS_AXIS
            else result.sweep_input.N
            for result in ordered
        ],
        dtype=float,
    )
    selected_points = []
    for result in ordered:
        candidates = [
            point for point in result.points if point.postprocess_mode == mode
        ]
        candidate_probabilities = {
            point.measurement_error_probability for point in candidates
        }
        if (
            len(candidates) != len(probabilities)
            or candidate_probabilities != expected_probabilities
        ):
            raise ValueError(
                "each N must contain the complete unique probability grid"
            )
        # The smaller p wins an exact Monte Carlo tie, making selection stable.
        selected_points.append(
            max(
                candidates,
                key=lambda point: (
                    point.difference,
                    -point.measurement_error_probability,
                ),
            )
        )
    return (
        x_values,
        np.asarray(
            [point.standard_success_probability for point in selected_points],
            dtype=float,
        ),
        np.asarray(
            [point.kitaev_success_probability for point in selected_points],
            dtype=float,
        ),
        np.asarray(
            [point.difference_standard_error for point in selected_points],
            dtype=float,
        ),
        np.asarray(
            [point.measurement_error_probability for point in selected_points],
            dtype=float,
        ),
        ordered,
        selected_points,
    )


def _sampling_display_label(
    base_mode: str,
    trials_per_base: int,
    trials_per_probability: int,
) -> str:
    if base_mode == ALL_BASES_MODE:
        return f"all eligible bases, {trials_per_base} trials per base"
    return f"one uniform base per paired trial, {trials_per_probability} trials per N"


def plot_recovery_vs_work_bits_or_number(
    output_path: Path,
    results: list[NumberSweepResult],
    postprocess_mode: str,
    ekera_config: EkeraPostprocessingConfig,
    x_axis: str,
    measurement_error_probability: float,
    base_mode: str,
    trials_per_base: int,
    trials_per_probability: int,
    fixed_num_phase_bits: int | None,
    success_y_max: float | None = None,
    difference_y_min: float | None = None,
    difference_y_max: float | None = None,
    maximize_over_p: bool = False,
    probability_values: list[float] | None = None,
    average_n_within_L: bool = False,
    show_individual_n: bool = False,
) -> None:
    """Save absolute success and standard-minus-Kitaev difference curves."""
    if show_individual_n and not average_n_within_L:
        raise ValueError("--show-individual-n requires --average-n-within-L")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if probability_values is None:
        probability_values = [measurement_error_probability]
    selected_curve_points = aggregated_curve_points(
        results=results,
        postprocess_mode=postprocess_mode,
        x_axis=x_axis,
        probability_values=probability_values,
        maximize_over_p=maximize_over_p,
        average_n_within_L=average_n_within_L,
    )
    x_values = np.asarray(
        [point.x_value for point in selected_curve_points], dtype=float
    )
    standard = np.asarray(
        [point.standard_success_probability for point in selected_curve_points],
        dtype=float,
    )
    kitaev = np.asarray(
        [point.kitaev_success_probability for point in selected_curve_points],
        dtype=float,
    )
    standard_errors = np.asarray(
        [point.difference_standard_error for point in selected_curve_points],
        dtype=float,
    )
    selected_probabilities = np.asarray(
        [
            point.measurement_error_probability
            for point in selected_curve_points
        ],
        dtype=float,
    )
    differences = standard - kitaev
    half_widths = 1.96 * standard_errors

    fig, (success_ax, difference_ax) = plt.subplots(
        2,
        1,
        figsize=(10.8, 8.7),
        sharex=True,
        gridspec_kw={"height_ratios": [1.15, 1.0]},
        constrained_layout=True,
    )
    if show_individual_n:
        # source_points use the group's selected p, including in peak mode.
        individual = [
            (curve_point.x_value, source_point)
            for curve_point in selected_curve_points
            for source_point in curve_point.source_points
        ]
        individual_x = [x_value for x_value, _ in individual]
        for attribute, color, label in (
            ("standard_success_probability", "#A23B2A", "Individual N (Standard)"),
            ("kitaev_success_probability", "#207F78", "Individual N (Kitaev)"),
        ):
            success_ax.scatter(
                individual_x,
                [getattr(point, attribute) for _, point in individual],
                color=color,
                marker="x",
                alpha=0.65,
                label=label,
            )
        individual_differences = np.asarray(
            [point.difference for _, point in individual], dtype=float
        )
        difference_ax.scatter(
            individual_x,
            individual_differences,
            color="#999999",
            marker="x",
            alpha=0.7,
            label="Individual N (base averaged)",
        )
    success_ax.plot(
        x_values,
        standard,
        color="#A23B2A",
        marker="s",
        linewidth=1.8,
        markersize=5,
        label="Standard Shor",
    )
    success_ax.plot(
        x_values,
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
    if show_individual_n:
        success_ax.legend(
            loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0, fontsize=9
        )
    else:
        success_ax.legend()

    difference_ax.axhline(0.0, color="#505050", linewidth=1.0, linestyle="--")
    difference_ax.plot(
        x_values,
        differences,
        color="#5B3C88",
        marker="D",
        linewidth=1.8,
        markersize=4.5,
        label=(
            r"$\max_p\Delta P_R$"
            if maximize_over_p
            else r"$\Delta P_R=P_{\rm std}-P_{\rm Kit}$"
        ),
    )
    difference_ax.fill_between(
        x_values,
        differences - half_widths,
        differences + half_widths,
        color="#5B3C88",
        alpha=0.18,
        label=(
            "Pointwise 95% interval"
            if maximize_over_p
            else "95% Monte Carlo interval"
        ),
    )
    finite_extent = np.abs(differences) + np.nan_to_num(half_widths, nan=0.0)
    if show_individual_n:
        finite_extent = np.concatenate((finite_extent, np.abs(individual_differences)))
    automatic_limit = max(0.05, min(1.0, 1.08 * float(np.max(finite_extent))))
    upper_limit = automatic_limit if difference_y_max is None else difference_y_max
    lower_limit = -upper_limit if difference_y_min is None else difference_y_min
    difference_ax.set_ylim(lower_limit, upper_limit)
    difference_ax.set_ylabel(r"$\Delta P_R$")
    difference_ax.grid(True, alpha=0.25)
    if show_individual_n:
        difference_ax.legend(
            loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0, fontsize=9
        )
    else:
        difference_ax.legend()
    if maximize_over_p:
        for index, (x_value, difference, selected_probability) in enumerate(
            zip(x_values, differences, selected_probabilities, strict=True)
        ):
            offset = 9 if index % 2 == 0 else -15
            difference_ax.annotate(
                f"p*={selected_probability:g}",
                (x_value, difference),
                textcoords="offset points",
                xytext=(0, offset),
                ha="center",
                va="bottom" if offset > 0 else "top",
                fontsize=7.5,
                color="#3F2B62",
            )

    if x_axis == WORK_BITS_AXIS:
        difference_ax.set_xlabel(r"Minimal work-register bits $L=\lceil\log_2N\rceil$")
        difference_ax.set_xticks(x_values)
        number_axis = success_ax.secondary_xaxis("top")
        number_axis.set_xticks(x_values)
        if average_n_within_L:
            number_axis.set_xticklabels(
                [f"n={len(point.results)}" for point in selected_curve_points]
            )
            number_axis.set_xlabel("Number of equally weighted N values at each L")
            group_sizes = sorted({len(point.results) for point in selected_curve_points})
            axis_description = (
                "equal average over N within each L; group sizes="
                + ",".join(map(str, group_sizes))
            )
        else:
            number_axis.set_xticklabels(
                [str(point.results[0].sweep_input.N) for point in selected_curve_points],
                rotation=45,
                ha="left",
            )
            number_axis.set_xlabel("Input N used at each L")
            axis_description = "one input N per distinct L"
    else:
        common_L = work_bits_for_input(selected_curve_points[0].results[0].sweep_input)
        difference_ax.set_xlabel(f"Input number N (common L={common_L})")
        difference_ax.set_xticks(x_values)
        axis_description = f"different N with common L={common_L}"
    difference_ax.tick_params(axis="x", labelrotation=45 if x_axis == NUMBER_AXIS else 0)

    bit_label = (
        f"fixed t={fixed_num_phase_bits}"
        if fixed_num_phase_bits is not None
        else r"per-number $t(N)=2\lceil\log_2N\rceil+1$"
    )
    probability_label = (
        "max over p grid "
        f"[{probability_values[0]:g},{probability_values[-1]:g}] "
        f"({len(probability_values)} points)"
        if maximize_over_p and probability_values is not None
        else f"p={measurement_error_probability:g}"
    )
    fig.suptitle(
        "Base-Averaged Exact-Order Recovery under Measurement Bit Flips\n"
        f"{postprocess_display_label(postprocess_mode, ekera_config)}, "
        f"{probability_label}, {bit_label}; "
        + _sampling_display_label(
            base_mode,
            trials_per_base,
            trials_per_probability,
        )
        + f"\n{axis_description}",
        fontsize=12.5,
    )
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _number_filename_token(value: float) -> str:
    return f"{value:.12g}".replace("-", "m").replace("+", "").replace(".", "p")


def output_filename_segment(
    numbers_file: Path,
    x_axis: str,
    measurement_error_probability: float,
    standard_backend: str,
    kitaev_backend: str,
    fixed_num_phase_bits: int | None,
    base_mode: str,
    trials_per_base: int,
    trials_per_probability: int,
    postprocess_mode: str,
    ekera_config: EkeraPostprocessingConfig,
    success_y_max: float | None = None,
    difference_y_min: float | None = None,
    difference_y_max: float | None = None,
    maximize_over_p: bool = False,
    probability_values: list[float] | None = None,
    average_n_within_L: bool = False,
    show_individual_n: bool = False,
) -> str:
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
    if maximize_over_p:
        if not probability_values:
            raise ValueError("probability_values are required when maximizing over p")
        probability_segment = (
            f"_pmax_{probability_filename_token(probability_values[0])}"
            f"_{probability_filename_token(probability_values[-1])}"
            f"_n{len(probability_values)}"
        )
    else:
        probability_segment = (
            f"_p_{probability_filename_token(measurement_error_probability)}"
        )
    return (
        f"x_{x_axis}_numbers_{numbers_file.stem.lower()}"
        f"{probability_segment}"
        f"_standard_{standard_backend}_kitaev_{kitaev_backend}"
        f"_{f't{fixed_num_phase_bits}' if fixed_num_phase_bits is not None else 't_by_N'}"
        f"_{trial_segment}_post_{postprocess_mode}{ekera_segment}"
        f"{'_avgNwithinL' if average_n_within_L else ''}"
        f"{'_individualN' if show_individual_n else ''}"
        + (
            f"_ymax{_number_filename_token(success_y_max)}"
            if success_y_max is not None
            else ""
        )
        + (
            f"_dymin{_number_filename_token(difference_y_min)}"
            if difference_y_min is not None
            else ""
        )
        + (
            f"_dymax{_number_filename_token(difference_y_max)}"
            if difference_y_max is not None
            else ""
        )
    )


def _format_optional(value: float) -> str:
    return "nan" if not math.isfinite(value) else f"{value:.6f}"


def _default_output_stem(filename_segment: str) -> str:
    """Bound automatic basenames in bytes, reserving space for the extension."""
    stem = f"base_averaged_order_recovery_vs_work_bits_or_number_{filename_segment}"
    encoded = stem.encode("utf-8")
    max_stem_bytes = 240
    if len(encoded) <= max_stem_bytes:
        return stem
    digest = hashlib.sha256(encoded).hexdigest()[:12]
    prefix = encoded[: max_stem_bytes - len(digest) - 1].decode(
        "utf-8", errors="ignore"
    ).rstrip("_")
    return f"{prefix}_{digest}"


def write_data_summary(
    output_path: Path,
    results: list[NumberSweepResult],
    numbers_file: Path,
    postprocess_mode: str,
    ekera_config: EkeraPostprocessingConfig,
    x_axis: str,
    measurement_error_probability: float,
    base_mode: str,
    trials_per_base: int,
    trials_per_probability: int,
    fixed_num_phase_bits: int | None,
    standard_backend: str,
    kitaev_backend: str,
    seed: int | None,
    maximize_over_p: bool = False,
    probability_values: list[float] | None = None,
    average_n_within_L: bool = False,
) -> None:
    """Write metadata and every base-averaged point in the plotted curve."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if probability_values is None:
        probability_values = [measurement_error_probability]
    selected_curve_points = aggregated_curve_points(
        results=results,
        postprocess_mode=postprocess_mode,
        x_axis=x_axis,
        probability_values=probability_values,
        maximize_over_p=maximize_over_p,
        average_n_within_L=average_n_within_L,
    )
    ordered = ordered_results(
        results,
        x_axis,
        average_n_within_L=average_n_within_L,
    )
    x_values = np.asarray(
        [point.x_value for point in selected_curve_points], dtype=float
    )
    standard = np.asarray(
        [point.standard_success_probability for point in selected_curve_points],
        dtype=float,
    )
    kitaev = np.asarray(
        [point.kitaev_success_probability for point in selected_curve_points],
        dtype=float,
    )
    selected_probabilities = np.asarray(
        [point.measurement_error_probability for point in selected_curve_points],
        dtype=float,
    )
    lines = [
        "Base-Averaged Exact-Order Recovery vs Work Bits or Input Number",
        f"Numbers file = {numbers_file}",
        f"X-axis = {x_axis}",
        f"Average equally over N within L = {average_n_within_L}",
        "Probability selection = "
        + (
            (
                "largest observed L-level mean Delta P_R after averaging over N"
                if average_n_within_L
                else "largest observed Delta P_R separately for each N"
            )
            if maximize_over_p
            else f"fixed p={measurement_error_probability:.12g}"
        ),
        f"Base sampling mode = {base_mode}",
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
        f"Seed = {'random' if seed is None else seed}",
    ]
    if maximize_over_p and probability_values is not None:
        lines.extend(
            [
                "Peak-search probability grid = "
                + ", ".join(f"{probability:.12g}" for probability in probability_values),
                f"Peak-search grid points = {len(probability_values)}",
            ]
        )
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
            "Definitions:",
            "  L = ceil(log2(N)) is the minimal modular work-register size.",
            "  Success means recovery of the exact true multiplicative order r, not factorization success.",
            "  Every N is averaged uniformly over eligible coprime bases 2 <= a <= N-2.",
            *(
                [
                    "  Each L-level probability is then the equal-weight mean of its N-level probabilities.",
                    "  The L-level paired SE conditions on the supplied N set and combines N-level Monte Carlo variances.",
                ]
                if average_n_within_L
                else []
            ),
            "  Delta P_R = Pr_std(recover r) - Pr_Kitaev(recover r).",
            "  Each paired trial uses the same selected base for both algorithms,",
            "  with independent phase-estimation samples and measurement-error masks.",
            "  The interval is Delta P_R +/- 1.96 paired Monte Carlo SE.",
            *(
                [
                    "  Peak mode reports the largest observed grid value; its pointwise interval",
                    "  does not correct for upward selection bias from maximizing noisy estimates.",
                    "  The selected p* and every underlying p-grid cell are recorded below.",
                ]
                if maximize_over_p
                else []
            ),
            "  With eigenphase backends, L labels problem size; no work-register state is evolved.",
            "",
            "Curve data:",
            "  x | L | N count | N values | selected p | mean Pr_std | mean Pr_Kitaev | mean Delta P_R | paired SE | between-N Delta std | CI lower | CI upper",
        ]
    )
    for index, curve_point in enumerate(selected_curve_points):
        standard_error = curve_point.difference_standard_error
        lower = curve_point.difference - 1.96 * standard_error
        upper = curve_point.difference + 1.96 * standard_error
        numbers_label = ",".join(
            str(result.sweep_input.N) for result in curve_point.results
        )
        lines.append(
            f"  {x_values[index]:>8.0f} |"
            f" {work_bits_for_input(curve_point.results[0].sweep_input):>3} |"
            f" {len(curve_point.results):>7} |"
            f" {numbers_label} |"
            f" {selected_probabilities[index]:>10.6f} |"
            f" {standard[index]:>7.6f} |"
            f" {kitaev[index]:>9.6f} |"
            f" {curve_point.difference:>9.6f} |"
            f" {_format_optional(standard_error):>9} |"
            f" {_format_optional(curve_point.between_number_difference_std):>19} |"
            f" {_format_optional(lower):>8} |"
            f" {_format_optional(upper):>8}"
        )
    if maximize_over_p or average_n_within_L:
        lines.extend(
            [
                "",
                "Per-N probability data:",
                "  N | L | p | Pr_std | Pr_Kitaev | Delta P_R | paired SE | std successes | Kitaev successes | paired trials",
            ]
        )
        for result in ordered:
            candidates = sorted(
                (
                    point
                    for point in result.points
                    if point.postprocess_mode == postprocess_mode
                ),
                key=lambda point: point.measurement_error_probability,
            )
            for point in candidates:
                lines.append(
                    f"  {result.sweep_input.N:>8} |"
                    f" {work_bits_for_input(result.sweep_input):>3} |"
                    f" {point.measurement_error_probability:>8.6f} |"
                    f" {point.standard_success_probability:>7.6f} |"
                    f" {point.kitaev_success_probability:>9.6f} |"
                    f" {point.difference:>9.6f} |"
                    f" {_format_optional(point.difference_standard_error):>9} |"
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
            "Plot base-averaged standard and Kitaev exact-order recovery "
            "versus work bits L or N at fixed p or maximized over a p grid."
        )
    )
    parser.add_argument(
        "--numbers-file",
        type=Path,
        required=True,
        help='JSON object containing a nonempty "numbers" list',
    )
    parser.add_argument(
        "--x-axis",
        choices=X_AXIS_CHOICES,
        required=True,
        help="L requires one N per distinct work-register size; N requires a common L",
    )
    parser.add_argument(
        "--average-n-within-L",
        action="store_true",
        help=(
            "Allow multiple N values per L and average their already "
            "base-averaged probabilities with equal N weight"
        ),
    )
    parser.add_argument(
        "--show-individual-n",
        action="store_true",
        help=(
            "Overlay each N's base-averaged result; requires --average-n-within-L. "
            "In peak mode, all N values within L use the group's selected p*."
        ),
    )
    parser.add_argument(
        "--p",
        type=float,
        default=DEFAULT_MEASUREMENT_ERROR_PROBABILITY,
        help="Fixed measurement bit-flip probability; ignored with --maximize-over-p",
    )
    parser.add_argument(
        "--maximize-over-p",
        "--peak-over-p",
        action="store_true",
        help=(
            "For each N, plot the largest observed standard-minus-Kitaev "
            "difference over the configured p grid"
        ),
    )
    parser.add_argument(
        "--min-p",
        type=float,
        default=DEFAULT_PEAK_MIN_PROBABILITY,
        help="Lower endpoint of the --maximize-over-p grid",
    )
    parser.add_argument(
        "--max-p",
        type=float,
        default=DEFAULT_PEAK_MAX_PROBABILITY,
        help="Upper endpoint of the --maximize-over-p grid",
    )
    parser.add_argument(
        "--num-points",
        type=int,
        default=DEFAULT_PEAK_NUM_PROBABILITY_POINTS,
        help="Number of p-grid points including both endpoints",
    )
    parser.add_argument(
        "--log-p-grid",
        action="store_true",
        help="Use logarithmic peak-search spacing; requires min-p > 0",
    )
    parser.add_argument(
        "--base-mode",
        choices=BASE_MODE_CHOICES,
        default="random",
    )
    parser.add_argument(
        "--trials-per-base",
        type=int,
        default=DEFAULT_TRIALS_PER_BASE,
        help="Trials for every eligible base and N in --base-mode all",
    )
    parser.add_argument(
        "--trials-per-number",
        "--trials",
        dest="trials_per_probability",
        type=int,
        default=DEFAULT_TRIALS_PER_PROBABILITY,
        help="Total paired trials per N in --base-mode random",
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
    parser.add_argument(
        "--postprocess",
        nargs="+",
        choices=POSTPROCESS_CHOICES,
        default=["one_shot"],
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
        "--success-y-max",
        "--y-max",
        dest="success_y_max",
        type=float,
        default=None,
    )
    parser.add_argument("--difference-y-min", type=float, default=None)
    parser.add_argument("--difference-y-max", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--summary-output", type=Path, default=None)
    return parser


def main() -> None:
    start_time = time.perf_counter()
    parser = build_argument_parser()
    args = parser.parse_args()

    if args.show_individual_n and not args.average_n_within_L:
        parser.error("--show-individual-n requires --average-n-within-L")
    if args.trials_per_base < 1:
        parser.error("trials-per-base must be >= 1")
    if args.trials_per_probability < 1:
        parser.error("trials-per-number must be >= 1")
    if args.analytic_window < 0:
        parser.error("analytic-window must be >= 0")
    if args.success_y_max is not None and args.success_y_max <= 0.0:
        parser.error("success-y-max must be > 0")
    if args.difference_y_min is not None and args.difference_y_min >= 0.0:
        parser.error("difference-y-min must be < 0")
    if args.difference_y_max is not None and args.difference_y_max <= 0.0:
        parser.error("difference-y-max must be > 0")
    if (
        args.difference_y_min is not None
        and args.difference_y_max is not None
        and args.difference_y_min >= args.difference_y_max
    ):
        parser.error("difference-y-min must be less than difference-y-max")

    try:
        if args.maximize_over_p:
            probability_values = build_probability_values(
                min_probability=args.min_p,
                max_probability=args.max_p,
                num_points=args.num_points,
                log_p_grid=args.log_p_grid,
            )
            measurement_error_probability = args.p
        else:
            [measurement_error_probability] = build_probability_values(
                min_probability=args.p,
                max_probability=args.p,
                num_points=1,
            )
            probability_values = [measurement_error_probability]
        numbers = load_numbers_file(args.numbers_file)
        sweep_inputs = validate_and_sort_sweep_inputs(
            build_number_sweep_inputs(
                numbers=numbers,
                fixed_num_phase_bits=args.bits,
                enumerate_all_bases=args.base_mode == ALL_BASES_MODE,
            ),
            args.x_axis,
            average_n_within_L=args.average_n_within_L,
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
            x_axis=args.x_axis,
            measurement_error_probability=measurement_error_probability,
            standard_backend=args.standard_backend,
            kitaev_backend=args.kitaev_backend,
            fixed_num_phase_bits=args.bits,
            base_mode=args.base_mode,
            trials_per_base=args.trials_per_base,
            trials_per_probability=args.trials_per_probability,
            postprocess_mode=postprocess_mode,
            ekera_config=ekera_config,
            success_y_max=args.success_y_max,
            difference_y_min=args.difference_y_min,
            difference_y_max=args.difference_y_max,
            maximize_over_p=args.maximize_over_p,
            probability_values=probability_values,
            average_n_within_L=args.average_n_within_L,
            show_individual_n=args.show_individual_n,
        )
        output_stem = _default_output_stem(suffix)
        figure_output_path = (
            _mode_specific_custom_path(
                args.output,
                postprocess_mode,
                multiple_modes,
            )
            if args.output is not None
            else Path(__file__).resolve().parent
            / "figures"
            / f"{output_stem}.png"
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
            / f"{output_stem}.txt"
        )
        write_data_summary(
            output_path=summary_output_path,
            results=results,
            numbers_file=args.numbers_file,
            postprocess_mode=postprocess_mode,
            ekera_config=ekera_config,
            x_axis=args.x_axis,
            measurement_error_probability=measurement_error_probability,
            base_mode=args.base_mode,
            trials_per_base=args.trials_per_base,
            trials_per_probability=args.trials_per_probability,
            fixed_num_phase_bits=args.bits,
            standard_backend=args.standard_backend,
            kitaev_backend=args.kitaev_backend,
            seed=args.seed,
            maximize_over_p=args.maximize_over_p,
            probability_values=probability_values,
            average_n_within_L=args.average_n_within_L,
        )
        print(f"Saved {postprocess_mode} data summary to: {summary_output_path}")
        plot_recovery_vs_work_bits_or_number(
            output_path=figure_output_path,
            results=results,
            postprocess_mode=postprocess_mode,
            ekera_config=ekera_config,
            x_axis=args.x_axis,
            measurement_error_probability=measurement_error_probability,
            base_mode=args.base_mode,
            trials_per_base=args.trials_per_base,
            trials_per_probability=args.trials_per_probability,
            fixed_num_phase_bits=args.bits,
            success_y_max=args.success_y_max,
            difference_y_min=args.difference_y_min,
            difference_y_max=args.difference_y_max,
            maximize_over_p=args.maximize_over_p,
            probability_values=probability_values,
            average_n_within_L=args.average_n_within_L,
            show_individual_n=args.show_individual_n,
        )
        print(f"Saved {postprocess_mode} figure to: {figure_output_path}")

    print(f"Numbers file: {args.numbers_file}")
    print(f"X-axis: {args.x_axis}")
    print(f"Average N within L: {args.average_n_within_L}")
    if args.maximize_over_p:
        print(
            "Peak-search p grid: "
            f"{probability_values[0]:g} to {probability_values[-1]:g}, "
            f"{len(probability_values)} points"
        )
    else:
        print(f"Measurement bit-flip probability: {measurement_error_probability:g}")
    print(f"Numbers: {', '.join(str(value.N) for value in sweep_inputs)}")
    print(f"Base mode: {args.base_mode}")
    if args.base_mode == ALL_BASES_MODE:
        print(f"Trials per base and N: {args.trials_per_base}")
    else:
        print(f"Paired trials per N: {args.trials_per_probability}")
    print(f"Postprocessing: {', '.join(postprocess_modes)}")
    print(f"Standard backend: {args.standard_backend}")
    print(f"Kitaev backend: {args.kitaev_backend}")
    print(f"Seed: {'random' if args.seed is None else args.seed}")
    print(f"Elapsed time: {time.perf_counter() - start_time:.2f} s")


if __name__ == "__main__":
    main()
