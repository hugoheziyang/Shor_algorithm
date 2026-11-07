from __future__ import annotations

# ruff: noqa: E402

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
from matplotlib.ticker import FormatStrFormatter, MaxNLocator


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from graphs.measurement_error.phase_distance_vs_order_common import (
    SINGLE_BITFLIP_SAFE_TAIL_RANGE,
    SingleBitflipRangeSpec,
    normalize_single_measurement_bitflip_ranges,
    run_kitaev_phase_distance_trial,
    run_standard_phase_distance_trial,
    validate_measurement_error_probability,
)
from graphs.measurement_error.plot_nearest_peak_decimal_distance_vs_order import (
    minimum_single_bit_flip_nearest_peak_distance,
)
from graphs.measurement_error.plot_noisy_cf_complement_fill import (
    measurement_error_model_display_label,
)
from graphs.measurement_error.plot_noisy_cf_membership_bar import (
    NoisyCFMembershipResult,
)
from graphs.measurement_error.plot_noisy_cf_membership_vs_order import (
    MP_REFERENCE_CURVE,
    TWO_MP_REFERENCE_CURVE,
    bit_numbers_display_label,
    build_argument_parser as build_membership_argument_parser,
    normalize_reference_curves,
    output_filename_segment,
    reference_curve_values,
    safe_tail_propagation_reference_values,
    simulate_noisy_cf_membership_vs_order,
    single_bitflip_bits_for_instance,
)
from graphs.measurement_error.plot_order_recovery_success_vs_order import (
    KITAEV_ALGORITHM,
    STANDARD_ALGORITHM,
    OrderRecoveryInstance,
    add_combined_figure_legend,
    algorithm_color_for_base,
    algorithm_display_label,
    algorithms_display_label,
    analytic_window_diagnostics_console_label,
    analytic_window_diagnostics_summary_lines,
    analytic_window_mass_diagnostics_for_instances,
    load_order_recovery_instances_from_file,
    normalize_algorithms,
    standard_statevector_allows_subdefault_phase_bits,
    validate_statevector_budget,
)
from shor_common.shor_utils import recover_order_with_mode
from shor_standard.analytic_sampling import QPEWindowMassDiagnostics
from shor_standard.backends import (
    ANALYTIC_STANDARD_BACKEND,
)


@dataclass(frozen=True)
class NoisyOrderRecoveryResult:
    instance: OrderRecoveryInstance
    algorithm: str
    measurement_error_probability: float
    trials: int
    num_phase_bits: int
    successful_trials: int
    standard_backend: str
    classical_error_correction: bool = False

    @property
    def success_probability(self) -> float:
        return self.successful_trials / self.trials


def euler_totient(value: int) -> int:
    """Return Euler's totient phi(value)."""
    if value < 1:
        raise ValueError("value must be >= 1")

    remaining = value
    result = value
    factor = 2
    while factor * factor <= remaining:
        if remaining % factor == 0:
            while remaining % factor == 0:
                remaining //= factor
            result -= result // factor
        factor += 1
    if remaining > 1:
        result -= result // remaining
    return result


def coprime_numerator_probability(true_order: int) -> float:
    """Return phi(r)/r, the probability that a uniform s mod r is coprime to r."""
    if true_order < 1:
        raise ValueError("true_order must be >= 1")
    return euler_totient(true_order) / true_order


def predicted_recovery_probability(
    outside_probability: float,
    true_order: int,
) -> float:
    """
    Convert an outside-CF probability into the usual analytic recovery model.

    The model is (1 - Pr(S^c)) * phi(r) / r.
    """
    if not math.isfinite(outside_probability) or not 0.0 <= outside_probability <= 1.0:
        raise ValueError("outside_probability must satisfy 0 <= value <= 1")
    return (1.0 - outside_probability) * coprime_numerator_probability(true_order)


def run_noisy_order_recovery_trial(
    instance: OrderRecoveryInstance,
    algorithm: str,
    num_phase_bits: int,
    measurement_error_probability: float,
    rng: np.random.Generator,
    standard_backend: str,
    analytic_window: int = 100,
    classical_error_correction: bool = False,
    single_measurement_bitflip_bits: tuple[int, ...] | None = None,
) -> bool:
    """Return whether one noisy phase-estimation result recovers the exact order."""
    if algorithm == KITAEV_ALGORITHM:
        trial = run_kitaev_phase_distance_trial(
            instance=instance,
            num_phase_bits=num_phase_bits,
            measurement_error_probability=measurement_error_probability,
            rng=rng,
            single_measurement_bitflip_bits=single_measurement_bitflip_bits,
        )
    elif algorithm == STANDARD_ALGORITHM:
        trial = run_standard_phase_distance_trial(
            instance=instance,
            num_phase_bits=num_phase_bits,
            measurement_error_probability=measurement_error_probability,
            rng=rng,
            standard_backend=standard_backend,
            analytic_window=analytic_window,
            single_measurement_bitflip_bits=single_measurement_bitflip_bits,
        )
    else:
        raise ValueError("unknown algorithm")

    bits = trial.noisy_bits
    if classical_error_correction:
        _, _, bits = minimum_single_bit_flip_nearest_peak_distance(
            bits,
            true_order=instance.true_order,
        )

    recovered_order = recover_order_with_mode(
        bits,
        instance.a,
        instance.N,
        postprocess_mode="one_shot",
    )
    return recovered_order == instance.true_order


def simulate_noisy_order_recovery_for_instance(
    instance: OrderRecoveryInstance,
    algorithm: str,
    num_phase_bits: int,
    measurement_error_probability: float,
    trials: int,
    rng: np.random.Generator,
    standard_backend: str,
    analytic_window: int = 100,
    classical_error_correction: bool = False,
    single_measurement_bitflip_bits: tuple[int, ...] | None = None,
) -> NoisyOrderRecoveryResult:
    """Estimate exact one-shot order-recovery probability for one instance."""
    if trials < 1:
        raise ValueError("trials must be >= 1")
    if num_phase_bits < 1:
        raise ValueError("num_phase_bits must be >= 1")
    if analytic_window < 0:
        raise ValueError("analytic_window must be >= 0")
    measurement_error_probability = validate_measurement_error_probability(
        measurement_error_probability
    )

    successful_trials = sum(
        run_noisy_order_recovery_trial(
            instance=instance,
            algorithm=algorithm,
            num_phase_bits=num_phase_bits,
            measurement_error_probability=measurement_error_probability,
            rng=rng,
            standard_backend=standard_backend,
            analytic_window=analytic_window,
            classical_error_correction=classical_error_correction,
            single_measurement_bitflip_bits=single_measurement_bitflip_bits,
        )
        for _ in range(trials)
    )
    return NoisyOrderRecoveryResult(
        instance=instance,
        algorithm=algorithm,
        measurement_error_probability=measurement_error_probability,
        trials=trials,
        num_phase_bits=num_phase_bits,
        successful_trials=successful_trials,
        standard_backend=standard_backend,
        classical_error_correction=classical_error_correction,
    )


def simulate_noisy_order_recovery_vs_order(
    instances: list[OrderRecoveryInstance],
    algorithms: list[str],
    num_phase_bits: int,
    measurement_error_probability: float,
    trials_per_instance: int,
    rng: np.random.Generator,
    standard_backend: str,
    analytic_window: int = 100,
    include_classical_error_correction: bool = False,
    single_measurement_bitflip_range: SingleBitflipRangeSpec = None,
) -> list[NoisyOrderRecoveryResult]:
    """Estimate exact one-shot order recovery over configured instances."""
    algorithms = normalize_algorithms(algorithms)
    ranges = normalize_single_measurement_bitflip_ranges(
        single_measurement_bitflip_range
    )
    results = []
    for algorithm in algorithms:
        for instance in instances:
            bit_numbers = single_bitflip_bits_for_instance(
                instance=instance,
                num_phase_bits=num_phase_bits,
                single_measurement_bitflip_range=ranges,
            )
            instance_seed = int(rng.integers(0, 2**63 - 1))
            results.append(
                simulate_noisy_order_recovery_for_instance(
                    instance=instance,
                    algorithm=algorithm,
                    num_phase_bits=num_phase_bits,
                    measurement_error_probability=measurement_error_probability,
                    trials=trials_per_instance,
                    rng=np.random.default_rng(instance_seed),
                    standard_backend=standard_backend,
                    analytic_window=analytic_window,
                    single_measurement_bitflip_bits=bit_numbers,
                )
            )
            if include_classical_error_correction:
                results.append(
                    simulate_noisy_order_recovery_for_instance(
                        instance=instance,
                        algorithm=algorithm,
                        num_phase_bits=num_phase_bits,
                        measurement_error_probability=measurement_error_probability,
                        trials=trials_per_instance,
                        rng=np.random.default_rng(instance_seed),
                        standard_backend=standard_backend,
                        analytic_window=analytic_window,
                        classical_error_correction=True,
                        single_measurement_bitflip_bits=bit_numbers,
                    )
                )
    return results


def analytic_recovery_reference_values(
    instances: list[OrderRecoveryInstance],
    measurement_error_probability: float,
    reference_curve: str,
) -> list[float]:
    """Return (1-Pr(S^c))*phi(r)/r for an exponential CF reference."""
    outside_values = reference_curve_values(
        instances=instances,
        measurement_error_probability=measurement_error_probability,
        reference_curve=reference_curve,
    )
    return [
        predicted_recovery_probability(outside_probability, instance.true_order)
        for instance, outside_probability in zip(instances, outside_values)
    ]


def safe_tail_analytic_recovery_reference_values(
    series: list[NoisyCFMembershipResult],
    num_phase_bits: int,
    measurement_error_probability: float,
    reference_curve: str,
) -> list[float]:
    """Return the safe-tail CF reference converted to order-recovery success."""
    outside_values = safe_tail_propagation_reference_values(
        series=series,
        num_phase_bits=num_phase_bits,
        measurement_error_probability=measurement_error_probability,
        reference_curve=reference_curve,
    )
    return [
        predicted_recovery_probability(
            outside_probability,
            result.instance.true_order,
        )
        for result, outside_probability in zip(series, outside_values)
    ]


def result_series_label(result: NoisyOrderRecoveryResult) -> str:
    suffix = "corrected" if result.classical_error_correction else "noisy"
    return f"{algorithm_display_label(result.algorithm)} {suffix}"


def analytic_reference_label(reference_curve: str) -> str:
    if reference_curve == MP_REFERENCE_CURVE:
        return "exp(-mp) phi(r)/r"
    if reference_curve == TWO_MP_REFERENCE_CURVE:
        return "exp(-2mp) phi(r)/r"
    raise ValueError("unknown reference curve")


def safe_tail_reference_label(
    result: NoisyCFMembershipResult,
    reference_curve: str,
) -> str:
    base = "mp" if reference_curve == MP_REFERENCE_CURVE else "2mp"
    suffix = "corrected" if result.classical_error_correction else "noisy"
    return f"{algorithm_display_label(result.algorithm)} {suffix} tail-ref {base}"


def adaptive_probability_ylim(values: list[float]) -> tuple[float, float]:
    finite_values = [value for value in values if math.isfinite(value)]
    if not finite_values or max(finite_values) <= 0.0:
        return 0.0, 0.05
    return 0.0, min(1.0, max(finite_values) * 1.12)


def plot_noisy_order_recovery_success_vs_order(
    output_path: Path,
    results: list[NoisyOrderRecoveryResult],
    algorithms: list[str],
    num_phase_bits: int,
    measurement_error_probability: float,
    trials_per_instance: int,
    single_measurement_bitflip_range: SingleBitflipRangeSpec = None,
    reference_curves: list[str] | tuple[str, ...] | None = None,
    include_safe_tail_propagation_reference: bool = False,
    safe_tail_reference_results: list[NoisyCFMembershipResult] | None = None,
    log_x: bool = False,
) -> None:
    """Plot empirical exact-order recovery and optional analytic references."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    algorithms = normalize_algorithms(algorithms)
    if not results:
        raise ValueError("results must be nonempty")
    reference_curves = normalize_reference_curves(reference_curves)
    ranges = normalize_single_measurement_bitflip_ranges(
        single_measurement_bitflip_range
    )
    if include_safe_tail_propagation_reference:
        if not reference_curves:
            raise ValueError(
                "safe-tail propagation references require reference curves"
            )
        if safe_tail_reference_results is None:
            raise ValueError(
                "safe-tail propagation references require auxiliary safe-tail results"
            )

    error_label = measurement_error_model_display_label(
        measurement_error_probability,
        single_measurement_bitflip_range=ranges,
    )
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    base_colors = {
        algorithm: color_cycle[index % len(color_cycle)]
        for index, algorithm in enumerate(algorithms)
    }
    markers = {KITAEV_ALGORITHM: "o", STANDARD_ALGORITHM: "s"}
    linestyles = {False: "-", True: "-."}
    result_keys = []
    for result in results:
        key = (result.algorithm, result.classical_error_correction)
        if key not in result_keys:
            result_keys.append(key)

    fig, ax = plt.subplots(figsize=(11, 6))
    plotted_values = []
    line_handles = []
    for algorithm, correction_enabled in result_keys:
        series = sorted(
            [
                result
                for result in results
                if result.algorithm == algorithm
                and result.classical_error_correction == correction_enabled
            ],
            key=lambda result: result.instance.true_order,
        )
        x_values = [result.instance.true_order for result in series]
        y_values = [result.success_probability for result in series]
        plotted_values.extend(y_values)
        (line,) = ax.plot(
            x_values,
            y_values,
            marker=markers[algorithm],
            linestyle=linestyles[correction_enabled],
            linewidth=2.0,
            markersize=5.5,
            color=algorithm_color_for_base(base_colors[algorithm], algorithm),
            alpha=0.92,
            label=result_series_label(series[0]),
        )
        line_handles.append(line)

    instances = sorted(
        {result.instance for result in results},
        key=lambda instance: instance.true_order,
    )
    reference_handles = []
    reference_styles = {
        MP_REFERENCE_CURVE: (":", "#444444"),
        TWO_MP_REFERENCE_CURVE: ("--", "#444444"),
    }
    for reference_curve in reference_curves:
        y_values = analytic_recovery_reference_values(
            instances=instances,
            measurement_error_probability=measurement_error_probability,
            reference_curve=reference_curve,
        )
        plotted_values.extend(y_values)
        linestyle, color = reference_styles[reference_curve]
        (line,) = ax.plot(
            [instance.true_order for instance in instances],
            y_values,
            marker="",
            linestyle=linestyle,
            linewidth=1.8,
            color=color,
            alpha=0.85,
            label=analytic_reference_label(reference_curve),
        )
        reference_handles.append(line)

    propagation_reference_handles = []
    if include_safe_tail_propagation_reference:
        rho_results = (
            safe_tail_reference_results
            if safe_tail_reference_results is not None
            else []
        )
        for algorithm, correction_enabled in result_keys:
            if algorithm != KITAEV_ALGORITHM:
                continue
            rho_series = sorted(
                [
                    result
                    for result in rho_results
                    if result.algorithm == algorithm
                    and result.classical_error_correction == correction_enabled
                ],
                key=lambda result: result.instance.true_order,
            )
            if not rho_series:
                raise ValueError("missing safe-tail reference series")
            for reference_curve in reference_curves:
                y_values = safe_tail_analytic_recovery_reference_values(
                    series=rho_series,
                    num_phase_bits=num_phase_bits,
                    measurement_error_probability=measurement_error_probability,
                    reference_curve=reference_curve,
                )
                plotted_values.extend(y_values)
                (line,) = ax.plot(
                    [result.instance.true_order for result in rho_series],
                    y_values,
                    marker="",
                    linestyle=(":" if reference_curve == MP_REFERENCE_CURVE else "--"),
                    linewidth=1.5,
                    color=algorithm_color_for_base(
                        base_colors[algorithm],
                        algorithm,
                    ),
                    alpha=0.62,
                    label=safe_tail_reference_label(
                        rho_series[0],
                        reference_curve,
                    ),
                )
                propagation_reference_handles.append(line)

    if log_x:
        ax.set_xscale("log", base=2)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylim(*adaptive_probability_ylim(plotted_values))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.set_xlabel("True multiplicative order r")
    ax.set_ylabel("Probability of recovering the true order")
    ax.set_title(
        "Noisy One-Shot Order Recovery Success vs True Order\n"
        f"{algorithms_display_label(algorithms)}, {error_label}, t = {num_phase_bits}"
    )
    ax.grid(True, alpha=0.25)

    fig.tight_layout(rect=[0.0, 0.0, 0.72, 1.0])
    add_combined_figure_legend(
        fig=fig,
        algorithm_handles=(
            line_handles + reference_handles + propagation_reference_handles
        ),
        measurement_handles=[],
        trials_per_instance=trials_per_instance,
        algorithm_title="Series",
        measurement_title="Measurement error",
        measurement_text_labels=[error_label],
        trials_title="Trials per instance",
    )
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_data_summary(
    output_path: Path,
    results: list[NoisyOrderRecoveryResult],
    algorithms: list[str],
    instances_file: Path,
    num_phase_bits: int,
    measurement_error_probability: float,
    trials_per_instance: int,
    seed: int | None,
    analytic_window_diagnostics: list[QPEWindowMassDiagnostics] | None = None,
    single_measurement_bitflip_range: SingleBitflipRangeSpec = None,
    reference_curves: list[str] | tuple[str, ...] | None = None,
    include_safe_tail_propagation_reference: bool = False,
    safe_tail_reference_results: list[NoisyCFMembershipResult] | None = None,
) -> None:
    """Write run metadata, empirical recovery data, and analytic references."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    algorithms = normalize_algorithms(algorithms)
    reference_curves = normalize_reference_curves(reference_curves)
    ranges = normalize_single_measurement_bitflip_ranges(
        single_measurement_bitflip_range
    )
    error_label = measurement_error_model_display_label(
        measurement_error_probability,
        single_measurement_bitflip_range=ranges,
    )
    standard_backends = sorted(
        {
            result.standard_backend
            for result in results
            if result.algorithm == STANDARD_ALGORITHM
        }
    )
    lines = [
        "Noisy One-Shot Order Recovery Success vs Order Summary",
        f"Algorithm = {algorithms_display_label(algorithms)}",
        *([f"Standard backend = {standard_backends[0]}"] if standard_backends else []),
        f"Instances file = {instances_file}",
        f"Fixed phase-estimation bits = {num_phase_bits}",
        f"Measurement error model = {error_label}",
        f"Reference curves = {', '.join(reference_curves) if reference_curves else 'none'}",
        "Safe-tail propagation references = "
        f"{'enabled' if include_safe_tail_propagation_reference else 'disabled'}",
        f"Trials per instance and algorithm = {trials_per_instance}",
        f"Seed = {'random' if seed is None else seed}",
        "",
        *analytic_window_diagnostics_summary_lines(analytic_window_diagnostics),
        *([""] if analytic_window_diagnostics else []),
        "Definitions:",
        "  Empirical success means one-shot continued fractions returned the exact true order r.",
        "  Analytic references use (1 - Pr(S^c)) * phi(r) / r.",
        "  This reference formula models the eigenphase numerator as uniform modulo r and",
        "  applies phi(r)/r as its coprimality probability.",
        "",
        "Per-order empirical data:",
        "  algorithm | series | true r | phi(r) | phi(r)/r | N | a | bitflip bits | success probability | successful trials | trials",
    ]

    for result in sorted(
        results,
        key=lambda item: (
            item.algorithm,
            item.classical_error_correction,
            item.instance.true_order,
        ),
    ):
        instance = result.instance
        bit_numbers = single_bitflip_bits_for_instance(
            instance=instance,
            num_phase_bits=num_phase_bits,
            single_measurement_bitflip_range=ranges,
        )
        series = "corrected" if result.classical_error_correction else "noisy"
        phi = euler_totient(instance.true_order)
        lines.append(
            f"  {algorithm_display_label(result.algorithm):>13} |"
            f" {series:>9} |"
            f" {instance.true_order:>6} |"
            f" {phi:>6} |"
            f" {phi / instance.true_order:>8.5f} |"
            f" {instance.N:>5} |"
            f" {instance.a:>5} |"
            f" {bit_numbers_display_label(bit_numbers):>12} |"
            f" {result.success_probability:>19.5f} |"
            f" {result.successful_trials:>17} |"
            f" {result.trials:>6}"
        )

    instances = sorted(
        {result.instance for result in results},
        key=lambda instance: instance.true_order,
    )
    if reference_curves:
        lines.extend(
            [
                "",
                "Analytic reference data:",
                "  reference | true r | phi(r) | phi(r)/r | predicted recovery probability",
            ]
        )
        for reference_curve in reference_curves:
            values = analytic_recovery_reference_values(
                instances=instances,
                measurement_error_probability=measurement_error_probability,
                reference_curve=reference_curve,
            )
            for instance, value in zip(instances, values):
                phi = euler_totient(instance.true_order)
                lines.append(
                    f"  {reference_curve:>9} |"
                    f" {instance.true_order:>6} |"
                    f" {phi:>6} |"
                    f" {phi / instance.true_order:>8.5f} |"
                    f" {value:>30.5f}"
                )

    if include_safe_tail_propagation_reference and safe_tail_reference_results:
        lines.extend(
            [
                "",
                "Auxiliary safe-tail membership data used by the analytic reference:",
                "  algorithm | series | true r | rho_tail=Pr(S^c | one safe-tail flip) | trials",
            ]
        )
        for result in sorted(
            [
                result
                for result in safe_tail_reference_results
                if result.algorithm == KITAEV_ALGORITHM
            ],
            key=lambda item: (
                item.classical_error_correction,
                item.instance.true_order,
            ),
        ):
            series = "corrected" if result.classical_error_correction else "noisy"
            lines.append(
                f"  {algorithm_display_label(result.algorithm):>13} |"
                f" {series:>9} |"
                f" {result.instance.true_order:>6} |"
                f" {result.outside_probability:>39.5f} |"
                f" {result.trials:>6}"
            )

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_argument_parser():
    """Build the same CLI as the noisy CF-membership-vs-order script."""
    parser = build_membership_argument_parser()
    parser.description = (
        "Plot one-shot exact-order recovery probability versus true order r, "
        "with optional CF-derived analytic references."
    )
    for action in parser._actions:
        if action.dest == "reference_curves":
            action.help = (
                "Overlay phi(r)/r times exp(-mp) and/or exp(-2mp), obtained "
                "from (1-Pr(S^c))*phi(r)/r with m=ceil(log2(r))"
            )
        elif action.dest == "include_safe_tail_propagation_reference":
            action.help = (
                "Also overlay the safe-tail propagation model after converting "
                "it to recovery probability with (1-Pr(S^c))*phi(r)/r"
            )
    return parser


def main() -> None:
    start_time = time.perf_counter()
    parser = build_argument_parser()
    args = parser.parse_args()
    algorithms = normalize_algorithms(args.algorithm)

    if args.bits < 1:
        parser.error("bits must be >= 1")
    if args.trials_per_instance < 1:
        parser.error("trials_per_instance must be >= 1")
    if args.analytic_window < 0:
        parser.error("analytic_window must be >= 0")

    try:
        p = validate_measurement_error_probability(args.p)
        ranges = normalize_single_measurement_bitflip_ranges(
            args.single_measurement_bitflip_range
        )
        reference_curves = normalize_reference_curves(args.reference_curves)
        if args.include_safe_tail_propagation_reference and not reference_curves:
            raise ValueError(
                "--include-safe-tail-propagation-reference requires "
                "--reference-curves mp and/or 2mp"
            )
        instances = load_order_recovery_instances_from_file(
            instances_file=args.instances_file,
            num_phase_bits=args.bits,
            enforce_default_phase_bits=not standard_statevector_allows_subdefault_phase_bits(
                algorithms,
                args.standard_backend,
            ),
        )
        for instance in instances:
            single_bitflip_bits_for_instance(
                instance=instance,
                num_phase_bits=args.bits,
                single_measurement_bitflip_range=ranges,
            )
            if args.include_safe_tail_propagation_reference:
                single_bitflip_bits_for_instance(
                    instance=instance,
                    num_phase_bits=args.bits,
                    single_measurement_bitflip_range=SINGLE_BITFLIP_SAFE_TAIL_RANGE,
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
        STANDARD_ALGORITHM in algorithms
        and args.standard_backend == ANALYTIC_STANDARD_BACKEND
    ):
        analytic_window_diagnostics = analytic_window_mass_diagnostics_for_instances(
            instances=instances,
            num_phase_bits=args.bits,
            analytic_window=args.analytic_window,
        )

    results = simulate_noisy_order_recovery_vs_order(
        instances=instances,
        algorithms=algorithms,
        num_phase_bits=args.bits,
        measurement_error_probability=p,
        trials_per_instance=args.trials_per_instance,
        rng=np.random.default_rng(args.seed),
        standard_backend=args.standard_backend,
        analytic_window=args.analytic_window,
        include_classical_error_correction=args.classical_error_correction,
        single_measurement_bitflip_range=ranges,
    )

    safe_tail_reference_results = None
    if args.include_safe_tail_propagation_reference:
        safe_tail_seed = (
            None
            if args.seed is None
            else int(np.random.default_rng(args.seed).integers(0, 2**63 - 1))
        )
        safe_tail_reference_results = simulate_noisy_cf_membership_vs_order(
            instances=instances,
            algorithms=algorithms,
            num_phase_bits=args.bits,
            measurement_error_probability=p,
            trials_per_instance=args.trials_per_instance,
            rng=np.random.default_rng(safe_tail_seed),
            standard_backend=args.standard_backend,
            analytic_window=args.analytic_window,
            include_classical_error_correction=args.classical_error_correction,
            single_measurement_bitflip_range=SINGLE_BITFLIP_SAFE_TAIL_RANGE,
        )

    suffix = output_filename_segment(
        algorithms=algorithms,
        standard_backend=args.standard_backend,
        instances_file=args.instances_file,
        num_phase_bits=args.bits,
        measurement_error_probability=p,
        include_classical_error_correction=args.classical_error_correction,
        single_measurement_bitflip_range=ranges,
        reference_curves=reference_curves,
        include_safe_tail_propagation_reference=(
            args.include_safe_tail_propagation_reference
        ),
    )
    figure_output_path = (
        args.output
        if args.output is not None
        else Path(__file__).resolve().parent
        / "figures"
        / f"noisy_order_recovery_success_vs_order_{suffix}.png"
    )
    data_output_path = (
        Path(__file__).resolve().parent
        / "data"
        / f"noisy_order_recovery_success_vs_order_summary_{suffix}.txt"
    )

    plot_noisy_order_recovery_success_vs_order(
        output_path=figure_output_path,
        results=results,
        algorithms=algorithms,
        num_phase_bits=args.bits,
        measurement_error_probability=p,
        trials_per_instance=args.trials_per_instance,
        single_measurement_bitflip_range=ranges,
        reference_curves=reference_curves,
        include_safe_tail_propagation_reference=(
            args.include_safe_tail_propagation_reference
        ),
        safe_tail_reference_results=safe_tail_reference_results,
        log_x=args.log_x,
    )
    write_data_summary(
        output_path=data_output_path,
        results=results,
        algorithms=algorithms,
        instances_file=args.instances_file,
        num_phase_bits=args.bits,
        measurement_error_probability=p,
        trials_per_instance=args.trials_per_instance,
        seed=args.seed,
        analytic_window_diagnostics=analytic_window_diagnostics,
        single_measurement_bitflip_range=ranges,
        reference_curves=reference_curves,
        include_safe_tail_propagation_reference=(
            args.include_safe_tail_propagation_reference
        ),
        safe_tail_reference_results=safe_tail_reference_results,
    )

    print(f"Saved figure to: {figure_output_path}")
    print(f"Saved data summary to: {data_output_path}")
    print(f"Algorithm: {algorithms_display_label(algorithms)}")
    if STANDARD_ALGORITHM in algorithms:
        print(f"Standard backend: {args.standard_backend}")
        if args.standard_backend == ANALYTIC_STANDARD_BACKEND:
            print(f"Analytic window: {args.analytic_window}")
            print(
                "Analytic window captured mass: "
                f"{analytic_window_diagnostics_console_label(analytic_window_diagnostics)}"
            )
    print(f"Instances file: {args.instances_file}")
    print(f"Instances used: {len(instances)}")
    print(f"Phase-estimation bits: {args.bits}")
    print(
        "Measurement error model: "
        f"{measurement_error_model_display_label(p, single_measurement_bitflip_range=ranges)}"
    )
    print(f"Trials per instance and algorithm: {args.trials_per_instance}")
    print(f"Seed: {'random' if args.seed is None else args.seed}")
    print(f"Elapsed seconds: {time.perf_counter() - start_time:.3f}")


if __name__ == "__main__":
    main()
