from __future__ import annotations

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
import numpy as np
from matplotlib.colors import TwoSlopeNorm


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
    build_fixed_instance,
    safe_filename_token,
    validate_depolarizing_standard_backend,
    validate_statevector_budget,
)
from graphs.depolarizing_error.plot_hamming_distance_vs_error_probability import (
    ERROR_MODEL_CHOICES,
    PER_QUBIT_DEPOLARIZING_MODEL,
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
    DEPOLARIZING_WORK_QUBIT_CHOICES,
    DEPOLARIZING_WORK_QUBITS_ALL,
    DEPOLARIZING_WORK_QUBITS_ORIGINAL,
    depolarizing_work_qubits_display_label,
    depolarizing_work_qubits_filename_segment,
    normalize_depolarizing_work_qubits,
    wrap_plot_description_rows,
)
from graphs.depolarizing_error.plot_order_recovery_success_vs_order import (
    OrderRecoveryInstance,
    probability_token,
    validate_error_probabilities,
)
from graphs.depolarizing_error.plot_phase_estimation_distribution import (
    RANDOM_PAULI_TOKEN,
    depolarizing_pauli_display_label,
    depolarizing_pauli_filename_segment,
    normalize_depolarizing_pauli_arg,
    normalize_padding_phase_radians,
    padding_phase_filename_segment,
)
from shor_common.classical_post import (
    EkeraPostprocessingConfig,
    validate_ekera_postprocessing_config,
)
from shor_common.errors import CONTROLLED_UNITARY_DEPOLARIZING_PAULI_CHOICES
from shor_common.modular_unitaries import (
    MODULAR_BLOCKS_WORK_UNITARY_EXTENSION,
    register_size,
)
from shor_common.shor_utils import recover_order_with_mode
from shor_one_qubit.shor import shor_order_finding_attempt as kitaev_order_attempt
from shor_standard.backends import (
    STANDARD_BACKEND_CHOICES,
    STATEVECTOR_STANDARD_BACKEND,
)
from shor_standard.shor import shor_order_finding_attempt as standard_order_attempt


DEFAULT_ERROR_PROBABILITY = 0.01
DEFAULT_TRIALS_PER_INSTANCE = 1000
Z_95 = 1.959963984540054
SMOOTHNESS_SWEEP = "smoothness"
FREQUENCY_SWEEP = "frequency"


@dataclass(frozen=True)
class EkeraHeatmapConfig:
    description: str
    fixed_frequency_bound: int
    fixed_smoothness_bound: int
    smoothness_bounds: tuple[int, ...]
    frequency_bounds: tuple[int, ...]
    instances: tuple[OrderRecoveryInstance, ...]


@dataclass(frozen=True)
class InstanceQuantumSamples:
    instance: OrderRecoveryInstance
    order_bit_bound: int
    num_phase_bits: int
    d0_bits: tuple[tuple[int, ...], ...]
    d1_bits: tuple[tuple[int, ...], ...]

    @property
    def trials(self) -> int:
        return len(self.d0_bits)


@dataclass(frozen=True)
class EkeraHeatmapCell:
    sweep: str
    axis_value: int
    instance: OrderRecoveryInstance
    order_bit_bound: int
    num_phase_bits: int
    frequency_bound: int
    smoothness_bound: int
    smoothness_multiplier: float
    d0_successes: int
    d1_successes: int
    trials: int
    paired_difference_sum_squares: int

    @property
    def d0_probability(self) -> float:
        return self.d0_successes / self.trials

    @property
    def d1_probability(self) -> float:
        return self.d1_successes / self.trials

    @property
    def probability_difference(self) -> float:
        return self.d1_probability - self.d0_probability

    @property
    def paired_standard_error(self) -> float:
        if self.trials <= 1:
            return 0.0
        mean = self.probability_difference
        sample_variance = (
            self.paired_difference_sum_squares - self.trials * mean * mean
        ) / (self.trials - 1)
        return math.sqrt(max(0.0, sample_variance) / self.trials)

    @property
    def confidence_interval_95(self) -> tuple[float, float]:
        half_width = Z_95 * self.paired_standard_error
        return (
            self.probability_difference - half_width,
            self.probability_difference + half_width,
        )

    @property
    def difference_resolved_95(self) -> bool:
        if self.trials <= 1:
            return False
        lower, upper = self.confidence_interval_95
        return lower > 0.0 or upper < 0.0


def _json_integer(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    return value


def _positive_integer_sequence(value, label: str, allow_zero: bool) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} must be a nonempty JSON list")
    values = tuple(_json_integer(item, f"{label}[]") for item in value)
    minimum = 0 if allow_zero else 1
    if any(item < minimum for item in values):
        comparator = ">= 0" if allow_zero else ">= 1"
        raise ValueError(f"{label} values must be {comparator}")
    if len(set(values)) != len(values):
        raise ValueError(f"{label} values must be distinct")
    return tuple(sorted(values))


def load_heatmap_config(path: Path) -> EkeraHeatmapConfig:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"could not read heatmap config: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in heatmap config: {path}") from exc

    if not isinstance(payload, dict):
        raise ValueError("heatmap config must contain a JSON object")

    fixed_frequency_bound = _json_integer(
        payload.get("fixed_B"),
        "fixed_B",
    )
    if fixed_frequency_bound < 0:
        raise ValueError("fixed_B must be >= 0")
    fixed_smoothness_bound = _json_integer(
        payload.get("fixed_smoothness_bound"),
        "fixed_smoothness_bound",
    )
    if fixed_smoothness_bound < 1:
        raise ValueError("fixed_smoothness_bound must be >= 1")

    smoothness_bounds = _positive_integer_sequence(
        payload.get("smoothness_bounds"),
        "smoothness_bounds",
        allow_zero=False,
    )
    frequency_bounds = _positive_integer_sequence(
        payload.get("B_values"),
        "B_values",
        allow_zero=True,
    )

    raw_instances = payload.get("instances")
    if not isinstance(raw_instances, list) or not raw_instances:
        raise ValueError("instances must be a nonempty JSON list")

    instances = []
    seen_orders = set()
    seen_pairs = set()
    for index, raw_instance in enumerate(raw_instances):
        if not isinstance(raw_instance, dict):
            raise ValueError(f"instances[{index}] must be an object")
        if "N" not in raw_instance or "a" not in raw_instance:
            raise ValueError(f"instances[{index}] must contain N and a")
        N = _json_integer(raw_instance["N"], f"instances[{index}].N")
        a = _json_integer(raw_instance["a"], f"instances[{index}].a")
        instance = build_fixed_instance(N, a)
        expected_order = raw_instance.get("r", raw_instance.get("order"))
        if expected_order is not None:
            expected_order = _json_integer(
                expected_order,
                f"instances[{index}].r",
            )
            if expected_order != instance.true_order:
                raise ValueError(
                    f"instances[{index}] expected r={expected_order}, but "
                    f"computed r={instance.true_order} for N={N}, a={a}"
                )
        pair = (N, a)
        if pair in seen_pairs:
            raise ValueError("instances must not repeat an (N, a) pair")
        if instance.true_order in seen_orders:
            raise ValueError(
                "instances must contain at most one representative per order r"
            )
        seen_pairs.add(pair)
        seen_orders.add(instance.true_order)
        instances.append(instance)

    instances.sort(key=lambda item: item.true_order)
    max_order_bit_bound = max(register_size(item.N) for item in instances)
    all_smoothness_bounds = (*smoothness_bounds, fixed_smoothness_bound)
    if min(all_smoothness_bounds) < max_order_bit_bound:
        raise ValueError(
            "every smoothness bound S must satisfy S >= max ceil(log2(N)) "
            f"across instances ({max_order_bit_bound}) so that c=S/m >= 1"
        )

    return EkeraHeatmapConfig(
        description=str(payload.get("description", "")).strip(),
        fixed_frequency_bound=fixed_frequency_bound,
        fixed_smoothness_bound=fixed_smoothness_bound,
        smoothness_bounds=smoothness_bounds,
        frequency_bounds=frequency_bounds,
        instances=tuple(instances),
    )


def smoothness_multiplier_for_bound(
    smoothness_bound: int,
    order_bit_bound: int,
) -> float:
    if smoothness_bound < order_bit_bound:
        raise ValueError("smoothness_bound must satisfy S >= m")
    multiplier = smoothness_bound / order_bit_bound
    if math.floor(multiplier * order_bit_bound) < smoothness_bound:
        multiplier = math.nextafter(multiplier, math.inf)
    if math.floor(multiplier * order_bit_bound) != smoothness_bound:
        raise ValueError("could not represent the requested smoothness bound")
    return multiplier


def is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def logarithmic_cell_edges(values: list[int]) -> np.ndarray:
    if not values or any(value <= 0 for value in values):
        raise ValueError("logarithmic cell coordinates must be positive")
    transformed = np.log(np.asarray(values, dtype=float))
    if len(values) == 1:
        half_width = 0.5 * math.log(2.0)
        transformed_edges = np.asarray(
            [transformed[0] - half_width, transformed[0] + half_width]
        )
    else:
        interior = 0.5 * (transformed[:-1] + transformed[1:])
        transformed_edges = np.concatenate(
            (
                [2.0 * transformed[0] - interior[0]],
                interior,
                [2.0 * transformed[-1] - interior[-1]],
            )
        )
    return np.exp(transformed_edges)


def sample_phase_bits(
    instance: OrderRecoveryInstance,
    algorithm: str,
    num_phase_bits: int,
    num_work_qubits: int,
    rng: np.random.Generator,
    error_config,
    standard_backend: str,
    padding_phase_radians: float,
) -> tuple[int, ...]:
    common_kwargs = {
        "N": instance.N,
        "a": instance.a,
        "rng": rng,
        "postprocess_mode": "one_shot",
        "error_config": error_config,
        "num_work_qubits": num_work_qubits,
        "padding_phase_radians": padding_phase_radians,
        "work_unitary_extension": MODULAR_BLOCKS_WORK_UNITARY_EXTENSION,
    }
    if algorithm == KITAEV_ALGORITHM:
        result = kitaev_order_attempt(
            num_phase_bits=num_phase_bits,
            **common_kwargs,
        )
    elif algorithm == STANDARD_ALGORITHM:
        result = standard_order_attempt(
            num_control_qubits=num_phase_bits,
            standard_backend=standard_backend,
            **common_kwargs,
        )
    else:
        raise ValueError("unknown algorithm")
    return tuple(int(bit) for bit in result["bits"])


def sample_matched_d0_d1_bits(
    config: EkeraHeatmapConfig,
    algorithm: str,
    error_model: str,
    error_probability: float,
    trials_per_instance: int,
    master_rng: np.random.Generator,
    standard_backend: str,
    fixed_num_phase_bits: int | None,
    depolarizing_region,
    depolarizing_paulis,
    depolarizing_work_qubits: str,
    padding_phase_radians: float,
) -> list[InstanceQuantumSamples]:
    if trials_per_instance < 1:
        raise ValueError("trials_per_instance must be >= 1")
    max_seed = np.iinfo(np.uint64).max
    samples = []
    for instance in config.instances:
        order_bit_bound = register_size(instance.N)
        num_phase_bits = (
            2 * order_bit_bound + 1
            if fixed_num_phase_bits is None
            else fixed_num_phase_bits
        )
        allowed_phase_bits = depolarizing_region_phase_bits(
            num_phase_bits=num_phase_bits,
            true_order=instance.true_order,
            depolarizing_region=depolarizing_region,
        )
        num_noisy_work_qubits = (
            order_bit_bound
            if depolarizing_work_qubits == DEPOLARIZING_WORK_QUBITS_ORIGINAL
            else None
        )
        error_config = error_config_for_model(
            error_model=error_model,
            error_probability=error_probability,
            allowed_phase_bits=allowed_phase_bits,
            depolarizing_paulis=depolarizing_paulis,
            num_noisy_work_qubits=num_noisy_work_qubits,
        )
        trial_seeds = tuple(
            int(master_rng.integers(0, max_seed, dtype=np.uint64))
            for _ in range(trials_per_instance)
        )
        bits_by_d = {}
        for extra_work_qubits in (0, 1):
            bits_by_d[extra_work_qubits] = tuple(
                sample_phase_bits(
                    instance=instance,
                    algorithm=algorithm,
                    num_phase_bits=num_phase_bits,
                    num_work_qubits=order_bit_bound + extra_work_qubits,
                    rng=np.random.default_rng(seed),
                    error_config=error_config,
                    standard_backend=standard_backend,
                    padding_phase_radians=padding_phase_radians,
                )
                for seed in trial_seeds
            )
        samples.append(
            InstanceQuantumSamples(
                instance=instance,
                order_bit_bound=order_bit_bound,
                num_phase_bits=num_phase_bits,
                d0_bits=bits_by_d[0],
                d1_bits=bits_by_d[1],
            )
        )
    return samples


def _ekera_outcomes(
    bit_samples: tuple[tuple[int, ...], ...],
    instance: OrderRecoveryInstance,
    frequency_bound: int,
    smoothness_bound: int,
    order_bit_bound: int,
) -> tuple[bool, ...]:
    smoothness_multiplier = smoothness_multiplier_for_bound(
        smoothness_bound,
        order_bit_bound,
    )
    ekera_config = validate_ekera_postprocessing_config(
        EkeraPostprocessingConfig(
            frequency_search_bound=frequency_bound,
            smoothness_multiplier=smoothness_multiplier,
            order_bit_bound=order_bit_bound,
        )
    )
    return tuple(
        recover_order_with_mode(
            list(bits),
            instance.a,
            instance.N,
            postprocess_mode="ekera",
            ekera_config=ekera_config,
        )
        == instance.true_order
        for bits in bit_samples
    )


def evaluate_ekera_heatmap_cells(
    config: EkeraHeatmapConfig,
    quantum_samples: list[InstanceQuantumSamples],
) -> list[EkeraHeatmapCell]:
    cells = []
    for sample in quantum_samples:
        outcome_cache = {}

        def outcomes(extra_work_qubits: int, B: int, S: int) -> tuple[bool, ...]:
            key = (extra_work_qubits, B, S)
            if key not in outcome_cache:
                bit_samples = sample.d0_bits if extra_work_qubits == 0 else sample.d1_bits
                outcome_cache[key] = _ekera_outcomes(
                    bit_samples=bit_samples,
                    instance=sample.instance,
                    frequency_bound=B,
                    smoothness_bound=S,
                    order_bit_bound=sample.order_bit_bound,
                )
            return outcome_cache[key]

        sweep_specs = [
            (
                SMOOTHNESS_SWEEP,
                smoothness_bound,
                config.fixed_frequency_bound,
                smoothness_bound,
            )
            for smoothness_bound in config.smoothness_bounds
        ]
        sweep_specs.extend(
            (
                FREQUENCY_SWEEP,
                frequency_bound,
                frequency_bound,
                config.fixed_smoothness_bound,
            )
            for frequency_bound in config.frequency_bounds
        )
        for sweep, axis_value, frequency_bound, smoothness_bound in sweep_specs:
            d0_outcomes = outcomes(0, frequency_bound, smoothness_bound)
            d1_outcomes = outcomes(1, frequency_bound, smoothness_bound)
            differences = tuple(
                int(d1) - int(d0)
                for d0, d1 in zip(d0_outcomes, d1_outcomes)
            )
            cells.append(
                EkeraHeatmapCell(
                    sweep=sweep,
                    axis_value=axis_value,
                    instance=sample.instance,
                    order_bit_bound=sample.order_bit_bound,
                    num_phase_bits=sample.num_phase_bits,
                    frequency_bound=frequency_bound,
                    smoothness_bound=smoothness_bound,
                    smoothness_multiplier=smoothness_multiplier_for_bound(
                        smoothness_bound,
                        sample.order_bit_bound,
                    ),
                    d0_successes=sum(d0_outcomes),
                    d1_successes=sum(d1_outcomes),
                    trials=sample.trials,
                    paired_difference_sum_squares=sum(
                        difference * difference for difference in differences
                    ),
                )
            )
    return cells


def heatmap_color_limit(
    cells: list[EkeraHeatmapCell],
    requested_limit: float | None,
) -> float:
    if requested_limit is not None:
        if not math.isfinite(requested_limit) or requested_limit <= 0.0:
            raise ValueError("color-limit must be finite and > 0")
        return requested_limit
    maximum = max(abs(cell.probability_difference) for cell in cells)
    if maximum > 0.0:
        return maximum
    return 1.0 / max(cell.trials for cell in cells)


def plot_heatmap(
    config: EkeraHeatmapConfig,
    cells: list[EkeraHeatmapCell],
    sweep: str,
    algorithm: str,
    error_model: str,
    error_probability: float,
    trials_per_instance: int,
    depolarizing_region,
    depolarizing_paulis,
    depolarizing_work_qubits: str,
    padding_phase_radians: float,
    fixed_num_phase_bits: int | None,
    log_r: bool,
    color_limit: float,
    show_uncertain_markers: bool,
    output_path: Path,
) -> None:
    selected = [cell for cell in cells if cell.sweep == sweep]
    axis_values = (
        config.smoothness_bounds
        if sweep == SMOOTHNESS_SWEEP
        else config.frequency_bounds
    )
    instances = config.instances
    lookup = {
        (cell.instance.true_order, cell.axis_value): cell for cell in selected
    }
    matrix = np.asarray(
        [
            [
                lookup[(instance.true_order, axis_value)].probability_difference
                for axis_value in axis_values
            ]
            for instance in instances
        ],
        dtype=float,
    ).T

    figure_width = max(7.8, 4.2 + 0.72 * len(instances))
    figure_height = max(5.2, 3.7 + 0.42 * len(axis_values))
    fig, ax = plt.subplots(figsize=(figure_width, figure_height))
    color_norm = TwoSlopeNorm(
        vmin=-color_limit,
        vcenter=0.0,
        vmax=color_limit,
    )
    if log_r:
        order_values = [instance.true_order for instance in instances]
        x_edges = logarithmic_cell_edges(order_values)
        y_edges = np.arange(len(axis_values) + 1, dtype=float) - 0.5
        image = ax.pcolormesh(
            x_edges,
            y_edges,
            matrix,
            cmap="RdBu_r",
            norm=color_norm,
            shading="flat",
            edgecolors="white",
            linewidth=0.8,
        )
        ax.set_xscale("log")
        ax.set_xlim(x_edges[0], x_edges[-1])
    else:
        image = ax.imshow(
            matrix,
            cmap="RdBu_r",
            norm=color_norm,
            aspect="equal",
            interpolation="nearest",
            origin="lower",
        )
    colorbar = fig.colorbar(image, ax=ax, pad=0.02)
    colorbar.set_label("P(recover r | D=1) - P(recover r | D=0)")

    x_tick_positions = (
        [instance.true_order for instance in instances]
        if log_r
        else np.arange(len(instances))
    )
    ax.set_xticks(x_tick_positions)
    x_labels = [
        f"{instance.true_order}\n(2^k)"
        if is_power_of_two(instance.true_order)
        else str(instance.true_order)
        for instance in instances
    ]
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("True order r")
    ax.set_yticks(np.arange(len(axis_values)))
    ax.set_yticklabels([str(value) for value in axis_values])
    if sweep == SMOOTHNESS_SWEEP:
        ax.set_ylabel("Effective smoothness bound S = c m")
        fixed_parameter = f"fixed B = {config.fixed_frequency_bound}"
    else:
        ax.set_ylabel("Frequency-search bound B")
        fixed_parameter = (
            f"fixed S = c m = {config.fixed_smoothness_bound}"
        )
    ax.set_title(
        "Ekera D=1 versus D=0 Exact-Order Recovery\n"
        f"{algorithm_display_label(algorithm)}, {fixed_parameter}, "
        f"p = {error_probability:g}"
    )

    if not log_r:
        ax.set_xticks(np.arange(-0.5, len(instances), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(axis_values), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.8, alpha=0.75)
        ax.tick_params(which="minor", bottom=False, left=False)

    if show_uncertain_markers:
        for column_index, instance in enumerate(instances):
            for row_index, axis_value in enumerate(axis_values):
                cell = lookup[(instance.true_order, axis_value)]
                if not cell.difference_resolved_95:
                    ax.scatter(
                        instance.true_order if log_r else column_index,
                        row_index,
                        marker="x",
                        s=22,
                        linewidths=0.8,
                        color="#222222",
                    )

    footer_rows = [
        " | ".join(
            [
                error_model_display_label(error_model),
                f"Pauli = {depolarizing_pauli_display_label(depolarizing_paulis)}",
                f"region = {depolarizing_region_display_label(depolarizing_region)}",
                depolarizing_work_qubits_display_label(depolarizing_work_qubits),
            ]
        ),
        " | ".join(
            [
                f"trials per (N,a,D) = {trials_per_instance}",
                f"S-grid size = {len(config.smoothness_bounds)}",
                f"B-grid size = {len(config.frequency_bounds)}",
                f"r scale = {'logarithmic' if log_r else 'equal-row'}",
                "D=0 and D=1 use matched trial seeds",
            ]
        ),
        " | ".join(
            [
                "L = ceil(log2 N) per instance",
                (
                    "t = 2L+1 per instance"
                    if fixed_num_phase_bits is None
                    else f"fixed t = {fixed_num_phase_bits}"
                ),
                "D in {0,1}",
                "modular-block extension",
                f"padding phase = {padding_phase_radians:.6g} rad",
                "x = paired 95% CI includes zero"
                if show_uncertain_markers
                else "uncertainty markers hidden",
            ]
        ),
    ]
    footer_lines = wrap_plot_description_rows(footer_rows)
    footer = "\n".join(footer_lines)
    footer_height = min(0.28, 0.035 + 0.023 * len(footer_lines))
    fig.text(0.5, 0.012, footer, ha="center", va="bottom", fontsize=8.2)
    fig.tight_layout(rect=(0, footer_height, 1, 1))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def write_data_summary(
    output_path: Path,
    config_path: Path,
    config: EkeraHeatmapConfig,
    cells: list[EkeraHeatmapCell],
    algorithm: str,
    error_model: str,
    error_probability: float,
    trials_per_instance: int,
    depolarizing_region,
    depolarizing_paulis,
    depolarizing_work_qubits: str,
    padding_phase_radians: float,
    fixed_num_phase_bits: int | None,
    log_r: bool,
    seed: int | None,
    color_limit: float,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "Ekera D=1 versus D=0 Order-Recovery Heatmap Summary",
        f"Configuration file = {config_path}",
        f"Description = {config.description or '(none)'}",
        f"Algorithm = {algorithm_display_label(algorithm)}",
        f"Error model = {error_model_display_label(error_model)}",
        f"Error probability p = {error_probability:.12g}",
        f"Depolarizing Pauli selection = {depolarizing_pauli_display_label(depolarizing_paulis)}",
        f"Controlled-U depolarizing region = {depolarizing_region_display_label(depolarizing_region)}",
        f"Noisy work qubits = {depolarizing_work_qubits_display_label(depolarizing_work_qubits)}",
        f"Padding phase = {padding_phase_radians:.12g} radians",
        f"Order-axis scale = {'logarithmic' if log_r else 'equal-row'}",
        "Work-unitary extension = modular blocks for both D=0 and D=1",
        "Per-instance base work-register size m = L = ceil(log2(N))",
        (
            "Phase-estimation bits t = 2m+1 per instance"
            if fixed_num_phase_bits is None
            else f"Phase-estimation bits t = {fixed_num_phase_bits} for every instance"
        ),
        f"Trials per (N,a,D) = {trials_per_instance}",
        f"Fixed B for S sweep = {config.fixed_frequency_bound}",
        f"Fixed S=cm for B sweep = {config.fixed_smoothness_bound}",
        "S values = " + ", ".join(str(value) for value in config.smoothness_bounds),
        "B values = " + ", ".join(str(value) for value in config.frequency_bounds),
        f"Shared absolute color limit = {color_limit:.12g}",
        "D=0 and D=1 replay the same per-trial RNG seeds.",
        "Every B and S configuration is evaluated from the same stored measured bits.",
        "A resolved cell has a paired 95% confidence interval excluding zero.",
        f"Seed = {'random' if seed is None else seed}",
        "",
        "sweep | axis_value | N | a | r | power_of_two_r | m | t | B | S_cm | derived_c | D0_successes | D1_successes | trials | P_D0 | P_D1 | delta_D1_minus_D0 | paired_standard_error | ci95_low | ci95_high | resolved_95",
    ]
    for cell in sorted(
        cells,
        key=lambda item: (
            item.sweep,
            item.instance.true_order,
            item.axis_value,
        ),
    ):
        ci_low, ci_high = cell.confidence_interval_95
        lines.append(
            f"{cell.sweep} | {cell.axis_value} | "
            f"{cell.instance.N} | {cell.instance.a} | {cell.instance.true_order} | "
            f"{str(is_power_of_two(cell.instance.true_order)).lower()} | "
            f"{cell.order_bit_bound} | {cell.num_phase_bits} | "
            f"{cell.frequency_bound} | {cell.smoothness_bound} | "
            f"{cell.smoothness_multiplier:.12g} | "
            f"{cell.d0_successes} | {cell.d1_successes} | {cell.trials} | "
            f"{cell.d0_probability:.8f} | {cell.d1_probability:.8f} | "
            f"{cell.probability_difference:.8f} | "
            f"{cell.paired_standard_error:.8f} | "
            f"{ci_low:.8f} | {ci_high:.8f} | "
            f"{str(cell.difference_resolved_95).lower()}"
        )
    output_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def output_filename_stem(
    config_path: Path,
    algorithm: str,
    error_model: str,
    error_probability: float,
    depolarizing_region,
    depolarizing_paulis,
    depolarizing_work_qubits: str,
    padding_phase_radians: float,
    fixed_num_phase_bits: int | None,
    log_r: bool,
) -> str:
    bits_segment = "_t_by_N" if fixed_num_phase_bits is None else f"_t{fixed_num_phase_bits}"
    return (
        f"{algorithm}_instances_{safe_filename_token(config_path.stem)}_"
        f"{error_model_filename_label(error_model)}"
        f"{depolarizing_pauli_filename_segment(depolarizing_paulis)}"
        f"_p_{probability_token(error_probability)}"
        f"{depolarizing_region_filename_segment(depolarizing_region)}"
        f"{depolarizing_work_qubits_filename_segment(depolarizing_work_qubits)}"
        f"{padding_phase_filename_segment(padding_phase_radians)}"
        f"{bits_segment}"
        f"{'_log_r' if log_r else ''}"
    )


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plot Ekera exact-order recovery differences between modular-block "
            "work registers with D=1 and D=0 over S=cm and B grids."
        )
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--algorithm",
        choices=ALGORITHM_CHOICES,
        default=KITAEV_ALGORITHM,
    )
    parser.add_argument(
        "--error-model",
        choices=ERROR_MODEL_CHOICES,
        default=PER_QUBIT_DEPOLARIZING_MODEL,
    )
    parser.add_argument("--p", type=float, default=DEFAULT_ERROR_PROBABILITY)
    parser.add_argument(
        "--trials-per-instance",
        type=int,
        default=DEFAULT_TRIALS_PER_INSTANCE,
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=None,
        help="Fixed t for all instances (default: t=2*ceil(log2(N))+1 per instance)",
    )
    parser.add_argument(
        "--depolarizing-pauli",
        "--depolarising-pauli",
        choices=(RANDOM_PAULI_TOKEN, *CONTROLLED_UNITARY_DEPOLARIZING_PAULI_CHOICES),
        default=RANDOM_PAULI_TOKEN,
    )
    add_depolarizing_region_argument(parser)
    parser.add_argument(
        "--depolarizing-work-qubits",
        "--depolarising-work-qubits",
        choices=DEPOLARIZING_WORK_QUBIT_CHOICES,
        default=DEPOLARIZING_WORK_QUBITS_ALL,
    )
    parser.add_argument("--padding-phase", type=float, default=0.0)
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
    parser.add_argument(
        "--color-limit",
        type=float,
        default=None,
        help="Symmetric absolute color limit shared by both heatmaps",
    )
    parser.add_argument("--hide-uncertain-markers", action="store_true")
    parser.add_argument(
        "--log-r",
        action="store_true",
        help="Place true-order columns at their values on a logarithmic x-axis",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--smoothness-output", type=Path, default=None)
    parser.add_argument("--frequency-output", type=Path, default=None)
    parser.add_argument("--summary-output", type=Path, default=None)
    return parser


def main() -> None:
    start_time = time.perf_counter()
    parser = build_argument_parser()
    args = parser.parse_args()

    try:
        config = load_heatmap_config(args.config)
        algorithm = args.algorithm
        error_model = normalize_error_model(args.error_model)
        [error_probability] = validate_error_probabilities([args.p])
        if args.trials_per_instance < 1:
            raise ValueError("trials-per-instance must be >= 1")
        if args.bits is not None and args.bits < 1:
            raise ValueError("bits must be >= 1")
        depolarizing_paulis = normalize_depolarizing_pauli_arg(
            args.depolarizing_pauli
        )
        depolarizing_work_qubits = normalize_depolarizing_work_qubits(
            args.depolarizing_work_qubits
        )
        padding_phase_radians = normalize_padding_phase_radians(
            args.padding_phase
        )
        validate_depolarizing_standard_backend(
            [algorithm],
            args.standard_backend,
        )
        for instance in config.instances:
            order_bit_bound = register_size(instance.N)
            num_phase_bits = (
                2 * order_bit_bound + 1
                if args.bits is None
                else args.bits
            )
            validate_statevector_budget(
                algorithms=[algorithm],
                standard_backend=args.standard_backend,
                num_phase_bits=num_phase_bits,
                max_N=instance.N,
                max_statevector_amplitudes=args.max_statevector_amplitudes,
                num_work_qubits=order_bit_bound + 1,
            )
        if args.color_limit is not None:
            heatmap_color_limit([], args.color_limit)
    except ValueError as exc:
        parser.error(str(exc))

    quantum_samples = sample_matched_d0_d1_bits(
        config=config,
        algorithm=algorithm,
        error_model=error_model,
        error_probability=error_probability,
        trials_per_instance=args.trials_per_instance,
        master_rng=np.random.default_rng(args.seed),
        standard_backend=args.standard_backend,
        fixed_num_phase_bits=args.bits,
        depolarizing_region=args.depolarizing_region,
        depolarizing_paulis=depolarizing_paulis,
        depolarizing_work_qubits=depolarizing_work_qubits,
        padding_phase_radians=padding_phase_radians,
    )
    cells = evaluate_ekera_heatmap_cells(config, quantum_samples)
    color_limit = heatmap_color_limit(cells, args.color_limit)

    common_stem = output_filename_stem(
        config_path=args.config,
        algorithm=algorithm,
        error_model=error_model,
        error_probability=error_probability,
        depolarizing_region=args.depolarizing_region,
        depolarizing_paulis=depolarizing_paulis,
        depolarizing_work_qubits=depolarizing_work_qubits,
        padding_phase_radians=padding_phase_radians,
        fixed_num_phase_bits=args.bits,
        log_r=args.log_r,
    )
    smoothness_output = args.smoothness_output or (
        DEFAULT_FIGURE_DIR
        / (
            "dp_ekera_D1_minus_D0_cm_vs_order_"
            f"{common_stem}_B{config.fixed_frequency_bound}.png"
        )
    )
    frequency_output = args.frequency_output or (
        DEFAULT_FIGURE_DIR
        / (
            "dp_ekera_D1_minus_D0_B_vs_order_"
            f"{common_stem}_S{config.fixed_smoothness_bound}.png"
        )
    )
    summary_output = args.summary_output or (
        DEFAULT_DATA_DIR
        / f"dp_ekera_D1_minus_D0_heatmaps_summary_{common_stem}.txt"
    )

    common_plot_kwargs = {
        "config": config,
        "cells": cells,
        "algorithm": algorithm,
        "error_model": error_model,
        "error_probability": error_probability,
        "trials_per_instance": args.trials_per_instance,
        "depolarizing_region": args.depolarizing_region,
        "depolarizing_paulis": depolarizing_paulis,
        "depolarizing_work_qubits": depolarizing_work_qubits,
        "padding_phase_radians": padding_phase_radians,
        "fixed_num_phase_bits": args.bits,
        "log_r": args.log_r,
        "color_limit": color_limit,
        "show_uncertain_markers": not args.hide_uncertain_markers,
    }
    plot_heatmap(
        sweep=SMOOTHNESS_SWEEP,
        output_path=smoothness_output,
        **common_plot_kwargs,
    )
    plot_heatmap(
        sweep=FREQUENCY_SWEEP,
        output_path=frequency_output,
        **common_plot_kwargs,
    )
    write_data_summary(
        output_path=summary_output,
        config_path=args.config,
        config=config,
        cells=cells,
        algorithm=algorithm,
        error_model=error_model,
        error_probability=error_probability,
        trials_per_instance=args.trials_per_instance,
        depolarizing_region=args.depolarizing_region,
        depolarizing_paulis=depolarizing_paulis,
        depolarizing_work_qubits=depolarizing_work_qubits,
        padding_phase_radians=padding_phase_radians,
        fixed_num_phase_bits=args.bits,
        log_r=args.log_r,
        seed=args.seed,
        color_limit=color_limit,
    )

    print(f"Saved S=cm heatmap to: {smoothness_output}")
    print(f"Saved B heatmap to: {frequency_output}")
    print(f"Saved data summary to: {summary_output}")
    print(
        f"Algorithm = {algorithm_display_label(algorithm)}; "
        f"instances = {len(config.instances)}; "
        f"trials per (N,a,D) = {args.trials_per_instance}"
    )
    print(
        f"S grid = {len(config.smoothness_bounds)} values at "
        f"B={config.fixed_frequency_bound}; B grid = "
        f"{len(config.frequency_bounds)} values at "
        f"S={config.fixed_smoothness_bound}"
    )
    print(f"Elapsed time: {time.perf_counter() - start_time:.2f} s")


if __name__ == "__main__":
    main()
