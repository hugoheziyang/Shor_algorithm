from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import textwrap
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
    build_probability_values,
    depolarizing_region_display_label,
    depolarizing_region_filename_segment,
    depolarizing_region_phase_bits,
    error_config_for_model,
    error_model_display_label,
    error_model_filename_label,
    normalize_error_model,
)
from graphs.depolarizing_error.plot_order_recovery_success_vs_order import (
    OrderRecoveryInstance,
    normalize_algorithms,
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
    normalize_controlled_unitary_depolarizing_paulis,
)
from shor_common.classical_post import (
    EkeraPostprocessingConfig,
    validate_ekera_postprocessing_config,
)
from shor_common.modular_unitaries import IDENTITY_WORK_UNITARY_EXTENSION
from shor_common.shor_utils import VALID_POSTPROCESS_MODES, default_num_phase_bits
from shor_one_qubit.shor import shor_order_finding_attempt as kitaev_order_attempt
from shor_standard.backends import (
    STANDARD_BACKEND_CHOICES,
    STATEVECTOR_STANDARD_BACKEND,
)
from shor_standard.shor import shor_order_finding_attempt as standard_order_attempt


DEFAULT_MIN_ERROR_PROBABILITY = 0.0
DEFAULT_MAX_ERROR_PROBABILITY = 0.1
DEFAULT_NUM_PROBABILITY_POINTS = 11
DEFAULT_TRIALS = 1000
DEFAULT_RANDOM_PADDING_PHASE_SAMPLES = 10
RANDOM_PADDING_PHASE_TOKEN = "random"
DEPOLARIZING_WORK_QUBITS_ALL = "all"
DEPOLARIZING_WORK_QUBITS_ORIGINAL = "original"
DEPOLARIZING_WORK_QUBIT_CHOICES = (
    DEPOLARIZING_WORK_QUBITS_ALL,
    DEPOLARIZING_WORK_QUBITS_ORIGINAL,
)
PAULI_LINE_STYLES = {
    RANDOM_PAULI_TOKEN: "-.",
    "X": "-",
    "Y": "--",
    "Z": ":",
}
PADDING_PHASE_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "<", ">", "*")
EXTRA_WORK_QUBIT_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "<", ">", "*")
POSTPROCESS_MARKERS = {
    "one_shot": "o",
    "rescue": "s",
    "ekera": "^",
}
PADDING_PHASE_FILL_STYLES = ("full", "none", "left", "right", "bottom", "top")
PLOT_DESCRIPTION_WRAP_CHARS = 100
ALGORITHM_COLORS = {
    KITAEV_ALGORITHM: "#1F6F78",
    STANDARD_ALGORITHM: "#A23B2A",
}
EXTRA_WORK_QUBIT_COLORS = (
    "#1F6F78",
    "#A23B2A",
    "#6A4C93",
    "#C27A1A",
    "#2F855A",
    "#3973AC",
    "#B24C83",
    "#555555",
)


@dataclass(frozen=True)
class OrderRecoveryProbabilityPoint:
    algorithm: str
    error_probability: float
    successful_trials: int
    trials: int
    postprocess_mode: str = "one_shot"
    depolarizing_paulis: tuple[str, ...] | None = None
    padding_phase_radians: float | str = 0.0
    sampled_padding_phases_radians: tuple[float, ...] = ()
    phase_success_probabilities: tuple[float, ...] = ()
    num_work_qubits: int | None = None
    extra_work_qubits: int | None = None

    @property
    def success_probability(self) -> float:
        if self.phase_success_probabilities:
            return float(np.mean(self.phase_success_probabilities))
        return self.successful_trials / self.trials

    @property
    def standard_error(self) -> float:
        if len(self.phase_success_probabilities) > 1:
            return float(
                np.std(self.phase_success_probabilities, ddof=1)
                / math.sqrt(len(self.phase_success_probabilities))
            )
        probability = self.success_probability
        return math.sqrt(probability * (1.0 - probability) / self.trials)

    @property
    def padding_phase_sample_count(self) -> int:
        return max(1, len(self.sampled_padding_phases_radians))


def normalize_postprocess_modes(
    modes: list[str] | tuple[str, ...] | None,
) -> list[str]:
    if modes is None:
        return ["one_shot"]
    if not modes:
        raise ValueError("at least one postprocessing mode is required")

    normalized = []
    for mode in modes:
        if mode not in VALID_POSTPROCESS_MODES:
            choices = ", ".join(VALID_POSTPROCESS_MODES)
            raise ValueError(f"postprocess mode must be one of: {choices}")
        if mode in normalized:
            raise ValueError("postprocess modes must be distinct")
        normalized.append(mode)
    return normalized


def clone_random_generator(
    rng: np.random.Generator,
) -> np.random.Generator:
    """Clone a NumPy generator without advancing the source stream."""
    cloned_rng = np.random.default_rng()
    cloned_rng.bit_generator.state = copy.deepcopy(rng.bit_generator.state)
    return cloned_rng


def postprocess_display_label(mode: str) -> str:
    labels = {
        "one_shot": "one-shot CF",
        "rescue": "legacy rescue",
        "ekera": "Ekera CF",
    }
    return labels[mode]


def postprocess_filename_segment(modes: list[str] | tuple[str, ...] | None) -> str:
    normalized = normalize_postprocess_modes(modes)
    if normalized == ["one_shot"]:
        return ""
    return "_post_" + "_".join(normalized)


def ekera_config_filename_segment(
    modes: list[str] | tuple[str, ...] | None,
    ekera_config: EkeraPostprocessingConfig | None,
) -> str:
    normalized_modes = normalize_postprocess_modes(modes)
    if "ekera" not in normalized_modes:
        return ""
    normalized_config = validate_ekera_postprocessing_config(ekera_config)
    return (
        f"_B{normalized_config.frequency_search_bound}"
        f"_c{normalized_config.smoothness_multiplier:g}"
    )


def normalize_depolarizing_pauli_selections(
    raw_paulis: list[str] | None,
) -> list[tuple[str, ...] | None]:
    if raw_paulis is None:
        raw_paulis = [RANDOM_PAULI_TOKEN]
    if not raw_paulis:
        raise ValueError("at least one depolarizing Pauli selection is required")

    selections = []
    for raw_pauli in raw_paulis:
        selection = normalize_depolarizing_pauli_arg(raw_pauli)
        if selection in selections:
            raise ValueError("depolarizing Pauli selections must be distinct")
        selections.append(selection)
    return selections


def normalize_extra_work_qubit_selections(
    raw_values: int | list[int] | tuple[int, ...] | None,
) -> list[int | None]:
    if raw_values is None:
        return [None]
    if isinstance(raw_values, (int, np.integer)):
        values = [int(raw_values)]
    else:
        values = [int(value) for value in raw_values]
    if not values:
        raise ValueError("at least one extra-work-qubits value is required")
    if any(value < 0 for value in values):
        raise ValueError("extra-work-qubits values must be >= 0")
    if len(set(values)) != len(values):
        raise ValueError("extra-work-qubits values must be distinct")
    return values


def normalize_depolarizing_work_qubits(value: str) -> str:
    if value not in DEPOLARIZING_WORK_QUBIT_CHOICES:
        choices = ", ".join(DEPOLARIZING_WORK_QUBIT_CHOICES)
        raise ValueError(f"depolarizing-work-qubits must be one of: {choices}")
    return value


def depolarizing_work_qubits_display_label(value: str) -> str:
    value = normalize_depolarizing_work_qubits(value)
    if value == DEPOLARIZING_WORK_QUBITS_ORIGINAL:
        return "original L = ceil(log2 N) qubits only"
    return "all simulated work qubits"


def depolarizing_work_qubits_filename_segment(value: str) -> str:
    value = normalize_depolarizing_work_qubits(value)
    if value == DEPOLARIZING_WORK_QUBITS_ORIGINAL:
        return "_noiseq_original"
    return ""


def order_recovery_curve_color(
    algorithm: str,
    num_algorithms: int,
    extra_work_qubit_index: int,
    num_extra_work_qubit_selections: int,
) -> str:
    if num_algorithms == 1 and num_extra_work_qubit_selections > 1:
        return EXTRA_WORK_QUBIT_COLORS[
            extra_work_qubit_index % len(EXTRA_WORK_QUBIT_COLORS)
        ]
    return ALGORITHM_COLORS[algorithm]


def wrap_plot_description_rows(
    rows: list[str],
    width: int = PLOT_DESCRIPTION_WRAP_CHARS,
) -> list[str]:
    wrapped_rows = []
    for row in rows:
        wrapped_rows.extend(
            textwrap.wrap(
                row,
                width=width,
                break_long_words=False,
                break_on_hyphens=False,
            )
            or [""]
        )
    return wrapped_rows


def normalize_depolarizing_pauli_specs(
    pauli_specs: list[ControlledUnitaryDepolarizingPauliSpec] | None,
) -> list[tuple[str, ...] | None]:
    if pauli_specs is None:
        return [None]
    if not pauli_specs:
        raise ValueError("at least one depolarizing Pauli selection is required")

    selections = []
    for pauli_spec in pauli_specs:
        selection = normalize_controlled_unitary_depolarizing_paulis(pauli_spec)
        if selection in selections:
            raise ValueError("depolarizing Pauli selections must be distinct")
        selections.append(selection)
    return selections


def depolarizing_pauli_selection_token(
    depolarizing_paulis: ControlledUnitaryDepolarizingPauliSpec,
) -> str:
    selection = normalize_controlled_unitary_depolarizing_paulis(
        depolarizing_paulis
    )
    if selection is None:
        return RANDOM_PAULI_TOKEN
    return "_".join(selection)


def depolarizing_pauli_selections_display_label(
    pauli_selections: list[ControlledUnitaryDepolarizingPauliSpec],
) -> str:
    return ", ".join(
        depolarizing_pauli_display_label(selection)
        for selection in pauli_selections
    )


def depolarizing_pauli_selections_filename_segment(
    pauli_selections: list[ControlledUnitaryDepolarizingPauliSpec],
) -> str:
    normalized = normalize_depolarizing_pauli_specs(pauli_selections)
    if len(normalized) == 1:
        return depolarizing_pauli_filename_segment(normalized[0])
    return "_paulis_" + "_".join(
        depolarizing_pauli_selection_token(selection)
        for selection in normalized
    )


def normalize_padding_phase_selections(
    padding_phase_radians: (
        float | str | list[float | str] | tuple[float | str, ...] | None
    ),
) -> list[float | str]:
    if padding_phase_radians is None:
        raw_phases = [0.0]
    elif isinstance(padding_phase_radians, (int, float, np.floating, str)):
        raw_phases = [padding_phase_radians]
    else:
        raw_phases = list(padding_phase_radians)
    if not raw_phases:
        raise ValueError("at least one padding phase is required")

    phases: list[float | str] = []
    for raw_phase in raw_phases:
        if isinstance(raw_phase, str) and raw_phase.lower() == RANDOM_PADDING_PHASE_TOKEN:
            phase: float | str = RANDOM_PADDING_PHASE_TOKEN
        else:
            try:
                phase = normalize_padding_phase_radians(float(raw_phase))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "padding phases must be numeric radians or 'random'"
                ) from exc
        duplicate = any(
            phase == other
            if isinstance(phase, str) or isinstance(other, str)
            else np.isclose(phase, other, rtol=0.0, atol=1e-12)
            for other in phases
        )
        if duplicate:
            raise ValueError(
                "padding phases must be distinct after normalization modulo 2 pi"
            )
        phases.append(phase)
    if RANDOM_PADDING_PHASE_TOKEN in phases and not any(
        not isinstance(phase, str)
        and np.isclose(phase, 0.0, rtol=0.0, atol=1e-12)
        for phase in phases
    ):
        phases.insert(0, 0.0)
    return phases


def padding_phase_curve_label(padding_phase_radians: float | str) -> str:
    if padding_phase_radians == RANDOM_PADDING_PHASE_TOKEN:
        return "random theta average"
    phase = normalize_padding_phase_radians(padding_phase_radians)
    return f"theta={phase:.6g} rad"


def padding_phase_selections_display_label(
    padding_phase_radians: (
        float | str | list[float | str] | tuple[float | str, ...] | None
    ),
) -> str:
    phases = normalize_padding_phase_selections(padding_phase_radians)
    return ", ".join(padding_phase_curve_label(phase) for phase in phases)


def padding_phase_selections_filename_segment(
    padding_phase_radians: (
        float | str | list[float | str] | tuple[float | str, ...] | None
    ),
) -> str:
    phases = normalize_padding_phase_selections(padding_phase_radians)
    if len(phases) == 1:
        return padding_phase_filename_segment(phases[0])
    tokens = [
        phase
        if isinstance(phase, str)
        else (
            format(phase, ".10g").replace("-", "m").replace(".", "p")
            + "rad"
        )
        for phase in phases
    ]
    return "_padthetas_" + "_".join(tokens)


def padding_phase_selections_equal(
    left: float | str,
    right: float | str,
) -> bool:
    if isinstance(left, str) or isinstance(right, str):
        return left == right
    return bool(np.isclose(left, right, rtol=0.0, atol=1e-12))


def padding_phase_summary_token(padding_phase_radians: float | str) -> str:
    if padding_phase_radians == RANDOM_PADDING_PHASE_TOKEN:
        return RANDOM_PADDING_PHASE_TOKEN
    return f"{padding_phase_radians:.12g}"


def padding_phase_sort_key(
    padding_phase_radians: float | str,
) -> tuple[int, float]:
    if padding_phase_radians == RANDOM_PADDING_PHASE_TOKEN:
        return (1, 0.0)
    return (0, float(padding_phase_radians))


def run_order_recovery_trial(
    instance: OrderRecoveryInstance,
    algorithm: str,
    num_phase_bits: int,
    rng: np.random.Generator,
    error_config,
    standard_backend: str,
    num_work_qubits: int | None,
    padding_phase_radians: float,
    work_unitary_extension: str = IDENTITY_WORK_UNITARY_EXTENSION,
    postprocess_mode: str = "one_shot",
    ekera_config: EkeraPostprocessingConfig | None = None,
) -> bool:
    postprocess_kwargs = {"postprocess_mode": postprocess_mode}
    if postprocess_mode == "ekera":
        postprocess_kwargs["ekera_config"] = ekera_config
    if algorithm == KITAEV_ALGORITHM:
        result = kitaev_order_attempt(
            N=instance.N,
            a=instance.a,
            num_phase_bits=num_phase_bits,
            rng=rng,
            error_config=error_config,
            num_work_qubits=num_work_qubits,
            padding_phase_radians=padding_phase_radians,
            work_unitary_extension=work_unitary_extension,
            **postprocess_kwargs,
        )
    elif algorithm == STANDARD_ALGORITHM:
        result = standard_order_attempt(
            N=instance.N,
            a=instance.a,
            num_control_qubits=num_phase_bits,
            rng=rng,
            error_config=error_config,
            standard_backend=standard_backend,
            num_work_qubits=num_work_qubits,
            padding_phase_radians=padding_phase_radians,
            work_unitary_extension=work_unitary_extension,
            **postprocess_kwargs,
        )
    else:
        raise ValueError("unknown algorithm")

    return result["order"] == instance.true_order


def estimate_order_recovery_probability(
    instance: OrderRecoveryInstance,
    algorithm: str,
    num_phase_bits: int,
    error_model: str,
    error_probability: float,
    trials: int,
    rng: np.random.Generator,
    standard_backend: str = STATEVECTOR_STANDARD_BACKEND,
    num_work_qubits: int | None = None,
    depolarizing_region=None,
    depolarizing_paulis: ControlledUnitaryDepolarizingPauliSpec = None,
    padding_phase_radians: float = 0.0,
    work_unitary_extension: str = IDENTITY_WORK_UNITARY_EXTENSION,
    extra_work_qubits: int | None = None,
    depolarizing_work_qubits: str = DEPOLARIZING_WORK_QUBITS_ALL,
    postprocess_mode: str = "one_shot",
    ekera_config: EkeraPostprocessingConfig | None = None,
) -> OrderRecoveryProbabilityPoint:
    if trials < 1:
        raise ValueError("trials must be >= 1")
    if num_phase_bits < 1:
        raise ValueError("num_phase_bits must be >= 1")

    error_model = normalize_error_model(error_model)
    [error_probability] = validate_error_probabilities([error_probability])
    padding_phase_radians = normalize_padding_phase_radians(
        padding_phase_radians
    )
    depolarizing_work_qubits = normalize_depolarizing_work_qubits(
        depolarizing_work_qubits
    )
    num_noisy_work_qubits = (
        effective_work_qubits_for_N(instance.N)
        if depolarizing_work_qubits == DEPOLARIZING_WORK_QUBITS_ORIGINAL
        else None
    )
    allowed_phase_bits = depolarizing_region_phase_bits(
        num_phase_bits=num_phase_bits,
        true_order=instance.true_order,
        depolarizing_region=depolarizing_region,
    )
    error_config = error_config_for_model(
        error_model=error_model,
        error_probability=error_probability,
        allowed_phase_bits=allowed_phase_bits,
        depolarizing_paulis=depolarizing_paulis,
        num_noisy_work_qubits=num_noisy_work_qubits,
    )
    depolarizing_paulis = normalize_controlled_unitary_depolarizing_paulis(
        depolarizing_paulis
    )

    successful_trials = sum(
        run_order_recovery_trial(
            instance=instance,
            algorithm=algorithm,
            num_phase_bits=num_phase_bits,
            rng=rng,
            error_config=error_config,
            standard_backend=standard_backend,
            num_work_qubits=num_work_qubits,
            padding_phase_radians=padding_phase_radians,
            work_unitary_extension=work_unitary_extension,
            postprocess_mode=postprocess_mode,
            ekera_config=ekera_config,
        )
        for _ in range(trials)
    )
    success_probability = successful_trials / trials
    return OrderRecoveryProbabilityPoint(
        algorithm=algorithm,
        postprocess_mode=postprocess_mode,
        error_probability=error_probability,
        successful_trials=successful_trials,
        trials=trials,
        depolarizing_paulis=depolarizing_paulis,
        padding_phase_radians=padding_phase_radians,
        sampled_padding_phases_radians=(padding_phase_radians,),
        phase_success_probabilities=(success_probability,),
        num_work_qubits=effective_work_qubits_for_N(
            instance.N,
            num_work_qubits,
        ),
        extra_work_qubits=extra_work_qubits,
    )


def estimate_random_padding_phase_average(
    instance: OrderRecoveryInstance,
    algorithm: str,
    num_phase_bits: int,
    error_model: str,
    error_probability: float,
    trials_per_phase: int,
    random_padding_phase_samples: int,
    rng: np.random.Generator,
    standard_backend: str = STATEVECTOR_STANDARD_BACKEND,
    num_work_qubits: int | None = None,
    depolarizing_region=None,
    depolarizing_paulis: ControlledUnitaryDepolarizingPauliSpec = None,
    work_unitary_extension: str = IDENTITY_WORK_UNITARY_EXTENSION,
    extra_work_qubits: int | None = None,
    depolarizing_work_qubits: str = DEPOLARIZING_WORK_QUBITS_ALL,
    postprocess_mode: str = "one_shot",
    ekera_config: EkeraPostprocessingConfig | None = None,
) -> OrderRecoveryProbabilityPoint:
    if random_padding_phase_samples < 1:
        raise ValueError("random_padding_phase_samples must be >= 1")

    max_seed = np.iinfo(np.uint64).max
    sampled_phases = tuple(
        float(rng.uniform(0.0, 2.0 * np.pi))
        for _ in range(random_padding_phase_samples)
    )
    sample_points = []
    for padding_phase in sampled_phases:
        sample_rng = np.random.default_rng(
            int(rng.integers(0, max_seed, dtype=np.uint64))
        )
        sample_points.append(
            estimate_order_recovery_probability(
                instance=instance,
                algorithm=algorithm,
                num_phase_bits=num_phase_bits,
                error_model=error_model,
                error_probability=error_probability,
                trials=trials_per_phase,
                rng=sample_rng,
                standard_backend=standard_backend,
                num_work_qubits=num_work_qubits,
                depolarizing_region=depolarizing_region,
                depolarizing_paulis=depolarizing_paulis,
                padding_phase_radians=padding_phase,
                work_unitary_extension=work_unitary_extension,
                extra_work_qubits=extra_work_qubits,
                depolarizing_work_qubits=depolarizing_work_qubits,
                postprocess_mode=postprocess_mode,
                ekera_config=ekera_config,
            )
        )

    return OrderRecoveryProbabilityPoint(
        algorithm=algorithm,
        postprocess_mode=postprocess_mode,
        error_probability=error_probability,
        successful_trials=sum(point.successful_trials for point in sample_points),
        trials=trials_per_phase * random_padding_phase_samples,
        depolarizing_paulis=normalize_controlled_unitary_depolarizing_paulis(
            depolarizing_paulis
        ),
        padding_phase_radians=RANDOM_PADDING_PHASE_TOKEN,
        sampled_padding_phases_radians=sampled_phases,
        phase_success_probabilities=tuple(
            point.success_probability for point in sample_points
        ),
        num_work_qubits=effective_work_qubits_for_N(
            instance.N,
            num_work_qubits,
        ),
        extra_work_qubits=extra_work_qubits,
    )


def simulate_order_recovery_sweep(
    instance: OrderRecoveryInstance,
    algorithms: list[str],
    num_phase_bits: int,
    error_model: str,
    error_probabilities: list[float],
    trials: int,
    master_rng: np.random.Generator,
    standard_backend: str = STATEVECTOR_STANDARD_BACKEND,
    num_work_qubits: int | None = None,
    depolarizing_region=None,
    depolarizing_pauli_specs: list[ControlledUnitaryDepolarizingPauliSpec] | None = None,
    padding_phase_radians: (
        float | str | list[float | str] | tuple[float | str, ...]
    ) = 0.0,
    random_padding_phase_samples: int = DEFAULT_RANDOM_PADDING_PHASE_SAMPLES,
    work_unitary_extension: str = IDENTITY_WORK_UNITARY_EXTENSION,
    extra_work_qubits: int | None = None,
    depolarizing_work_qubits: str = DEPOLARIZING_WORK_QUBITS_ALL,
    postprocess_modes: list[str] | tuple[str, ...] | None = None,
    ekera_config: EkeraPostprocessingConfig | None = None,
) -> list[OrderRecoveryProbabilityPoint]:
    algorithms = normalize_algorithms(algorithms)
    error_probabilities = validate_error_probabilities(error_probabilities)
    pauli_selections = normalize_depolarizing_pauli_specs(
        depolarizing_pauli_specs
    )
    padding_phases = normalize_padding_phase_selections(
        padding_phase_radians
    )
    postprocess_modes = normalize_postprocess_modes(postprocess_modes)
    if random_padding_phase_samples < 1:
        raise ValueError("random_padding_phase_samples must be >= 1")
    max_seed = np.iinfo(np.uint64).max
    points = []
    for algorithm in algorithms:
        for depolarizing_paulis in pauli_selections:
            for padding_phase in padding_phases:
                for error_probability in error_probabilities:
                    stream_seed = int(
                        master_rng.integers(0, max_seed, dtype=np.uint64)
                    )
                    for postprocess_mode in postprocess_modes:
                        rng = np.random.default_rng(stream_seed)
                        if padding_phase == RANDOM_PADDING_PHASE_TOKEN:
                            point = estimate_random_padding_phase_average(
                                instance=instance,
                                algorithm=algorithm,
                                num_phase_bits=num_phase_bits,
                                error_model=error_model,
                                error_probability=error_probability,
                                trials_per_phase=trials,
                                random_padding_phase_samples=random_padding_phase_samples,
                                rng=rng,
                                standard_backend=standard_backend,
                                num_work_qubits=num_work_qubits,
                                depolarizing_region=depolarizing_region,
                                depolarizing_paulis=depolarizing_paulis,
                                work_unitary_extension=work_unitary_extension,
                                extra_work_qubits=extra_work_qubits,
                                depolarizing_work_qubits=depolarizing_work_qubits,
                                postprocess_mode=postprocess_mode,
                                ekera_config=ekera_config,
                            )
                        else:
                            point = estimate_order_recovery_probability(
                                instance=instance,
                                algorithm=algorithm,
                                num_phase_bits=num_phase_bits,
                                error_model=error_model,
                                error_probability=error_probability,
                                trials=trials,
                                rng=rng,
                                standard_backend=standard_backend,
                                num_work_qubits=num_work_qubits,
                                depolarizing_region=depolarizing_region,
                                depolarizing_paulis=depolarizing_paulis,
                                padding_phase_radians=padding_phase,
                                work_unitary_extension=work_unitary_extension,
                                extra_work_qubits=extra_work_qubits,
                                depolarizing_work_qubits=depolarizing_work_qubits,
                                postprocess_mode=postprocess_mode,
                                ekera_config=ekera_config,
                            )
                        points.append(point)
    return points


def probability_grid_filename_segment(
    probabilities: list[float],
    grid_kind: str,
) -> str:
    minimum = probability_token(min(probabilities))
    maximum = probability_token(max(probabilities))
    return f"_{grid_kind}_{minimum}_{maximum}_n{len(probabilities)}"


def work_unitary_comparison_filename_segment(
    work_unitary_extension: str,
    extra_work_qubits: int | list[int] | tuple[int, ...] | None,
) -> str:
    selections = normalize_extra_work_qubit_selections(extra_work_qubits)
    if selections == [None]:
        return work_unitary_extension_filename_segment(
            work_unitary_extension,
            None,
        )
    if len(selections) == 1:
        return work_unitary_extension_filename_segment(
            work_unitary_extension,
            selections[0],
        )
    mode_segment = work_unitary_extension_filename_segment(
        work_unitary_extension,
        None,
    )
    return mode_segment + "_Ds_" + "_".join(str(value) for value in selections)


def output_filename_segment(
    instance: OrderRecoveryInstance,
    algorithms: list[str],
    num_phase_bits: int,
    error_model: str,
    error_probabilities: list[float],
    grid_kind: str,
    num_work_qubits: int | None = None,
    depolarizing_region=None,
    depolarizing_pauli_specs: list[ControlledUnitaryDepolarizingPauliSpec] | None = None,
    padding_phase_radians: (
        float | str | list[float | str] | tuple[float | str, ...]
    ) = 0.0,
    random_padding_phase_samples: int = DEFAULT_RANDOM_PADDING_PHASE_SAMPLES,
    work_unitary_extension: str = IDENTITY_WORK_UNITARY_EXTENSION,
    extra_work_qubits: int | list[int] | tuple[int, ...] | None = None,
    depolarizing_work_qubits: str = DEPOLARIZING_WORK_QUBITS_ALL,
    postprocess_modes: list[str] | tuple[str, ...] | None = None,
    ekera_config: EkeraPostprocessingConfig | None = None,
) -> str:
    padding_phases = normalize_padding_phase_selections(padding_phase_radians)
    random_samples_segment = (
        f"_random_phase_samples_{random_padding_phase_samples}"
        if RANDOM_PADDING_PHASE_TOKEN in padding_phases
        else ""
    )
    return (
        f"{algorithm_filename_prefix(algorithms)}"
        f"N{instance.N}_a{instance.a}_t{num_phase_bits}_"
        f"{error_model_filename_label(error_model)}"
        f"{depolarizing_pauli_selections_filename_segment(depolarizing_pauli_specs)}"
        f"{depolarizing_region_filename_segment(depolarizing_region)}"
        f"{postprocess_filename_segment(postprocess_modes)}"
        f"{depolarizing_work_qubits_filename_segment(depolarizing_work_qubits)}"
        f"{padding_phase_selections_filename_segment(padding_phases)}"
        f"{work_unitary_comparison_filename_segment(work_unitary_extension, extra_work_qubits)}"
        f"{random_samples_segment}"
        f"{probability_grid_filename_segment(error_probabilities, grid_kind)}"
        f"{work_register_filename_segment(num_work_qubits) if extra_work_qubits is None else ''}"
        f"{ekera_config_filename_segment(postprocess_modes, ekera_config)}"
    )


def plot_order_recovery_success_vs_error_probability(
    instance: OrderRecoveryInstance,
    points: list[OrderRecoveryProbabilityPoint],
    algorithms: list[str],
    num_phase_bits: int,
    error_model: str,
    output_path: Path,
    num_work_qubits: int | None = None,
    depolarizing_region=None,
    depolarizing_pauli_specs: list[ControlledUnitaryDepolarizingPauliSpec] | None = None,
    padding_phase_radians: (
        float | str | list[float | str] | tuple[float | str, ...]
    ) = 0.0,
    random_padding_phase_samples: int = DEFAULT_RANDOM_PADDING_PHASE_SAMPLES,
    log_p_grid: bool = False,
    y_min: float = 0.0,
    y_max: float = 1.0,
    work_unitary_extension: str = IDENTITY_WORK_UNITARY_EXTENSION,
    extra_work_qubits: int | list[int] | tuple[int, ...] | None = None,
    depolarizing_work_qubits: str = DEPOLARIZING_WORK_QUBITS_ALL,
    trials_per_phase: int | None = None,
    postprocess_modes: list[str] | tuple[str, ...] | None = None,
    ekera_config: EkeraPostprocessingConfig | None = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    markers = {
        KITAEV_ALGORITHM: "o",
        STANDARD_ALGORITHM: "s",
    }
    pauli_selections = normalize_depolarizing_pauli_specs(
        depolarizing_pauli_specs
    )
    padding_phases = normalize_padding_phase_selections(
        padding_phase_radians
    )
    extra_work_qubit_selections = normalize_extra_work_qubit_selections(
        extra_work_qubits
    )
    postprocess_modes = normalize_postprocess_modes(postprocess_modes)
    if trials_per_phase is None:
        inferred_trial_counts = {
            point.trials // point.padding_phase_sample_count
            for point in points
        }
        trials_label = (
            str(next(iter(inferred_trial_counts)))
            if len(inferred_trial_counts) == 1
            else "varied"
        )
    else:
        if trials_per_phase < 1:
            raise ValueError("trials_per_phase must be >= 1")
        trials_label = str(trials_per_phase)

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    for algorithm in algorithms:
        for postprocess_mode in postprocess_modes:
            for depolarizing_paulis in pauli_selections:
                pauli_token = depolarizing_pauli_selection_token(
                    depolarizing_paulis
                )
                for extra_index, extra_work_qubit_count in enumerate(
                    extra_work_qubit_selections
                ):
                    for phase_index, padding_phase in enumerate(padding_phases):
                        selected = sorted(
                            (
                                point
                                for point in points
                                if point.algorithm == algorithm
                                and point.postprocess_mode == postprocess_mode
                                and point.depolarizing_paulis == depolarizing_paulis
                                and point.extra_work_qubits == extra_work_qubit_count
                                and padding_phase_selections_equal(
                                    point.padding_phase_radians,
                                    padding_phase,
                                )
                            ),
                            key=lambda point: point.error_probability,
                        )
                        label = algorithm_display_label(algorithm)
                        if len(postprocess_modes) > 1:
                            label += ", " + postprocess_display_label(
                                postprocess_mode
                            )
                        if len(pauli_selections) > 1:
                            label += ", " + depolarizing_pauli_display_label(
                                depolarizing_paulis
                            )
                        if len(extra_work_qubit_selections) > 1:
                            label += f", D={extra_work_qubit_count}"
                        if len(padding_phases) > 1:
                            label += ", " + padding_phase_curve_label(padding_phase)
                        if len(postprocess_modes) > 1:
                            marker = POSTPROCESS_MARKERS[postprocess_mode]
                        elif len(extra_work_qubit_selections) > 1:
                            marker = EXTRA_WORK_QUBIT_MARKERS[
                                extra_index % len(EXTRA_WORK_QUBIT_MARKERS)
                            ]
                        elif len(padding_phases) > 1:
                            marker = PADDING_PHASE_MARKERS[
                                phase_index % len(PADDING_PHASE_MARKERS)
                            ]
                        else:
                            marker = markers[algorithm]
                        fillstyle = (
                            PADDING_PHASE_FILL_STYLES[
                                phase_index % len(PADDING_PHASE_FILL_STYLES)
                            ]
                            if len(extra_work_qubit_selections) > 1
                            and len(padding_phases) > 1
                            else "full"
                        )
                        color = order_recovery_curve_color(
                            algorithm=algorithm,
                            num_algorithms=len(algorithms),
                            extra_work_qubit_index=extra_index,
                            num_extra_work_qubit_selections=len(
                                extra_work_qubit_selections
                            ),
                        )
                        ax.plot(
                            [point.error_probability for point in selected],
                            [point.success_probability for point in selected],
                            marker=marker,
                            fillstyle=fillstyle,
                            markersize=5.5,
                            linestyle=PAULI_LINE_STYLES[pauli_token],
                            linewidth=1.8,
                            color=color,
                            label=label,
                        )

    if log_p_grid:
        ax.set_xscale("log")
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Depolarizing error probability p")
    ax.set_ylabel("Exact-order recovery probability")
    ax.set_title(
        "Order Recovery vs Depolarizing Error Probability\n"
        f"N = {instance.N}, a = {instance.a}, r = {instance.true_order}, "
        f"t = {num_phase_bits}"
    )
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.grid(True, alpha=0.25)
    curve_count = (
        len(algorithms)
        * len(postprocess_modes)
        * len(pauli_selections)
        * len(padding_phases)
        * len(extra_work_qubit_selections)
    )
    ax.legend(
        loc="best",
        frameon=True,
        framealpha=0.9,
        fontsize=8.5 if curve_count > 4 else None,
        ncol=2 if curve_count > 4 else 1,
        columnspacing=1.0,
    )

    trials_row_parts = [
        f"trials per fixed phase or random phase draw = {trials_label}"
    ]
    if RANDOM_PADDING_PHASE_TOKEN in padding_phases:
        trials_row_parts.append(
            f"random phase samples = {random_padding_phase_samples}"
        )
    padding_row = (
        "padding phases = "
        f"{padding_phase_selections_display_label(padding_phases)}"
    )
    if extra_work_qubit_selections == [None]:
        work_register_row = " | ".join(
            [
                work_register_display_label(num_work_qubits),
                work_unitary_extension_display_label(
                    instance.N,
                    effective_work_qubits_for_N(instance.N, num_work_qubits),
                    work_unitary_extension,
                ),
            ]
        )
    else:
        work_register_row = " | ".join(
            [
                "extra work-qubit curves D = "
                + ", ".join(
                    str(value) for value in extra_work_qubit_selections
                ),
                f"work-unitary extension = {work_unitary_extension}",
            ]
        )
    footer_rows = wrap_plot_description_rows(
        [
            " | ".join(trials_row_parts),
            "postprocessing = "
            + ", ".join(postprocess_display_label(mode) for mode in postprocess_modes),
            *(
                [
                    "Ekera parameters: "
                    f"B = {ekera_config.frequency_search_bound}, "
                    f"c = {ekera_config.smoothness_multiplier:g}"
                ]
                if "ekera" in postprocess_modes and ekera_config is not None
                else []
            ),
            " | ".join(
                [
                    error_model_display_label(error_model),
                    "Pauli curves = "
                    f"{depolarizing_pauli_selections_display_label(pauli_selections)}",
                ]
            ),
            " | ".join(
                [
                    f"region = {depolarizing_region_display_label(depolarizing_region)}",
                    "noisy work qubits = "
                    f"{depolarizing_work_qubits_display_label(depolarizing_work_qubits)}",
                ]
            ),
            work_register_row,
            padding_row,
        ]
    )
    footer = "\n".join(footer_rows)
    figure_height = 5.2 + max(0, len(footer_rows) - 2) * 0.22
    fig.set_size_inches(8.4, figure_height)
    footer_height_inches = 0.18 + 0.19 * len(footer_rows)
    bottom_margin = max(0.105, footer_height_inches / figure_height)
    fig.text(0.5, 0.012, footer, ha="center", va="bottom", fontsize=8.5)
    fig.tight_layout(rect=(0, bottom_margin, 1, 1))
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def write_data_summary(
    output_path: Path,
    instance: OrderRecoveryInstance,
    points: list[OrderRecoveryProbabilityPoint],
    algorithms: list[str],
    num_phase_bits: int,
    trials: int,
    error_model: str,
    grid_kind: str,
    seed: int | None,
    standard_backend: str = STATEVECTOR_STANDARD_BACKEND,
    num_work_qubits: int | None = None,
    depolarizing_region=None,
    depolarizing_pauli_specs: list[ControlledUnitaryDepolarizingPauliSpec] | None = None,
    padding_phase_radians: (
        float | str | list[float | str] | tuple[float | str, ...]
    ) = 0.0,
    random_padding_phase_samples: int = DEFAULT_RANDOM_PADDING_PHASE_SAMPLES,
    work_unitary_extension: str = IDENTITY_WORK_UNITARY_EXTENSION,
    extra_work_qubits: int | list[int] | tuple[int, ...] | None = None,
    depolarizing_work_qubits: str = DEPOLARIZING_WORK_QUBITS_ALL,
    postprocess_modes: list[str] | tuple[str, ...] | None = None,
    ekera_config: EkeraPostprocessingConfig | None = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    extra_work_qubit_selections = normalize_extra_work_qubit_selections(
        extra_work_qubits
    )
    seed_label = "random" if seed is None else str(seed)
    pauli_selections = normalize_depolarizing_pauli_specs(
        depolarizing_pauli_specs
    )
    padding_phases = normalize_padding_phase_selections(
        padding_phase_radians
    )
    postprocess_modes = normalize_postprocess_modes(postprocess_modes)
    lines = [
        "Depolarizing Order-Recovery Success vs Error Probability Summary",
        f"N = {instance.N}",
        f"a = {instance.a}",
        f"True order r = {instance.true_order}",
        f"Algorithms = {', '.join(algorithm_display_label(value) for value in algorithms)}",
        "Postprocessing modes = "
        + ", ".join(postprocess_display_label(mode) for mode in postprocess_modes),
        *(
            [
                f"Ekera frequency-search bound B = {ekera_config.frequency_search_bound}",
                "Ekera smoothness multiplier c = "
                f"{ekera_config.smoothness_multiplier:g}",
            ]
            if "ekera" in postprocess_modes and ekera_config is not None
            else []
        ),
        f"Standard backend = {standard_backend}",
        f"Phase-estimation bits t = {num_phase_bits}",
        "Work-register curves = "
        + "; ".join(
            work_unitary_extension_display_label(
                instance.N,
                (
                    effective_work_qubits_for_N(instance.N, num_work_qubits)
                    if extra is None
                    else effective_work_qubits_for_N(instance.N) + extra
                ),
                work_unitary_extension,
            )
            for extra in extra_work_qubit_selections
        ),
        f"Trials per fixed phase or random phase draw = {trials}",
        f"Error model = {error_model_display_label(error_model)}",
        "Depolarizing Pauli curves = "
        f"{depolarizing_pauli_selections_display_label(pauli_selections)}",
        f"Controlled-U depolarizing region = {depolarizing_region_display_label(depolarizing_region)}",
        "Depolarizing work-qubit targets = "
        f"{depolarizing_work_qubits_display_label(depolarizing_work_qubits)}",
        "Padded-state extensions = "
        f"{padding_phase_selections_display_label(padding_phases)}",
        *(
            [
                "Random padding-phase samples per curve point = "
                f"{random_padding_phase_samples}"
            ]
            if RANDOM_PADDING_PHASE_TOKEN in padding_phases
            else []
        ),
        f"Probability grid = {grid_kind}",
        f"Seed = {seed_label}",
        (
            "Success means the one-shot postprocessor returned the exact true order r."
            if postprocess_modes == ["one_shot"]
            else "Success means the selected postprocessor returned the exact true order r."
        ),
        "Postprocessing modes and D values use matched initial quantum/error streams within corresponding curve configurations.",
        "D streams remain event-by-event matched only while their random draw counts agree; each algorithm, Pauli selection, padding-phase category, and probability value otherwise uses an independent stream.",
        "For the random category, success_probability is the arithmetic mean over the sampled-phase probabilities.",
        "For the random category, standard_error is the standard error of that phase-sample mean.",
        "",
        "algorithm | Pauli selection | D | work_qubits_L | postprocessing | padding_phase_category | p | phase_samples | trials_per_phase | total_successes | total_trials | success_probability | standard_error | sampled_phases_radians | phase_success_probabilities",
    ]
    for point in sorted(
        points,
        key=lambda value: (
            value.algorithm,
            postprocess_modes.index(value.postprocess_mode),
            depolarizing_pauli_selection_token(value.depolarizing_paulis),
            -1 if value.extra_work_qubits is None else value.extra_work_qubits,
            padding_phase_sort_key(value.padding_phase_radians),
            value.error_probability,
        ),
    ):
        lines.append(
            f"{algorithm_display_label(point.algorithm)} | "
            f"{depolarizing_pauli_display_label(point.depolarizing_paulis)} | "
            f"{'default' if point.extra_work_qubits is None else point.extra_work_qubits} | "
            f"{point.num_work_qubits} | "
            f"{postprocess_display_label(point.postprocess_mode)} | "
            f"{padding_phase_summary_token(point.padding_phase_radians)} | "
            f"{point.error_probability:.12g} | "
            f"{point.padding_phase_sample_count} | "
            f"{point.trials // point.padding_phase_sample_count} | "
            f"{point.successful_trials} | {point.trials} | "
            f"{point.success_probability:.8f} | {point.standard_error:.8f} | "
            f"{','.join(f'{value:.12g}' for value in point.sampled_padding_phases_radians)} | "
            f"{','.join(f'{value:.8f}' for value in point.phase_success_probabilities)}"
        )

    output_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Plot exact-order recovery probability against "
            "depolarizing error probability for a fixed (N, a)."
        )
    )
    parser.add_argument("N", type=int, help="Composite number to analyze")
    parser.add_argument("--a", type=int, required=True, help="Fixed coprime base")
    parser.add_argument(
        "--algorithm",
        nargs="+",
        choices=ALGORITHM_CHOICES,
        default=[KITAEV_ALGORITHM, STANDARD_ALGORITHM],
    )
    parser.add_argument(
        "--postprocess",
        nargs="+",
        choices=VALID_POSTPROCESS_MODES,
        default=["one_shot"],
        help="Postprocessing modes to compare using matched quantum/error streams",
    )
    parser.add_argument(
        "--ekera-frequency-bound",
        type=int,
        default=10,
        metavar="B",
        help="For Ekera curves, solve measured frequencies j-B through j+B",
    )
    parser.add_argument(
        "--ekera-smoothness-multiplier",
        type=float,
        default=10.0,
        metavar="C",
        help="For Ekera curves, use the cm-smooth missing-factor bound",
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=None,
        help="Phase-estimation bits t (default: 2 * ceil(log2(N)) + 1)",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=DEFAULT_TRIALS,
        help="Trials for each fixed phase or random padding-phase draw",
    )
    parser.add_argument(
        "--error-model",
        choices=ERROR_MODEL_CHOICES,
        default=BLOCK_DEPOLARIZING_MODEL,
    )
    parser.add_argument(
        "--error-probabilities",
        type=float,
        nargs="+",
        default=None,
        help="Explicit p values; overrides --min-p/--max-p/--num-points",
    )
    parser.add_argument("--min-p", type=float, default=DEFAULT_MIN_ERROR_PROBABILITY)
    parser.add_argument("--max-p", type=float, default=DEFAULT_MAX_ERROR_PROBABILITY)
    parser.add_argument("--num-points", type=int, default=DEFAULT_NUM_PROBABILITY_POINTS)
    parser.add_argument("--log-p-grid", action="store_true")
    parser.add_argument(
        "--depolarizing-pauli",
        "--depolarising-pauli",
        nargs="+",
        choices=(RANDOM_PAULI_TOKEN, *CONTROLLED_UNITARY_DEPOLARIZING_PAULI_CHOICES),
        default=[RANDOM_PAULI_TOKEN],
        help=(
            "One or more Pauli selections to compare. 'random' chooses "
            "uniformly from X/Y/Z for each hit."
        ),
    )
    parser.add_argument(
        "--depolarizing-work-qubits",
        "--depolarising-work-qubits",
        choices=DEPOLARIZING_WORK_QUBIT_CHOICES,
        default=DEPOLARIZING_WORK_QUBITS_ALL,
        help=(
            "Target all simulated work qubits, or only the original "
            "ceil(log2(N)) qubits while leaving added D qubits ideal"
        ),
    )
    parser.add_argument(
        "--padding-phase",
        "--padding-phase-radians",
        "--padding-phases",
        "--padding-phases-radians",
        dest="padding_phase_radians",
        type=str,
        nargs="+",
        default=["0"],
        help=(
            "One or more base-unitary phases theta in radians, or 'random', "
            "for the stationary phase tail. Random automatically includes "
            "the theta=0 baseline."
        ),
    )
    parser.add_argument(
        "--random-padding-phase-samples",
        type=int,
        default=DEFAULT_RANDOM_PADDING_PHASE_SAMPLES,
        help=(
            "Uniform random theta samples averaged at every random-category "
            "curve point"
        ),
    )
    add_depolarizing_region_argument(parser)
    parser.add_argument(
        "--standard-backend",
        choices=STANDARD_BACKEND_CHOICES,
        default=STATEVECTOR_STANDARD_BACKEND,
        help="Backend used for standard Shor. Depolarizing errors require statevector.",
    )
    parser.add_argument(
        "--max-statevector-amplitudes",
        type=int,
        default=DEFAULT_MAX_STATEVECTOR_AMPLITUDES,
    )
    add_work_register_arguments(
        parser,
        include_extra_work_qubits=True,
        extra_work_qubits_nargs="+",
    )
    add_work_unitary_extension_argument(parser)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--y-min", type=float, default=0.0)
    parser.add_argument("--y-max", type=float, default=1.0)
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
        num_phase_bits = (
            default_num_phase_bits(args.N)
            if args.bits is None
            else int(args.bits)
        )
        if num_phase_bits < 1:
            raise ValueError("bits must be >= 1")
        if args.trials < 1:
            raise ValueError("trials must be >= 1")
        if args.random_padding_phase_samples < 1:
            raise ValueError("random-padding-phase-samples must be >= 1")
        if args.y_min < 0.0 or args.y_max > 1.0 or args.y_min >= args.y_max:
            raise ValueError("y limits must satisfy 0 <= y-min < y-max <= 1")

        if args.error_probabilities is None:
            probability_values = validate_error_probabilities(
                build_probability_values(
                    min_probability=args.min_p,
                    max_probability=args.max_p,
                    num_points=args.num_points,
                    log_p_grid=args.log_p_grid,
                )
            )
            grid_kind = "log_grid" if args.log_p_grid else "linear_grid"
        else:
            probability_values = validate_error_probabilities(
                args.error_probabilities
            )
            if args.log_p_grid and any(value <= 0.0 for value in probability_values):
                raise ValueError("--log-p-grid requires every explicit p value to be > 0")
            grid_kind = "explicit_log" if args.log_p_grid else "explicit"
        probability_values = sorted(probability_values)

        depolarizing_pauli_selections = normalize_depolarizing_pauli_selections(
            args.depolarizing_pauli
        )
        padding_phase_radians = normalize_padding_phase_selections(
            args.padding_phase_radians
        )
        depolarizing_work_qubits = normalize_depolarizing_work_qubits(
            args.depolarizing_work_qubits
        )
        validate_depolarizing_standard_backend(
            algorithms,
            args.standard_backend,
        )
        extra_work_qubit_selections = normalize_extra_work_qubit_selections(
            args.extra_work_qubits
        )
        work_configurations = [
            (
                extra,
                resolve_work_qubits(
                    [args.N],
                    requested_work_qubits=args.work_qubits,
                    fixed_work_register=args.fixed_work_register,
                    extra_work_qubits=extra,
                ),
            )
            for extra in extra_work_qubit_selections
        ]
        num_work_qubits = (
            work_configurations[0][1]
            if extra_work_qubit_selections == [None]
            else None
        )
        largest_num_work_qubits = max(
            effective_work_qubits_for_N(args.N, configured_work_qubits)
            for _, configured_work_qubits in work_configurations
        )
        validate_statevector_budget(
            algorithms=algorithms,
            standard_backend=args.standard_backend,
            num_phase_bits=num_phase_bits,
            max_N=args.N,
            max_statevector_amplitudes=args.max_statevector_amplitudes,
            num_work_qubits=largest_num_work_qubits,
        )
    except ValueError as exc:
        parser.error(str(exc))

    master_rng = np.random.default_rng(args.seed)
    points = []
    for extra, configured_work_qubits in work_configurations:
        points.extend(
            simulate_order_recovery_sweep(
                instance=instance,
                algorithms=algorithms,
                num_phase_bits=num_phase_bits,
                error_model=error_model,
                error_probabilities=probability_values,
                trials=args.trials,
                master_rng=clone_random_generator(master_rng),
                standard_backend=args.standard_backend,
                num_work_qubits=configured_work_qubits,
                depolarizing_region=args.depolarizing_region,
                depolarizing_pauli_specs=depolarizing_pauli_selections,
                padding_phase_radians=padding_phase_radians,
                random_padding_phase_samples=args.random_padding_phase_samples,
                work_unitary_extension=args.work_unitary_extension,
                extra_work_qubits=extra,
                depolarizing_work_qubits=depolarizing_work_qubits,
                postprocess_modes=postprocess_modes,
                ekera_config=ekera_config,
            )
        )

    suffix = output_filename_segment(
        instance=instance,
        algorithms=algorithms,
        num_phase_bits=num_phase_bits,
        error_model=error_model,
        error_probabilities=probability_values,
        grid_kind=grid_kind,
        num_work_qubits=num_work_qubits,
        depolarizing_region=args.depolarizing_region,
        depolarizing_pauli_specs=depolarizing_pauli_selections,
        padding_phase_radians=padding_phase_radians,
        random_padding_phase_samples=args.random_padding_phase_samples,
        work_unitary_extension=args.work_unitary_extension,
        extra_work_qubits=args.extra_work_qubits,
        depolarizing_work_qubits=depolarizing_work_qubits,
        postprocess_modes=postprocess_modes,
        ekera_config=ekera_config,
    )
    figure_output_path = args.output or (
        DEFAULT_FIGURE_DIR
        / f"order_recovery_success_vs_error_probability_{suffix}.png"
    )
    data_output_path = (
        DEFAULT_DATA_DIR
        / f"order_recovery_success_vs_error_probability_summary_{suffix}.txt"
    )

    plot_order_recovery_success_vs_error_probability(
        instance=instance,
        points=points,
        algorithms=algorithms,
        num_phase_bits=num_phase_bits,
        error_model=error_model,
        output_path=figure_output_path,
        num_work_qubits=num_work_qubits,
        depolarizing_region=args.depolarizing_region,
        depolarizing_pauli_specs=depolarizing_pauli_selections,
        padding_phase_radians=padding_phase_radians,
        random_padding_phase_samples=args.random_padding_phase_samples,
        log_p_grid=args.log_p_grid,
        y_min=args.y_min,
        y_max=args.y_max,
        work_unitary_extension=args.work_unitary_extension,
        extra_work_qubits=args.extra_work_qubits,
        depolarizing_work_qubits=depolarizing_work_qubits,
        trials_per_phase=args.trials,
        postprocess_modes=postprocess_modes,
        ekera_config=ekera_config,
    )
    write_data_summary(
        output_path=data_output_path,
        instance=instance,
        points=points,
        algorithms=algorithms,
        num_phase_bits=num_phase_bits,
        trials=args.trials,
        error_model=error_model,
        grid_kind=grid_kind,
        seed=args.seed,
        standard_backend=args.standard_backend,
        num_work_qubits=num_work_qubits,
        depolarizing_region=args.depolarizing_region,
        depolarizing_pauli_specs=depolarizing_pauli_selections,
        padding_phase_radians=padding_phase_radians,
        random_padding_phase_samples=args.random_padding_phase_samples,
        work_unitary_extension=args.work_unitary_extension,
        extra_work_qubits=args.extra_work_qubits,
        depolarizing_work_qubits=depolarizing_work_qubits,
        postprocess_modes=postprocess_modes,
        ekera_config=ekera_config,
    )

    print(f"Saved figure to: {figure_output_path}")
    print(f"Saved data summary to: {data_output_path}")
    print(f"N = {instance.N}, a = {instance.a}, true order r = {instance.true_order}")
    print(f"Algorithms = {', '.join(algorithm_display_label(value) for value in algorithms)}")
    print(
        "Postprocessing = "
        + ", ".join(postprocess_display_label(mode) for mode in postprocess_modes)
    )
    if "ekera" in postprocess_modes:
        print(
            "Ekera parameters: "
            f"B = {ekera_config.frequency_search_bound}, "
            f"c = {ekera_config.smoothness_multiplier:g}"
        )
    print(f"Phase-estimation bits t = {num_phase_bits}")
    print(f"Trials per fixed phase or random phase draw = {args.trials}")
    print(f"Error model: {error_model_display_label(error_model)}")
    print(
        "Depolarizing Pauli curves: "
        + depolarizing_pauli_selections_display_label(
            depolarizing_pauli_selections
        )
    )
    print(
        "Padded-state extensions: "
        + padding_phase_selections_display_label(padding_phase_radians)
    )
    if RANDOM_PADDING_PHASE_TOKEN in padding_phase_radians:
        print(
            "Random padding-phase samples per curve point = "
            f"{args.random_padding_phase_samples}"
        )
    print(
        "Controlled-U depolarizing region: "
        + depolarizing_region_display_label(args.depolarizing_region)
    )
    print(
        "Depolarizing work-qubit targets: "
        + depolarizing_work_qubits_display_label(depolarizing_work_qubits)
    )
    if extra_work_qubit_selections == [None]:
        print(f"Work register: {work_register_display_label(num_work_qubits)}")
        print(
            "Work-unitary extension: "
            + work_unitary_extension_display_label(
                args.N,
                effective_work_qubits_for_N(args.N, num_work_qubits),
                args.work_unitary_extension,
            )
        )
    else:
        print(
            "Extra work-qubit curves: "
            + ", ".join(
                f"D={extra} (L={configured_work_qubits})"
                for extra, configured_work_qubits in work_configurations
            )
        )
        print(f"Work-unitary extension: {args.work_unitary_extension}")
    print(f"Elapsed time: {time.perf_counter() - start_time:.2f} s")


if __name__ == "__main__":
    main()
