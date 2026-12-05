from __future__ import annotations

import math
from argparse import ArgumentParser, Namespace
from pathlib import Path

import numpy as np

from shor_common.classical_post import (
    DEFAULT_EKERA_CUTOFF_EXPONENT,
    DEFAULT_EKERA_FREQUENCY_SEARCH_BOUND,
    DEFAULT_EKERA_SMOOTHNESS_MULTIPLIER,
    EkeraPostprocessingConfig,
    validate_ekera_postprocessing_config,
)
from shor_common.errors import ErrorConfig, validate_error_config
from shor_common.modular_unitaries import validate_work_register_size, work_dim
from shor_common.shor_utils import VALID_POSTPROCESS_MODES, validate_postprocess_mode
from shor_one_qubit.shor import shor_order_finding_attempt as kitaev_order_attempt
from shor_standard.shor import shor_order_finding_attempt as standard_order_attempt


KITAEV_ALGORITHM = "kitaev"
STANDARD_ALGORITHM = "standard"
ALGORITHM_CHOICES = (KITAEV_ALGORITHM, STANDARD_ALGORITHM)
ALGORITHM_COLORS = {
    KITAEV_ALGORITHM: "#D55E00",
    STANDARD_ALGORITHM: "#0072B2",
}
DEFAULT_MAX_STATEVECTOR_AMPLITUDES = 2**24
DEFAULT_FIGURE_DIR = Path(__file__).resolve().parent / "figures"
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"
POSTPROCESSING_DATA_FIELDS = (
    "postprocess_mode",
    "ekera_frequency_bound",
    "ekera_smoothness_multiplier",
    "ekera_order_bit_bound",
    "ekera_cutoff_exponent",
)


def add_postprocessing_arguments(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--postprocess", choices=VALID_POSTPROCESS_MODES, default="one_shot"
    )
    parser.add_argument(
        "--ekera-frequency-bound",
        type=int,
        default=DEFAULT_EKERA_FREQUENCY_SEARCH_BOUND,
        metavar="B",
        help="For Ekera, search measured frequencies y-B through y+B",
    )
    parser.add_argument(
        "--ekera-smoothness-multiplier",
        type=float,
        default=DEFAULT_EKERA_SMOOTHNESS_MULTIPLIER,
        metavar="C",
        help="For Ekera, set the cm-smooth missing-factor bound (C >= 1)",
    )
    parser.add_argument(
        "--ekera-order-bit-bound",
        type=int,
        default=None,
        metavar="M",
        help="For Ekera, supply a bound r < 2**M (default: ceil(log2(N)))",
    )
    parser.add_argument(
        "--ekera-cutoff-exponent",
        type=float,
        default=DEFAULT_EKERA_CUTOFF_EXPONENT,
        metavar="ALPHA",
        help="For Ekera, require CF denominator q < 2**(ALPHA*t), 0 <= ALPHA <= 1",
    )


def ekera_config_from_arguments(args: Namespace) -> EkeraPostprocessingConfig | None:
    if args.postprocess != "ekera":
        return None
    return validate_ekera_postprocessing_config(
        EkeraPostprocessingConfig(
            frequency_search_bound=args.ekera_frequency_bound,
            smoothness_multiplier=args.ekera_smoothness_multiplier,
            order_bit_bound=args.ekera_order_bit_bound,
            cutoff_exponent=args.ekera_cutoff_exponent,
        )
    )


def postprocessing_metadata(
    postprocess_mode: str = "one_shot",
    ekera_config: EkeraPostprocessingConfig | None = None,
) -> dict:
    postprocess_mode = validate_postprocess_mode(postprocess_mode)
    metadata = dict.fromkeys(POSTPROCESSING_DATA_FIELDS)
    metadata["postprocess_mode"] = postprocess_mode
    if postprocess_mode == "ekera":
        config = validate_ekera_postprocessing_config(ekera_config)
        metadata.update(
            ekera_frequency_bound=config.frequency_search_bound,
            ekera_smoothness_multiplier=config.smoothness_multiplier,
            ekera_order_bit_bound=config.order_bit_bound,
            ekera_cutoff_exponent=config.cutoff_exponent,
        )
    return metadata


def postprocessing_filename_suffix(
    postprocess_mode: str = "one_shot",
    ekera_config: EkeraPostprocessingConfig | None = None,
) -> str:
    postprocess_mode = validate_postprocess_mode(postprocess_mode)
    if postprocess_mode == "one_shot":
        return ""
    if postprocess_mode == "rescue":
        return "_rescue"
    config = validate_ekera_postprocessing_config(ekera_config)
    # str(float) retains enough precision to distinguish different settings.
    c = str(config.smoothness_multiplier).removesuffix(".0")
    alpha = str(config.cutoff_exponent).removesuffix(".0")
    m = "auto" if config.order_bit_bound is None else str(config.order_bit_bound)
    return f"_ekera_B{config.frequency_search_bound}_c{c}_m{m}_cut{alpha}"


def postprocessing_display_label(
    postprocess_mode: str = "one_shot",
    ekera_config: EkeraPostprocessingConfig | None = None,
) -> str:
    postprocess_mode = validate_postprocess_mode(postprocess_mode)
    if postprocess_mode != "ekera":
        return f"Postprocessing: {postprocess_mode}"
    config = validate_ekera_postprocessing_config(ekera_config)
    m = "auto" if config.order_bit_bound is None else str(config.order_bit_bound)
    return (
        f"Postprocessing: Ekerå (B={config.frequency_search_bound}, "
        f"c={config.smoothness_multiplier:g}, m={m}, "
        f"cutoff exponent={config.cutoff_exponent:g})"
    )


def normalize_algorithms(
    raw_algorithms: list[str] | tuple[str, ...] | None,
) -> list[str]:
    if raw_algorithms is None:
        return list(ALGORITHM_CHOICES)

    algorithms = []
    for algorithm in raw_algorithms:
        if algorithm not in ALGORITHM_CHOICES:
            raise ValueError(f"unknown algorithm: {algorithm}")
        if algorithm not in algorithms:
            algorithms.append(algorithm)
    if not algorithms:
        raise ValueError("at least one algorithm is required")
    return algorithms


def algorithm_display_label(algorithm: str) -> str:
    if algorithm == KITAEV_ALGORITHM:
        return "Kitaev (semiclassical IQFT)"
    if algorithm == STANDARD_ALGORITHM:
        return "Standard QPE"
    raise ValueError(f"unknown algorithm: {algorithm}")


def validate_instance(N: int, a: int, num_phase_bits: int) -> None:
    if N < 4:
        raise ValueError("N must satisfy N >= 4")
    if not (2 <= a <= N - 2):
        raise ValueError("a must satisfy 2 <= a <= N - 2")
    if math.gcd(a, N) != 1:
        raise ValueError("a must be coprime to N")
    if num_phase_bits < 1:
        raise ValueError("num_phase_bits must be >= 1")


def validate_overrotations(values) -> list[float]:
    overrotations = [float(value) for value in values]
    if not overrotations:
        raise ValueError("at least one coherent overrotation is required")
    if not all(np.isfinite(value) for value in overrotations):
        raise ValueError("coherent overrotations must be finite")
    return overrotations


def validate_angle_error_stddevs(values) -> list[float]:
    stddevs = [float(value) for value in values]
    if not stddevs:
        raise ValueError("at least one angle-error standard deviation is required")
    if not all(np.isfinite(value) and value >= 0.0 for value in stddevs):
        raise ValueError("angle-error standard deviations must be finite and >= 0")
    return stddevs


def coherent_error_config(overrotation: float) -> ErrorConfig:
    return validate_error_config(
        ErrorConfig(inverse_qft_coherent_overrotation=float(overrotation))
    )


def gaussian_angle_error_config(algorithm: str, stddev: float) -> ErrorConfig:
    stddev = validate_angle_error_stddevs([stddev])[0]
    if algorithm == KITAEV_ALGORITHM:
        config = ErrorConfig(inverse_qft_single_qubit_angle_error_stddev=stddev)
    elif algorithm == STANDARD_ALGORITHM:
        config = ErrorConfig(inverse_qft_two_qubit_angle_error_stddev=stddev)
    else:
        raise ValueError(f"unknown algorithm: {algorithm}")
    return validate_error_config(config)


def bits_to_integer(bits: list[int]) -> int:
    value = 0
    for bit in bits:
        if bit not in (0, 1):
            raise ValueError("bits must contain only 0 or 1")
        value = (value << 1) | bit
    return value


def validate_statevector_budget(
    algorithms: list[str],
    N: int,
    num_phase_bits: int,
    num_work_qubits: int | None,
    max_statevector_amplitudes: int | None,
) -> int:
    effective_work_qubits = validate_work_register_size(N, num_work_qubits)
    if max_statevector_amplitudes is None:
        return effective_work_qubits
    if max_statevector_amplitudes < 1:
        raise ValueError("max_statevector_amplitudes must be >= 1")

    work_dimension = work_dim(N, num_work_qubits=effective_work_qubits)
    for algorithm in algorithms:
        control_dimension = 2**num_phase_bits if algorithm == STANDARD_ALGORITHM else 2
        amplitudes = control_dimension * work_dimension
        if amplitudes > max_statevector_amplitudes:
            raise ValueError(
                f"{algorithm} requires {amplitudes:,} statevector amplitudes; "
                f"limit is {max_statevector_amplitudes:,}"
            )
    return effective_work_qubits


def run_order_attempt(
    algorithm: str,
    N: int,
    a: int,
    num_phase_bits: int,
    overrotation: float,
    rng,
    postprocess_mode: str = "one_shot",
    num_work_qubits: int | None = None,
    ekera_config: EkeraPostprocessingConfig | None = None,
) -> dict:
    error_config = coherent_error_config(overrotation)
    kwargs = {
        "N": N,
        "a": a,
        "rng": rng,
        "postprocess_mode": postprocess_mode,
        "error_config": error_config,
        "num_work_qubits": num_work_qubits,
    }
    if postprocess_mode == "ekera":
        kwargs["ekera_config"] = validate_ekera_postprocessing_config(ekera_config)
    if algorithm == KITAEV_ALGORITHM:
        return kitaev_order_attempt(
            num_phase_bits=num_phase_bits,
            **kwargs,
        )
    if algorithm == STANDARD_ALGORITHM:
        return standard_order_attempt(
            num_control_qubits=num_phase_bits,
            standard_backend="statevector",
            **kwargs,
        )
    raise ValueError(f"unknown algorithm: {algorithm}")


def run_gaussian_angle_error_order_attempt(
    algorithm: str,
    N: int,
    a: int,
    num_phase_bits: int,
    angle_error_stddev: float,
    rng,
    postprocess_mode: str = "one_shot",
    num_work_qubits: int | None = None,
    ekera_config: EkeraPostprocessingConfig | None = None,
) -> dict:
    error_config = gaussian_angle_error_config(algorithm, angle_error_stddev)
    kwargs = {
        "N": N,
        "a": a,
        "rng": rng,
        "postprocess_mode": postprocess_mode,
        "error_config": error_config,
        "num_work_qubits": num_work_qubits,
    }
    if postprocess_mode == "ekera":
        kwargs["ekera_config"] = validate_ekera_postprocessing_config(ekera_config)
    if algorithm == KITAEV_ALGORITHM:
        return kitaev_order_attempt(
            num_phase_bits=num_phase_bits,
            **kwargs,
        )
    if algorithm == STANDARD_ALGORITHM:
        return standard_order_attempt(
            num_control_qubits=num_phase_bits,
            standard_backend="statevector",
            **kwargs,
        )
    raise ValueError(f"unknown algorithm: {algorithm}")
