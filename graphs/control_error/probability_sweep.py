"""Monte Carlo control-noise sweeps with expanded or compiled Kitaev feedback.

Control-only errors preserve the work unitary's eigenspaces. Starting the
modular work register in |1> therefore permits a uniform draw of s/r, followed
by control-only evolution. This samples the same marginal output distribution
as the full control/work circuit, including all feedback and Pauli propagation.
"""

from dataclasses import dataclass, field, replace
import math
from numbers import Integral
import struct
import time

import numpy as np

from shor_common.classical_post import (
    EkeraPostprocessingConfig,
    validate_ekera_postprocessing_config,
)
from shor_common.control_errors import (
    ControlError,
    apply_control_errors_at_site,
    apply_control_pauli,
    control_error_location,
    control_error_locations,
    validate_control_errors,
)
from shor_common.errors import ErrorConfig
from shor_common.shor_utils import recover_order_with_mode, validate_postprocess_mode
from shor_one_qubit.kitaev_pe import iterative_phase_estimation
from shor_standard.analytic_sampling import multiplicative_order
from shor_standard.phase_estimation import integer_to_bits
from shor_standard.qft import (
    apply_inverse_qft_gatewise_to_control,
    apply_inverse_qft_to_control,
)

from .common import (
    ALGORITHMS,
    DEFAULT_MAX_AMPLITUDES,
    _integer,
    difference_estimate,
    sampled_estimate,
)
from .base_averaging import run_base_averaged_sweep, validate_base_selection
from .compiled_kitaev import (
    CompiledKitaevSite,
    compiled_kitaev_sites,
    sample_compiled_kitaev_outcome,
)


REGIONS = ("1", "2", "3A", "3B")
NOISE_MODEL_VERSION = 2
COMPILED_MODEL_VERSION = 3


def noise_model_version(model):
    """Expanded mapping stays at v2; compiled v3 excludes the measurement gap."""
    return COMPILED_MODEL_VERSION if model == "compiled" else NOISE_MODEL_VERSION


def _probability(value):
    if isinstance(value, bool):
        raise ValueError("probabilities must be finite numbers between 0 and 1")
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("probabilities must be finite numbers between 0 and 1")
    return 0.0 if value == 0 else value


@dataclass(frozen=True)
class ProbabilitySweepConfig:
    N: int
    a: int | None
    num_bits: int
    probabilities: tuple[float, ...]
    cases: tuple[int, ...] = (1, 2, 3)
    region: str = "all"
    pauli: str = "X"
    trials: int = 1000
    seed: int | None = None
    postprocess_mode: str = "one_shot"
    ekera_config: EkeraPostprocessingConfig = field(
        default_factory=EkeraPostprocessingConfig
    )
    algorithms: tuple[str, ...] = ALGORITHMS
    max_statevector_amplitudes: int = DEFAULT_MAX_AMPLITUDES
    base_mode: str = "fixed"
    kitaev_model: str = "expanded"

    def __post_init__(self):
        for name, minimum in (
            ("N", 4),
            ("num_bits", 1),
            ("trials", 1),
            ("max_statevector_amplitudes", 1),
        ):
            object.__setattr__(self, name, _integer(getattr(self, name), name, minimum))
        object.__setattr__(
            self, "a", validate_base_selection(self.N, self.a, self.base_mode)
        )
        if self.kitaev_model not in ("expanded", "compiled"):
            raise ValueError("kitaev_model must be expanded or compiled")
        probabilities = tuple(sorted(set(_probability(p) for p in self.probabilities)))
        if not probabilities:
            raise ValueError("select at least one error probability")
        object.__setattr__(self, "probabilities", probabilities)
        if not self.cases or any(
            isinstance(c, bool) or not isinstance(c, Integral) or c not in (1, 2, 3)
            for c in self.cases
        ):
            raise ValueError("cases must select one or more of 1, 2, 3")
        object.__setattr__(self, "cases", tuple(sorted(set(map(int, self.cases)))))
        if self.region not in ("all", "3A", "3B"):
            raise ValueError("region must be all, 3A, or 3B")
        if self.region != "all" and 3 not in self.cases:
            raise ValueError("--region requires case 3 in --cases")
        if self.region == "3B" and self.num_bits == 1:
            raise ValueError("case 3B has no sites for t=1")
        pauli = str(self.pauli).upper()
        if pauli not in ("X", "Y", "Z", "ALL"):
            raise ValueError("pauli must be X, Y, Z, or all")
        object.__setattr__(self, "pauli", "all" if pauli == "ALL" else pauli)
        if self.seed is not None:
            object.__setattr__(self, "seed", _integer(self.seed, "seed", 0))
        if isinstance(self.algorithms, str) or not self.algorithms:
            raise ValueError("select at least one algorithm: standard, kitaev")
        algorithms = tuple(dict.fromkeys(self.algorithms))
        if any(algorithm not in ALGORITHMS for algorithm in algorithms):
            raise ValueError("algorithms must be standard and/or kitaev")
        object.__setattr__(self, "algorithms", algorithms)
        if (
            "standard" in algorithms
            and 2**self.num_bits > self.max_statevector_amplitudes
        ):
            raise ValueError(
                f"standard requires {2**self.num_bits:,} control-statevector amplitudes; "
                f"limit is {self.max_statevector_amplitudes:,}. Select --algorithm kitaev "
                "for a larger-t run, or explicitly raise the limit."
            )
        if "kitaev" in algorithms and self.max_statevector_amplitudes < 2:
            raise ValueError("kitaev requires 2 control-statevector amplitudes")
        validate_postprocess_mode(self.postprocess_mode)
        object.__setattr__(
            self,
            "ekera_config",
            validate_ekera_postprocessing_config(self.ekera_config),
        )


def native_error_sites(config, algorithm):
    """Selected expanded slots, or the unique gaps of compiled Kitaev feedback.

    The expanded decomposition includes slots conditioned on a zero bit.
    Expanded includes every original 3B opportunity, mapped after H in Kitaev.
    Compiled samples each selected gap once and excludes the H-to-measurement gap.
    """
    if algorithm not in ALGORITHMS:
        raise ValueError("algorithm must be standard or kitaev")
    if algorithm == "kitaev" and config.kitaev_model == "compiled":
        return compiled_kitaev_sites(config)
    sites = []
    for location in control_error_locations(config.num_bits):
        case, region = location["case"], location["region"]
        if case not in config.cases:
            continue
        if case == 3 and config.region != "all" and region != config.region:
            continue
        sites.append(ControlError(case, location["k"], "X", location.get("l")))
    return tuple(sites)


def site_counts(sites, num_bits):
    regions = [site_location(site, num_bits)["region"] for site in sites]
    return {
        **{region: regions.count(region) for region in REGIONS},
        "total": len(sites),
    }


def site_location(site, num_bits):
    if isinstance(site, CompiledKitaevSite):
        return site.location()
    return {
        key: value
        for key, value in control_error_location(site, num_bits).items()
        if key != "pauli"
    }


def sample_control_faults(sites, probability, pauli, rng):
    """Independent Bernoulli faults; mixed Paulis are chosen per faulty site."""
    active = np.flatnonzero(rng.random(len(sites)) < probability)
    paulis = rng.choice(("X", "Y", "Z"), size=len(active)) if pauli == "all" else None
    return tuple(
        replace(site, pauli=pauli if paulis is None else paulis[i])
        for i, index in enumerate(active)
        for site in (sites[index],)
    )


def eigenphase_power_factory(numerator, order):
    """Use modular integer arithmetic before converting a powered phase to radians."""

    def factory(power):
        phase = np.exp(2j * np.pi * ((numerator * (power % order)) % order) / order)
        return lambda work: phase * work

    return factory


def standard_eigenphase_probabilities(numerator, order, num_bits, errors=()):
    """Full standard control circuit for one eigenphase and fixed Pauli faults."""
    errors = validate_control_errors(errors, num_bits)
    state = np.full(2**num_bits, 1 / math.sqrt(2**num_bits), dtype=complex)
    for k in range(1, num_bits + 1):
        state = apply_control_errors_at_site(
            state,
            errors,
            case=1,
            k=k,
            control_qubit=k - 1,
            num_control_qubits=num_bits,
        )
        phase = np.exp(
            2j * np.pi * ((numerator * pow(2, num_bits - k, order)) % order) / order
        )
        state.reshape(-1, 2, 2 ** (num_bits - k))[:, 1, :] *= phase
    for error in errors:
        if error.case == 2:
            state = apply_control_pauli(state, error.k - 1, error.pauli, num_bits)
    case3 = tuple(error for error in errors if error.case == 3)
    state = (
        apply_inverse_qft_gatewise_to_control(state, num_bits, control_errors=case3)
        if case3
        else apply_inverse_qft_to_control(state, num_bits)
    )
    probabilities = np.abs(state) ** 2
    return probabilities / probabilities.sum()


def sample_eigenphase_outcome(
    algorithm, numerator, order, num_bits, errors, rng, kitaev_model="expanded"
):
    if algorithm == "standard":
        probabilities = standard_eigenphase_probabilities(
            numerator, order, num_bits, errors
        )
        return int(rng.choice(len(probabilities), p=probabilities))
    if algorithm != "kitaev":
        raise ValueError("algorithm must be standard or kitaev")
    if kitaev_model == "compiled":
        return sample_compiled_kitaev_outcome(
            eigenphase_power_factory(numerator, order), num_bits, errors, rng
        )
    bits, _, _ = iterative_phase_estimation(
        np.ones(1, dtype=complex),
        eigenphase_power_factory(numerator, order),
        num_bits,
        rng=rng,
        error_config=ErrorConfig(control_errors=errors),
    )
    return sum(bit << (num_bits - 1 - i) for i, bit in enumerate(bits))


def probability_rng(seed_entropy, algorithm, probability, channel):
    """Stable independent fault/measurement streams, keyed by p rather than its index."""
    words = struct.unpack("!II", struct.pack("!d", probability))
    key = (ALGORITHMS.index(algorithm), *words, channel)
    return np.random.default_rng(np.random.SeedSequence(seed_entropy, spawn_key=key))


@dataclass
class ProbabilitySweepResult:
    config: ProbabilitySweepConfig
    rows: list[dict]
    metadata: dict


def run_probability_sweep(config, progress=None):
    if config.base_mode == "all":
        return run_base_averaged_sweep(
            config, run_probability_sweep, ProbabilitySweepResult, progress
        )
    start = time.perf_counter()
    order = multiplicative_order(config.a, config.N)
    seed_entropy = int(np.random.SeedSequence(config.seed).entropy)
    sites = {
        algorithm: native_error_sites(config, algorithm)
        for algorithm in config.algorithms
    }
    counts = {
        algorithm: site_counts(selected, config.num_bits)
        for algorithm, selected in sites.items()
    }
    recovery_cache = {}
    completed = 0
    total = (
        len(set((0.0, *config.probabilities))) * len(config.algorithms) * config.trials
    )
    rows, cache = [], {}

    def estimate(algorithm, p):
        nonlocal completed
        key = (algorithm, p)
        if key in cache:
            return cache[key]
        fault_rng = probability_rng(seed_entropy, algorithm, p, 0)
        quantum_rng = probability_rng(seed_entropy, algorithm, p, 1)
        successes = fault_count = 0
        for trial in range(1, config.trials + 1):
            errors = sample_control_faults(sites[algorithm], p, config.pauli, fault_rng)
            fault_count += len(errors)
            numerator = int(quantum_rng.integers(order))
            outcome = sample_eigenphase_outcome(
                algorithm,
                numerator,
                order,
                config.num_bits,
                errors,
                quantum_rng,
                kitaev_model=config.kitaev_model,
            )
            if outcome not in recovery_cache:
                recovered = recover_order_with_mode(
                    integer_to_bits(outcome, config.num_bits),
                    config.a,
                    config.N,
                    config.postprocess_mode,
                    config.ekera_config,
                )
                recovery_cache[outcome] = recovered == order
            successes += int(recovery_cache[outcome])
            completed += 1
            if progress is not None and (trial % 20 == 0 or trial == config.trials):
                progress(completed, total, algorithm, p, trial)
        cache[key] = (sampled_estimate(successes, config.trials), fault_count)
        return cache[key]

    for baseline, p in ((True, 0.0), *((False, p) for p in config.probabilities)):
        common = {
            "N": config.N,
            "a": config.a,
            "true_order": order,
            "num_phase_bits": config.num_bits,
            "method": "monte-carlo",
            "postprocess": config.postprocess_mode,
            "cases": ",".join(map(str, config.cases)),
            "region": config.region,
            "pauli": config.pauli,
            "error_probability": p,
            "is_baseline": baseline,
            "kitaev_model": config.kitaev_model,
            "noise_model_version": noise_model_version(config.kitaev_model),
        }
        estimates = {}
        for algorithm in config.algorithms:
            estimates[algorithm], fault_count = estimate(algorithm, p)
            rows.append(
                {
                    **common,
                    "algorithm": algorithm,
                    "eligible_sites": counts[algorithm]["total"],
                    **{
                        f"sites_case{region}": counts[algorithm][region]
                        for region in REGIONS
                    },
                    "expected_faults_per_trial": p * counts[algorithm]["total"],
                    "sampled_faults_total": fault_count,
                    "mean_faults_per_trial": fault_count / config.trials,
                    **estimates[algorithm].to_dict(),
                }
            )
        if len(estimates) == 2:
            rows.append(
                {
                    **common,
                    "algorithm": "difference",
                    "eligible_sites": None,
                    **{f"sites_case{region}": None for region in REGIONS},
                    "expected_faults_per_trial": None,
                    "sampled_faults_total": None,
                    "mean_faults_per_trial": None,
                    **difference_estimate(
                        estimates["standard"], estimates["kitaev"]
                    ).to_dict(),
                }
            )
    metadata = {
        "N": config.N,
        "a": config.a,
        "true_order": order,
        "num_phase_bits": config.num_bits,
        "cases": list(config.cases),
        "region": config.region,
        "pauli": config.pauli,
        "probabilities": list(config.probabilities),
        "method": "monte-carlo",
        "kitaev_model": config.kitaev_model,
        "noise_model_version": noise_model_version(config.kitaev_model),
        "algorithms": list(config.algorithms),
        "trials_per_algorithm_per_probability": config.trials,
        "requested_seed": config.seed,
        "seed_entropy": seed_entropy,
        "postprocess": config.postprocess_mode,
        "ekera_config": config.ekera_config.to_dict()
        if config.postprocess_mode == "ekera"
        else None,
        "noise_model": "independent Pauli faults at standard expanded slots and Kitaev compiled gate gaps"
        if config.kitaev_model == "compiled"
        else "independent faults at every original standard-numbered site, mapped one-to-one into expanded Kitaev",
        "pauli_probabilities_given_fault": {pauli: 1 / 3 for pauli in ("X", "Y", "Z")}
        if config.pauli == "all"
        else {config.pauli: 1.0},
        "kitaev_3B_policy": "excluded in compiled mode; final H and measurement are an ideal X-basis measurement"
        if config.kitaev_model == "compiled"
        else "every original 3B fault is retained after H and before measurement, preserving multiplicity and local order",
        "feedback_slots": "one compiled phase per round j<t; zero-angle phases retained"
        if config.kitaev_model == "compiled"
        else "expanded; zero-bit feedback slots retained",
        "kitaev_gap_policy": "union of selected case labels; shared case-2/3A gap sampled once"
        if config.kitaev_model == "compiled"
        else "all original case labels retained, including repeated 3B opportunities at a shared measurement gap",
        "compiled_measurement_gap": "excluded"
        if config.kitaev_model == "compiled"
        else None,
        "excluded_noise": [
            "preparation gate",
            "SWAP",
            "work register",
            "additional classical readout errors",
        ],
        "success_definition": "recovered order equals the true multiplicative order",
        "difference_definition": "standard minus kitaev",
        "confidence_intervals": "Wilson 95%; independent-sample Newcombe for differences",
        "sampling_backend": "uniform modular eigenphase s/r; standard control statevector, Kitaev one control",
        "site_counts": counts,
        "eligible_locations": {
            algorithm: [site_location(site, config.num_bits) for site in selected]
            for algorithm, selected in sites.items()
        },
        "max_statevector_amplitudes": config.max_statevector_amplitudes,
        "baseline_reuses_p0_samples": 0.0 in config.probabilities,
        "total_simulated_trials": completed,
        "classified_outcomes": len(recovery_cache),
        "calculation_elapsed_seconds": time.perf_counter() - start,
    }
    return ProbabilitySweepResult(config, rows, metadata)
