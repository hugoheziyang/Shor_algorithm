"""Exact and sampled order-recovery scans for mapped local control faults."""

from dataclasses import dataclass, field
import math
from numbers import Integral
import time

import numpy as np

from shor_common.classical_post import (
    EkeraPostprocessingConfig,
    validate_ekera_postprocessing_config,
)
from shor_common.control_errors import (
    ControlError,
    control_error_location,
    normalize_control_errors,
)
from shor_common.errors import ErrorConfig
from shor_common.modular_unitaries import validate_work_register_size
from shor_common.shor_utils import (
    make_basis_state,
    make_controlled_power_factory,
    recover_order_with_mode,
    validate_postprocess_mode,
)
from shor_one_qubit.kitaev_pe import (
    iterative_pe_round_state,
    iterative_phase_estimation,
)
from shor_standard.analytic_sampling import multiplicative_order
from shor_standard.phase_estimation import (
    control_register_probabilities,
    integer_to_bits,
    standard_phase_estimation_state,
)

from .base_averaging import run_base_averaged_sweep, validate_base_selection


ALGORITHMS = ("standard", "kitaev")
DEFAULT_MAX_AMPLITUDES = 8_000_000
DEFAULT_MAX_EXACT_OUTCOMES = 2**18
Z95 = 1.959963984540054


def _integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


@dataclass(frozen=True)
class SweepConfig:
    N: int
    a: int | None
    num_bits: int
    case: int
    pauli: str = "X"
    region: str | tuple[str, str] = "all"
    method: str = "exact"
    trials: int = 1000
    seed: int | None = None
    postprocess_mode: str = "one_shot"
    ekera_config: EkeraPostprocessingConfig = field(
        default_factory=EkeraPostprocessingConfig
    )
    num_work_qubits: int | None = None
    algorithms: tuple[str, ...] = ALGORITHMS
    max_statevector_amplitudes: int = DEFAULT_MAX_AMPLITUDES
    max_exact_outcomes: int = DEFAULT_MAX_EXACT_OUTCOMES
    num_errors: int = 1
    paulis: tuple[str, str] | None = None
    distinct_qubits: bool = False
    base_mode: str = "fixed"

    def __post_init__(self):
        for name, minimum in (
            ("N", 4),
            ("num_bits", 1),
            ("case", 1),
            ("trials", 1),
            ("max_statevector_amplitudes", 1),
            ("max_exact_outcomes", 1),
            ("num_errors", 1),
        ):
            object.__setattr__(self, name, _integer(getattr(self, name), name, minimum))
        object.__setattr__(
            self, "a", validate_base_selection(self.N, self.a, self.base_mode)
        )
        if self.case not in (1, 2, 3):
            raise ValueError("case must be 1, 2, or 3")
        object.__setattr__(self, "pauli", str(self.pauli).upper())
        if self.pauli not in ("X", "Y", "Z"):
            raise ValueError("pauli must be X, Y, or Z")
        if self.num_errors not in (1, 2):
            raise ValueError("num_errors must be 1 or 2")
        if self.paulis is not None:
            if self.num_errors != 2:
                raise ValueError("--paulis requires --num-errors 2")
            if isinstance(self.paulis, str) or len(self.paulis) != 2:
                raise ValueError("paulis must contain exactly two X/Y/Z operators")
            paulis = tuple(str(pauli).upper() for pauli in self.paulis)
            if any(pauli not in ("X", "Y", "Z") for pauli in paulis):
                raise ValueError("paulis must contain exactly two X/Y/Z operators")
            object.__setattr__(self, "paulis", paulis)
        if self.distinct_qubits and self.num_errors != 2:
            raise ValueError("--distinct-qubits requires --num-errors 2")
        if self.distinct_qubits and self.num_bits == 1:
            raise ValueError("two distinct standard wires require t >= 2")
        if isinstance(self.region, str):
            regions = (self.region,)
        elif isinstance(self.region, (tuple, list)) and len(self.region) in (1, 2):
            regions = tuple(self.region)
        else:
            raise ValueError(
                "region must contain one value or two values in error order"
            )
        if any(region not in ("all", "3A", "3B") for region in regions):
            raise ValueError("region must be all, 3A, or 3B")
        if len(regions) == 2 and (self.num_errors != 2 or self.case != 3):
            raise ValueError("two region values require --case 3 --num-errors 2")
        if self.case != 3 and regions != ("all",):
            raise ValueError("--region 3A/3B is only applicable to case 3")
        if self.case == 3 and "3B" in regions and self.num_bits == 1:
            raise ValueError("case 3B has no sites for t=1")
        object.__setattr__(
            self, "region", regions[0] if len(set(regions)) == 1 else regions
        )
        if self.method not in ("exact", "monte-carlo"):
            raise ValueError("method must be exact or monte-carlo")
        if self.seed is not None:
            object.__setattr__(self, "seed", _integer(self.seed, "seed", 0))
        if isinstance(self.algorithms, str) or not self.algorithms:
            raise ValueError("select at least one algorithm: standard, kitaev")
        algorithms = tuple(dict.fromkeys(self.algorithms))
        if any(algorithm not in ALGORITHMS for algorithm in algorithms):
            raise ValueError("algorithms must be standard and/or kitaev")
        object.__setattr__(self, "algorithms", algorithms)
        validate_postprocess_mode(self.postprocess_mode)
        object.__setattr__(
            self,
            "ekera_config",
            validate_ekera_postprocessing_config(self.ekera_config),
        )
        if self.num_work_qubits is not None:
            _integer(self.num_work_qubits, "num_work_qubits")
        work_bits = validate_work_register_size(self.N, self.num_work_qubits)
        object.__setattr__(self, "num_work_qubits", work_bits)
        for algorithm in algorithms:
            controls = 2**self.num_bits if algorithm == "standard" else 2
            required = controls * 2**work_bits
            if required > self.max_statevector_amplitudes:
                advice = (
                    "Monte Carlo still uses the full standard statevector; select "
                    "--algorithm kitaev for a larger-t sampled run."
                    if algorithm == "standard"
                    else "Select a smaller work register or instance."
                )
                raise ValueError(
                    f"{algorithm} requires {required:,} statevector amplitudes; limit is "
                    f"{self.max_statevector_amplitudes:,}. {advice}"
                )
        if self.method == "exact" and 2**self.num_bits > self.max_exact_outcomes:
            raise ValueError(
                f"exact calculation has {2**self.num_bits:,} possible outcomes per location; "
                f"limit is {self.max_exact_outcomes:,}. Use --method monte-carlo or "
                "explicitly increase --max-exact-outcomes."
            )

    @property
    def error_paulis(self):
        return (
            self.paulis if self.paulis is not None else (self.pauli,) * self.num_errors
        )

    @property
    def error_regions(self):
        return (
            (self.region,) * self.num_errors
            if isinstance(self.region, str)
            else self.region
        )

    @property
    def region_token(self):
        return self.region if isinstance(self.region, str) else "-".join(self.region)


def scan_errors(config: SweepConfig, error_number=1) -> tuple[ControlError, ...]:
    if error_number not in range(1, config.num_errors + 1):
        raise ValueError("error_number must identify a configured error")
    pauli = config.error_paulis[error_number - 1]
    region = config.error_regions[error_number - 1]
    if config.case in (1, 2):
        return tuple(
            ControlError(config.case, k, pauli) for k in range(1, config.num_bits + 1)
        )
    errors = (
        ControlError(3, k, pauli, local_index)
        for k in range(1, config.num_bits + 1)
        for local_index in range(1, config.num_bits + 1)
    )
    return tuple(
        error
        for error in errors
        if region == "all"
        or control_error_location(error, config.num_bits)["region"] == region
    )


def pair_axis_errors(config: SweepConfig, error_number=1) -> tuple[ControlError, ...]:
    """Case 3 orders all 3A sites before all 3B sites; each group is (k,l) ordered."""
    errors = scan_errors(config, error_number)
    if config.case == 3:
        errors = tuple(
            sorted(
                errors,
                key=lambda error: (
                    control_error_location(error, config.num_bits)["region"],
                    error.k,
                    error.l,
                ),
            )
        )
    return errors


def pair_site_lookup(config: SweepConfig, error_number=1) -> list[dict]:
    lookup = []
    for index, error in enumerate(pair_axis_errors(config, error_number), 1):
        location = control_error_location(error, config.num_bits)
        location.pop("pauli")
        location.setdefault("l", None)
        lookup.append({"axis_index": index, **location})
    return lookup


def _faults(error):
    """Accept the existing one-fault API as well as ordered fault tuples."""
    if error is None:
        return ()
    if isinstance(error, ControlError):
        return (error,)
    return normalize_control_errors(error)


def _normalized_probabilities(probabilities):
    probabilities = np.asarray(probabilities, dtype=float)
    total = float(np.sum(probabilities))
    if (
        not np.all(np.isfinite(probabilities))
        or np.any(probabilities < 0)
        or not math.isclose(total, 1.0, abs_tol=1e-10, rel_tol=1e-10)
    ):
        raise RuntimeError(f"circuit probabilities are not normalized: total={total}")
    return probabilities / total


def exact_kitaev_probabilities(work, power_factory, num_bits, error=None):
    """Enumerate unnormalized branch states; no sampling or probability pruning."""
    probabilities = np.zeros(2**num_bits)
    bits = [None] * num_bits
    error_config = ErrorConfig(control_errors=_faults(error))

    def visit(round_index, branch_work, label):
        weight = float(np.vdot(branch_work, branch_work).real)
        if weight == 0.0:
            return
        if round_index == 0:
            probabilities[label] = weight
            return
        state = iterative_pe_round_state(
            branch_work,
            power_factory(2 ** (round_index - 1)),
            round_index,
            num_bits,
            bits,
            error_config=error_config,
        )
        for bit in (0, 1):
            bits[round_index - 1] = bit
            visit(
                round_index - 1, state[bit], label | (bit << (num_bits - round_index))
            )
        bits[round_index - 1] = None

    visit(num_bits, work, 0)
    return _normalized_probabilities(probabilities)


@dataclass(frozen=True)
class Estimate:
    probability: float
    standard_error: float
    ci95_low: float
    ci95_high: float
    trials: int | None = None
    successes: int | None = None

    def to_dict(self):
        return {
            "success_probability": self.probability,
            "standard_error": self.standard_error,
            "ci95_low": self.ci95_low,
            "ci95_high": self.ci95_high,
            "trials": self.trials,
            "successful_trials": self.successes,
        }


def sampled_estimate(successes, trials):
    """Binomial estimate with a Wilson 95% interval, including endpoints 0 and 1."""
    trials = _integer(trials, "trials")
    successes = _integer(successes, "successes", 0)
    if successes > trials:
        raise ValueError("successes must not exceed trials")
    probability = successes / trials
    z2 = Z95**2
    denominator = 1 + z2 / trials
    center = (probability + z2 / (2 * trials)) / denominator
    radius = (
        Z95
        * math.sqrt(probability * (1 - probability) / trials + z2 / (4 * trials**2))
        / denominator
    )
    return Estimate(
        probability,
        math.sqrt(probability * (1 - probability) / trials),
        0.0 if successes == 0 else max(0.0, center - radius),
        1.0 if successes == trials else min(1.0, center + radius),
        trials,
        successes,
    )


def difference_estimate(standard, kitaev):
    """Standard minus Kitaev; independent samples, Wilson/Newcombe interval."""
    delta = standard.probability - kitaev.probability
    low = delta - math.hypot(
        standard.probability - standard.ci95_low, kitaev.ci95_high - kitaev.probability
    )
    high = delta + math.hypot(
        standard.ci95_high - standard.probability, kitaev.probability - kitaev.ci95_low
    )
    return Estimate(
        delta,
        math.hypot(standard.standard_error, kitaev.standard_error),
        max(-1.0, low),
        min(1.0, high),
        standard.trials,
    )


@dataclass
class SweepResult:
    config: SweepConfig
    rows: list[dict]
    metadata: dict


class RecoveryEvaluator:
    """Reuse the same classical outcome classification throughout a sweep."""

    def __init__(self, config):
        self.config = config
        self.true_order = multiplicative_order(config.a, config.N)
        self.work = make_basis_state(1, 2**config.num_work_qubits)
        self.power_factory = make_controlled_power_factory(
            config.a,
            config.N,
            num_work_qubits=config.num_work_qubits,
        )
        self.recovery_cache = {}
        self.seed_entropy = (
            int(np.random.SeedSequence(config.seed).entropy)
            if config.method == "monte-carlo"
            else None
        )

    def is_success(self, outcome):
        outcome = int(outcome)
        if outcome not in self.recovery_cache:
            order = recover_order_with_mode(
                integer_to_bits(outcome, self.config.num_bits),
                self.config.a,
                self.config.N,
                self.config.postprocess_mode,
                self.config.ekera_config,
            )
            self.recovery_cache[outcome] = order == self.true_order
        return self.recovery_cache[outcome]

    def rng_for(self, algorithm, error):
        # Stable keys make results independent of scan order or region selection.
        faults = _faults(error)
        if len(faults) > 1:
            key = (
                ALGORITHMS.index(algorithm),
                4,
                len(faults),
                *(
                    item
                    for fault in faults
                    for item in (
                        fault.case,
                        fault.k,
                        fault.l or 0,
                        ("X", "Y", "Z").index(fault.pauli) + 1,
                    )
                ),
            )
            return np.random.default_rng(
                np.random.SeedSequence(self.seed_entropy, spawn_key=key)
            )
        error = faults[0] if faults else None
        key = (
            (ALGORITHMS.index(algorithm), 0, 0, 0, 0)
            if error is None
            else (
                ALGORITHMS.index(algorithm),
                error.case,
                error.k,
                error.l or 0,
                ("X", "Y", "Z").index(error.pauli) + 1,
            )
        )
        return np.random.default_rng(
            np.random.SeedSequence(self.seed_entropy, spawn_key=key)
        )

    def probabilities(self, algorithm, error=None):
        config = ErrorConfig(control_errors=_faults(error))
        if algorithm == "standard":
            state = standard_phase_estimation_state(
                self.work,
                self.power_factory,
                self.config.num_bits,
                error_config=config,
            )
            return _normalized_probabilities(control_register_probabilities(state))
        if algorithm == "kitaev":
            return exact_kitaev_probabilities(
                self.work, self.power_factory, self.config.num_bits, error
            )
        raise ValueError("algorithm must be standard or kitaev")

    def estimate(self, algorithm, error=None):
        config = self.config
        if config.method == "exact":
            probabilities = self.probabilities(algorithm, error)
            success = math.fsum(
                float(probabilities[y])
                for y in np.flatnonzero(probabilities)
                if self.is_success(y)
            )
            success = min(1.0, max(0.0, success))
            return Estimate(success, 0.0, success, success)
        rng = self.rng_for(algorithm, error)
        if algorithm == "standard":
            # One quantum evolution per site, regardless of the number of shots.
            outcomes = rng.choice(
                2**config.num_bits,
                size=config.trials,
                p=self.probabilities(algorithm, error),
            )
            labels, counts = np.unique(outcomes, return_counts=True)
            successes = sum(
                int(count)
                for label, count in zip(labels, counts)
                if self.is_success(label)
            )
        elif algorithm == "kitaev":
            # No full 2**t distribution is built in this sampled path.
            fault_config = ErrorConfig(control_errors=_faults(error))
            successes = 0
            for _ in range(config.trials):
                bits, _, _ = iterative_phase_estimation(
                    self.work,
                    self.power_factory,
                    config.num_bits,
                    rng=rng,
                    error_config=fault_config,
                )
                label = 0
                for bit in bits:
                    label = (label << 1) | bit
                successes += self.is_success(label)
        else:
            raise ValueError("algorithm must be standard or kitaev")
        return sampled_estimate(successes, config.trials)


def run_sweep(config: SweepConfig, progress=None) -> SweepResult:
    if config.base_mode == "all":
        return run_base_averaged_sweep(config, run_sweep, SweepResult, progress)
    if config.num_errors == 2:
        return run_pair_sweep(config, progress)
    start = time.perf_counter()
    errors = scan_errors(config)
    evaluator = RecoveryEvaluator(config)
    rows = []
    completed = 0
    total = (len(errors) + 1) * len(config.algorithms)
    for error in (None, *errors):
        location = (
            control_error_location(error, config.num_bits)
            if error
            else {
                "case": 0,
                "region": "clean",
                "k": None,
                "l": None,
                "pauli": "",
                "site_label": None,
                "standard_location": "no control error",
                "kitaev_round": None,
                "kitaev_position": "no control error",
            }
        )
        common = {
            "N": config.N,
            "a": config.a,
            "true_order": evaluator.true_order,
            "num_phase_bits": config.num_bits,
            "num_work_qubits": config.num_work_qubits,
            "method": config.method,
            "postprocess": config.postprocess_mode,
            "is_baseline": error is None,
            **location,
        }
        common["potentially_distinguishing"] = bool(
            error is not None
            and error.case == 3
            and error.l >= config.num_bits - error.k + 3
        )
        estimates = {}
        for algorithm in config.algorithms:
            estimate = evaluator.estimate(algorithm, error)
            estimates[algorithm] = estimate
            rows.append({**common, "algorithm": algorithm, **estimate.to_dict()})
            completed += 1
            if progress is not None:
                progress(completed, total, algorithm, error)
        if set(estimates) == set(ALGORITHMS):
            rows.append(
                {
                    **common,
                    "algorithm": "difference",
                    **difference_estimate(
                        estimates["standard"], estimates["kitaev"]
                    ).to_dict(),
                }
            )
    return SweepResult(
        config, rows, _sweep_metadata(config, evaluator, len(errors), start)
    )


def _sweep_metadata(config, evaluator, site_count, start):
    return {
        "N": config.N,
        "a": config.a,
        "true_order": evaluator.true_order,
        "num_phase_bits": config.num_bits,
        "num_work_qubits": config.num_work_qubits,
        "case": config.case,
        "region": config.region,
        "regions": list(config.error_regions),
        "pauli": config.pauli if config.num_errors == 1 else None,
        "num_errors": config.num_errors,
        "paulis": list(config.error_paulis),
        "method": config.method,
        "algorithms": list(config.algorithms),
        "trials_per_algorithm_per_site": config.trials
        if config.method == "monte-carlo"
        else None,
        "requested_seed": config.seed,
        "seed_entropy": evaluator.seed_entropy,
        "postprocess": config.postprocess_mode,
        "ekera_config": config.ekera_config.to_dict()
        if config.postprocess_mode == "ekera"
        else None,
        "success_definition": "recovered order equals the true multiplicative order",
        "difference_definition": "standard minus kitaev",
        "confidence_intervals": "Wilson 95%; independent-sample Newcombe for differences"
        if config.method == "monte-carlo"
        else "not sampled; numerical probabilities",
        "standard_backend": "statevector",
        "max_statevector_amplitudes": config.max_statevector_amplitudes,
        "max_exact_outcomes": config.max_exact_outcomes,
        "site_count": site_count,
        "classified_outcomes": len(evaluator.recovery_cache),
        "calculation_elapsed_seconds": time.perf_counter() - start,
    }


def _pair_location(first, second, index1, index2, num_bits):
    fields = (
        "k",
        "l",
        "pauli",
        "region",
        "site_label",
        "standard_location",
        "kitaev_round",
        "kitaev_position",
    )
    row = {"axis_index1": index1, "axis_index2": index2}
    for number, error in enumerate((first, second), 1):
        location = control_error_location(error, num_bits) if error else {}
        row.update({f"{name}{number}": location.get(name) for name in fields})
        row[f"potentially_distinguishing{number}"] = bool(
            error and error.case == 3 and error.l >= num_bits - error.k + 3
        )
    row["region"] = f"{row['region1']}-{row['region2']}" if first else "clean"
    return row


def run_pair_sweep(config: SweepConfig, progress=None) -> SweepResult:
    """Full ordered pair map; identical-Pauli mirrored cells share estimates."""
    if config.base_mode == "all":
        return run_base_averaged_sweep(config, run_pair_sweep, SweepResult, progress)
    start = time.perf_counter()
    evaluator = RecoveryEvaluator(config)
    sites1 = pair_axis_errors(config, 1)
    sites2 = pair_axis_errors(config, 2)
    width, height = len(sites1), len(sites2)
    rows, cache = [], {}
    completed = 0
    total = (width * height + 1) * len(config.algorithms)
    symmetric = config.error_paulis[0] == config.error_paulis[1]
    evaluated = masked = reused_pairs = 0
    base = {
        "N": config.N,
        "a": config.a,
        "true_order": evaluator.true_order,
        "num_phase_bits": config.num_bits,
        "num_work_qubits": config.num_work_qubits,
        "method": config.method,
        "postprocess": config.postprocess_mode,
        "num_errors": 2,
    }

    def add_cell(first, second, index1, index2):
        nonlocal completed, evaluated, masked, reused_pairs
        baseline = first is None
        is_masked = bool(
            not baseline and config.distinct_qubits and first.k == second.k
        )
        common = {
            **base,
            "case": 0 if baseline else config.case,
            "is_baseline": baseline,
            "is_masked": is_masked,
            **_pair_location(first, second, index1, index2, config.num_bits),
        }
        faults = () if baseline else (first, second)
        if symmetric:
            faults = tuple(
                sorted(faults, key=lambda fault: (fault.case, fault.k, fault.l or 0))
            )
        reused = faults in cache
        if is_masked:
            masked += 1
        elif not baseline and reused:
            reused_pairs += 1
        elif not baseline and not reused:
            evaluated += 1
        estimates = {} if is_masked else cache.get(faults, {})
        for algorithm in config.algorithms:
            if is_masked:
                data = {
                    "success_probability": None,
                    "standard_error": None,
                    "ci95_low": None,
                    "ci95_high": None,
                    "trials": None,
                    "successful_trials": None,
                }
            else:
                if algorithm not in estimates:
                    estimates[algorithm] = evaluator.estimate(algorithm, faults)
                data = estimates[algorithm].to_dict()
            rows.append({**common, "algorithm": algorithm, **data})
            completed += 1
            if progress is not None:
                progress(completed, total, algorithm, faults or None)
        if not is_masked:
            cache[faults] = estimates
        if set(config.algorithms) == set(ALGORITHMS):
            data = (
                {
                    "success_probability": None,
                    "standard_error": None,
                    "ci95_low": None,
                    "ci95_high": None,
                    "trials": None,
                    "successful_trials": None,
                }
                if is_masked
                else difference_estimate(
                    estimates["standard"], estimates["kitaev"]
                ).to_dict()
            )
            rows.append({**common, "algorithm": "difference", **data})

    add_cell(None, None, None, None)
    for index2, second in enumerate(sites2, 1):
        for index1, first in enumerate(sites1, 1):
            add_cell(first, second, index1, index2)
    lookup1 = pair_site_lookup(config, 1)
    lookup2 = pair_site_lookup(config, 2)
    shared_lookup = lookup1 == lookup2
    lookup = (
        lookup1
        if shared_lookup
        else [
            {"error_number": number, "axis": axis, **item}
            for number, axis, items in (
                (1, "horizontal", lookup1),
                (2, "vertical", lookup2),
            )
            for item in items
        ]
    )
    metadata = _sweep_metadata(config, evaluator, width, start)
    metadata.update(
        {
            "site_count1": width,
            "site_count2": height,
            "pair_grid_shape": [height, width],
            "pair_count": width * height,
            "masked_pair_count": masked,
            "evaluated_pair_count": evaluated,
            "distinct_qubits": config.distinct_qubits,
            "same_wire_pairs_included": not config.distinct_qubits,
            "symmetric_estimates_reused": reused_pairs > 0,
            "reused_pair_count": reused_pairs,
            "trials_per_algorithm_per_pair": config.trials
            if config.method == "monte-carlo"
            else None,
            "region_filter_applies_to": "both errors"
            if isinstance(config.region, str)
            else "per error",
            "axis_ordering": "3A then 3B; k then l within each group"
            if config.case == 3
            else "k",
            "horizontal_axis": "error 1 location",
            "vertical_axis": "error 2 location",
            "site_lookup": lookup,
            "site_lookup1": lookup1,
            "site_lookup2": lookup2,
            "site_lookup_layout": "shared" if shared_lookup else "per-error",
        }
    )
    return SweepResult(config, rows, metadata)
