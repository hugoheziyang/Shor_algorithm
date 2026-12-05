"""Monte Carlo Q over configured N, with fresh uniform coprime bases per trial."""

from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from shor_common.classical_post import (
    EkeraPostprocessingConfig,
    validate_ekera_postprocessing_config,
)
from shor_common.control_errors import ControlError, control_error_location
from shor_common.shor_utils import recover_order_with_mode, validate_postprocess_mode
from shor_standard.phase_estimation import integer_to_bits

from .average_loss_sampling import _PairedMoments, _labels, _result_row
from .common import _integer
from .order_oracle import (
    ExactOrderOracle,
    eligible_base_count,
    sample_coprime_bases,
    sample_filtered_bases,
    validate_order_filter,
)
from .probability_sweep import noise_model_version
from .single_x_sampling import single_pauli_paths
from .pauli_sites import (
    candidate_count,
    candidate_specs,
    compiled_spec_location,
    count_formulas,
    compiled_ratio_formula,
)


def load_numbers(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    numbers = value.get("numbers") if isinstance(value, dict) else value
    if not isinstance(numbers, list):
        raise ValueError("numbers config must contain a list under 'numbers'")
    return tuple(numbers)


@dataclass(frozen=True)
class NumberSweepConfig:
    numbers: tuple[int, ...]
    trials: int = 10_000
    kitaev_models: tuple[str, ...] = ("expanded", "compiled")
    postprocess_mode: str = "one_shot"
    ekera_config: EkeraPostprocessingConfig = field(
        default_factory=EkeraPostprocessingConfig
    )
    seed: int | None = None
    batch_size: int = 1024
    zero_slope_tolerance: float = 1e-10
    pauli: str = "X"
    order_filter: str = "all"

    def __post_init__(self):
        candidate_count(1, "compiled", self.pauli)
        validate_order_filter(self.order_filter)
        numbers = tuple(_integer(N, "N", 4) for N in self.numbers)
        if not numbers or len(set(numbers)) != len(numbers):
            raise ValueError("numbers must be a nonempty list without duplicates")
        if any(N in (4, 6) for N in numbers):
            raise ValueError("N=4 and N=6 have no eligible bases in 2 <= a <= N-2")
        if any(N > np.iinfo(np.int64).max for N in numbers):
            raise ValueError(
                "N must fit a signed 64-bit integer for eigenphase sampling"
            )
        object.__setattr__(self, "numbers", tuple(sorted(numbers)))
        models = (
            (self.kitaev_models,)
            if isinstance(self.kitaev_models, str)
            else tuple(dict.fromkeys(self.kitaev_models))
        )
        if not models or any(model not in ("expanded", "compiled") for model in models):
            raise ValueError("select expanded and/or compiled Kitaev")
        object.__setattr__(self, "kitaev_models", models)
        object.__setattr__(self, "trials", _integer(self.trials, "trials per N", 2))
        object.__setattr__(self, "batch_size", _integer(self.batch_size, "batch_size"))
        if self.seed is not None:
            object.__setattr__(self, "seed", _integer(self.seed, "seed", 0))
        object.__setattr__(
            self, "postprocess_mode", validate_postprocess_mode(self.postprocess_mode)
        )
        object.__setattr__(
            self,
            "ekera_config",
            validate_ekera_postprocessing_config(self.ekera_config),
        )
        tolerance = float(self.zero_slope_tolerance)
        if (
            isinstance(self.zero_slope_tolerance, bool)
            or not math.isfinite(tolerance)
            or tolerance < 0
        ):
            raise ValueError("zero_slope_tolerance must be finite and nonnegative")
        object.__setattr__(self, "zero_slope_tolerance", tolerance)


@dataclass
class NumberSweepResult:
    config: NumberSweepConfig
    rows: list[dict]
    base_rows: list[dict]
    site_rows: list[dict]
    metadata: dict


def draw_site_indices(counts, size, streams):
    """Separate RNG streams enforce independent locations for every branch."""
    return {
        model: streams[model].integers(count, size=size)
        for model, count in counts.items()
    }


def _sample_branches(numerators, order, t, uniforms, specifications, pauli="X"):
    zero = np.zeros(len(numerators), dtype=np.int64)
    clean, _ = single_pauli_paths(
        numerators, order, t, zero, zero, zero, uniforms=uniforms, pauli=pauli
    )
    paths = {"clean": _labels(clean)}
    for model, specs in specifications.items():
        case, wire, slot = specs.T
        bits, _ = single_pauli_paths(
            numerators, order, t, case, wire, slot, uniforms=uniforms, pauli=pauli
        )
        paths[model] = _labels(bits)
    return paths


def _append_site_counts(rows, N, t, model, original, coherent, counts, pauli="X"):
    for index in np.flatnonzero(counts):
        case, wire, slot = map(int, original[index])
        if model == "compiled":
            region, round_index, gap = compiled_spec_location(original[index], t)
            k, local_slot = None, None
        else:
            region = control_error_location(
                ControlError(case, wire, pauli, slot or None), t
            )["region"]
            round_index = t + 1 - wire if case in (1, 2) else wire
            gap = "after_h" if model == "expanded" and region == "3B" else ""
            k, local_slot = wire, slot or None
        rows.append(
            {
                "N": N,
                "pauli": pauli,
                "num_phase_bits": t,
                "algorithm": "standard" if model == "standard" else "kitaev",
                "kitaev_model": "" if model == "standard" else model,
                "region": region,
                "case": case,
                "k": k,
                "l": local_slot,
                "kitaev_round": round_index,
                "gap": gap,
                "coherent_case": int(coherent[index, 0]),
                "coherent_wire": int(coherent[index, 1]),
                "coherent_slot": int(coherent[index, 2]) or None,
                "sampled_trials": int(counts[index]),
                "site_sampling_probability": 1 / len(original),
            }
        )


def run_number_sweep(config, progress=None):
    start = time.perf_counter()
    entropy = int(np.random.SeedSequence(config.seed).entropy)
    rows, base_rows, site_rows, number_records = [], [], [], []
    completed = sampled_paths = 0
    total = len(config.numbers) * config.trials
    for N in config.numbers:
        point_start = time.perf_counter()
        L = (N - 1).bit_length()
        t = 2 * L + 1
        oracle = ExactOrderOracle(N)
        eligible = eligible_base_count(oracle, config.order_filter)
        base_counts = Counter()
        model_names = ("standard", *config.kitaev_models)
        specs = {
            model: candidate_specs(t, model, config.pauli) for model in model_names
        }
        histograms = {
            model: np.zeros(len(specs[model][0]), dtype=np.int64)
            for model in model_names
        }
        channel = {"standard": 3, "expanded": 4, "compiled": 5}
        streams = {
            model: np.random.default_rng(
                np.random.SeedSequence([entropy, N, channel[model]])
            )
            for model in model_names
        }
        base_rng, phase_rng, measurement_rng = [
            np.random.default_rng(np.random.SeedSequence([entropy, N, index]))
            for index in range(3)
        ]
        moments = {model: _PairedMoments() for model in config.kitaev_models}

        @lru_cache(maxsize=65536)
        def success(a, label):
            return (
                recover_order_with_mode(
                    integer_to_bits(label, t),
                    a,
                    N,
                    config.postprocess_mode,
                    config.ekera_config,
                )
                == oracle.cache[a]
            )

        for offset in range(0, config.trials, config.batch_size):
            size = min(config.batch_size, config.trials - offset)
            bases = (
                sample_coprime_bases(N, size, base_rng)
                if config.order_filter == "all"
                else sample_filtered_bases(oracle, size, base_rng)
            )
            unique, counts = np.unique(bases, return_counts=True)
            base_counts.update(
                {int(a): int(count) for a, count in zip(unique, counts, strict=True)}
            )
            orders = np.fromiter(
                (oracle.order(int(a)) for a in bases), dtype=np.int64, count=size
            )
            uniforms = measurement_rng.random((size, t))
            indices = draw_site_indices(
                {model: len(specs[model][0]) for model in model_names}, size, streams
            )
            selected = {model: specs[model][1][indices[model]] for model in model_names}
            for model in model_names:
                np.add.at(histograms[model], indices[model], 1)
            successes = {
                name: np.empty(size, dtype=float) for name in ("clean", *model_names)
            }
            # Grouping only batches vector operations. Every trial has its
            # own fresh base, eigenphase and uniforms; no sampled path is
            # reused as an additional independent observation.
            for order in np.unique(orders):
                positions = np.flatnonzero(orders == order)
                numerators = phase_rng.integers(int(order), size=len(positions))
                paths = _sample_branches(
                    numerators,
                    int(order),
                    t,
                    uniforms[positions],
                    {model: selected[model][positions] for model in model_names},
                    pauli=config.pauli,
                )
                for name, labels in paths.items():
                    successes[name][positions] = np.fromiter(
                        (
                            success(int(a), int(label))
                            for a, label in zip(bases[positions], labels, strict=True)
                        ),
                        dtype=float,
                        count=len(positions),
                    )
            for model in config.kitaev_models:
                moments[model].add(
                    np.column_stack(
                        (successes["clean"], successes["standard"], successes[model])
                    )
                )
            completed += size
            sampled_paths += size * (2 + len(config.kitaev_models))
            if progress is not None:
                progress(completed, total, N, t)
        for a, count in sorted(base_counts.items()):
            base_rows.append(
                {
                    "N": N,
                    "pauli": config.pauli,
                    "L": L,
                    "num_phase_bits": t,
                    "a": a,
                    "true_order": oracle.cache[a],
                    "sampled_trials": count,
                }
            )
        point = SimpleNamespace(
            N=N,
            base_mode="random",
            postprocess_mode=config.postprocess_mode,
            trials=config.trials,
            zero_slope_tolerance=config.zero_slope_tolerance,
            pauli=config.pauli,
        )
        for model in config.kitaev_models:
            probabilities, mean, covariance = moments[model].finish()
            row = _result_row(
                point,
                None,
                None,
                t,
                len(base_counts),
                probabilities,
                mean,
                covariance,
                model=model,
            )
            row.pop("trials_per_base")
            row.update(
                L=L,
                trials_per_N=config.trials,
                eligible_base_count=eligible,
                sampled_distinct_bases=len(base_counts),
                order_filter=config.order_filter,
            )
            rows.append(row)
        for model in model_names:
            _append_site_counts(
                site_rows,
                N,
                t,
                model,
                *specs[model],
                histograms[model],
                pauli=config.pauli,
            )
        number_records.append(
            {
                "N": N,
                "L": L,
                "num_phase_bits": t,
                "trials": config.trials,
                "eligible_base_count": eligible,
                "sampled_distinct_bases": len(base_counts),
                "sampled_orders": sorted({oracle.cache[a] for a in base_counts}),
                "N_factorization": {
                    str(prime): exponent for prime, exponent in oracle.factors.items()
                },
                "order_algorithm": "factor phi(N), then remove prime factors with exact modular-power tests",
                "order_cache_hits": oracle.cache_hits,
                "elapsed_seconds": time.perf_counter() - point_start,
            }
        )
        success.cache_clear()
    metadata = {
        "numbers": list(config.numbers),
        "number_records": number_records,
        "method": "monte-carlo",
        "trials_per_N": config.trials,
        "seed": config.seed,
        "seed_entropy": entropy,
        "batch_size": config.batch_size,
        "kitaev_models": list(config.kitaev_models),
        "model_versions": {
            model: noise_model_version(model) for model in config.kitaev_models
        },
        "postprocess": config.postprocess_mode,
        "ekera_config": config.ekera_config.to_dict()
        if config.postprocess_mode == "ekera"
        else None,
        "phase_bit_rule": "L=ceil(log2(N))=(N-1).bit_length(); t=2*L+1",
        "order_filter": config.order_filter,
        "base_sampling": "fresh uniform coprime base per trial, with replacement, 2 <= a <= N-2"
        + (
            ", conditioned on non-power-of-two order"
            if config.order_filter != "all"
            else ""
        )
        + "; rejection sampling without enumerating eligible bases",
        "location_sampling": "independent uniform candidate sites for standard and each Kitaev model; separate RNG streams; no shared original site draw",
        "pairing": "same N, base, eigenphase and measurement uniforms across branches; independent trials",
        "expanded_mapping": "independently draw an original opportunity; every X 3B maps to earliest post-H coherent slot on its wire, preserving multiplicity; Z 3B is structurally harmless and excluded from candidates",
        "compiled_measurement_gap": "excluded",
        "candidate_site_counts": count_formulas(config.pauli),
        "slope_ratio_relation": {
            "expanded": "L_std/L_Kit=Q",
            "compiled": "L_std/L_Kit=" + compiled_ratio_formula(config.pauli),
        },
        "estimator": "ratio of mean paired recovery losses over random-base trials; no averaging of individual base ratios",
        "uncertainty": "pointwise approximate 95% Fieller intervals from covariance of independent paired trials, including base selection",
        "backend": f"sequential single-{config.pauli} sampling of the full output distributions, no statevector or frequency-window truncation",
        "pauli": config.pauli,
        "cases": [1, 2, 3],
        "region": "all",
        "P0_normalization": False,
        "zero_slope_tolerance": config.zero_slope_tolerance,
        "sampled_quantum_paths": sampled_paths,
        "base_data_kind": "sampled base counts and exact orders; total counts per N equal trials_per_N",
        "site_data_kind": "sampled opportunity counts; standard draw is shared across comparisons but independent of every Kitaev draw",
        "calculation_elapsed_seconds": time.perf_counter() - start,
    }
    return NumberSweepResult(config, rows, base_rows, site_rows, metadata)
