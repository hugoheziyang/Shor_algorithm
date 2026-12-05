"""Exact-k readout-flip experiments, averaged uniformly over coprime bases.

The quantum distribution is sampled without a frequency window. Standard
readout flips are applied after clean QPE; Kitaev flips enter adaptive feedback.
"""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
import math
import time

import numpy as np

from graphs.control_error.order_oracle import ExactOrderOracle
from shor_common.classical_post import EkeraPostprocessingConfig

from .initial_slope import (
    MeasurementSlopeConfig,
    _classifier,
    _integer,
    _labels,
    sample_kitaev_paths,
)
from .position_base_averaging import eligible_base_count, sample_filtered_bases


METRICS = (
    "clean_success_probability",
    "standard_success_probability",
    "kitaev_success_probability",
    "standard_loss",
    "kitaev_loss",
    "difference",
)


@dataclass(frozen=True)
class ErrorCountConfig:
    numbers: tuple[int, ...]
    error_counts: tuple[int, ...] = tuple(range(7))
    base_mode: str = "random"
    trials: int = 10000
    seed: int | None = None
    batch_size: int = 1024
    order_filter: str = "all"
    postprocess_modes: tuple[str, ...] = ("one_shot",)
    ekera_config: EkeraPostprocessingConfig = field(
        default_factory=EkeraPostprocessingConfig
    )
    bits: int | None = None

    def __post_init__(self):
        numbers = tuple(_integer(N, "N", 9) for N in self.numbers)
        if not numbers or len(numbers) != len(set(numbers)):
            raise ValueError("numbers must be nonempty and distinct")
        counts = tuple(
            sorted({_integer(k, "error count", 0) for k in self.error_counts})
        )
        if not counts:
            raise ValueError("select at least one error count")
        modes = tuple(dict.fromkeys(self.postprocess_modes))
        if not modes or any(mode not in ("one_shot", "ekera") for mode in modes):
            raise ValueError("postprocess must be one_shot and/or ekera")
        object.__setattr__(self, "numbers", tuple(sorted(numbers)))
        object.__setattr__(self, "error_counts", counts)
        object.__setattr__(self, "postprocess_modes", modes)
        object.__setattr__(self, "trials", _integer(self.trials, "trials", 2))
        object.__setattr__(self, "batch_size", _integer(self.batch_size, "batch size"))
        if self.seed is not None:
            object.__setattr__(self, "seed", _integer(self.seed, "seed", 0))
        if self.bits is not None:
            object.__setattr__(self, "bits", _integer(self.bits, "phase bits"))
        # Validate all instances and parameter bounds before doing any sampling.
        self.tasks()

    def tasks(self):
        tasks = []
        for N in self.numbers:
            oracle = ExactOrderOracle(N)
            if (
                N % 2 == 0
                or sum(oracle.factors.values()) < 2
                or math.gcd(*oracle.factors.values()) > 1
            ):
                raise ValueError(f"N={N} must be an odd composite non-perfect-power")
            t = self.bits if self.bits is not None else 2 * (N - 1).bit_length() + 1
            if self.error_counts[-1] > t:
                raise ValueError(f"N={N}: error count exceeds phase-bit count t={t}")
            for mode in self.postprocess_modes:
                cfg = MeasurementSlopeConfig(
                    N,
                    None,
                    (t,),
                    method="monte-carlo",
                    base_mode=self.base_mode,
                    order_filter=self.order_filter,
                    postprocess_mode=mode,
                    ekera_config=self.ekera_config,
                    trials=self.trials,
                    seed=self.seed,
                    batch_size=self.batch_size,
                )
            if eligible_base_count(oracle, self.order_filter) == 0:
                raise ValueError(f"N={N} has no eligible bases")
            tasks.append((cfg, oracle))
        return tasks


def sample_flip_ranks(size, t, rng):
    """Each row is an independent uniform permutation of 0..t-1.

    ranks < k selects a uniform k-subset, nested across k for paired estimates.
    Columns are measurement positions, numbered MSB first.
    """
    return rng.permuted(np.broadcast_to(np.arange(t), (size, t)), axis=1)


def sample_masked_paths(numerators, order, uniforms, masks):
    """Conditional Kitaev sampling with an arbitrary per-trial readout mask."""
    size, t = uniforms.shape
    if masks.shape != (size, t) or len(numerators) != size:
        raise ValueError("mask, uniform, and eigenphase shapes disagree")
    bits = np.zeros((size, t), dtype=np.int8)
    feedback = np.zeros(size)
    for j in range(t, 0, -1):
        power = pow(2, j - 1, order)
        if order <= math.isqrt(np.iinfo(np.int64).max):
            phase = ((numerators * power) % order) / order
        else:
            phase = np.fromiter(
                ((int(s) * power % order) / order for s in numerators), float, size
            )
        probability_zero = np.cos(np.pi * (phase - feedback)) ** 2
        bits[:, j - 1] = (uniforms[:, j - 1] >= probability_zero) ^ masks[:, j - 1]
        feedback = bits[:, j - 1] / 4 + feedback / 2
    return bits


def error_count_batch(numerators, order, uniforms, ranks, counts, classifiers):
    """Return paired [clean, std, kit, clean-std, clean-kit, std-kit] samples."""
    size, t = uniforms.shape
    clean = sample_kitaev_paths(
        numerators, order, t, np.zeros(size, dtype=int), uniforms
    )

    def classify(bits, classifier):
        return np.fromiter((classifier(int(y)) for y in _labels(bits)), float, size)

    baselines = [classify(clean, classifier) for classifier in classifiers]
    values = np.empty((size, len(counts), len(classifiers), len(METRICS)))
    for index, k in enumerate(counts):
        if k:
            masks = ranks < k
            standard = clean ^ masks
            kitaev = sample_masked_paths(numerators, order, uniforms, masks)
        for mode, (classifier, baseline) in enumerate(
            zip(classifiers, baselines, strict=True)
        ):
            std = classify(standard, classifier) if k else baseline
            kit = classify(kitaev, classifier) if k else baseline
            values[:, index, mode] = np.column_stack(
                (baseline, std, kit, baseline - std, baseline - kit, std - kit)
            )
    return values


class _Moments:
    def __init__(self, shape):
        self.count = 0
        self.total = np.zeros(shape)
        self.squared = np.zeros(shape)

    def add(self, values):
        self.count += len(values)
        self.total += values.sum(axis=0)
        self.squared += np.square(values).sum(axis=0)

    def finish(self):
        mean = self.total / self.count
        variance_of_mean = np.maximum(0, self.squared - self.total**2 / self.count) / (
            self.count * (self.count - 1)
        )
        return mean, variance_of_mean


def _number_experiment(config, cfg, oracle, entropy, progress):
    t = cfg.t_values[0]
    shape = (len(config.error_counts), len(config.postprocess_modes), len(METRICS))
    population = eligible_base_count(oracle, config.order_filter)
    representatives = {}
    base_counts, order_counts = Counter(), Counter()

    def classifiers_for(order, a):
        if order not in representatives:
            fixed = replace(cfg, a=int(a), base_mode="fixed")
            representatives[order] = [
                _classifier(replace(fixed, postprocess_mode=mode), t)
                for mode in config.postprocess_modes
            ]
        return representatives[order]

    def stream(channel):
        return np.random.default_rng(np.random.SeedSequence([entropy, cfg.N, channel]))

    base_rng, phase_rng, measure_rng, mask_rng = [
        stream(channel) for channel in range(4)
    ]

    def batch(order, size, classifiers):
        return error_count_batch(
            phase_rng.integers(order, size=size),
            order,
            measure_rng.random((size, t)),
            sample_flip_ranks(size, t, mask_rng),
            config.error_counts,
            classifiers,
        )

    if config.base_mode == "random":
        moments = _Moments(shape)
        for offset in range(0, config.trials, config.batch_size):
            size = min(config.batch_size, config.trials - offset)
            bases, orders = sample_filtered_bases(
                oracle, size, base_rng, config.order_filter
            )
            base_counts.update(map(int, bases))
            order_counts.update(map(int, orders))
            values = np.empty((size,) + shape)
            for order_value in np.unique(orders):
                order = int(order_value)
                indices = np.flatnonzero(orders == order)
                values[indices] = batch(
                    order, len(indices), classifiers_for(order, bases[indices[0]])
                )
            moments.add(values)
            if progress:
                progress(cfg.N, offset + size, config.trials)
        means, variances = moments.finish()
        draws = config.trials
    else:
        groups = defaultdict(list)
        for a in range(2, cfg.N - 1):
            if math.gcd(a, cfg.N) == 1:
                order = oracle.order(a)
                if config.order_filter == "all" or order & (order - 1):
                    groups[order].append(a)
        means, variances = np.zeros(shape), np.zeros(shape)
        completed, draws = 0, population * config.trials
        for order, bases in sorted(groups.items()):
            # Every base receives trials independent samples. Pooling bases with
            # the same order is distributionally identical at fixed N, including
            # these recovery rules, and retains the stratified sampling variance.
            size_total = len(bases) * config.trials
            moments = _Moments(shape)
            classifiers = classifiers_for(order, bases[0])
            for offset in range(0, size_total, config.batch_size):
                size = min(config.batch_size, size_total - offset)
                moments.add(batch(order, size, classifiers))
                completed += size
                if progress:
                    progress(cfg.N, completed, draws)
            mean, variance = moments.finish()
            weight = len(bases) / population
            means += weight * mean
            variances += weight**2 * variance
            base_counts.update({a: config.trials for a in bases})
            order_counts[order] = size_total
    rows = []
    for index, k in enumerate(config.error_counts):
        for mode_index, mode in enumerate(config.postprocess_modes):
            row = {
                "N": cfg.N,
                "L": (cfg.N - 1).bit_length(),
                "num_phase_bits": t,
                "error_count": k,
                "error_fraction": k / t,
                "postprocess": mode,
                "base_mode": config.base_mode,
                "base_population": population,
                "distinct_bases_sampled": len(base_counts),
                "paired_trials": draws,
                "effective_ekera_order_bit_bound": (
                    cfg.ekera_config.order_bit_bound or (cfg.N - 1).bit_length()
                )
                if mode == "ekera"
                else None,
            }
            for metric_index, metric in enumerate(METRICS):
                value = float(means[index, mode_index, metric_index])
                se = math.sqrt(float(variances[index, mode_index, metric_index]))
                row[metric] = value
                row[metric + "_standard_error"] = se
                row[metric + "_ci95_low"] = value - 1.96 * se
                row[metric + "_ci95_high"] = value + 1.96 * se
            rows.append(row)
    return rows, {"N": cfg.N, "order_draw_counts": dict(sorted(order_counts.items()))}


def average_within_work_bits(number_rows):
    groups = defaultdict(list)
    for row in number_rows:
        groups[(row["L"], row["error_count"], row["postprocess"])].append(row)
    rows = []
    for (L, k, mode), members in sorted(groups.items()):
        count = len(members)
        row = {
            "L": L,
            "error_count": k,
            "postprocess": mode,
            "number_count": count,
            "numbers": sorted(member["N"] for member in members),
            "num_phase_bits": members[0]["num_phase_bits"],
            "error_fraction": members[0]["error_fraction"],
        }
        if len({member["num_phase_bits"] for member in members}) != 1:
            raise ValueError("all N within L must use the same phase-bit count")
        for metric in METRICS:
            value = math.fsum(member[metric] for member in members) / count
            se = (
                math.sqrt(
                    math.fsum(
                        member[metric + "_standard_error"] ** 2 for member in members
                    )
                )
                / count
            )
            row[metric] = value
            row[metric + "_standard_error"] = se
            row[metric + "_ci95_low"] = value - 1.96 * se
            row[metric + "_ci95_high"] = value + 1.96 * se
        row["between_number_difference_std"] = (
            float(np.std([member["difference"] for member in members], ddof=1))
            if count > 1
            else None
        )
        rows.append(row)
    return rows


def run_error_count_sweep(config, progress=None):
    started = time.monotonic()
    entropy = int(np.random.SeedSequence(config.seed).entropy)
    number_rows, records = [], []
    for cfg, oracle in config.tasks():
        rows, record = _number_experiment(config, cfg, oracle, entropy, progress)
        number_rows.extend(rows)
        records.append(record)
    return {
        "schema_version": 1,
        "config": asdict(config),
        "metadata": {
            "seed_entropy": entropy,
            "elapsed_seconds": time.monotonic() - started,
            "base_population": "2 <= a <= N-2, gcd(a,N)=1; uniform over eligible bases after the selected order filter",
            "N_weighting": "equal weight for every supplied N within L",
            "mask_sampling": "uniform k-subsets without replacement within a trial; nested subsets across k",
            "pairing": "shared base, eigenphase s/r, clean path, measurement uniforms, and error mask across implementations and postprocessors",
            "backend": "full-distribution eigenphase conditional sampling; no frequency window or work-register statevector",
            "error_count_definition": "number of physically injected measurement readout flips; Kitaev feedback may alter additional output bits",
            "trials_definition": "per N per k in random mode; per eligible base per k in all mode",
            "uncertainty": "pointwise approximate 95% Monte Carlo intervals; losses and gaps use paired trial differences, all mode uses stratified variances; between-N spread is separate; covariance across k is not exported",
            "order_reuse": "at fixed N, bases sharing r have identical QPE distributions and recovery success classifiers; representatives retain their base multiplicities",
            "identities": [
                "G(1,L) = D_L/t",
                "P_A(p;L) = sum_k binom(t,k)*p**k*(1-p)**(t-k)*P_A[k](L)",
            ],
            "number_records": records,
        },
        "number_rows": number_rows,
        "rows": average_within_work_bits(number_rows),
    }
