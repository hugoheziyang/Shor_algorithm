"""Monte Carlo recovery baselines and unbiased single-rotation initial slopes."""

from dataclasses import dataclass, field
from functools import lru_cache
import math

import numpy as np

from shor_common.classical_post import (
    EkeraPostprocessingConfig,
    validate_ekera_postprocessing_config,
)
from shor_common.shor_utils import recover_order_with_mode, validate_postprocess_mode
from graphs.control_error.order_oracle import ExactOrderOracle, sample_coprime_bases

from .base_sampling import validate_base_selection
from .order_filters import eligible_base_count, sample_filtered_bases
from .rotation_sampling import (
    bits_to_labels,
    integer,
    probability_from_sigma,
    rotation_paths,
    rotation_sites,
    sigma_from_probability,
)


Z95 = 1.959963984540054


@dataclass(frozen=True)
class TrajectoryConfig:
    N: int
    t: int
    a: int | None = None
    base_mode: str = "random"
    trials: int = 10000
    batch_size: int = 512
    seed: int | None = None
    postprocess_mode: str = "one_shot"
    ekera_config: EkeraPostprocessingConfig = field(
        default_factory=EkeraPostprocessingConfig
    )
    order_filter: str = "all"

    def __post_init__(self):
        for name in ("N", "t", "batch_size"):
            object.__setattr__(self, name, integer(getattr(self, name), name))
        object.__setattr__(self, "trials", integer(self.trials, "trials", 2))
        if self.N > np.iinfo(np.int64).max:
            raise ValueError("N must fit a signed 64-bit integer")
        object.__setattr__(
            self,
            "a",
            validate_base_selection(
                self.N, self.a, self.t, self.base_mode, self.order_filter
            ),
        )
        object.__setattr__(
            self, "postprocess_mode", validate_postprocess_mode(self.postprocess_mode)
        )
        object.__setattr__(
            self,
            "ekera_config",
            validate_ekera_postprocessing_config(self.ekera_config),
        )
        if self.seed is not None:
            object.__setattr__(self, "seed", integer(self.seed, "seed", 0))


class Moments:
    """Streaming means and covariance of the estimated means."""

    def __init__(self, dimension):
        self.count = 0
        self.total = np.zeros(dimension)
        self.cross = np.zeros((dimension, dimension))

    def add(self, values):
        values = np.asarray(values, dtype=float)
        self.count += len(values)
        self.total += values.sum(axis=0)
        self.cross += values.T @ values

    def finish(self):
        mean = self.total / self.count
        covariance = (self.cross - np.outer(self.total, self.total) / self.count) / (
            self.count * (self.count - 1)
        )
        covariance = (covariance + covariance.T) / 2
        covariance[np.diag_indices_from(covariance)] = np.maximum(
            0, covariance.diagonal()
        )
        return mean, covariance


def estimate(value, variance, *, probability=False):
    error = math.sqrt(max(0.0, float(variance)))
    low, high = value - Z95 * error, value + Z95 * error
    if probability:
        low, high = max(0.0, low), min(1.0, high)
    return {
        "value": float(value),
        "standard_error": error,
        "ci95_low": float(low),
        "ci95_high": float(high),
    }


def ratio_estimate(numerator, denominator, covariance):
    """Pointwise approximate Fieller interval; preserve unbounded intervals."""
    result = {
        "value": None,
        "ci95_low": None,
        "ci95_high": None,
        "ci_bounded": False,
        "reason": "denominator is zero",
    }
    if abs(denominator) <= 1e-14:
        return result
    ratio = float(numerator / denominator)
    result["value"] = ratio
    vnn, vdd, vnd = covariance[0, 0], covariance[1, 1], covariance[0, 1]
    quadratic = denominator**2 - Z95**2 * vdd
    if quadratic <= 0:
        result["reason"] = (
            "denominator interval includes zero; Fieller interval unbounded"
        )
        return result
    center = numerator * denominator - Z95**2 * vnd
    constant = numerator**2 - Z95**2 * vnn
    discriminant = center**2 - quadratic * constant
    if discriminant < -1e-12 * max(center**2, abs(quadratic * constant), 1e-300):
        result["reason"] = "Fieller interval could not be resolved numerically"
        return result
    half = math.sqrt(max(0.0, float(discriminant))) / quadratic
    result.update(
        ci95_low=float(center / quadratic - half),
        ci95_high=float(center / quadratic + half),
        ci_bounded=True,
        reason="",
    )
    return result


class TrialPopulation:
    def __init__(self, config, entropy):
        self.config, self.entropy = config, int(entropy)
        oracle = ExactOrderOracle(config.N)
        rng = self.rng(1, include_t=False)
        self.bases = (
            (
                sample_coprime_bases(config.N, config.trials, rng)
                if config.order_filter == "all"
                else sample_filtered_bases(oracle, config.trials, rng)
            )
            if config.base_mode == "random"
            else np.full(config.trials, config.a, dtype=np.int64)
        )
        unique = np.unique(self.bases)
        self.eligible_base_count = eligible_base_count(oracle, config.order_filter)
        self.excluded_base_count = oracle.eligible_base_count - self.eligible_base_count
        self.true_orders = {int(a): oracle.order(int(a)) for a in unique}
        self.orders = np.fromiter(
            (self.true_orders[int(a)] for a in self.bases), dtype=np.int64
        )

        @lru_cache(maxsize=100000)
        def classify(a, label):
            bits = [(label >> shift) & 1 for shift in range(config.t - 1, -1, -1)]
            recovered = recover_order_with_mode(
                bits,
                a,
                config.N,
                config.postprocess_mode,
                ekera_config=config.ekera_config,
            )
            return int(recovered == self.true_orders[a])

        self.classify = classify

    def rng(self, channel, *keys, include_t=True):
        return np.random.default_rng(
            np.random.SeedSequence(
                [
                    self.entropy,
                    self.config.N,
                    self.config.t if include_t else 0,
                    channel,
                    *keys,
                ]
            )
        )

    def successes(self, bits, start):
        return np.fromiter(
            (
                self.classify(int(a), int(label))
                for a, label in zip(
                    self.bases[start : start + len(bits)],
                    bits_to_labels(bits),
                    strict=True,
                )
            ),
            dtype=float,
            count=len(bits),
        )

    def metadata(self):
        bases, counts = np.unique(self.bases, return_counts=True)
        c = self.config
        return {
            "N": c.N,
            "L": (c.N - 1).bit_length(),
            "num_bits": c.t,
            "base_mode": c.base_mode,
            "order_filter": c.order_filter,
            "eligible_base_count": self.eligible_base_count,
            "excluded_base_count": self.excluded_base_count,
            "a": c.a,
            "trials": c.trials,
            "batch_size": c.batch_size,
            "seed_entropy": self.entropy,
            "requested_seed": c.seed,
            "postprocess_mode": c.postprocess_mode,
            "ekera_config": c.ekera_config.to_dict(),
            "base_sequence": self.bases.tolist(),
            "base_records": [
                {"a": int(a), "true_order": self.true_orders[int(a)], "trials": int(n)}
                for a, n in zip(bases, counts, strict=True)
            ],
            "site_counts": {
                alg: len(rotation_sites(c.t, alg)) for alg in ("standard", "kitaev")
            },
            "sampler": "full-distribution conditional eigenphase trajectories; no control/work statevector",
            "base_weighting": "uniform independent coprime-base draws with replacement in 2 <= a <= N-2"
            + (
                ", conditioned on non-power-of-two order"
                if c.order_filter != "all"
                else ""
            )
            if c.base_mode == "random"
            else "fixed base",
            "coupling": "shared bases, eigenphases and measurement uniforms; independent standard/Kitaev fault sites",
            "intervals": "approximate pointwise 95% paired Monte Carlo intervals; Fieller ratios",
        }


def run_baselines(
    config,
    values,
    *,
    x_axis="sigma",
    representations=("gaussian", "discrete"),
    algorithms=("standard", "kitaev"),
    progress=None,
):
    representations = tuple(dict.fromkeys(representations))
    algorithms = tuple(dict.fromkeys(algorithms))
    values = tuple(float(v) for v in values)
    if not values or any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("noise grid must be nonempty, finite and nonnegative")
    if len(set(values)) != len(values):
        raise ValueError("noise grid must not contain duplicates")
    if x_axis not in ("sigma", "p"):
        raise ValueError("x_axis must be sigma or p")
    if not representations or any(
        r not in ("gaussian", "discrete") for r in representations
    ):
        raise ValueError("choose gaussian and/or discrete noise")
    if not algorithms or any(a not in ("standard", "kitaev") for a in algorithms):
        raise ValueError("choose standard and/or kitaev")
    grid = []
    for value in values:
        sigma = (
            value
            if x_axis == "sigma"
            else (sigma_from_probability(value) if value < 0.5 else None)
        )
        p = probability_from_sigma(value) if x_axis == "sigma" else value
        if not 0 <= p <= 1:
            raise ValueError("fault probabilities must be in [0, 1]")
        if "gaussian" in representations and (
            sigma is None or not math.isfinite(sigma)
        ):
            raise ValueError("Gaussian/compare mode requires p < 1/2")
        grid.append((value, sigma, p))
    entropy = int(np.random.SeedSequence(config.seed).entropy)
    population = TrialPopulation(config, entropy)
    dimension = len(grid) * len(algorithms) * len(representations)
    moments = Moments(dimension)
    keys = [
        (alg, rep, index)
        for alg in algorithms
        for rep in representations
        for index in range(len(grid))
    ]
    phase_rng, uniform_rng = population.rng(2), population.rng(3)
    noise_rngs = {
        (alg, rep): population.rng(4, ("standard", "kitaev").index(alg), ri)
        for alg in algorithms
        for ri, rep in enumerate(("gaussian", "discrete"))
        if rep in representations
    }
    for start in range(0, config.trials, config.batch_size):
        stop = min(start + config.batch_size, config.trials)
        orders = population.orders[start:stop]
        numerators = phase_rng.integers(0, orders)
        uniforms = uniform_rng.random((stop - start, config.t))
        observations = np.empty((stop - start, dimension))
        for alg in algorithms:
            n = len(rotation_sites(config.t, alg))
            for rep in representations:
                rng = noise_rngs[alg, rep]
                draws = (
                    rng.standard_normal((stop - start, n))
                    if rep == "gaussian"
                    else rng.random((stop - start, n))
                )
                for index, (_, sigma, p) in enumerate(grid):
                    kwargs = (
                        {"angle_errors": draws * sigma}
                        if rep == "gaussian"
                        else {"faults": draws < p}
                    )
                    bits, _ = rotation_paths(
                        numerators, orders, config.t, alg, uniforms=uniforms, **kwargs
                    )
                    observations[:, keys.index((alg, rep, index))] = (
                        population.successes(bits, start)
                    )
        moments.add(observations)
        if progress is not None:
            progress(stop, config.trials)
    mean, covariance = moments.finish()
    rows = []
    for index, (alg, rep, grid_index) in enumerate(keys):
        value, sigma, p = grid[grid_index]
        point = estimate(mean[index], covariance[index, index], probability=True)
        rows.append(
            {
                "algorithm": alg,
                "representation": rep,
                "x": value,
                "sigma_radians": sigma,
                "fault_probability": p,
                "successful_trials": int(round(mean[index] * config.trials)),
                "trials": config.trials,
                "num_rotations": len(rotation_sites(config.t, alg)),
                **point,
            }
        )
    differences = []
    if set(representations) == {"gaussian", "discrete"}:
        for alg in algorithms:
            for index, (value, _, _) in enumerate(grid):
                g, d = (
                    keys.index((alg, "gaussian", index)),
                    keys.index((alg, "discrete", index)),
                )
                differences.append(
                    {
                        "algorithm": alg,
                        "x": value,
                        **estimate(
                            mean[g] - mean[d],
                            covariance[g, g] + covariance[d, d] - 2 * covariance[g, d],
                        ),
                    }
                )
    metadata = population.metadata()
    metadata.update(
        x_axis=x_axis,
        noise_values=list(values),
        representations=list(representations),
        algorithms=list(algorithms),
        probability_mapping="p = (1-exp(-sigma**2/2))/2",
        series_covariance=covariance.tolist(),
        series_keys=keys,
        statistical_scope="uncertainty conditions on supplied N; shared draws correlate grid points",
    )
    return {"rows": rows, "differences": differences, "metadata": metadata}


def run_slopes(config, progress=None):
    entropy = int(np.random.SeedSequence(config.seed).entropy)
    population = TrialPopulation(config, entropy)
    phase_rng, uniform_rng = population.rng(2), population.rng(3)
    site_rngs = {
        alg: population.rng(5, i) for i, alg in enumerate(("standard", "kitaev"))
    }
    site_counts = {
        alg: np.zeros(len(rotation_sites(config.t, alg)), dtype=np.int64)
        for alg in site_rngs
    }
    moments = Moments(3)
    for start in range(0, config.trials, config.batch_size):
        stop = min(start + config.batch_size, config.trials)
        size = stop - start
        orders = population.orders[start:stop]
        numerators = phase_rng.integers(0, orders)
        uniforms = uniform_rng.random((size, config.t))
        clean_bits, _ = rotation_paths(
            numerators, orders, config.t, "kitaev", uniforms=uniforms
        )
        clean = population.successes(clean_bits, start)
        observations = np.empty((size, 3))
        observations[:, 0] = clean
        for column, alg in enumerate(("standard", "kitaev"), 1):
            count = len(site_counts[alg])
            sites = (
                site_rngs[alg].integers(count, size=size)
                if count
                else np.full(size, -1)
            )
            bits, _ = rotation_paths(
                numerators, orders, config.t, alg, uniforms=uniforms, single_sites=sites
            )
            observations[:, column] = count * (
                clean - population.successes(bits, start)
            )
            if count:
                site_counts[alg] += np.bincount(sites, minlength=count)
        moments.add(observations)
        if progress is not None:
            progress(stop, config.trials)
    mean, covariance = moments.finish()
    metadata = population.metadata()
    metadata.update(
        sampled_gate_counts={a: c.tolist() for a, c in site_counts.items()},
        estimator="S_A = n_A * mean(I_clean - I_single_fault); independent uniform gate per algorithm",
        slope_definition="S_A = -dP_A/dp at p=0; Gaussian coefficient C_A = S_A/4",
    )
    return {
        "N": config.N,
        "L": (config.N - 1).bit_length(),
        "t": config.t,
        "mean": mean.tolist(),
        "covariance": covariance.tolist(),
        "metadata": metadata,
    }


def mean_loss_ratio(raw_ratio, t):
    """Q=(S_std/n_std)/(S_Kit/n_Kit)=2R/t, with matching Fieller limits."""
    result = dict(raw_ratio)
    if t <= 1:
        result.update(
            value=None,
            ci95_low=None,
            ci95_high=None,
            ci_bounded=False,
            reason="t=1 has no physical rotation sites",
        )
        return result
    for metric in ("value", "ci95_low", "ci95_high"):
        if result[metric] is not None:
            result[metric] = float(result[metric] * 2 / t)
    return result


def slope_summary(mean, covariance, t, normalization="none"):
    mean, covariance = np.asarray(mean), np.asarray(covariance)
    result = {"P0": estimate(mean[0], covariance[0, 0], probability=True)}
    for i, alg in enumerate(("standard", "kitaev"), 1):
        n = len(rotation_sites(t, alg))
        result[alg] = estimate(mean[i], covariance[i, i])
        result[alg]["num_rotations"] = n
        result[alg]["gaussian_coefficient"] = float(mean[i] / 4)
        if normalization == "none":
            display = result[alg].copy()
        elif normalization == "per-gate":
            display = estimate(mean[i] / n, covariance[i, i] / n**2) if n else None
        elif normalization == "p0":
            if mean[0] <= 0:
                display = None
            else:
                ratio = mean[i] / mean[0]
                variance = (
                    covariance[i, i]
                    + ratio**2 * covariance[0, 0]
                    - 2 * ratio * covariance[i, 0]
                ) / mean[0] ** 2
                display = estimate(ratio, variance)
        else:
            raise ValueError("normalization must be none, p0 or per-gate")
        result[alg]["display"] = display
    result["ratio"] = ratio_estimate(mean[1], mean[2], covariance[1:, 1:])
    result["mean_loss_ratio"] = mean_loss_ratio(result["ratio"], t)
    result["gate_count_ratio"] = t / 2 if t > 1 else None
    return result
