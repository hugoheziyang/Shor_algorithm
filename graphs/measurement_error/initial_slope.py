"""Fixed-base recovery slopes for independent classical readout bit flips.

L_A = -P_A'(0) = sum_i(P0 - P_A,i). Kitaev flips enter adaptive feedback;
standard flips permute the completed clean output. No finite-p fit is used.
"""

from dataclasses import dataclass, field
from functools import lru_cache
import math
from numbers import Integral
import time

import numpy as np

from graphs.control_error.order_oracle import ExactOrderOracle
from shor_common.classical_post import (
    EkeraPostprocessingConfig,
    validate_ekera_postprocessing_config,
)
from shor_common.shor_utils import recover_order_with_mode, validate_postprocess_mode
from shor_standard.phase_estimation import integer_to_bits


DEFAULT_MAX_EXACT_OUTCOMES = 2**18
Z95 = 1.959963984540054


def _integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


@dataclass(frozen=True)
class MeasurementSlopeConfig:
    N: int
    a: int | None
    t_values: tuple[int, ...]
    method: str = "exact"
    postprocess_mode: str = "one_shot"
    ekera_config: EkeraPostprocessingConfig = field(
        default_factory=EkeraPostprocessingConfig
    )
    trials: int = 10_000
    seed: int | None = None
    batch_size: int = 1024
    max_exact_outcomes: int = DEFAULT_MAX_EXACT_OUTCOMES
    zero_slope_tolerance: float = 1e-10
    base_mode: str = "fixed"
    order_filter: str = "non-power-of-two"
    true_order: int | None = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "N", _integer(self.N, "N", 4))
        if self.base_mode not in ("fixed", "all", "random"):
            raise ValueError("base_mode must be fixed, all, or random")
        if self.order_filter not in ("all", "non-power-of-two"):
            raise ValueError("order_filter must be all or non-power-of-two")
        if self.base_mode == "fixed":
            object.__setattr__(self, "a", _integer(self.a, "a", 2))
            if self.a > self.N - 2 or math.gcd(self.a, self.N) != 1:
                raise ValueError("a must be coprime to N and satisfy 2 <= a <= N-2")
        elif self.a is not None:
            raise ValueError("omit --a when using --base-mode all or random")
        values = tuple(sorted({_integer(t, "phase bit count") for t in self.t_values}))
        if not values:
            raise ValueError("select at least one phase bit count")
        object.__setattr__(self, "t_values", values)
        if self.method not in ("exact", "monte-carlo"):
            raise ValueError("method must be exact or monte-carlo")
        if self.base_mode == "random" and self.method != "monte-carlo":
            raise ValueError("--base-mode random requires --method monte-carlo")
        validate_postprocess_mode(self.postprocess_mode)
        object.__setattr__(
            self,
            "ekera_config",
            validate_ekera_postprocessing_config(self.ekera_config),
        )
        for name, minimum in (
            ("trials", 2),
            ("batch_size", 1),
            ("max_exact_outcomes", 1),
        ):
            object.__setattr__(self, name, _integer(getattr(self, name), name, minimum))
        if self.seed is not None:
            object.__setattr__(self, "seed", _integer(self.seed, "seed", 0))
        tolerance = float(self.zero_slope_tolerance)
        if (
            isinstance(self.zero_slope_tolerance, bool)
            or not math.isfinite(tolerance)
            or tolerance < 0
        ):
            raise ValueError("zero_slope_tolerance must be finite and nonnegative")
        object.__setattr__(self, "zero_slope_tolerance", tolerance)
        if self.method == "exact" and (1 << values[-1]) > self.max_exact_outcomes:
            raise ValueError(
                "exact mode exceeds --max-exact-outcomes; reduce t, increase the limit, "
                "or use --method monte-carlo"
            )
        oracle = ExactOrderOracle(self.N)
        order = (
            oracle.order(self.a) if self.base_mode == "fixed" else oracle.group_exponent
        )
        object.__setattr__(
            self, "true_order", order if self.base_mode == "fixed" else None
        )
        if self.order_filter == "non-power-of-two" and order & (order - 1) == 0:
            raise ValueError(
                "this diagnostic requires an order r that is not a power of two; choose another base/N or use --order-filter all"
            )
        if self.method == "monte-carlo" and self.N > np.iinfo(np.int64).max:
            raise ValueError(
                "Monte Carlo eigenphase numerators must fit a signed 64-bit integer"
            )
        bound = self.ekera_config.order_bit_bound
        if (
            self.postprocess_mode == "ekera"
            and bound is not None
            and order >= (1 << bound)
        ):
            raise ValueError("--ekera-order-bit-bound M must satisfy 2**M > r")

    @property
    def m(self):
        return (
            (self.true_order - 1).bit_length() if self.true_order is not None else None
        )


@dataclass
class MeasurementSlopeResult:
    config: MeasurementSlopeConfig
    rows: list[dict]
    site_rows: list[dict]
    metadata: dict


def _classifier(config, t):
    @lru_cache(maxsize=32768)
    def success(label):
        return (
            recover_order_with_mode(
                integer_to_bits(int(label), t),
                config.a,
                config.N,
                config.postprocess_mode,
                config.ekera_config,
            )
            == config.true_order
        )

    return success


def _region(i, m):
    return "leading" if i <= m else "middle" if i <= 2 * m else "tail"


def _site_row(config, t, algorithm, i, baseline, paired_clean, single, loss, se, count):
    head = min(2 * config.m, t)
    return {
        "N": config.N,
        "a": config.a,
        "true_order": config.true_order,
        "m": config.m,
        "num_phase_bits": t,
        "algorithm": algorithm,
        "bit_position": i,
        "region": _region(i, config.m),
        "head_or_tail": "head" if i <= head else "tail",
        "method": config.method,
        "postprocess": config.postprocess_mode,
        "clean_success_probability": baseline,
        "paired_clean_success_probability": paired_clean,
        "single_flip_success_probability": single,
        "loss_contribution": loss,
        "loss_standard_error": se,
        "sampled_trials": count,
        "site_sampling_probability": 1 / (head if i <= head else t - head)
        if config.method == "monte-carlo"
        else None,
    }


def _exact_point(config, t, progress):
    """Reduce exact branch masses; prefix/suffix products avoid division by zero.

    For a fixed recorded string, feedback is fixed. Forcing a flip at i
    replaces only its raw-measurement factor f_i by 1-f_i. All other factors
    already condition on that recorded (possibly corrupted) feedback history.
    """
    size = 1 << t
    labels = np.arange(size, dtype=np.int64)
    bits = ((labels[:, None] >> np.arange(t - 1, -1, -1)) & 1).astype(np.int8)
    classifier = _classifier(config, t)
    successful = np.empty(size, dtype=bool)
    for offset in range(0, size, 1024):
        stop = min(size, offset + 1024)
        successful[offset:stop] = [classifier(y) for y in range(offset, stop)]
        if progress:
            progress(t, "classifying outcomes", stop, size)
    clean = np.zeros(size)
    single_kit = np.zeros(t)
    factors = np.empty((t, size))
    prefix = np.empty((t + 1, size))
    order = config.true_order
    for s in range(order):
        feedback = np.zeros(size)
        for j in range(t, 0, -1):
            phase = (pow(2, j - 1, order) * s % order) / order
            prob_zero = np.cos(np.pi * (phase - feedback)) ** 2
            factors[j - 1] = np.where(bits[:, j - 1] == 0, prob_zero, 1 - prob_zero)
            feedback = bits[:, j - 1] / 4 + feedback / 2
        prefix[0] = 1
        np.cumprod(factors, axis=0, out=prefix[1:])
        clean += prefix[t] / order
        suffix = np.ones(size)
        for i in range(t - 1, -1, -1):
            mass = prefix[i] * (1 - factors[i]) * suffix
            single_kit[i] += float(mass[successful].sum()) / order
            suffix *= factors[i]
        if progress:
            progress(t, "summing eigenphases", s + 1, order)
    baseline = float(clean[successful].sum())
    single_std = np.array(
        [
            float(clean[labels[successful] ^ (1 << (t - i))].sum())
            for i in range(1, t + 1)
        ]
    )
    losses = np.array([baseline - single_std, baseline - single_kit])
    head = min(2 * config.m, t)
    mean = np.array(
        [
            baseline,
            losses[0, :head].mean(),
            losses[0, head:].mean() if head < t else 0,
            losses[1, :head].mean(),
            losses[1, head:].mean() if head < t else 0,
        ]
    )
    sites = [
        _site_row(
            config,
            t,
            algorithm,
            i,
            baseline,
            baseline,
            float(single[i - 1]),
            float(baseline - single[i - 1]),
            None,
            None,
        )
        for algorithm, single in (("standard", single_std), ("kitaev", single_kit))
        for i in range(1, t + 1)
    ]
    return mean, None, sites


def sample_kitaev_paths(numerators, order, t, flip_positions, uniforms):
    """Batch the existing eigenphase conditional sampler, with one forced flip.

    Positions are MSB-first, 1..t; zero denotes a clean path. Uniform columns
    are indexed by phase bit (column j-1 is used at round j).
    """
    bits = np.zeros((len(numerators), t), dtype=np.int8)
    feedback = np.zeros(len(numerators))
    for j in range(t, 0, -1):
        power = pow(2, j - 1, order)
        if order <= math.isqrt(np.iinfo(np.int64).max):
            phase = ((numerators * power) % order) / order
        else:
            phase = np.fromiter(
                ((int(s) * power % order) / order for s in numerators),
                float,
                len(numerators),
            )
        prob_zero = np.cos(np.pi * (phase - feedback)) ** 2
        raw = (uniforms[:, j - 1] >= prob_zero).astype(np.int8)
        bits[:, j - 1] = raw ^ (flip_positions == j)
        feedback = bits[:, j - 1] / 4 + feedback / 2
    return bits


def _labels(bits):
    labels = np.zeros(len(bits), dtype=np.uint64 if bits.shape[1] <= 64 else object)
    for column in bits.T:
        labels = 2 * labels + column.astype(labels.dtype)
    return labels


class _Moments:
    def __init__(self):
        self.count = 0
        self.total = np.zeros(5)
        self.cross = np.zeros((5, 5))

    def add(self, values):
        self.count += len(values)
        self.total += values.sum(axis=0)
        self.cross += values.T @ values

    def finish(self):
        mean = self.total / self.count
        covariance = (self.cross - np.outer(self.total, self.total) / self.count) / (
            self.count * (self.count - 1)
        )
        covariance = (covariance + covariance.T) / 2
        covariance[np.diag_indices(5)] = np.maximum(np.diag(covariance), 0)
        return mean, covariance


def _sampled_point(config, t, entropy, progress):
    head = min(2 * config.m, t)
    streams = [
        np.random.default_rng(np.random.SeedSequence([entropy, t, channel]))
        for channel in range(6)
    ]
    classifier = _classifier(config, t)
    moments = _Moments()
    # Per-site [count, paired clean successes, noisy successes, loss sum, loss^2 sum].
    audit = {name: np.zeros((t, 5)) for name in ("standard", "kitaev")}
    for offset in range(0, config.trials, config.batch_size):
        size = min(config.batch_size, config.trials - offset)
        numerators = streams[0].integers(config.true_order, size=size)
        uniforms = streams[1].random((size, t))
        clean = sample_kitaev_paths(
            numerators, config.true_order, t, np.zeros(size, dtype=int), uniforms
        )
        clean_success = np.fromiter(
            (classifier(int(y)) for y in _labels(clean)), float, size
        )
        values = np.zeros((size, 5))
        values[:, 0] = clean_success
        for branch, (algorithm, low, high) in enumerate(
            (
                ("standard", 1, head),
                ("standard", head + 1, t),
                ("kitaev", 1, head),
                ("kitaev", head + 1, t),
            ),
            1,
        ):
            if low > high:
                continue
            positions = streams[branch + 1].integers(low, high + 1, size=size)
            if algorithm == "standard":
                noisy = clean.copy()
                noisy[np.arange(size), positions - 1] ^= 1
            else:
                noisy = sample_kitaev_paths(
                    numerators, config.true_order, t, positions, uniforms
                )
            noisy_success = np.fromiter(
                (classifier(int(y)) for y in _labels(noisy)), float, size
            )
            losses = clean_success - noisy_success
            values[:, branch] = losses
            for column, weights in enumerate(
                (np.ones(size), clean_success, noisy_success, losses, losses**2)
            ):
                audit[algorithm][:, column] += np.bincount(
                    positions - 1, weights=weights, minlength=t
                )
        moments.add(values)
        if progress:
            progress(t, "paired trials", offset + size, config.trials)
    mean, covariance = moments.finish()
    sites = []
    for algorithm, counts in audit.items():
        for i, (count, clean_sum, noisy_sum, loss_sum, squares) in enumerate(counts, 1):
            count = int(count)
            se = (
                math.sqrt(max(0, squares - loss_sum**2 / count) / (count * (count - 1)))
                if count > 1
                else None
            )
            sites.append(
                _site_row(
                    config,
                    t,
                    algorithm,
                    i,
                    float(mean[0]),
                    clean_sum / count if count else None,
                    noisy_sum / count if count else None,
                    loss_sum / count if count else None,
                    se,
                    count,
                )
            )
    return mean, covariance, sites


def _ratio(name, numerator, denominator, covariance, tolerance):
    """Ratio and pointwise Fieller interval; covariance is for the two means."""
    defined = abs(denominator) > tolerance
    row = {
        name: numerator / denominator if defined else None,
        f"{name}_defined": defined,
        f"{name}_undefined_reason": ""
        if defined
        else "denominator is zero within tolerance",
        f"{name}_ci95_low": None,
        f"{name}_ci95_high": None,
        f"{name}_ci_bounded": False,
        f"{name}_standard_error": None,
        f"{name}_ci_undefined_reason": "exact calculation"
        if covariance is None
        else "ratio is undefined",
    }
    if covariance is None or not defined:
        return row
    vn, vd, cross = (
        float(covariance[0, 0]),
        float(covariance[1, 1]),
        float(covariance[0, 1]),
    )
    q = row[name]
    row[f"{name}_standard_error"] = math.sqrt(
        max(0, vn + q * q * vd - 2 * q * cross)
    ) / abs(denominator)
    quadratic = denominator**2 - Z95**2 * vd
    if quadratic <= 0:
        row[f"{name}_ci_undefined_reason"] = (
            "denominator confidence interval includes zero; Fieller interval is unbounded"
        )
        return row
    center = numerator * denominator - Z95**2 * cross
    constant = numerator**2 - Z95**2 * vn
    discriminant = center**2 - quadratic * constant
    scale = max(abs(center**2), abs(quadratic * constant), 1e-300)
    if discriminant < -1e-12 * scale:
        row[f"{name}_ci_undefined_reason"] = (
            "Fieller interval could not be resolved numerically"
        )
        return row
    half = math.sqrt(max(0, discriminant)) / quadratic
    row.update(
        {
            f"{name}_ci95_low": center / quadratic - half,
            f"{name}_ci95_high": center / quadratic + half,
            f"{name}_ci_bounded": True,
            f"{name}_ci_undefined_reason": "",
        }
    )
    return row


def _summary_row(config, t, mean, covariance):
    head, tail = min(2 * config.m, t), max(0, t - 2 * config.m)
    vectors = {
        "clean_success_probability": np.array([1, 0, 0, 0, 0]),
        "standard_head_loss_rate": np.array([0, head, 0, 0, 0]),
        "standard_tail_loss_rate": np.array([0, 0, tail, 0, 0]),
        "kitaev_head_loss_rate": np.array([0, 0, 0, head, 0]),
        "kitaev_tail_loss_rate": np.array([0, 0, 0, 0, tail]),
    }
    for algorithm in ("standard", "kitaev"):
        vectors[f"{algorithm}_loss_rate"] = (
            vectors[f"{algorithm}_head_loss_rate"]
            + vectors[f"{algorithm}_tail_loss_rate"]
        )
        vectors[f"{algorithm}_initial_slope"] = -vectors[f"{algorithm}_loss_rate"]
    vectors["standard_mean_loss_per_head_site"] = (
        vectors["standard_head_loss_rate"] / head
    )
    vectors["kitaev_mean_loss_per_site"] = vectors["kitaev_loss_rate"] / t
    vectors["difference_initial_slope"] = (
        vectors["kitaev_loss_rate"] - vectors["standard_loss_rate"]
    )
    row = {
        "N": config.N,
        "a": config.a,
        "true_order": config.true_order,
        "m": config.m,
        "num_phase_bits": t,
        "head_positions": head,
        "tail_positions": tail,
        "method": config.method,
        "postprocess": config.postprocess_mode,
        "paired_trials": config.trials if config.method == "monte-carlo" else None,
        "counting_reference_ratio": t / head,
    }
    for name, vector in vectors.items():
        value = float(vector @ mean)
        se = (
            math.sqrt(max(0, float(vector @ covariance @ vector)))
            if covariance is not None
            else None
        )
        row.update(
            {
                name: value,
                f"{name}_standard_error": se,
                f"{name}_ci95_low": value - Z95 * se if se is not None else None,
                f"{name}_ci95_high": value + Z95 * se if se is not None else None,
            }
        )
    for name, numerator, denominator in (
        ("slope_ratio", "kitaev_loss_rate", "standard_loss_rate"),
        ("q", "kitaev_mean_loss_per_site", "standard_mean_loss_per_head_site"),
        ("head_only_slope_ratio", "kitaev_loss_rate", "standard_head_loss_rate"),
        (
            "standard_tail_to_head_ratio",
            "standard_tail_loss_rate",
            "standard_head_loss_rate",
        ),
    ):
        transform = np.array([vectors[numerator], vectors[denominator]])
        row.update(
            _ratio(
                name,
                row[numerator],
                row[denominator],
                transform @ covariance @ transform.T
                if covariance is not None
                else None,
                config.zero_slope_tolerance,
            )
        )
    if covariance is not None:
        row["mean_loss_covariance"] = float(
            vectors["kitaev_mean_loss_per_site"]
            @ covariance
            @ vectors["standard_mean_loss_per_head_site"]
        )
    else:
        row["mean_loss_covariance"] = None
    return row


def run_measurement_slope_sweep(config, progress=None):
    if config.base_mode != "fixed":
        raise ValueError("base averaging is available in the position-loss plot")
    start = time.perf_counter()
    entropy = (
        int(np.random.SeedSequence(config.seed).entropy)
        if config.method == "monte-carlo"
        else None
    )
    rows, sites = [], []
    for t in config.t_values:
        mean, covariance, site_rows = (
            _exact_point(config, t, progress)
            if config.method == "exact"
            else _sampled_point(config, t, entropy, progress)
        )
        rows.append(_summary_row(config, t, mean, covariance))
        sites.extend(site_rows)
    defined_q = [row["q"] for row in rows if row["q_defined"]]
    metadata = {
        "N": config.N,
        "a": config.a,
        "true_order": config.true_order,
        "m": config.m,
        "base_mode": "fixed",
        "t_values": list(config.t_values),
        "method": config.method,
        "postprocess": config.postprocess_mode,
        "ekera_config": config.ekera_config.to_dict()
        if config.postprocess_mode == "ekera"
        else None,
        "effective_ekera_order_bit_bound": (
            config.ekera_config.order_bit_bound or (config.N - 1).bit_length()
        )
        if config.postprocess_mode == "ekera"
        else None,
        "postprocessing_policy": "same postprocessor and parameters at every t; success means recovered order equals true r",
        "noise_model": "independent classical flips at all t physical readout sites; single-flip circuits give the derivative at p=0",
        "standard_readout": "flip the completed clean bit string; no feedback corruption",
        "kitaev_readout": "flip each raw measured bit before storing and using it for subsequent feedback",
        "bit_numbering": "1 is the most significant phase bit; Kitaev executes t,t-1,...,1",
        "loss_rate_definition": "L_A=-P_A'(0)=sum_i(P0-P_A,i); signed losses are retained",
        "head_definition": "positions 1..min(2m,t), m=ceil(log2 r); tail is the remainder",
        "q_definition": "Q=(L_Kit/t)/(H_std/min(2m,t)); Kitaev over standard",
        "slope_ratio_definition": "R=L_Kit/L_std=P_Kit'(0)/P_std'(0)",
        "exact_identity": "R=(t/min(2m,t))*Q/(1+T_std/H_std), where denominators are nonzero",
        "count_reference_assumption": "standard tail negligible and Q=1; not a theorem about dangerous positions",
        "zero_slope_tolerance": config.zero_slope_tolerance,
        "max_exact_outcomes": config.max_exact_outcomes,
        "backend": "exact conditional branch products averaged over all eigenphases"
        if config.method == "exact"
        else "batched exact eigenphase conditional sampling; no frequency window or full statevector",
        "trials_per_t_per_algorithm_per_nonempty_region": config.trials
        if config.method == "monte-carlo"
        else None,
        "seed": config.seed if config.method == "monte-carlo" else None,
        "seed_entropy": entropy,
        "batch_size": config.batch_size if config.method == "monte-carlo" else None,
        "sampling": "uniform eigenphase; independent uniform site draws for each algorithm/region; shared clean/eigenphase/measurement uniforms for paired losses"
        if config.method == "monte-carlo"
        else None,
        "uncertainty": "pointwise approximate normal intervals for linear quantities and Fieller intervals for ratios, including full paired covariance"
        if config.method == "monte-carlo"
        else "exact numerical probabilities; floating-point rounding only",
        "site_data_kind": "exhaustive per-position losses"
        if config.method == "exact"
        else "conditional per-position estimates with unequal sampled counts; aggregate slopes use region-size times mean paired loss, not the unweighted sum of sampled site means",
        "minimum_over_plotted_t": min(defined_q) if defined_q else None,
        "asymptotic_interpretation": "finite-grid evidence only; linear growth needs positive Q bounded above and away from zero and a negligible relative standard tail",
        "calculation_elapsed_seconds": time.perf_counter() - start,
    }
    return MeasurementSlopeResult(config, rows, sites, metadata)
