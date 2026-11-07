"""Paired, order-stratified Monte Carlo for average single-X/Z loss ratios."""

from dataclasses import dataclass, field
from functools import lru_cache
import math
from statistics import NormalDist
import time

import numpy as np

from shor_common.classical_post import EkeraPostprocessingConfig
from shor_common.control_errors import ControlError, control_error_location
from shor_common.shor_utils import recover_order_with_mode
from shor_standard.analytic_sampling import multiplicative_order
from shor_standard.phase_estimation import integer_to_bits

from .average_loss_ratio import _ratio_row
from .base_averaging import coprime_bases
from .common import _integer
from .probability_sweep import ProbabilitySweepConfig, noise_model_version
from .single_x_sampling import single_pauli_paths
from .pauli_sites import (
    candidate_count,
    candidate_specs,
    compiled_spec_location,
    count_formulas,
    compiled_ratio_formula,
)
from .slope_sweep import SlopeSweepResult


@dataclass(frozen=True)
class AverageLossSamplingConfig:
    N: int
    a: int | None
    t_values: tuple[int, ...]
    base_mode: str = "fixed"
    postprocess_mode: str = "one_shot"
    ekera_config: EkeraPostprocessingConfig = field(
        default_factory=EkeraPostprocessingConfig
    )
    trials: int = 10_000
    seed: int | None = None
    batch_size: int = 1024
    zero_slope_tolerance: float = 1e-10
    method: str = field(default="monte-carlo", init=False)
    kitaev_models: tuple[str, ...] = field(default=("compiled",), init=False)
    pauli: str = "X"
    cases: tuple[int, ...] = field(default=(1, 2, 3), init=False)
    region: str = field(default="all", init=False)

    def __post_init__(self):
        candidate_count(1, "compiled", self.pauli)
        values = tuple(
            sorted(set(_integer(t, "phase bit count") for t in self.t_values))
        )
        if not values:
            raise ValueError("select at least one phase bit count")
        object.__setattr__(self, "t_values", values)
        # Sequential sampling uses no full standard statevector. Reuse the
        # common base/postprocessor validation with small-control validation.
        probe = ProbabilitySweepConfig(
            self.N,
            self.a,
            values[-1],
            (0.0,),
            base_mode=self.base_mode,
            algorithms=("kitaev",),
            kitaev_model="compiled",
            postprocess_mode=self.postprocess_mode,
            ekera_config=self.ekera_config,
        )
        for name in ("N", "a", "postprocess_mode", "ekera_config"):
            object.__setattr__(self, name, getattr(probe, name))
        object.__setattr__(self, "trials", _integer(self.trials, "trials", 2))
        object.__setattr__(self, "batch_size", _integer(self.batch_size, "batch_size"))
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


class _PairedMoments:
    def __init__(self):
        self.count = 0
        self.success_sum = np.zeros(3)
        self.loss_sum = np.zeros(2)
        self.cross_sum = np.zeros((2, 2))

    def add(self, successes):
        losses = successes[:, :1] - successes[:, 1:]
        self.count += len(successes)
        self.success_sum += successes.sum(axis=0)
        self.loss_sum += losses.sum(axis=0)
        self.cross_sum += losses.T @ losses

    def finish(self):
        mean = self.loss_sum / self.count
        covariance = (
            self.cross_sum - np.outer(self.loss_sum, self.loss_sum) / self.count
        ) / (self.count * (self.count - 1))
        covariance = (covariance + covariance.T) / 2
        covariance[np.diag_indices(2)] = np.maximum(np.diag(covariance), 0)
        return self.success_sum / self.count, mean, covariance


def _uncertainty(row, mean, covariance):
    """Pointwise approximate 95% Fieller interval with paired covariance."""
    z = NormalDist().inv_cdf(0.975)
    numerator, denominator = map(float, mean)
    vnn, vdd, vnd = (
        float(covariance[0, 0]),
        float(covariance[1, 1]),
        float(covariance[0, 1]),
    )
    for index, algorithm in enumerate(("standard", "kitaev")):
        se = math.sqrt(max(0.0, float(covariance[index, index])))
        available = (
            row.get(
                f"{algorithm}_candidate_sites",
                row.get(f"{algorithm}_candidate_x_sites", 0),
            )
            > 0
        )
        row[f"{algorithm}_mean_loss_standard_error"] = se if available else None
        row[f"{algorithm}_mean_loss_ci95_low"] = (
            float(mean[index]) - z * se if available else None
        )
        row[f"{algorithm}_mean_loss_ci95_high"] = (
            float(mean[index]) + z * se if available else None
        )
    row.update(
        mean_loss_covariance=vnd,
        q_standard_error=None,
        q_ci95_low=None,
        q_ci95_high=None,
        q_ci_bounded=False,
        q_ci_undefined_reason="Q is undefined",
        positive_kitaev_loss_supported=denominator - z * math.sqrt(vdd) > 0,
    )
    if not row["q_defined"]:
        return row
    q = row["q"]
    row["q_standard_error"] = math.sqrt(
        max(0.0, vnn + q * q * vdd - 2 * q * vnd)
    ) / abs(denominator)
    quadratic = denominator * denominator - z * z * vdd
    if quadratic <= 0:
        row["q_ci_undefined_reason"] = (
            "Kitaev mean-loss confidence interval includes zero; Fieller interval is unbounded"
        )
        return row
    center_term = numerator * denominator - z * z * vnd
    constant = numerator * numerator - z * z * vnn
    discriminant = center_term * center_term - quadratic * constant
    scale = max(abs(center_term * center_term), abs(quadratic * constant), 1e-300)
    if discriminant < -1e-12 * scale:
        row["q_ci_undefined_reason"] = (
            "Fieller interval could not be resolved numerically"
        )
        return row
    half = math.sqrt(max(0.0, discriminant)) / quadratic
    center = center_term / quadratic
    row.update(
        q_ci95_low=center - half,
        q_ci95_high=center + half,
        q_ci_bounded=True,
        q_ci_undefined_reason="",
    )
    return row


def _result_row(
    config, a, order, t, base_count, success, mean, covariance, model="compiled"
):
    row = {
        "N": config.N,
        "a": a,
        "true_order": order,
        "base_mode": config.base_mode if a is None else "fixed",
        "base_count": base_count,
        "num_phase_bits": t,
        "kitaev_model": model,
        "noise_model_version": noise_model_version(model),
        "pauli": config.pauli,
        "cases": "1,2,3",
        "region": "all",
        "method": "monte-carlo",
        "postprocess": config.postprocess_mode,
        "trials_per_base": config.trials,
        "clean_success_probability": float(success[0]),
    }
    for index, algorithm in enumerate(("standard", "kitaev")):
        expanded = algorithm == "standard" or model == "expanded"
        count = candidate_count(t, "standard" if expanded else "compiled", config.pauli)
        loss = float(mean[index]) * count
        row.update(
            {
                f"{algorithm}_loss_rate": loss,
                f"{algorithm}_initial_slope": -loss,
                f"{algorithm}_candidate_x_sites": t * t - 1 if expanded else t - 1,
                f"{algorithm}_candidate_sites": count,
                f"{algorithm}_guaranteed_harmless_sites": (
                    t * (t + 2) if expanded else 3 * t - 1
                )
                - count,
                f"{algorithm}_eligible_sites": t * (t + 2) if expanded else 3 * t - 1,
                f"{algorithm}_guaranteed_harmless_x_sites": 2 * t + 1
                if expanded
                else 2 * t,
                f"{algorithm}_single_error_success_probability": float(
                    success[index + 1]
                ),
            }
        )
    row = _ratio_row(row, config.zero_slope_tolerance)
    row["slope_ratio"] = row["slope_ratio_from_q"]
    row["ratio_defined"] = row["q_defined"]
    row["ratio_undefined_reason"] = row["q_undefined_reason"]
    return _uncertainty(row, mean, covariance)


def _labels(bits):
    labels = np.zeros(len(bits), dtype=np.uint64 if bits.shape[1] <= 64 else object)
    for column in bits.T:
        labels = labels * 2 + column.astype(
            np.uint64 if bits.shape[1] <= 64 else object
        )
    return labels


def _classifier(config, a, t, order):
    @lru_cache(maxsize=32768)
    def success(label):
        return (
            recover_order_with_mode(
                integer_to_bits(int(label), t),
                a,
                config.N,
                config.postprocess_mode,
                config.ekera_config,
            )
            == order
        )

    return success


def run_average_loss_sampling(config, progress=None):
    start = time.perf_counter()
    bases = coprime_bases(config.N) if config.base_mode == "all" else (config.a,)
    orders = {a: multiplicative_order(a, config.N) for a in bases}
    groups = {}
    for a in bases:
        groups.setdefault(orders[a], []).append(a)
    entropy = int(np.random.SeedSequence(config.seed).entropy)
    rows, base_rows, site_rows = [], [], []
    sampled_paths = completed = 0
    total = len(config.t_values) * len(groups) * config.trials
    for t in config.t_values:
        specs, _ = candidate_specs(t, "standard", config.pauli)
        specifications = specs.tolist()
        kit_specs, _ = candidate_specs(t, "compiled", config.pauli)
        average_success = np.zeros(3)
        average_mean = np.zeros(2)
        average_covariance = np.zeros((2, 2))
        for order, group in groups.items():
            streams = [
                np.random.default_rng(
                    np.random.SeedSequence([entropy, t, order, channel])
                )
                for channel in range(4)
            ]
            per_base = {a: _PairedMoments() for a in group}
            classifiers = {a: _classifier(config, a, t, order) for a in group}
            group_moments = _PairedMoments()
            standard_counts = np.zeros(len(specifications), dtype=np.int64)
            kitaev_counts = np.zeros(len(kit_specs), dtype=np.int64)
            for offset in range(0, config.trials, config.batch_size):
                size = min(config.batch_size, config.trials - offset)
                numerators = streams[0].integers(order, size=size)
                uniforms = streams[1].random((size, t))
                zero = np.zeros(size, dtype=np.int64)
                clean, _ = single_pauli_paths(
                    numerators,
                    order,
                    t,
                    zero,
                    zero,
                    zero,
                    uniforms=uniforms,
                    pauli=config.pauli,
                )
                paths = [clean]
                if len(specifications):
                    indices = streams[2].integers(len(specifications), size=size)
                    case, wire, slot = specs[indices].T
                    standard, _ = single_pauli_paths(
                        numerators,
                        order,
                        t,
                        case,
                        wire,
                        slot,
                        uniforms=uniforms,
                        pauli=config.pauli,
                    )
                    np.add.at(standard_counts, indices, 1)
                    kit_indices = streams[3].integers(len(kit_specs), size=size)
                    # Compiled gaps have exact coherent equivalents. X
                    # candidates are before feedback; Z includes all gaps.
                    kitaev, _ = single_pauli_paths(
                        numerators,
                        order,
                        t,
                        *kit_specs[kit_indices].T,
                        uniforms=uniforms,
                        pauli=config.pauli,
                    )
                    np.add.at(kitaev_counts, kit_indices, 1)
                    paths += [standard, kitaev]
                    sampled_paths += 3 * size
                else:
                    paths += [clean, clean]
                    sampled_paths += size
                labels = [_labels(bits) for bits in paths]
                group_success = np.zeros((size, 3))
                for a in group:
                    success = np.column_stack(
                        [
                            np.fromiter(
                                (classifiers[a](int(label)) for label in branch),
                                dtype=float,
                                count=size,
                            )
                            for branch in labels
                        ]
                    )
                    per_base[a].add(success)
                    group_success += success / len(group)
                group_moments.add(group_success)
                completed += size
                if progress is not None:
                    progress(completed, total, t, group[0])
            for a, moments in per_base.items():
                success, mean, covariance = moments.finish()
                base_rows.append(
                    _result_row(config, a, order, t, 1, success, mean, covariance)
                )
            success, mean, covariance = group_moments.finish()
            weight = len(group) / len(bases)
            average_success += weight * success
            average_mean += weight * mean
            average_covariance += weight * weight * covariance
            for index in np.flatnonzero(standard_counts):
                case, wire, slot = specifications[index]
                location = control_error_location(
                    ControlError(case, wire, config.pauli, slot or None), t
                )
                site_rows.append(
                    {
                        "N": config.N,
                        "num_phase_bits": t,
                        "true_order": order,
                        "base_count": len(group),
                        "algorithm": "standard",
                        "pauli": config.pauli,
                        "region": location["region"],
                        "k": wire,
                        "l": slot or None,
                        "kitaev_round": None,
                        "gap": "",
                        "sampled_trials": int(standard_counts[index]),
                        "site_sampling_probability": 1 / len(specifications),
                    }
                )
            for index in np.flatnonzero(kitaev_counts):
                region, round_index, gap = compiled_spec_location(kit_specs[index], t)
                site_rows.append(
                    {
                        "N": config.N,
                        "num_phase_bits": t,
                        "true_order": order,
                        "base_count": len(group),
                        "algorithm": "kitaev",
                        "pauli": config.pauli,
                        "region": region,
                        "k": None,
                        "l": None,
                        "kitaev_round": round_index,
                        "gap": gap,
                        "sampled_trials": int(kitaev_counts[index]),
                        "site_sampling_probability": 1 / len(kit_specs),
                    }
                )
        rows.append(
            _result_row(
                config,
                config.a,
                orders.get(config.a),
                t,
                len(bases),
                average_success,
                average_mean,
                average_covariance,
            )
        )
    defined = [row["q"] for row in rows if row["q_defined"]]
    formulas = count_formulas(config.pauli)
    metadata = {
        "N": config.N,
        "a": config.a,
        "true_order": orders.get(config.a),
        "base_mode": config.base_mode,
        "bases": list(bases),
        "base_count": len(bases),
        "base_records": [{"a": a, "true_order": orders[a]} for a in bases],
        "base_weighting": "equal weight per eligible base (2 <= a <= N-2, gcd(a,N)=1)",
        "t_values": list(config.t_values),
        "kitaev_models": ["compiled"],
        "pauli": config.pauli,
        "cases": [1, 2, 3],
        "region": "all",
        "noise_model_version": noise_model_version("compiled"),
        "method": "monte-carlo",
        "postprocess": config.postprocess_mode,
        "ekera_config": config.ekera_config.to_dict()
        if config.postprocess_mode == "ekera"
        else None,
        "trials_per_base": config.trials,
        "trials_per_order_group": config.trials,
        "seed": config.seed,
        "seed_entropy": entropy,
        "batch_size": config.batch_size,
        "quantum_order_groups": [
            {"true_order": order, "bases": group} for order, group in groups.items()
        ],
        "quantum_base_reuse": True,
        "sampled_quantum_paths": sampled_paths,
        "backend": f"sequential original-standard single-{config.pauli} trajectories; compiled faults use exact single-fault deferral",
        "measurement_sampling": "full distribution; no frequency window or statevector truncation",
        "estimator": "paired clean/single-fault successes with common eigenphase and uniforms; candidate sites sampled uniformly",
        "q_aggregation": "weight each order group by its eligible base count; form ratio after averaging losses",
        "uncertainty": "pointwise approximate 95% Fieller intervals using paired covariance; independent order strata weighted by squared base fractions; same-order bases are correlated samples",
        "site_data_kind": "sampled candidate-site counts per order group, not exhaustive single-site loss probabilities",
        "compiled_measurement_gap": "excluded",
        "P0_normalization": False,
        "slope_ratio_relation": f"L_std/L_Kit = {compiled_ratio_formula(config.pauli)}, nonzero Kitaev loss rate",
        "plotted_quantity": f"Q(t) = [L_std(t)/({formulas['standard']})] / [L_Kit(t)/({formulas['compiled']})]",
        "candidate_site_counts": {
            "standard": formulas["standard"],
            "kitaev_compiled": formulas["compiled"],
        },
        "zero_slope_tolerance": config.zero_slope_tolerance,
        "minimum_over_plotted_t": min(defined) if defined else None,
        "calculation_elapsed_seconds": time.perf_counter() - start,
    }
    return SlopeSweepResult(config, rows, base_rows, site_rows, metadata)
