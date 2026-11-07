"""Exact initial recovery-loss slopes from clean and single-Pauli circuits.

For either Kitaev model, a single fault before CU, before feedback, or before
H has an equivalent location in the coherent standard circuit. Deferring the
intermediate measurements gives its full output distribution. This permits
reuse of standard control-only eigenphase calculations, without sampling or
enumerating multiple-fault patterns.

Expanded mapped 3B faults are placed at the earliest post-H coherent site
on their wire, preserving their separate original opportunities. Compiled
mode excludes the final H-to-measurement gap.
"""

from dataclasses import dataclass, field, replace
import math
import time

import numpy as np

from shor_common.classical_post import EkeraPostprocessingConfig
from shor_common.control_errors import ControlError
from shor_common.shor_utils import recover_order_with_mode
from shor_standard.analytic_sampling import multiplicative_order
from shor_standard.phase_estimation import integer_to_bits

from .base_averaging import coprime_bases
from .common import DEFAULT_MAX_AMPLITUDES, DEFAULT_MAX_EXACT_OUTCOMES, _integer
from .compiled_kitaev import CompiledKitaevSite
from .pauli_sites import harmless_site
from .probability_sweep import (
    REGIONS,
    noise_model_version,
    ProbabilitySweepConfig,
    native_error_sites,
    site_counts,
    site_location,
    standard_eigenphase_probabilities,
)


@dataclass(frozen=True)
class SlopeSweepConfig:
    N: int
    a: int | None
    t_values: tuple[int, ...]
    kitaev_models: tuple[str, ...] = ("expanded",)
    base_mode: str = "fixed"
    pauli: str = "X"
    cases: tuple[int, ...] = (1, 2, 3)
    region: str = "all"
    postprocess_mode: str = "one_shot"
    ekera_config: EkeraPostprocessingConfig = field(
        default_factory=EkeraPostprocessingConfig
    )
    max_statevector_amplitudes: int = DEFAULT_MAX_AMPLITUDES
    max_exact_outcomes: int = DEFAULT_MAX_EXACT_OUTCOMES
    zero_slope_tolerance: float = 1e-10

    def __post_init__(self):
        values = tuple(
            sorted(set(_integer(t, "phase bit count") for t in self.t_values))
        )
        if not values:
            raise ValueError("select at least one phase bit count")
        object.__setattr__(self, "t_values", values)
        models = (
            (self.kitaev_models,)
            if isinstance(self.kitaev_models, str)
            else tuple(dict.fromkeys(self.kitaev_models))
        )
        if not models or any(model not in ("expanded", "compiled") for model in models):
            raise ValueError("kitaev_models must select expanded and/or compiled")
        object.__setattr__(self, "kitaev_models", models)
        probe = self.point_config(values[-1], models[0])
        for name in (
            "N",
            "a",
            "base_mode",
            "pauli",
            "cases",
            "region",
            "postprocess_mode",
            "ekera_config",
            "max_statevector_amplitudes",
        ):
            object.__setattr__(self, name, getattr(probe, name))
        if self.region == "3B" and 1 in values:
            raise ValueError("case 3B has no sites for t=1")
        maximum = _integer(self.max_exact_outcomes, "max_exact_outcomes")
        object.__setattr__(self, "max_exact_outcomes", maximum)
        if 2 ** values[-1] > maximum:
            raise ValueError(
                f"exact slopes require {2 ** values[-1]:,} outcomes at the largest t; "
                f"limit is {maximum:,}. Reduce t or raise --max-exact-outcomes."
            )
        tolerance = float(self.zero_slope_tolerance)
        if (
            isinstance(self.zero_slope_tolerance, bool)
            or not math.isfinite(tolerance)
            or tolerance < 0
        ):
            raise ValueError("zero_slope_tolerance must be finite and nonnegative")
        object.__setattr__(self, "zero_slope_tolerance", tolerance)

    def point_config(self, t, model):
        return ProbabilitySweepConfig(
            self.N,
            self.a,
            t,
            (0.0,),
            cases=self.cases,
            region=self.region,
            pauli=self.pauli,
            postprocess_mode=self.postprocess_mode,
            ekera_config=self.ekera_config,
            max_statevector_amplitudes=self.max_statevector_amplitudes,
            base_mode=self.base_mode,
            kitaev_model=model,
        )


def guaranteed_harmless_x(site, t):
    """Structural no-ops for output probabilities, independent of the instance."""
    return harmless_site(site, t, "X")


def coherent_representative(site, t, mapped_kitaev=False):
    """Single-fault deferral; no original index is assigned to a merged gate."""
    if isinstance(site, CompiledKitaevSite):
        j = site.round_index
        if site.gap == "before_cu":
            site = ControlError(1, t + 1 - j, site.pauli)
        elif site.gap == "before_feedback":
            site = ControlError(2, t + 1 - j, site.pauli)
        else:
            site = ControlError(3, j, site.pauli, t - j + 1)
    if site.pauli == "Z":
        if site.case == 3 and site.l > t - site.k + 1:
            return None
        # Cache one propagator per wire, retaining all opportunities in L.
        j = t + 1 - site.k if site.case in (1, 2) else site.k
        return ControlError(3, j, "Z", t - j + 1)
    if mapped_kitaev and site.case == 3 and site.l > t - site.k + 1:
        # Every original 3B fault is applied immediately before the mapped
        # measurement, equivalent to the earliest post-H site on that wire.
        # Later original l values remain separate opportunities in the sum.
        site = replace(site, l=t - site.k + 2)
    # Case 2 and the first 3A slot commute past all intervening operations on
    # other wires. Keep one evaluation key even though both slots are counted.
    if site.case == 3 and site.l == 1:
        site = ControlError(2, t + 1 - site.k, site.pauli)
    return None if site.pauli == "X" and guaranteed_harmless_x(site, t) else site


class _ExactSingleFaultEvaluator:
    def __init__(self, config, a, t, order):
        self.t, self.order = t, order
        self.successful = np.fromiter(
            (
                recover_order_with_mode(
                    integer_to_bits(y, t),
                    a,
                    config.N,
                    config.postprocess_mode,
                    config.ekera_config,
                )
                == order
                for y in range(2**t)
            ),
            dtype=bool,
            count=2**t,
        )
        self.cache = {}
        self.state_evaluations = 0
        self.quantum_group = None

    def success(self, error=None, mapped_kitaev=False):
        key = (
            coherent_representative(error, self.t, mapped_kitaev)
            if error is not None
            else None
        )
        if key not in self.cache and self.quantum_group is not None:
            self.quantum_group.fill(key, self)
        if key not in self.cache:
            probabilities = []
            for s in range(self.order):
                distribution = standard_eigenphase_probabilities(
                    s,
                    self.order,
                    self.t,
                    () if key is None else (key,),
                )
                probabilities.append(float(np.sum(distribution[self.successful])))
                self.state_evaluations += 1
            self.cache[key] = min(1.0, max(0.0, math.fsum(probabilities) / self.order))
        return self.cache[key]


class _SharedOrderQuantumEvaluation:
    """Stream one distribution through every same-order base's success mask.

    Only scalar probabilities are cached. Full output distributions are
    discarded after reduction, so no cache of exponentially large arrays
    grows with the number of faults or eigenphases.
    """

    def __init__(self, evaluators):
        self.evaluators = tuple(evaluators)
        for evaluator in self.evaluators:
            evaluator.quantum_group = self

    def fill(self, key, owner):
        probabilities = [[] for _ in self.evaluators]
        for s in range(owner.order):
            distribution = standard_eigenphase_probabilities(
                s, owner.order, owner.t, () if key is None else (key,)
            )
            for evaluator, values in zip(self.evaluators, probabilities, strict=True):
                values.append(float(np.sum(distribution[evaluator.successful])))
            owner.state_evaluations += 1
        for evaluator, values in zip(self.evaluators, probabilities, strict=True):
            evaluator.cache[key] = min(1.0, max(0.0, math.fsum(values) / owner.order))


def _curve(config, point, a, order, evaluator, algorithm, model, site_rows):
    sites = native_error_sites(point, algorithm)
    baseline = evaluator.success()
    paulis = ("X", "Y", "Z") if config.pauli == "all" else (config.pauli,)
    contributions = {region: [] for region in REGIONS}
    for site in sites:
        location = site_location(site, point.num_bits)
        for pauli in paulis:
            fault = replace(site, pauli=pauli)
            recovery = evaluator.success(fault, mapped_kitaev=algorithm == "kitaev")
            loss = baseline - recovery
            contributions[location["region"]].append(loss / len(paulis))
            site_rows.append(
                {
                    "N": config.N,
                    "a": a,
                    "true_order": order,
                    "num_phase_bits": point.num_bits,
                    "algorithm": algorithm,
                    "kitaev_model": model,
                    "noise_model_version": noise_model_version(model),
                    "region": location["region"],
                    "site_label": location["site_label"],
                    "k": location.get("k"),
                    "l": location.get("l"),
                    "kitaev_round": location.get("kitaev_round"),
                    "gap": location.get("gap", ""),
                    "pauli": pauli,
                    "pauli_weight": 1 / len(paulis),
                    "clean_success_probability": baseline,
                    "single_fault_success_probability": recovery,
                    "loss_contribution": loss,
                    "weighted_loss_contribution": loss / len(paulis),
                    "guaranteed_harmless_x": guaranteed_harmless_x(
                        site, point.num_bits
                    ),
                    "guaranteed_harmless": harmless_site(
                        site, point.num_bits, config.pauli
                    ),
                }
            )
    by_region = {region: math.fsum(values) for region, values in contributions.items()}
    harmless = sum(guaranteed_harmless_x(site, point.num_bits) for site in sites)
    harmless_selected = sum(
        harmless_site(site, point.num_bits, config.pauli) for site in sites
    )
    return {
        "clean": baseline,
        "loss": math.fsum(by_region.values()),
        "by_region": by_region,
        "counts": site_counts(sites, point.num_bits),
        "harmless_x": harmless,
        "candidate_x": len(sites) - harmless,
        "harmless": harmless_selected,
        "candidate": len(sites) - harmless_selected,
    }


def _comparison_row(config, a, order, t, model, standard, kitaev):
    row = {
        "N": config.N,
        "a": a,
        "true_order": order,
        "base_mode": "fixed",
        "base_count": 1,
        "num_phase_bits": t,
        "kitaev_model": model,
        "noise_model_version": noise_model_version(model),
        "pauli": config.pauli,
        "cases": ",".join(map(str, config.cases)),
        "region": config.region,
        "method": "exact",
        "postprocess": config.postprocess_mode,
        "clean_success_probability": standard["clean"],
    }
    for algorithm, curve in (("standard", standard), ("kitaev", kitaev)):
        row.update(
            {
                f"{algorithm}_loss_rate": curve["loss"],
                f"{algorithm}_initial_slope": -curve["loss"],
                f"{algorithm}_eligible_sites": curve["counts"]["total"],
                f"{algorithm}_guaranteed_harmless_x_sites": curve["harmless_x"],
                f"{algorithm}_candidate_x_sites": curve["candidate_x"],
                f"{algorithm}_guaranteed_harmless_sites": curve["harmless"],
                f"{algorithm}_candidate_sites": curve["candidate"],
                **{
                    f"{algorithm}_case{region}_loss_rate": curve["by_region"][region]
                    for region in REGIONS
                },
            }
        )
    row["counting_reference_ratio"] = (
        standard["candidate"] / kitaev["candidate"]
        if config.pauli in ("X", "Z") and kitaev["candidate"]
        else None
    )
    _set_ratio(row, config.zero_slope_tolerance)
    return row


def _set_ratio(row, tolerance):
    denominator = row["kitaev_loss_rate"]
    defined = abs(denominator) > tolerance
    row["slope_ratio"] = row["standard_loss_rate"] / denominator if defined else None
    row["ratio_defined"] = defined
    row["ratio_undefined_reason"] = (
        "" if defined else "Kitaev loss rate is zero within tolerance"
    )


@dataclass
class SlopeSweepResult:
    config: SlopeSweepConfig
    rows: list[dict]
    base_rows: list[dict]
    site_rows: list[dict]
    metadata: dict


def run_slope_sweep(config, progress=None):
    start = time.perf_counter()
    bases = coprime_bases(config.N) if config.base_mode == "all" else (config.a,)
    orders = {a: multiplicative_order(a, config.N) for a in bases}
    order_groups = {}
    for a in bases:
        order_groups.setdefault(orders[a], []).append(a)
    rows, base_rows, site_rows = [], [], []
    state_evaluations = classified = completed = evaluations_without_reuse = 0
    total = len(bases) * len(config.t_values)
    for t in config.t_values:
        point_configs = {
            model: config.point_config(t, model) for model in config.kitaev_models
        }
        per_model = {model: [] for model in config.kitaev_models}
        for order, group_bases in order_groups.items():
            evaluators = {
                a: _ExactSingleFaultEvaluator(config, a, t, order) for a in group_bases
            }
            if len(group_bases) > 1:
                _SharedOrderQuantumEvaluation(evaluators.values())
            for a, evaluator in evaluators.items():
                standard = _curve(
                    config,
                    next(iter(point_configs.values())),
                    a,
                    order,
                    evaluator,
                    "standard",
                    "",
                    site_rows,
                )
                for model, point in point_configs.items():
                    kitaev = _curve(
                        config, point, a, order, evaluator, "kitaev", model, site_rows
                    )
                    comparison = _comparison_row(
                        config, a, order, t, model, standard, kitaev
                    )
                    base_rows.append(comparison)
                    per_model[model].append(comparison)
                state_evaluations += evaluator.state_evaluations
                evaluations_without_reuse += evaluator.state_evaluations * len(
                    group_bases
                )
                classified += 2**t
                completed += 1
                if progress is not None:
                    progress(completed, total, t, a)
            # Break the group/evaluator reference cycle before the next group.
            for evaluator in evaluators.values():
                evaluator.quantum_group = None
        for model, members in per_model.items():
            averaged = dict(members[0])
            averaged.update(
                {
                    "a": config.a,
                    "true_order": orders[config.a] if config.a is not None else None,
                    "base_mode": config.base_mode,
                    "base_count": len(bases),
                }
            )
            mean_fields = ["clean_success_probability"] + [
                field
                for field in averaged
                if field.endswith("_loss_rate") or field.endswith("_initial_slope")
            ]
            for metric in mean_fields:
                averaged[metric] = math.fsum(
                    member[metric] for member in members
                ) / len(bases)
            _set_ratio(averaged, config.zero_slope_tolerance)
            rows.append(averaged)
    metadata = {
        "N": config.N,
        "a": config.a,
        "true_order": orders[config.a] if config.a is not None else None,
        "base_mode": config.base_mode,
        "bases": list(bases),
        "base_count": len(bases),
        "base_records": [{"a": a, "true_order": orders[a]} for a in bases],
        "quantum_order_groups": [
            {"true_order": order, "bases": group}
            for order, group in order_groups.items()
        ],
        "quantum_base_reuse": True,
        "quantum_reuse_policy": "one distribution per t/order/eigenphase/coherent fault; each base retains its own postprocessing mask; only scalar probabilities cached",
        "base_weighting": "uniform over all coprime bases satisfying 2 <= a <= N-2"
        if config.base_mode == "all"
        else "one fixed base",
        "t_values": list(config.t_values),
        "kitaev_models": list(config.kitaev_models),
        "noise_model_version": max(
            noise_model_version(model) for model in config.kitaev_models
        ),
        "model_versions": {
            model: noise_model_version(model) for model in config.kitaev_models
        },
        "pauli": config.pauli,
        "cases": list(config.cases),
        "region": config.region,
        "postprocess": config.postprocess_mode,
        "ekera_config": config.ekera_config.to_dict()
        if config.postprocess_mode == "ekera"
        else None,
        "method": "exact",
        "evaluation_point": "p=0",
        "loss_rate_definition": "L_A = -dP_A/dp at p=0 = sum_i(P_clean - P_single_fault_i)",
        "ratio_definition": "mean standard loss rate / mean Kitaev loss rate; means taken before division",
        "counting_reference_definition": "X/Z: ratio of candidate sites after removing structurally harmless sites for the selected Pauli; equal mean loss per candidate site is an assumption",
        "all_case_expanded_x_reference": "1, t>1; identical original mapped opportunity counts",
        "all_case_compiled_x_reference": "t+1, t>1",
        "all_case_expanded_z_reference": "1; identical original mapped opportunity counts",
        "all_case_compiled_z_reference": "t(t+5)/(2(3t-1))",
        "backend": "exact uniform modular eigenphase mixture with coherent control-statevector single-fault deferral",
        "kitaev_single_fault_mapping": "every expanded 3B maps to the earliest post-H coherent site on its wire; compiled mode has no post-H faults",
        "compiled_measurement_gap": "excluded",
        "compiled_feedback": "one phase per round j<t, including zero angles; shared gaps sampled once",
        "excluded_noise": [
            "preparation gate",
            "SWAP",
            "work register",
            "additional classical readout errors",
        ],
        "max_statevector_amplitudes": config.max_statevector_amplitudes,
        "max_exact_outcomes": config.max_exact_outcomes,
        "zero_slope_tolerance": config.zero_slope_tolerance,
        "classified_outcomes": classified,
        "evaluated_conditional_statevectors": state_evaluations,
        "statevector_evaluations_without_base_reuse": evaluations_without_reuse,
        "calculation_elapsed_seconds": time.perf_counter() - start,
    }
    return SlopeSweepResult(config, rows, base_rows, site_rows, metadata)
