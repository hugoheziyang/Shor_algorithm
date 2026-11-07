"""Equal-weight averages over the repository's finite set of coprime bases."""

from dataclasses import replace
import json
import math
from numbers import Integral
import time

import numpy as np


def validate_base_selection(N, a, base_mode):
    if base_mode not in ("fixed", "all"):
        raise ValueError("base_mode must be fixed or all")
    if base_mode == "all":
        if a is not None:
            raise ValueError("omit --a when using --base-mode all")
        if not coprime_bases(N):
            raise ValueError("N has no eligible coprime bases with 2 <= a <= N-2")
        return None
    if isinstance(a, bool) or not isinstance(a, Integral):
        raise ValueError("--a is required for --base-mode fixed and must be an integer")
    a = int(a)
    if not 2 <= a <= N - 2 or math.gcd(a, N) != 1:
        raise ValueError("a must be coprime to N and satisfy 2 <= a <= N-2")
    return a


def coprime_bases(N):
    return tuple(a for a in range(2, N - 1) if math.gcd(a, N) == 1)


def seed_for_base(seed_entropy, a):
    """Key by the base value so iteration order cannot change its streams."""
    words = np.random.SeedSequence([seed_entropy, a]).generate_state(4)
    return sum(int(word) << (32 * index) for index, word in enumerate(words))


def base_title(config, metadata):
    if config.base_mode == "all":
        return f"mean over {metadata['base_count']} coprime bases (2 ≤ a ≤ N−2)"
    return f"a={config.a}, r={metadata['true_order']}"


def base_filename_token(config):
    return "bases_all" if config.base_mode == "all" else f"a{config.a}"


class _RowAverager:
    """Retain per-base probabilities/counts without retaining whole result tables."""

    def __init__(self, rows):
        self.rows = [dict(row) for row in rows]
        self.strata = [
            {
                "probabilities": [],
                "successes": [],
                "variance": 0.0,
                "lower_squared": 0.0,
                "upper_squared": 0.0,
                "faults": 0,
            }
            for row in rows
        ]

    def add(self, rows):
        for row, stratum in zip(rows, self.strata, strict=True):
            p = row["success_probability"]
            stratum["probabilities"].append(p)
            stratum["successes"].append(row["successful_trials"])
            if p is None:
                continue
            stratum["variance"] += row["standard_error"] ** 2
            stratum["lower_squared"] += (p - row["ci95_low"]) ** 2
            stratum["upper_squared"] += (row["ci95_high"] - p) ** 2
            stratum["faults"] += row.get("sampled_faults_total") or 0

    def finish(self):
        for row, stratum in zip(self.rows, self.strata, strict=True):
            probabilities = stratum["probabilities"]
            count = len(probabilities)
            trials = row["trials"]
            row.update(
                {
                    "a": None,
                    "true_order": None,
                    "base_mode": "all",
                    "base_count": count,
                    "trials_per_base": trials,
                    "base_success_probabilities": json.dumps(probabilities),
                    "base_successful_trials": json.dumps(stratum["successes"]),
                }
            )
            if row["success_probability"] is None:
                continue
            probability = math.fsum(probabilities) / count
            lower_bound = -1.0 if row["algorithm"] == "difference" else 0.0
            row.update(
                {
                    "success_probability": probability,
                    "standard_error": math.sqrt(stratum["variance"]) / count,
                    "ci95_low": max(
                        lower_bound,
                        probability - math.sqrt(stratum["lower_squared"]) / count,
                    ),
                    "ci95_high": min(
                        1.0, probability + math.sqrt(stratum["upper_squared"]) / count
                    ),
                    "trials": None if trials is None else count * trials,
                    "successful_trials": None
                    if row["successful_trials"] is None
                    else sum(stratum["successes"]),
                }
            )
            if (
                "sampled_faults_total" in row
                and row["sampled_faults_total"] is not None
            ):
                row["sampled_faults_total"] = stratum["faults"]
                row["mean_faults_per_trial"] = stratum["faults"] / row["trials"]
        return self.rows


def run_base_averaged_sweep(config, runner, result_type, progress=None):
    """Exhaust every eligible base, with independent, equal-size Monte Carlo strata.

    Independent stratum Wilson limits are combined by MOVER (root-sum-square
    deviations), rather than treating the fixed base mixture as iid Bernoulli
    samples. The same construction combines per-base Newcombe differences.
    """
    start = time.perf_counter()
    bases = coprime_bases(config.N)
    sampled = getattr(config, "method", "monte-carlo") == "monte-carlo"
    seed_entropy = int(np.random.SeedSequence(config.seed).entropy) if sampled else None
    base_records, classified, simulated = [], 0, 0
    metadata = averager = None
    for index, a in enumerate(bases):
        seed = seed_for_base(seed_entropy, a) if sampled else config.seed
        fixed = replace(config, a=a, base_mode="fixed", seed=seed)

        def base_progress(completed, total, *details):
            if progress is not None:
                progress(index * total + completed, len(bases) * total, *details)

        result = runner(fixed, progress=base_progress if progress is not None else None)
        if averager is None:
            averager = _RowAverager(result.rows)
            metadata = dict(result.metadata)
        averager.add(result.rows)
        base_records.append(
            {
                "a": a,
                "true_order": result.metadata["true_order"],
                "seed_entropy": seed if sampled else None,
            }
        )
        classified += result.metadata["classified_outcomes"]
        simulated += result.metadata.get("total_simulated_trials", 0)
    metadata.update(
        {
            "a": None,
            "true_order": None,
            "base_mode": "all",
            "base_count": len(bases),
            "bases": list(bases),
            "base_records": base_records,
            "base_weighting": "uniform over all coprime bases satisfying 2 <= a <= N-2",
            "requested_seed": config.seed,
            "seed_entropy": seed_entropy,
            "trials_per_base": config.trials if sampled else None,
            "trials_per_averaged_point_per_algorithm": config.trials * len(bases)
            if sampled
            else None,
            "confidence_intervals": "stratified Wilson/MOVER 95%; independent-sample differences"
            if sampled
            else "not sampled; arithmetic mean of exact numerical probabilities",
            "classified_outcomes": classified,
            "calculation_elapsed_seconds": time.perf_counter() - start,
        }
    )
    if "total_simulated_trials" in metadata:
        metadata["total_simulated_trials"] = simulated
    for field in (
        "trials_per_algorithm_per_site",
        "trials_per_algorithm_per_pair",
        "trials_per_algorithm_per_probability",
    ):
        if field in metadata:
            metadata[field] = config.trials * len(bases) if sampled else None
    return result_type(config, averager.finish(), metadata)
