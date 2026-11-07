"""Uniform coprime-base averages of fixed-t single-position recovery losses."""

from collections import Counter, defaultdict
from dataclasses import replace
import math

import numpy as np

from graphs.control_error.order_oracle import ExactOrderOracle, sample_coprime_bases

from .initial_slope import MeasurementSlopeResult, Z95, _classifier, _ratio
from .position_loss import _PositionMoments, position_loss_batch, run_position_loss


def eligible_base_count(oracle, order_filter):
    # In a finite abelian group, the elements of 2-power order form its
    # Sylow-2 subgroup, of size the largest power of two dividing phi(N).
    return (
        oracle.phi - (oracle.phi & -oracle.phi)
        if order_filter == "non-power-of-two"
        else oracle.eligible_base_count
    )


def sample_filtered_bases(oracle, size, rng, order_filter):
    """Uniform rejection sampling, without enumerating the coprime population."""
    if eligible_base_count(oracle, order_filter) == 0:
        raise ValueError("no coprime bases satisfy the selected order filter")
    bases, orders = [], []
    remaining = size
    while remaining:
        candidates = sample_coprime_bases(oracle.N, remaining, rng)
        candidate_orders = np.fromiter(
            (oracle.order(int(a)) for a in candidates), np.int64, len(candidates)
        )
        keep = (
            np.ones(len(candidates), dtype=bool)
            if order_filter == "all"
            else (candidate_orders & (candidate_orders - 1)) != 0
        )
        bases.append(candidates[keep])
        orders.append(candidate_orders[keep])
        remaining -= int(keep.sum())
    return np.concatenate(bases), np.concatenate(orders)


def _base_statistics(order_counts):
    total = sum(order_counts.values())
    records = [
        {
            "true_order": order,
            "m": (order - 1).bit_length(),
            "weight": count / total,
            "count": count,
        }
        for order, count in sorted(order_counts.items())
    ]
    return {
        "order_records": records,
        "mean_m": math.fsum(row["weight"] * row["m"] for row in records),
        "min_m": min(row["m"] for row in records),
        "max_m": max(row["m"] for row in records),
    }


def _metadata(config, oracle, entropy):
    return {
        "N": config.N,
        "a": None,
        "true_order": None,
        "m": None,
        "base_mode": config.base_mode,
        "order_filter": config.order_filter,
        "base_count": eligible_base_count(oracle, config.order_filter),
        "base_count_before_order_filter": oracle.eligible_base_count,
        "excluded_base_count": oracle.eligible_base_count
        - eligible_base_count(oracle, config.order_filter),
        "base_population": "2 <= a <= N-2 and gcd(a,N)=1"
        + (
            ", conditioned on non-power-of-two order"
            if config.order_filter == "non-power-of-two"
            else ""
        ),
        "base_weighting": "uniform over eligible bases; order classes are weighted by base multiplicity",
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
        "seed": config.seed if config.method == "monte-carlo" else None,
        "seed_entropy": entropy,
        "batch_size": config.batch_size if config.method == "monte-carlo" else None,
        "same_order_reuse": "at fixed N, ideal modular readout-noise distributions depend only on r; the supported recovery rules test modular powers against 1, so their success masks also depend only on r; one representative per order is used",
        "backend": "exact conditional probabilities"
        if config.method == "exact"
        else "batched full-distribution eigenphase conditional sampling; no frequency window or statevector",
        "minimum_over_plotted_t": None,
    }


def _site_template(config, algorithm, i, base_count):
    return {
        "N": config.N,
        "a": None,
        "true_order": None,
        "m": None,
        "base_mode": config.base_mode,
        "base_count": base_count,
        "num_phase_bits": config.t_values[0],
        "algorithm": algorithm,
        "bit_position": i,
        "region": "base-averaged",
        "head_or_tail": "",
        "method": config.method,
        "postprocess": config.postprocess_mode,
        "site_sampling_probability": None,
    }


def _add_interval(row, field, value, se):
    row[field] = value
    error_field = (
        "loss_standard_error"
        if field == "loss_contribution"
        else field + "_standard_error"
    )
    interval_prefix = "loss" if field == "loss_contribution" else field
    row[error_field] = se
    row[interval_prefix + "_ci95_low"] = value - Z95 * se if se is not None else None
    row[interval_prefix + "_ci95_high"] = value + Z95 * se if se is not None else None


def _summary(config, sites, baseline, baseline_se, base_count):
    row = {
        "N": config.N,
        "a": None,
        "true_order": None,
        "m": None,
        "base_mode": config.base_mode,
        "base_count": base_count,
        "num_phase_bits": config.t_values[0],
        "method": config.method,
        "postprocess": config.postprocess_mode,
    }
    _add_interval(row, "clean_success_probability", baseline, baseline_se)
    endpoints = {}
    for algorithm in ("standard", "kitaev"):
        endpoint = [site for site in sites if site["algorithm"] == algorithm][-1]
        endpoints[algorithm] = endpoint
        loss, se = (
            endpoint["cumulative_loss"],
            endpoint["cumulative_loss_standard_error"],
        )
        _add_interval(row, algorithm + "_loss_rate", loss, se)
        _add_interval(row, algorithm + "_initial_slope", -loss, se)
    endpoint = endpoints["kitaev"]
    difference = endpoint["cumulative_loss"] - endpoints["standard"]["cumulative_loss"]
    _add_interval(
        row,
        "difference_initial_slope",
        difference,
        endpoint["cumulative_difference_standard_error"],
    )
    covariance = None
    if config.method == "monte-carlo":
        vs = endpoints["standard"]["cumulative_loss_standard_error"] ** 2
        vk = endpoint["cumulative_loss_standard_error"] ** 2
        vd = endpoint["cumulative_difference_standard_error"] ** 2
        cross = (vs + vk - vd) / 2
        covariance = np.array([[vk, cross], [cross, vs]])
    row.update(
        _ratio(
            "slope_ratio",
            row["kitaev_loss_rate"],
            row["standard_loss_rate"],
            covariance,
            config.zero_slope_tolerance,
        )
    )
    return row


def _all_bases(config, oracle, entropy, progress):
    groups = defaultdict(list)
    for a in range(2, config.N - 1):
        if math.gcd(a, config.N) != 1:
            continue
        order = oracle.order(a)
        if config.order_filter == "all" or order & (order - 1):
            groups[order].append(a)
    count = sum(map(len, groups.values()))
    if count != eligible_base_count(oracle, config.order_filter):
        raise RuntimeError("eligible base enumeration disagrees with the group count")
    parts = []
    records = []
    for index, (order, bases) in enumerate(sorted(groups.items()), 1):
        seed = (
            int(
                np.random.SeedSequence([entropy, order]).generate_state(
                    1, dtype=np.uint64
                )[0]
            )
            if entropy is not None
            else None
        )
        fixed = replace(config, a=bases[0], base_mode="fixed", seed=seed)

        def group_progress(t, stage, done, total):
            if progress:
                progress(t, f"order {order}: {stage}", done, total)

        part = run_position_loss(fixed, progress=group_progress)
        parts.append((len(bases) / count, part))
        records.extend(
            {
                "a": a,
                "true_order": order,
                "weight": 1 / count,
                "paired_trials_per_position": config.trials
                if config.method == "monte-carlo"
                else None,
                "shared_order_seed": seed,
            }
            for a in bases
        )
        if progress:
            progress(config.t_values[0], "complete order groups", index, len(groups))
    sites = []
    for position, first in enumerate(parts[0][1].site_rows):
        row = _site_template(config, first["algorithm"], first["bit_position"], count)
        for field in (
            "clean_success_probability",
            "paired_clean_success_probability",
            "single_flip_success_probability",
        ):
            row[field] = math.fsum(
                weight * part.site_rows[position][field] for weight, part in parts
            )
        for field, se_field in (
            ("loss_contribution", "loss_standard_error"),
            ("cumulative_loss", "cumulative_loss_standard_error"),
            ("cumulative_difference", "cumulative_difference_standard_error"),
        ):
            value = math.fsum(
                weight * part.site_rows[position][field] for weight, part in parts
            )
            se = (
                math.sqrt(
                    math.fsum(
                        (weight * part.site_rows[position][se_field]) ** 2
                        for weight, part in parts
                    )
                )
                if config.method == "monte-carlo"
                else None
            )
            _add_interval(row, field, value, se)
        row["sampled_trials"] = (
            count * config.trials if config.method == "monte-carlo" else None
        )
        sites.append(row)
    baseline = math.fsum(
        weight * part.rows[0]["clean_success_probability"] for weight, part in parts
    )
    baseline_se = (
        math.sqrt(
            math.fsum(
                (weight * part.rows[0]["clean_success_probability_standard_error"]) ** 2
                for weight, part in parts
            )
        )
        if config.method == "monte-carlo"
        else None
    )
    metadata = _metadata(config, oracle, entropy)
    metadata.update(
        _base_statistics({order: len(bases) for order, bases in groups.items()})
    )
    metadata.update(
        base_records=records,
        distinct_bases_evaluated=count,
        trials_per_base_per_position=config.trials
        if config.method == "monte-carlo"
        else None,
        trials_per_position_per_algorithm=count * config.trials
        if config.method == "monte-carlo"
        else None,
        independently_sampled_order_groups=len(groups)
        if config.method == "monte-carlo"
        else None,
        actual_quantum_trials_per_position=len(groups) * config.trials
        if config.method == "monte-carlo"
        else None,
        uncertainty="exact numerical probabilities"
        if config.method == "exact"
        else "independent order strata, weighted by squared base multiplicity fractions; same-order bases share samples and are fully correlated; cumulative/difference covariance retained",
        mean_m_kind="exact base-weighted mean",
    )
    return MeasurementSlopeResult(
        config, [_summary(config, sites, baseline, baseline_se, count)], sites, metadata
    )


def _random_bases(config, oracle, entropy, progress):
    t = config.t_values[0]
    phase_rng, measurement_rng, base_rng = [
        np.random.default_rng(np.random.SeedSequence([entropy, t, channel]))
        for channel in range(3)
    ]
    positions = _PositionMoments(t)
    base_counts, order_counts = Counter(), Counter()
    representatives = {}
    clean_sum = 0.0
    for offset in range(0, config.trials, config.batch_size):
        size = min(config.batch_size, config.trials - offset)
        bases, orders = sample_filtered_bases(
            oracle, size, base_rng, config.order_filter
        )
        base_counts.update(map(int, bases))
        order_counts.update(map(int, orders))
        losses = np.empty((size, 2, t))
        for order_value in np.unique(orders):
            order = int(order_value)
            indices = np.flatnonzero(orders == order)
            if order not in representatives:
                fixed = replace(config, a=int(bases[indices[0]]), base_mode="fixed")
                representatives[order] = (fixed, _classifier(fixed, t))
            fixed, classifier = representatives[order]
            numerators = phase_rng.integers(order, size=len(indices))
            uniforms = measurement_rng.random((len(indices), t))
            clean, group_losses = position_loss_batch(
                fixed, numerators, uniforms, classifier
            )
            losses[indices] = group_losses
            clean_sum += float(clean.sum())
        positions.add(losses)
        if progress:
            progress(
                t,
                "random-base paired trials at every position",
                offset + size,
                config.trials,
            )
    baseline = clean_sum / config.trials
    baseline_se = math.sqrt(max(0, baseline * (1 - baseline)) / (config.trials - 1))
    loss, loss_se, cumulative, cumulative_se = positions.finish()
    difference, difference_se = positions.difference_estimates()
    count = eligible_base_count(oracle, config.order_filter)
    sites = []
    for algorithm_index, algorithm in enumerate(("standard", "kitaev")):
        for i in range(t):
            row = _site_template(config, algorithm, i + 1, count)
            row.update(
                clean_success_probability=baseline,
                paired_clean_success_probability=baseline,
                single_flip_success_probability=baseline
                - float(loss[algorithm_index, i]),
                sampled_trials=config.trials,
            )
            _add_interval(
                row,
                "loss_contribution",
                float(loss[algorithm_index, i]),
                float(loss_se[algorithm_index, i]),
            )
            _add_interval(
                row,
                "cumulative_loss",
                float(cumulative[algorithm_index, i]),
                float(cumulative_se[algorithm_index, i]),
            )
            _add_interval(
                row,
                "cumulative_difference",
                float(difference[i]),
                float(difference_se[i]),
            )
            sites.append(row)
    metadata = _metadata(config, oracle, entropy)
    metadata.update(_base_statistics(order_counts))
    metadata.update(
        base_records=[
            {"a": a, "true_order": oracle.order(a), "sampled_trials": draws}
            for a, draws in sorted(base_counts.items())
        ],
        distinct_bases_evaluated=len(base_counts),
        trials_per_position_per_algorithm=config.trials,
        total_base_draws=config.trials,
        base_sampling="fresh uniform coprime base with replacement on each paired trial; rejection applies the selected order filter; no complete base enumeration",
        uncertainty="pointwise approximate 95% intervals from iid paired trials including base selection; all positions and both implementations share each trial's selected base, eigenphase, and measurement uniforms",
        mean_m_kind="sample mean over base draws",
    )
    return MeasurementSlopeResult(
        config, [_summary(config, sites, baseline, baseline_se, count)], sites, metadata
    )


def run_base_averaged_position_loss(config, progress=None):
    oracle = ExactOrderOracle(config.N)
    entropy = (
        int(np.random.SeedSequence(config.seed).entropy)
        if config.method == "monte-carlo"
        else None
    )
    return (
        _all_bases(config, oracle, entropy, progress)
        if config.base_mode == "all"
        else _random_bases(config, oracle, entropy, progress)
    )
