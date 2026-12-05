"""Single-position and cumulative recovery losses at one fixed phase precision."""

import math
import time

import numpy as np

from shor_common.shor_utils import default_num_phase_bits

from .initial_slope import (
    MeasurementSlopeResult,
    Z95,
    _Moments,
    _classifier,
    _labels,
    _site_row,
    _summary_row,
    run_measurement_slope_sweep,
    sample_kitaev_paths,
)


class _PositionMoments:
    """Accumulate per-position losses and cumulative losses on paired trials.

    Computing the cumulative loss on each trial retains all cross-position
    covariance without allocating a (2t)x(2t) covariance matrix.
    """

    def __init__(self, t):
        self.count = 0
        self.loss_sum = np.zeros((2, t))
        self.loss_squares = np.zeros((2, t))
        self.cumulative_sum = np.zeros((2, t))
        self.cumulative_squares = np.zeros((2, t))
        self.difference_sum = np.zeros(t)
        self.difference_squares = np.zeros(t)

    def add(self, losses):
        # losses has axes (trial, algorithm, position).
        cumulative = np.cumsum(losses, axis=2)
        self.count += len(losses)
        self.loss_sum += losses.sum(axis=0)
        self.loss_squares += (losses**2).sum(axis=0)
        self.cumulative_sum += cumulative.sum(axis=0)
        self.cumulative_squares += (cumulative**2).sum(axis=0)
        difference = cumulative[:, 1] - cumulative[:, 0]
        self.difference_sum += difference.sum(axis=0)
        self.difference_squares += (difference**2).sum(axis=0)

    def difference_estimates(self):
        mean = self.difference_sum / self.count
        variance = (self.difference_squares - self.difference_sum**2 / self.count) / (
            self.count * (self.count - 1)
        )
        return mean, np.sqrt(np.maximum(0, variance))

    def finish(self):
        def estimates(total, squares):
            mean = total / self.count
            variance = (squares - total**2 / self.count) / (
                self.count * (self.count - 1)
            )
            return mean, np.sqrt(np.maximum(0, variance))

        loss, loss_se = estimates(self.loss_sum, self.loss_squares)
        cumulative, cumulative_se = estimates(
            self.cumulative_sum, self.cumulative_squares
        )
        return loss, loss_se, cumulative, cumulative_se


def _exact_positions(config, progress):
    result = run_measurement_slope_sweep(config, progress=progress)
    for algorithm in ("standard", "kitaev"):
        cumulative = 0.0
        for row in result.site_rows:
            if row["algorithm"] != algorithm:
                continue
            cumulative += row["loss_contribution"]
            row.update(
                loss_ci95_low=None,
                loss_ci95_high=None,
                cumulative_loss=cumulative,
                cumulative_loss_standard_error=None,
                cumulative_loss_ci95_low=None,
                cumulative_loss_ci95_high=None,
            )
    return result


def _sampled_positions(config, progress):
    t = config.t_values[0]
    head = min(2 * config.m, t)
    entropy = int(np.random.SeedSequence(config.seed).entropy)
    phase_rng, measurement_rng = [
        np.random.default_rng(np.random.SeedSequence([entropy, t, channel]))
        for channel in range(2)
    ]
    classifier = _classifier(config, t)
    moments, positions = _Moments(), _PositionMoments(t)
    for offset in range(0, config.trials, config.batch_size):
        size = min(config.batch_size, config.trials - offset)
        numerators = phase_rng.integers(config.true_order, size=size)
        uniforms = measurement_rng.random((size, t))
        clean_success, losses = position_loss_batch(
            config, numerators, uniforms, classifier
        )
        positions.add(losses)
        values = np.column_stack(
            (
                clean_success,
                losses[:, 0, :head].mean(axis=1),
                losses[:, 0, head:].mean(axis=1) if head < t else np.zeros(size),
                losses[:, 1, :head].mean(axis=1),
                losses[:, 1, head:].mean(axis=1) if head < t else np.zeros(size),
            )
        )
        moments.add(values)
        if progress:
            progress(t, "paired trials at every position", offset + size, config.trials)
    mean, covariance = moments.finish()
    loss, loss_se, cumulative, cumulative_se = positions.finish()
    _, difference_se = positions.difference_estimates()
    rows = []
    for algorithm_index, algorithm in enumerate(("standard", "kitaev")):
        for i in range(1, t + 1):
            value, se = (
                float(loss[algorithm_index, i - 1]),
                float(loss_se[algorithm_index, i - 1]),
            )
            total, total_se = (
                float(cumulative[algorithm_index, i - 1]),
                float(cumulative_se[algorithm_index, i - 1]),
            )
            row = _site_row(
                config,
                t,
                algorithm,
                i,
                float(mean[0]),
                float(mean[0]),
                float(mean[0]) - value,
                value,
                se,
                config.trials,
            )
            # Every position is evaluated, so no site-selection probability applies.
            row.update(
                site_sampling_probability=None,
                loss_ci95_low=value - Z95 * se,
                loss_ci95_high=value + Z95 * se,
                cumulative_loss=total,
                cumulative_loss_standard_error=total_se,
                cumulative_loss_ci95_low=total - Z95 * total_se,
                cumulative_loss_ci95_high=total + Z95 * total_se,
                cumulative_difference_standard_error=float(difference_se[i - 1]),
            )
            rows.append(row)
    summary = _summary_row(config, t, mean, covariance)
    metadata = {
        "N": config.N,
        "a": config.a,
        "true_order": config.true_order,
        "m": config.m,
        "t_values": [t],
        "base_mode": "fixed",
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
        "seed": config.seed,
        "seed_entropy": entropy,
        "batch_size": config.batch_size,
        "backend": "batched exact eigenphase conditional sampling; full distribution without frequency windows or statevectors",
        "sampling": "uniform eigenphase, shared clean trajectory and measurement uniforms; exactly one forced flip at every position for both implementations",
        "uncertainty": "pointwise approximate 95% normal intervals; cumulative variances include cross-position covariance, and Kitaev-minus-standard difference variances also include covariance between implementations",
        "minimum_over_plotted_t": summary["q"] if summary["q_defined"] else None,
    }
    return MeasurementSlopeResult(config, [summary], rows, metadata)


def position_loss_batch(config, numerators, uniforms, classifier):
    """Paired fixed-order losses reused by fixed and random-base estimators."""
    t, size = config.t_values[0], len(numerators)
    clean = sample_kitaev_paths(
        numerators, config.true_order, t, np.zeros(size, dtype=int), uniforms
    )
    clean_success = np.fromiter(
        (classifier(int(y)) for y in _labels(clean)), float, size
    )
    losses = np.empty((size, 2, t))
    for i in range(1, t + 1):
        standard = clean.copy()
        standard[:, i - 1] ^= 1
        kitaev = sample_kitaev_paths(
            numerators, config.true_order, t, np.full(size, i), uniforms
        )
        for algorithm, noisy in enumerate((standard, kitaev)):
            success = np.fromiter(
                (classifier(int(y)) for y in _labels(noisy)), float, size
            )
            losses[:, algorithm, i - 1] = clean_success - success
    return clean_success, losses


def run_position_loss(config, progress=None):
    """Evaluate Delta_A,i(t) and sum_(i<=n) Delta_A,i(t), keeping t fixed."""
    if len(config.t_values) != 1:
        raise ValueError(
            "position-loss plots require exactly one fixed phase bit count t"
        )
    start = time.perf_counter()
    if config.base_mode == "fixed":
        result = (
            _exact_positions(config, progress)
            if config.method == "exact"
            else _sampled_positions(config, progress)
        )
    else:
        from .position_base_averaging import run_base_averaged_position_loss

        result = run_base_averaged_position_loss(config, progress=progress)
    mean_m = config.m if config.base_mode == "fixed" else result.metadata["mean_m"]
    t = config.t_values[0]
    result.metadata.update(
        designated_phase_bits=config.t_values[0],
        conventional_phase_bits=default_num_phase_bits(config.N),
        conventional_phase_bits_definition="2*ceil(log2(N))+1; marker is drawn when within the fixed-t plot range",
        transition_reference_position=t / 2 + mean_m,
        cutoff_transition_reference_position=(
            config.ekera_config.cutoff_exponent * t + mean_m
            if config.postprocess_mode == "ekera"
            else None
        ),
        transition_reference_definition="heuristic t/2 + m; m is ceil(log2(r)) for a fixed base, the base-weighted mean m in all mode, or the sampled mean m in random mode; equals half of the existing mean 2m marker",
        cutoff_transition_reference_definition="heuristic alpha*t + m for the Ekera cutoff q < 2**(alpha*t); only drawn within the phase-bit range and when distinct from t/2 + m; reduced denominators and recovery rules can shift or broaden the transition",
        position_sampling="exhaustive",
        trials_per_position_per_algorithm=result.metadata.get(
            "trials_per_position_per_algorithm",
            config.trials if config.method == "monte-carlo" else None,
        ),
        base_mode=config.base_mode,
        order_filter=config.order_filter,
        bit_numbering="i=1 is the most significant phase bit; Kitaev executes t down to 1",
        loss_definition="Delta_A,i(t)=P0(t)-P_A,i(t); exactly position i is physically flipped, including Kitaev feedback propagation",
        cumulative_definition="C_A(n;t)=sum_(i=1..n) Delta_A,i(t); the phase precision and postprocessing stay fixed at t for every n",
        cumulative_difference_definition="D(n;t)=C_Kit(n;t)-C_std(n;t); positive values mean larger accumulated Kitaev recovery loss",
        endpoint_identity="C_A(t;t)=-P_A'(0;t); cumulative sums combine separate single-flip experiments, not simultaneous flips",
        signed_losses="retained, including beneficial flips; cumulative curves need not be monotone",
        site_data_kind="every position evaluated with equal trial count; cumulative and per-position estimates exported together",
        calculation_elapsed_seconds=time.perf_counter() - start,
    )
    grouped = {
        algorithm: [row for row in result.site_rows if row["algorithm"] == algorithm]
        for algorithm in ("standard", "kitaev")
    }
    for standard, kitaev in zip(grouped["standard"], grouped["kitaev"], strict=True):
        difference = kitaev["cumulative_loss"] - standard["cumulative_loss"]
        for row in (standard, kitaev):
            se = row.get("cumulative_difference_standard_error")
            row.update(
                cumulative_difference=difference,
                cumulative_difference_standard_error=se,
                cumulative_difference_ci95_low=difference - Z95 * se
                if se is not None
                else None,
                cumulative_difference_ci95_high=difference + Z95 * se
                if se is not None
                else None,
            )
    for algorithm in ("standard", "kitaev"):
        endpoint = [row for row in result.site_rows if row["algorithm"] == algorithm][
            -1
        ]
        if not math.isclose(
            endpoint["cumulative_loss"],
            result.rows[0][f"{algorithm}_loss_rate"],
            rel_tol=1e-10,
            abs_tol=1e-12,
        ):
            raise RuntimeError(
                "cumulative endpoint does not match the total loss coefficient"
            )
    return result
