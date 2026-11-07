"""Circular Gaussian display smoothing of discrete phase probability masses."""

import math

import numpy as np

from .common import Z95, _integer


def normalize_distribution_style(value):
    value = str(value).lower()
    value = {"stems": "raw", "smoothed": "smooth"}.get(value, value)
    if value not in ("raw", "smooth", "both"):
        raise ValueError("distribution style must be raw, smooth, or both")
    return value


def validate_sigma_bins(value):
    if isinstance(value, bool):
        raise ValueError("--smooth-sigma-bins must be finite and positive")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("--smooth-sigma-bins must be finite and positive")
    return value


def circular_gaussian_kernel(num_bins, sigma_bins):
    num_bins = _integer(num_bins, "num_bins")
    sigma_bins = validate_sigma_bins(sigma_bins)
    with np.errstate(over="ignore", under="ignore"):
        if sigma_bins < num_bins / 8:
            # Wrap the integer-lattice Gaussian, retaining eight standard
            # deviations. Distinct periodic images add into the same cell.
            radius = math.ceil(8 * sigma_bins)
            offsets = np.arange(-radius, radius + 1)
            weights = np.bincount(
                offsets % num_bins,
                weights=np.exp(-0.5 * (offsets / sigma_bins) ** 2),
                minlength=num_bins,
            )
        else:
            # Poisson summation evaluates the same periodized Gaussian with
            # few terms when the width approaches or exceeds the period.
            phase = 2 * np.pi * np.arange(num_bins) / num_bins
            weights = np.ones(num_bins)
            harmonics = math.ceil((num_bins / sigma_bins) * (8.5 / (2 * math.pi)))
            for harmonic in range(1, harmonics + 1):
                scale = np.float64(sigma_bins / num_bins) * harmonic
                coefficient = np.exp(-2 * np.pi**2 * scale**2)
                weights += 2 * coefficient * np.cos(harmonic * phase)
    return weights / weights.sum()


def _convolve(values, kernel):
    return np.fft.irfft(np.fft.rfft(values) * np.fft.rfft(kernel), n=len(values))


def smooth_phase_masses(values, sigma_bins):
    """Linear, mass-preserving circular convolution, also valid for differences.

    Width is measured in displayed histogram bins. No clipping, resampling,
    or renormalization of a phase window is applied. Floating-point roundoff
    can produce values of order machine epsilon in otherwise zero cells.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or np.any(~np.isfinite(values)):
        raise ValueError("smoothing requires a nonempty finite one-dimensional array")
    return _convolve(values, circular_gaussian_kernel(len(values), sigma_bins))


def smoothed_mass_estimate(counts, trials, sigma_bins):
    """Approximate intervals for kernel-weighted per-trial observations.

    For q_j=sum_b w_(j-b) p_b, the sample variance of its mean is
    [sum_b w_(j-b)^2 p_hat_b - q_hat_j^2]/(trials-1). This includes the
    multinomial covariance between original bins.
    """
    trials = _integer(trials, "trials", 2)
    counts = np.asarray(counts)
    if (
        counts.ndim != 1
        or not len(counts)
        or counts.dtype.kind not in "iu"
        or np.any(counts < 0)
        or int(counts.sum()) != trials
    ):
        raise ValueError("counts must be nonnegative integers summing to trials")
    kernel = circular_gaussian_kernel(len(counts), sigma_bins)
    probabilities = counts / trials
    mean = _convolve(probabilities, kernel)
    variance = np.maximum(
        0, (_convolve(probabilities, kernel**2) - mean**2) / (trials - 1)
    )
    half = Z95 * np.sqrt(variance)
    return mean, variance, np.maximum(0, mean - half), np.minimum(1, mean + half)
