"""Raw phase histograms for native Standard and compiled Kitaev control noise."""

from dataclasses import dataclass
import struct
import time

import numpy as np

from .common import Z95, _integer
from .distribution_sampling import PhaseNoiseLayout, noisy_phase_paths, outcome_bins
from .order_oracle import ExactOrderOracle
from .probability_sweep import (
    ProbabilitySweepConfig,
    native_error_sites,
    site_counts,
    site_location,
)


@dataclass(frozen=True)
class PhaseDistributionConfig:
    N: int
    a: int
    num_bits: int
    probabilities: tuple[float, ...] = (0.01,)
    paulis: tuple[str, ...] = ("X", "Z")
    trials: int = 100_000
    seed: int | None = None
    batch_size: int = 1024
    cases: tuple[int, ...] = (1, 2, 3)
    region: str = "all"
    bins: int | None = None
    max_bins: int = 2**18
    reference_method: str = "auto"
    max_exact_reference_outcomes: int = 2**18

    def __post_init__(self):
        # The new sampler needs no full Standard statevector. Native sites
        # and common validation come from the existing model unchanged.
        probe = self.site_config()
        for name in (
            "N",
            "a",
            "num_bits",
            "probabilities",
            "trials",
            "seed",
            "cases",
            "region",
        ):
            object.__setattr__(self, name, getattr(probe, name))
        if self.N > np.iinfo(np.int64).max:
            raise ValueError(
                "N must fit a signed 64-bit integer for eigenphase sampling"
            )
        paulis = (self.paulis,) if isinstance(self.paulis, str) else self.paulis
        paulis = tuple(dict.fromkeys(str(value).upper() for value in paulis))
        if not paulis or any(value not in ("X", "Z") for value in paulis):
            raise ValueError("select X, Z, or both for --pauli")
        object.__setattr__(self, "paulis", paulis)
        for name in ("batch_size", "max_bins", "max_exact_reference_outcomes"):
            object.__setattr__(self, name, _integer(getattr(self, name), name))
        if self.bins is not None:
            object.__setattr__(self, "bins", _integer(self.bins, "bins"))
        if self.num_bins > 2**self.num_bits:
            raise ValueError(
                "--bins cannot exceed the number of discrete phase outcomes"
            )
        if self.num_bins > self.max_bins:
            raise ValueError(
                f"plot/export requires {self.num_bins:,} bins; limit is {self.max_bins:,}. Use --bins to aggregate outcomes or raise --max-bins."
            )
        if self.reference_method not in ("auto", "exact", "monte-carlo"):
            raise ValueError("reference_method must be auto, exact, or monte-carlo")
        if (
            self.reference_method == "exact"
            and 2**self.num_bits > self.max_exact_reference_outcomes
        ):
            raise ValueError(
                "exact clean reference exceeds --max-exact-reference-outcomes; choose auto/monte-carlo or raise that limit"
            )

    @property
    def num_bins(self):
        return 2**self.num_bits if self.bins is None else self.bins

    def site_config(self):
        return ProbabilitySweepConfig(
            self.N,
            self.a,
            self.num_bits,
            self.probabilities,
            trials=self.trials,
            seed=self.seed,
            cases=self.cases,
            region=self.region,
            algorithms=("kitaev",),
            kitaev_model="compiled",
        )


def bin_edges(num_bits, bins):
    """Exact integer partitions for b=floor(y*bins/2**t)."""
    Q = 1 << num_bits
    return tuple((index * Q + bins - 1) // bins for index in range(bins + 1))


def exact_clean_histogram(order, num_bits, bins):
    """Order-coset geometric sums; averages all modular eigenphases exactly.

    Q=mr+R has R orbit cosets of length m+1 and r-R of length m.
    This evaluates all Q probabilities without summing r separate circuits.
    """
    order, num_bits = _integer(order, "order"), _integer(num_bits, "num_bits")
    bins = _integer(bins, "bins")
    Q = 1 << num_bits
    if bins > Q:
        raise ValueError("bins cannot exceed Q")
    labels = np.arange(Q, dtype=np.int64)
    # This routine is only used within the configurable full-outcome cap.
    if Q <= 2**31:
        phase = (labels * (order % Q) % Q) / Q
    else:
        phase = np.fromiter((int(y) * (order % Q) % Q / Q for y in labels), float, Q)
    phase = np.minimum(phase, 1 - phase)
    length, remainder = divmod(Q, order)
    denominator = np.sinc(phase)
    short = length * np.sinc(length * phase) / denominator
    long = (length + 1) * np.sinc((length + 1) * phase) / denominator
    probabilities = ((order - remainder) * short**2 + remainder * long**2) / Q**2
    probabilities /= probabilities.sum()
    indices = labels * bins // Q
    return np.bincount(indices, weights=probabilities, minlength=bins)


def distribution_rng(entropy, pauli, algorithm, p, channel):
    words = struct.unpack("!II", struct.pack("!d", p))
    key = (
        {"X": 0, "Z": 1}[pauli],
        {"standard": 0, "kitaev": 1, "reference": 2}[algorithm],
        *words,
        channel,
    )
    return np.random.default_rng(np.random.SeedSequence(entropy, spawn_key=key))


@dataclass
class PhaseDistributionResult:
    config: PhaseDistributionConfig
    order: int
    counts: dict
    reference: np.ndarray
    reference_counts: np.ndarray | None
    metadata: dict


def run_phase_distribution(config, progress=None):
    start = time.perf_counter()
    order = ExactOrderOracle(config.N).order(config.a)
    entropy = int(np.random.SeedSequence(config.seed).entropy)
    point = config.site_config()
    layouts = {
        algorithm: PhaseNoiseLayout(
            algorithm, config.num_bits, native_error_sites(point, algorithm)
        )
        for algorithm in ("standard", "kitaev")
    }
    exact_reference = (
        config.reference_method != "monte-carlo"
        and 2**config.num_bits <= config.max_exact_reference_outcomes
    )
    total = config.trials * (
        2 * len(config.paulis) * len(config.probabilities) + int(not exact_reference)
    )
    completed, counts, audit = 0, {}, []

    def sample(layout, pauli, p, label):
        nonlocal completed
        streams = [
            distribution_rng(entropy, pauli, label, p, channel) for channel in range(3)
        ]
        histogram = np.zeros(config.num_bins, dtype=np.int64)
        faults_total = trials_with_faults = 0
        for offset in range(0, config.trials, config.batch_size):
            size = min(config.batch_size, config.trials - offset)
            numerators = streams[0].integers(order, size=size)
            active = streams[1].random((size, len(layout.sites))) < p
            uniforms = streams[2].random((size, config.num_bits))
            bits, _ = noisy_phase_paths(
                layout, numerators, order, active, pauli, uniforms=uniforms
            )
            histogram += np.bincount(
                outcome_bins(bits, config.num_bins), minlength=config.num_bins
            )
            faults_total += int(active.sum())
            trials_with_faults += int(np.count_nonzero(active.any(axis=1)))
            completed += size
            if progress is not None:
                progress(completed, total, pauli, label, p)
        return histogram, faults_total, trials_with_faults

    if exact_reference:
        reference_counts = None
        reference = exact_clean_histogram(order, config.num_bits, config.num_bins)
    else:
        reference_counts, _, _ = sample(
            PhaseNoiseLayout("kitaev", config.num_bits, ()), "X", 0.0, "reference"
        )
        reference = reference_counts / config.trials
    for pauli in config.paulis:
        for p in config.probabilities:
            for algorithm, layout in layouts.items():
                histogram, fault_count, nonzero = sample(layout, pauli, p, algorithm)
                counts[pauli, p, algorithm] = histogram
                audit.append(
                    dict(
                        pauli=pauli,
                        error_probability=p,
                        algorithm=algorithm,
                        trials=config.trials,
                        sampled_faults_total=fault_count,
                        trials_with_faults=nonzero,
                        expected_faults_per_trial=p * len(layout.sites),
                    )
                )
    metadata = dict(
        N=config.N,
        a=config.a,
        true_order=order,
        num_phase_bits=config.num_bits,
        probabilities=list(config.probabilities),
        paulis=list(config.paulis),
        trials_per_algorithm_per_pauli_per_probability=config.trials,
        cases=list(config.cases),
        region=config.region,
        kitaev_model="compiled",
        method="monte-carlo",
        requested_reference_method=config.reference_method,
        reference_method="exact" if exact_reference else "monte-carlo",
        reference_trials=None if exact_reference else config.trials,
        max_exact_reference_outcomes=config.max_exact_reference_outcomes,
        seed=config.seed,
        seed_entropy=entropy,
        batch_size=config.batch_size,
        bins=config.num_bins,
        requested_bins=config.bins,
        max_bins=config.max_bins,
        discrete_outcomes=2**config.num_bits,
        binning="b=floor(y*bins/2^t); sum probability mass, without smoothing or renormalizing a phase window",
        noise_model="independent Bernoulli fault at every selected native site; selected pure Pauli at all faulty sites; multiple faults allowed",
        compiled_measurement_gap="excluded",
        compiled_zero_angle_feedback="retained",
        site_counts={
            name: site_counts(layout.sites, config.num_bits)
            for name, layout in layouts.items()
        },
        eligible_locations={
            name: [site_location(site, config.num_bits) for site in layout.sites]
            for name, layout in layouts.items()
        },
        noise_audit=audit,
        sampling="uniform eigenphase s/r; independent phase, fault and measurement RNG streams for every circuit/Pauli/p",
        backend="batched conditional sampling of original Standard IQFT gates and compiled Kitaev gaps; no full noisy statevector or frequency-window truncation",
        reference_definition="common noiseless marginal distribution for modular work input |1>, averaged uniformly over s/r",
        confidence_intervals="pointwise 95% Wilson for bin masses; independent-sample Newcombe for Standard-minus-Kitaev; not simultaneous bands",
        postprocessing="raw phase outcomes before classical order recovery",
        sampled_quantum_paths=completed,
        calculation_elapsed_seconds=time.perf_counter() - start,
    )
    return PhaseDistributionResult(
        config, order, counts, reference, reference_counts, metadata
    )


def _wilson(counts, trials):
    probability = counts / trials
    denominator = 1 + Z95**2 / trials
    center = (probability + Z95**2 / (2 * trials)) / denominator
    half = (
        Z95
        * np.sqrt(probability * (1 - probability) / trials + Z95**2 / (4 * trials**2))
        / denominator
    )
    return (
        probability,
        np.where(counts == 0, 0, np.maximum(0, center - half)),
        np.where(counts == trials, 1, np.minimum(1, center + half)),
    )


def distribution_estimates(result, pauli, p):
    standard, slo, shi = _wilson(
        result.counts[pauli, p, "standard"], result.config.trials
    )
    kitaev, klo, khi = _wilson(result.counts[pauli, p, "kitaev"], result.config.trials)
    difference = standard - kitaev
    dlo = difference - np.sqrt((standard - slo) ** 2 + (khi - kitaev) ** 2)
    dhi = difference + np.sqrt((shi - standard) ** 2 + (kitaev - klo) ** 2)
    return dict(
        standard_probability=standard,
        standard_ci95_low=slo,
        standard_ci95_high=shi,
        kitaev_probability=kitaev,
        kitaev_ci95_low=klo,
        kitaev_ci95_high=khi,
        difference_probability=difference,
        difference_ci95_low=np.maximum(-1, dlo),
        difference_ci95_high=np.minimum(1, dhi),
    )


def distribution_rows(result):
    config = result.config
    Q, edges = 1 << config.num_bits, bin_edges(config.num_bits, config.num_bins)
    for p in config.probabilities:
        for pauli in config.paulis:
            estimates = distribution_estimates(result, pauli, p)
            for index, (left, right) in enumerate(
                zip(edges[:-1], edges[1:], strict=True)
            ):
                yield dict(
                    N=config.N,
                    a=config.a,
                    true_order=result.order,
                    num_phase_bits=config.num_bits,
                    error_probability=p,
                    pauli=pauli,
                    bin_index=index,
                    outcome_start=left,
                    outcome_stop_exclusive=right,
                    phase_start=left / Q,
                    phase_stop=right / Q,
                    phase_center=(left + right - 1) / (2 * Q),
                    trials_per_algorithm=config.trials,
                    standard_count=int(result.counts[pauli, p, "standard"][index]),
                    kitaev_count=int(result.counts[pauli, p, "kitaev"][index]),
                    noiseless_probability=float(result.reference[index]),
                    noiseless_count=None
                    if result.reference_counts is None
                    else int(result.reference_counts[index]),
                    **{name: float(value[index]) for name, value in estimates.items()},
                )
