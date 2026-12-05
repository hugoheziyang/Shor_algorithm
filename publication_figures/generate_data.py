"""Compute the supplementary publication inputs using the repository models."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache, partial
from itertools import product
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from graphs.control_error.average_loss_ratio import _ratio_row  # noqa: E402
from graphs.control_error.average_loss_sampling import _uncertainty  # noqa: E402
from graphs.control_error.common import sampled_estimate  # noqa: E402
from graphs.control_error.cli import save_csv  # noqa: E402
from graphs.control_error.compiled_kitaev import sample_compiled_kitaev_outcome  # noqa: E402
from graphs.coherent_error.rotation_experiments import TrajectoryConfig, run_baselines  # noqa: E402
from graphs.control_error.number_sweep import (  # noqa: E402
    NumberSweepConfig,
    load_numbers,
    run_number_sweep,
)
from graphs.control_error.order_oracle import ExactOrderOracle  # noqa: E402
from graphs.control_error.phase_distribution import (  # noqa: E402
    PhaseDistributionConfig,
    exact_clean_histogram,
    run_phase_distribution,
)
from graphs.control_error.probability_sweep import (  # noqa: E402
    ProbabilitySweepConfig,
    native_error_sites,
    sample_control_faults,
)
from graphs.control_error.slope_sweep import SlopeSweepConfig, run_slope_sweep  # noqa: E402
from graphs.depolarizing_error.plot_padding_phase_marker_experiment import (  # noqa: E402
    bits_to_integer,
    simulate_padding_marker_experiment,
)
from graphs.depolarizing_error.plot_hamming_distance_vs_error_probability import (  # noqa: E402
    error_config_for_model,
)
from graphs.measurement_error.fixed_error_count import (  # noqa: E402
    ErrorCountConfig,
    average_within_work_bits as average_fixed_count_within_work_bits,
    run_error_count_sweep,
)
from graphs.measurement_error.initial_slope import MeasurementSlopeConfig  # noqa: E402
from graphs.measurement_error.plot_mean_log_order_vs_work_bits import (  # noqa: E402
    average_within_work_bits,
    fit_linear,
    number_statistics,
    validate_numbers,
)
from graphs.measurement_error.position_loss import run_position_loss  # noqa: E402
from shor_common.classical_post import EkeraPostprocessingConfig  # noqa: E402
from shor_common.errors import apply_controlled_unitary_depolarizing_error  # noqa: E402
from shor_common.shor_utils import (  # noqa: E402
    default_num_phase_bits,
    make_basis_state,
    make_controlled_power_factory,
    recover_order_with_mode,
)
from shor_common.work_register_frames import apply_work_register_frame  # noqa: E402
from shor_one_qubit.kitaev_pe import iterative_phase_estimation  # noqa: E402
from shor_standard.phase_estimation import integer_to_bits  # noqa: E402


DATA = Path(__file__).resolve().parent / "source_data"
SEED = 20261130
EKERA = EkeraPostprocessingConfig(frequency_search_bound=0, smoothness_multiplier=1)
MODES = ("one_shot", "ekera")
ALGORITHMS = ("standard", "kitaev")
PAULIS = ("X", "Z")
WORK_NOISE = "per-qubit-depolarizing"
MARKER_BINS = (348, 1230, 1970)
MARKER_P = (0.01, 0.05, 0.10)
MARKER_CHANNELS = (("X", "computational"), ("Z", "computational"), ("Z", "hadamard"))
MARKER_TRIALS = 10_000
INDEPENDENT_MARKER_SETTINGS = dict(
    N=55, a=16, marker_bins=(819, 2458, 5734), random_stream_mode="independent"
)
WORK_RECOVERY_N, WORK_RECOVERY_T = 55, 13
WORK_RESIDUAL_PHASE_FRACTION = 3 / 8
WORK_P = tuple(i / 100 for i in range(1, 21))
WORK_TRIALS = 100_000
CONTROL_P = (0.000125, 0.00025, 0.0005, 0.00075, 0.001, 0.0015, 0.002, 0.003, 0.005)
CONTROL_TRIALS = 20_000
ROTATION_TRIALS = 100_000
READOUT_N = 55
READOUT_TRIALS = 100_000
FIXED_COUNT_TRIALS = 100_000
# Seed entropy recorded in the original fixed-count sweep fb4970b1a8a4.
FIXED_COUNT_SEED = 196530121833747913852972973936848955658
CONTROL_SCALING_SEED = 298458717168566115701861396149994934571


def save_table(name, rows):
    save_csv(DATA / f"{name}.csv", rows)


@lru_cache(maxsize=128)
def recovery_mask(N, a, t, order, mode):
    return np.fromiter(
        (
            recover_order_with_mode(integer_to_bits(y, t), a, N, mode, EKERA) == order
            for y in range(2**t)
        ),
        dtype=bool,
        count=2**t,
    )


def coprime_bases(N):
    return [a for a in range(2, N - 1) if math.gcd(N, a) == 1]


def clean_modulus(N):
    oracle = ExactOrderOracle(N)
    bases_by_order = defaultdict(list)
    for a in coprime_bases(N):
        bases_by_order[oracle.order(a)].append(a)
    t = 2 * (N - 1).bit_length() + 1
    datasets = ("postprocessing", "postprocessing_non_power_of_two")
    counts = dict.fromkeys(datasets, 0)
    totals = {dataset: dict.fromkeys(MODES, 0.0) for dataset in datasets}
    for order, bases in bases_by_order.items():
        included = datasets if order & (order - 1) else ("postprocessing",)
        for dataset in included:
            counts[dataset] += len(bases)
        pmf = exact_clean_histogram(order, t, 2**t)
        # For a fixed N and order, every modular exponent test has the
        # same result for all bases in this class.
        for mode in MODES:
            mask = recovery_mask(N, bases[0], t, order, mode)
            weighted = len(bases) * float(pmf[mask].sum())
            for dataset in included:
                totals[dataset][mode] += weighted

    rows = {}
    for dataset, count in counts.items():
        if not count:
            rows[dataset] = []
            continue
        rows[dataset] = [
            dict(
                N=N,
                t=t,
                base_count=count,
                postprocess=mode,
                value=total / count,
            )
            for mode, total in totals[dataset].items()
        ]
    return rows


def clean_recovery(pool):
    numbers = (15, 21, 33, 55, 77, 95, 123)
    results = list(pool.map(clean_modulus, numbers))
    for dataset in results[0]:
        save_table(dataset, [row for result in results for row in result[dataset]])


def readout_uniform_order_point(job):
    t, mode = job
    oracle = ExactOrderOracle(READOUT_N)
    representatives = {}
    for a in coprime_bases(READOUT_N):
        order = oracle.order(a)
        if order & (order - 1):
            representatives.setdefault(order, a)
    orders = sorted(representatives)
    seeds = np.random.SeedSequence([SEED, 3, t, MODES.index(mode)])
    draw_seed, *sampler_seeds = seeds.spawn(len(orders) + 1)
    rng = np.random.default_rng(draw_seed)
    draws = np.bincount(
        rng.integers(len(orders), size=READOUT_TRIALS), minlength=len(orders)
    )

    clean_successes = 0
    successes = defaultdict(int)
    # Conditional on N and r, the phase path and modular tests depend only
    # on r. Each representative stands for any base with that order.
    for order, count, seed in zip(orders, draws, sampler_seeds, strict=True):
        config = MeasurementSlopeConfig(
            N=READOUT_N,
            a=representatives[order],
            t_values=(t,),
            method="monte-carlo",
            trials=int(count),
            seed=int(seed.generate_state(1, dtype=np.uint64)[0]),
            postprocess_mode=mode,
            ekera_config=EKERA,
        )
        samples = run_position_loss(config).site_rows
        clean_successes += round(samples[0]["clean_success_probability"] * count)
        for row in samples:
            key = row["algorithm"], row["bit_position"]
            successes[key] += round(row["single_flip_success_probability"] * count)

    mean_m = sum((order - 1).bit_length() for order in orders) / len(orders)
    order_draws = json.dumps(dict(zip(orders, draws.tolist(), strict=True)))
    rows = []
    for (algorithm, position), recovered in successes.items():
        estimate = sampled_estimate(recovered, READOUT_TRIALS)
        rows.append(
            dict(
                N=READOUT_N,
                t=t,
                j=position,
                postprocess=mode,
                algorithm=algorithm,
                L=(READOUT_N - 1).bit_length(),
                m=mean_m,
                clean=clean_successes / READOUT_TRIALS,
                value=estimate.probability,
                low=estimate.ci95_low,
                high=estimate.ci95_high,
                trials=READOUT_TRIALS,
                order_draws=order_draws,
            )
        )
    print(f"  Uniform-order readout sweep for {mode}, t={t} complete", flush=True)
    return rows


def readout_positions_uniform_orders(pool):
    jobs = product((13, 30), MODES)
    rows = [
        row for result in pool.map(readout_uniform_order_point, jobs) for row in result
    ]
    save_table("readout_positions_uniform_orders", rows)


def fixed_count_modulus(N):
    config = ErrorCountConfig(
        numbers=(N,),
        error_counts=(1, 2, 3),
        base_mode="random",
        trials=FIXED_COUNT_TRIALS,
        seed=FIXED_COUNT_SEED,
        order_filter="non-power-of-two",
        postprocess_modes=("ekera",),
        ekera_config=EKERA,
    )
    sweep = run_error_count_sweep(config)
    (record,) = sweep["metadata"]["number_records"]
    order_draws = json.dumps(record["order_draw_counts"])
    print(f"  Fixed-count sweep for N={N} complete", flush=True)
    return [
        row | {"order_filter": config.order_filter, "order_draws": order_draws}
        for row in sweep["number_rows"]
    ]


def readout_fixed_count(pool):
    path = ROOT / "graphs/config/order_recovery_numbers_five_per_work_bits_example.json"
    numbers = json.loads(path.read_text())["numbers"]
    by_number = [row for rows in pool.map(fixed_count_modulus, numbers) for row in rows]
    by_size = average_fixed_count_within_work_bits(by_number)
    save_table(
        "readout_fixed_count",
        [
            dict(
                L=row["L"],
                t=row["num_phase_bits"],
                k=row["error_count"],
                numbers=row["numbers"],
                value=row["difference"],
                low=row["difference_ci95_low"],
                high=row["difference_ci95_high"],
                paired_trials=row["number_count"] * FIXED_COUNT_TRIALS,
            )
            for row in by_size
        ],
    )
    save_table("readout_fixed_count_by_number", by_number)


def sample_mean_order(oracle):
    seed = int(np.random.SeedSequence([SEED, oracle.N]).generate_state(1)[0])
    return number_statistics(
        oracle,
        base_mode="random",
        order_filter="all",
        m_definition="ceil",
        trials=100_000,
        seed=seed,
    )


def mean_order_size(pool):
    config = ROOT / "graphs/config"
    small = json.loads(
        (config / "order_recovery_numbers_five_per_work_bits_example.json").read_text()
    )
    large = json.loads(
        (config / "mean_log_order_numbers_five_per_work_bits_to_30.json").read_text()
    )
    numbers = small["numbers"] + [
        N for N in large["numbers"] if (N - 1).bit_length() > 16
    ]
    oracles = validate_numbers(numbers)
    by_number = list(pool.map(sample_mean_order, oracles.values()))
    by_size = average_within_work_bits(by_number)
    fit = fit_linear(by_size)
    for row in by_size:
        row["fit"] = fit["alpha"] * row["L"] + fit["beta"]
    save_table("mean_order", by_size)
    save_table("mean_order_by_number", by_number)


def control_base(a, *, N, t, probabilities, trials):
    config = PhaseDistributionConfig(
        N=N,
        a=a,
        num_bits=t,
        probabilities=probabilities,
        trials=trials,
        seed=SEED + a,
    )
    result = run_phase_distribution(config)
    mask = recovery_mask(N, a, t, result.order, "ekera")
    print(f"  Control sweep for N={N}, a={a} complete", flush=True)
    return {key: int(histogram[mask].sum()) for key, histogram in result.counts.items()}


def control_linear(pool):
    sample_base = partial(
        control_base, N=21, t=11, probabilities=CONTROL_P, trials=CONTROL_TRIALS
    )
    samples = list(pool.map(sample_base, coprime_bases(21)))
    rows = []
    for pauli, p, algorithm in sorted(samples[0]):
        key = pauli, p, algorithm
        probability = np.array([base[key] / CONTROL_TRIALS for base in samples])
        value = float(probability.mean())
        # Fixed, equally weighted bases, with independent Bernoulli trials per base.
        se = np.sqrt(
            np.sum(probability * (1 - probability) / (CONTROL_TRIALS - 1))
        ) / len(samples)
        rows.append(
            dict(
                pauli=pauli,
                algorithm=algorithm,
                p=p,
                value=value,
                low=max(0.0, value - 1.96 * se),
                high=min(1.0, value + 1.96 * se),
                trials_per_base=CONTROL_TRIALS,
            )
        )
    save_table("control_linear", rows)


def control_recovery(pool):
    N, t, trials = 55, 13, 1_000
    probabilities = tuple(i / 200 for i in range(1, 41))
    oracle = ExactOrderOracle(N)
    bases = []
    for a in coprime_bases(N):
        order = oracle.order(a)
        if order & (order - 1):
            bases.append(a)
    population = dict(N=N, t=t, base_count=len(bases), order_filter="non-power-of-two")
    exact_jobs = [
        pool.submit(
            run_slope_sweep,
            SlopeSweepConfig(
                N=N,
                a=None,
                t_values=(t,),
                kitaev_models=("compiled",),
                base_mode="all",
                pauli=pauli,
                postprocess_mode="ekera",
                ekera_config=EKERA,
            ),
        )
        for pauli in PAULIS
    ]
    sample_base = partial(
        control_base, N=N, t=t, probabilities=probabilities, trials=trials
    )
    samples = list(pool.map(sample_base, bases))
    sweep = []
    for pauli, p, algorithm in sorted(samples[0]):
        key = pauli, p, algorithm
        estimates = [sampled_estimate(base[key], trials) for base in samples]
        value = math.fsum(e.probability for e in estimates) / len(bases)
        # Combine independent base strata's Wilson limits using MOVER.
        lower = math.hypot(*(e.probability - e.ci95_low for e in estimates))
        upper = math.hypot(*(e.ci95_high - e.probability for e in estimates))
        sweep.append(
            dict(
                **population,
                pauli=pauli,
                algorithm=algorithm,
                p=p,
                value=value,
                low=max(0.0, value - lower / len(bases)),
                high=min(1.0, value + upper / len(bases)),
                trials_per_base=trials,
                seed=SEED,
            )
        )
    slopes = []
    for pauli, job in zip(PAULIS, exact_jobs, strict=True):
        by_base = {row["a"]: row for row in job.result().base_rows}
        exact = [by_base[a] for a in bases]
        clean = math.fsum(row["clean_success_probability"] for row in exact) / len(
            bases
        )
        for algorithm in ALGORITHMS:
            cost = math.fsum(row[f"{algorithm}_loss_rate"] for row in exact) / len(
                bases
            )
            slopes.append(
                dict(
                    **population,
                    pauli=pauli,
                    algorithm=algorithm,
                    clean=clean,
                    cost=cost,
                )
            )
    with TemporaryDirectory(dir=DATA) as directory:
        staged = Path(directory)
        save_csv(staged / "control_recovery.csv", sweep)
        save_csv(staged / "control_first_order.csv", slopes)
        for path in staged.iterdir():
            path.replace(DATA / path.name)


def control_scaling_point(config):
    result = run_number_sweep(config)
    (row,) = result.rows
    (record,) = result.metadata["number_records"]
    print(f"  Control scaling for N={row['N']}, {row['pauli']} complete", flush=True)
    return row | {
        "sampled_orders": json.dumps(record["sampled_orders"]),
        "seed": config.seed,
    }


def mean_control_scaling(members, tolerance):
    count = len(members)
    first = members[0]
    row = {key: first[key] for key in ("num_phase_bits", "pauli", "kitaev_model")}
    for algorithm in ALGORITHMS:
        rate = f"{algorithm}_loss_rate"
        sites = f"{algorithm}_candidate_sites"
        row[rate] = math.fsum(member[rate] for member in members) / count
        row[sites] = first[sites]
    row = _ratio_row(row, tolerance)
    mean = [row[f"{algorithm}_mean_loss_per_site"] for algorithm in ALGORITHMS]

    # Independent moduli have squared weights in the covariance of the mean.
    covariance = np.diag(
        [
            math.fsum(
                member[f"{algorithm}_mean_loss_standard_error"] ** 2
                for member in members
            )
            / count**2
            for algorithm in ALGORITHMS
        ]
    )
    covariance[0, 1] = covariance[1, 0] = (
        math.fsum(member["mean_loss_covariance"] for member in members) / count**2
    )
    return _uncertainty(row, mean, covariance)


def control_scaling(pool):
    path = ROOT / "graphs/config/order_recovery_numbers_five_per_work_bits_example.json"
    config = NumberSweepConfig(
        load_numbers(path),
        trials=100_000,
        kitaev_models=("compiled",),
        postprocess_mode="ekera",
        ekera_config=EKERA,
        seed=CONTROL_SCALING_SEED,
        order_filter="non-power-of-two",
    )
    points = [
        replace(config, numbers=(N,), pauli=pauli)
        for N in reversed(config.numbers)
        for pauli in PAULIS
    ]
    by_number = sorted(
        pool.map(control_scaling_point, points),
        key=lambda row: (row["N"], row["pauli"]),
    )
    groups = defaultdict(list)
    for row in by_number:
        groups[row["L"], row["pauli"]].append(row)
    rows = []
    for (L, pauli), members in sorted(groups.items()):
        row = mean_control_scaling(members, config.zero_slope_tolerance)
        common = dict(
            L=L,
            pauli=pauli,
            t=row["num_phase_bits"],
            number_count=len(members),
            numbers=json.dumps([member["N"] for member in members]),
            order_filter=config.order_filter,
            trials_per_N=config.trials,
            trials=len(members) * config.trials,
            seed=config.seed,
        )
        for algorithm in ALGORITHMS:
            n = row[f"{algorithm}_candidate_sites"]
            rows.append(
                dict(
                    **common,
                    quantity="cost",
                    series=algorithm,
                    value=row[f"{algorithm}_loss_rate"],
                    low=n * row[f"{algorithm}_mean_loss_ci95_low"],
                    high=n * row[f"{algorithm}_mean_loss_ci95_high"],
                )
            )
        for quantity, scale in (
            ("ratio", row["site_count_ratio"]),
            ("normalized", 1.0),
        ):
            values = {
                field: None if row[column] is None else scale * row[column]
                for field, column in (
                    ("value", "q"),
                    ("low", "q_ci95_low"),
                    ("high", "q_ci95_high"),
                )
            }
            rows.append(
                dict(**common, quantity=quantity, series=row["pauli"], **values)
            )
    with TemporaryDirectory(dir=DATA) as directory:
        staged = Path(directory)
        save_csv(staged / "control_scaling_by_number.csv", by_number)
        save_csv(staged / "control_scaling.csv", rows)
        for path in staged.iterdir():
            path.replace(DATA / path.name)


def work_marker_distribution(job, *, N, a, t, order, marker_bins, random_stream_mode):
    p, pauli, frame = job
    seed = np.random.SeedSequence(
        [SEED, round(1000 * p), PAULIS.index(pauli), int(frame == "hadamard")]
    )
    (experiment,) = simulate_padding_marker_experiment(
        N,
        a,
        ["kitaev"],
        t,
        MARKER_TRIALS,
        WORK_NOISE,
        p,
        list(marker_bins),
        np.random.default_rng(seed),
        order,
        depolarizing_paulis=pauli,
        random_stream_mode=random_stream_mode,
        work_register_frame=frame,
    )
    counts = np.zeros((1 + len(marker_bins), 1 << t), dtype=np.int32)
    for i, sample in enumerate((experiment.noisy_identity, *experiment.noisy_markers)):
        for row in sample.rows:
            counts[i, row.outcome_integer] = row.count
    print(f"  Marker sweep for p={p:g}, {pauli}, {frame} complete", flush=True)
    return counts


def work_phase_markers(
    pool,
    *,
    dataset="work_markers",
    N=21,
    a=11,
    marker_bins=MARKER_BINS,
    probabilities=MARKER_P,
    channels=MARKER_CHANNELS,
    random_stream_mode="matched",
):
    t = default_num_phase_bits(N)
    order = ExactOrderOracle(N).order(a)
    jobs = [(p, *channel) for p, channel in product(probabilities, channels)]
    sample = partial(
        work_marker_distribution,
        N=N,
        a=a,
        t=t,
        order=order,
        marker_bins=marker_bins,
        random_stream_mode=random_stream_mode,
    )
    histograms = np.array(list(pool.map(sample, jobs)))
    histograms = histograms.reshape(
        len(probabilities), len(channels), 1 + len(marker_bins), 1 << t
    )
    with TemporaryDirectory(dir=DATA) as directory:
        path = Path(directory) / f"{dataset}.npz"
        np.savez_compressed(
            path,
            N=N,
            a=a,
            t=t,
            order=order,
            seed=SEED,
            probabilities=probabilities,
            marker_bins=marker_bins,
            paulis=[pauli for pauli, _ in channels],
            frames=[frame for _, frame in channels],
            trials=MARKER_TRIALS,
            counts=histograms,
            ideal=exact_clean_histogram(order, t, 1 << t),
            random_stream_mode=random_stream_mode,
        )
        path.replace(DATA / path.name)


def compiled_marker_distribution(
    job, *, N, a, t, p, sites, work_probability, trials, seed, work_register_frame
):
    (work_pauli, control_pauli), marker_bin = job
    entropy = [seed, N, a, t, round(1000 * p), PAULIS.index(control_pauli), marker_bin]
    if work_pauli is not None:
        entropy.extend((PAULIS.index(work_pauli), round(1000 * work_probability)))
    seed_sequence = np.random.SeedSequence(
        entropy, spawn_key=(1,) if work_register_frame == "hadamard" else ()
    )
    fault_rng, measure_rng, work_rng = (
        np.random.default_rng(child) for child in seed_sequence.spawn(3)
    )
    work_noise = None
    if work_pauli is not None:
        work_noise = partial(
            apply_controlled_unitary_depolarizing_error,
            error_config=error_config_for_model(
                WORK_NOISE, work_probability, depolarizing_paulis=work_pauli
            ),
            rng=work_rng,
        )
    work = apply_work_register_frame(
        make_basis_state(1, 1 << (N - 1).bit_length()), work_register_frame
    )
    factory = lru_cache(maxsize=t)(
        make_controlled_power_factory(
            a,
            N,
            padding_phase_radians=math.tau * marker_bin / (1 << t),
            work_register_frame=work_register_frame,
        )
    )
    counts = np.zeros(1 << t, dtype=np.int32)
    fault_count = 0
    for _ in range(trials):
        faults = sample_control_faults(sites, p, control_pauli, fault_rng)
        outcome = sample_compiled_kitaev_outcome(
            factory,
            t,
            faults,
            measure_rng,
            initial_work_state=work,
            work_noise=work_noise,
        )
        counts[outcome] += 1
        fault_count += len(faults)
    print(
        f"  Work {work_pauli or 'ideal'}, control {control_pauli}, marker bin {marker_bin} complete",
        flush=True,
    )
    return counts, fault_count


def control_phase_markers(
    pool,
    *,
    dataset="control_markers",
    work_paulis=(None,),
    work_probability=0.0,
    control_paulis=PAULIS,
    trials=MARKER_TRIALS,
    seed=SEED,
    work_register_frame="computational",
):
    N, a = INDEPENDENT_MARKER_SETTINGS["N"], INDEPENDENT_MARKER_SETTINGS["a"]
    marker_bins = INDEPENDENT_MARKER_SETTINGS["marker_bins"]
    t = default_num_phase_bits(N)
    order = ExactOrderOracle(N).order(a)
    p = 0.05
    config = ProbabilitySweepConfig(
        N, a, t, (p,), algorithms=("kitaev",), kitaev_model="compiled"
    )
    sites = native_error_sites(config, "kitaev")
    sample = partial(
        compiled_marker_distribution,
        N=N,
        a=a,
        t=t,
        p=p,
        sites=sites,
        work_probability=work_probability,
        trials=trials,
        seed=seed,
        work_register_frame=work_register_frame,
    )
    channels = tuple(product(work_paulis, control_paulis))
    counts, fault_counts = zip(*pool.map(sample, product(channels, (0, *marker_bins))))
    shape = (1, len(channels), 1 + len(marker_bins))
    with TemporaryDirectory(dir=DATA) as directory:
        path = Path(directory) / f"{dataset}.npz"
        np.savez_compressed(
            path,
            N=N,
            a=a,
            t=t,
            order=order,
            seed=seed,
            probabilities=(p,),
            marker_bins=marker_bins,
            paulis=[control for _, control in channels],
            work_paulis=[work or "ideal" for work, _ in channels],
            work_probability=work_probability,
            work_probabilities=[
                0.0 if work is None else work_probability for work, _ in channels
            ],
            frames=(work_register_frame,) * len(channels),
            trials=trials,
            counts=np.stack(counts).reshape(*shape, 1 << t),
            ideal=exact_clean_histogram(order, t, 1 << t),
            random_stream_mode="independent",
            control_model=config.kitaev_model,
            control_sites=[site.location()["site_label"] for site in sites],
            fault_counts=np.asarray(fault_counts).reshape(shape),
        )
        path.replace(DATA / path.name)


def large_x_marker_batch(job, *, N, a, t, p, batch_trials):
    frame, marker_bin, batch = job
    seed = np.random.SeedSequence(
        [SEED, N, a, t, round(1000 * p), int(frame == "hadamard"), marker_bin, batch]
    )
    rng = np.random.default_rng(seed)
    work = apply_work_register_frame(
        make_basis_state(1, 1 << (N - 1).bit_length()), frame
    )
    factory = make_controlled_power_factory(
        a,
        N,
        padding_phase_radians=math.tau * marker_bin / (1 << t),
        work_register_frame=frame,
    )
    config = error_config_for_model(WORK_NOISE, p, depolarizing_paulis="X")
    outcomes = np.empty(batch_trials, dtype=np.uint32)
    for trial in range(batch_trials):
        bits, _, _ = iterative_phase_estimation(work, factory, t, rng, config)
        outcomes[trial] = bits_to_integer(bits)
    return outcomes


def work_markers_large_x(pool):
    N, a, p = 2173, 160, 0.05
    t = default_num_phase_bits(N)
    order = ExactOrderOracle(N).order(a)
    plot_bits = default_num_phase_bits(INDEPENDENT_MARKER_SETTINGS["N"])
    marker_bins = tuple(
        index << (t - plot_bits) for index in INDEPENDENT_MARKER_SETTINGS["marker_bins"]
    )
    frames = ("computational", "hadamard")
    batches, batch_trials = 10, 1000
    jobs = product(frames, (0, *marker_bins), range(batches))
    sample = partial(
        large_x_marker_batch, N=N, a=a, t=t, p=p, batch_trials=batch_trials
    )
    trials = batches * batch_trials
    outcomes = np.stack(list(pool.map(sample, jobs))).reshape(
        len(frames), 1 + len(marker_bins), trials
    )
    with TemporaryDirectory(dir=DATA) as directory:
        path = Path(directory) / "work_markers_large_x.npz"
        np.savez_compressed(
            path,
            N=N,
            a=a,
            t=t,
            order=order,
            p=p,
            marker_bins=marker_bins,
            plot_bits=plot_bits,
            frames=frames,
            pauli="X",
            trials=trials,
            outcomes=outcomes,
            seed=SEED,
            random_stream_mode="independent",
        )
        path.replace(DATA / path.name)


def work_recovery_point(job, *, bases, phase_fraction):
    p, pauli = job
    N, t = WORK_RECOVERY_N, WORK_RECOVERY_T
    seed = np.random.SeedSequence([SEED, 1, N, round(1000 * p), PAULIS.index(pauli)])
    base_rng, circuit_rng = (np.random.default_rng(child) for child in seed.spawn(2))
    factories = [
        make_controlled_power_factory(
            a, N, padding_phase_radians=math.tau * phase_fraction
        )
        for a in bases
    ]
    work = make_basis_state(1, 1 << (N - 1).bit_length())
    config = error_config_for_model(WORK_NOISE, p, depolarizing_paulis=pauli)
    histogram = np.zeros((len(bases), 1 << t), dtype=np.int64)
    for index in base_rng.integers(len(bases), size=WORK_TRIALS):
        bits, _, _ = iterative_phase_estimation(
            work, factories[index], t, rng=circuit_rng, error_config=config
        )
        histogram[index, bits_to_integer(bits)] += 1
    print(
        f"  Work recovery for phase={phase_fraction:g}, p={p:g}, {pauli} complete",
        flush=True,
    )
    return job, histogram


def work_recovery(pool, *, dataset="work_recovery", phase_fraction=0.0, modes=MODES):
    N, t = WORK_RECOVERY_N, WORK_RECOVERY_T
    oracle = ExactOrderOracle(N)
    eligible = {}
    for a in coprime_bases(N):
        order = oracle.order(a)
        if order & (order - 1):
            eligible[a] = order
    bases = tuple(eligible)
    orders = np.array(list(eligible.values()))
    sample = partial(work_recovery_point, bases=bases, phase_fraction=phase_fraction)
    samples = pool.map(sample, product(WORK_P, PAULIS))
    ideals = {r: exact_clean_histogram(int(r), t, 1 << t) for r in np.unique(orders)}
    ideal = np.array([ideals[r] for r in orders])
    masks = {
        mode: np.array(
            [
                recovery_mask(N, a, t, int(r), mode)
                for a, r in zip(bases, orders, strict=True)
            ]
        )
        for mode in modes
    }
    settings = dict(
        N=N,
        t=t,
        base_count=len(bases),
        order_filter="non-power-of-two",
        residual_phase_fraction=phase_fraction,
        algorithm="kitaev",
        seed=SEED,
    )
    rows = []
    for pauli, mode in product(PAULIS, modes):
        mask = masks[mode]
        value = float((ideal * mask).sum(axis=1).mean())
        rows.append(
            dict(
                **settings,
                p=0.0,
                pauli=pauli,
                postprocess=mode,
                value=value,
                low=value,
                high=value,
                trials=0,
                order_draw_counts=None,
                zero_phase_success_probability=float((ideal[:, 0] * mask[:, 0]).mean()),
            )
        )
    for (p, pauli), histogram in samples:
        base_counts = histogram.sum(axis=1)
        order_counts = json.dumps(
            {int(r): int(base_counts[orders == r].sum()) for r in np.unique(orders)}
        )
        for mode, mask in masks.items():
            estimate = sampled_estimate(int(histogram[mask].sum()), WORK_TRIALS)
            rows.append(
                dict(
                    **settings,
                    p=p,
                    pauli=pauli,
                    postprocess=mode,
                    value=estimate.probability,
                    low=estimate.ci95_low,
                    high=estimate.ci95_high,
                    trials=WORK_TRIALS,
                    order_draw_counts=order_counts,
                    zero_phase_success_probability=int(histogram[mask[:, 0], 0].sum())
                    / WORK_TRIALS,
                )
            )
    with TemporaryDirectory(dir=DATA) as directory:
        path = Path(directory) / f"{dataset}.csv"
        save_csv(path, rows)
        path.replace(DATA / path.name)


def rotation_point(index):
    seed = int(np.random.SeedSequence([SEED, 2, index]).generate_state(1)[0])
    config = TrajectoryConfig(
        N=21,
        t=11,
        trials=ROTATION_TRIALS,
        batch_size=1024,
        seed=seed,
        postprocess_mode="ekera",
        ekera_config=EKERA,
    )
    result = run_baselines(config, [index / 40])
    rows = result["rows"] + [
        row | {"representation": "difference"} for row in result["differences"]
    ]
    return [
        dict(
            algorithm=row["algorithm"],
            representation=row["representation"],
            sigma=row["x"],
            value=row["value"],
            low=row["ci95_low"],
            high=row["ci95_high"],
            trials=ROTATION_TRIALS,
        )
        for row in rows
    ]


def rotation_equivalence(pool):
    # Independent sigma points retain the paired Gaussian/discrete trials
    # within each point without sharing Monte Carlo deviations across the grid.
    save_table(
        "rotation_recovery",
        [row for rows in pool.map(rotation_point, range(21)) for row in rows],
    )


JOBS = {
    "postprocessing": clean_recovery,
    "readout_positions_uniform_orders": readout_positions_uniform_orders,
    "readout_fixed_count": readout_fixed_count,
    "mean_order": mean_order_size,
    "control_linear": control_linear,
    "control_recovery": control_recovery,
    "control_scaling": control_scaling,
    "control_markers": control_phase_markers,
    "control_x_marker_repeat": partial(
        control_phase_markers,
        dataset="control_x_marker_repeat",
        control_paulis=("X",),
        trials=100_000,
        seed=20261204,
    ),
    "joint_markers": partial(
        control_phase_markers,
        dataset="joint_markers",
        work_paulis=PAULIS,
        work_probability=0.05,
    ),
    "control_work_markers_hadamard": partial(
        control_phase_markers,
        dataset="control_work_markers_hadamard",
        work_paulis=(None, "Z"),
        work_probability=0.05,
        work_register_frame="hadamard",
    ),
    "rotation_equivalence": rotation_equivalence,
    "work_markers": partial(
        work_phase_markers,
        dataset="work_markers_independent",
        probabilities=(0.01, 0.05),
        channels=MARKER_CHANNELS[:2],
        **INDEPENDENT_MARKER_SETTINGS,
    ),
    "work_markers_hadamard": work_phase_markers,
    "work_markers_hadamard_independent": partial(
        work_phase_markers,
        dataset="work_markers_hadamard_independent",
        probabilities=(0.05,),
        channels=(("X", "hadamard"), ("Z", "hadamard")),
        **INDEPENDENT_MARKER_SETTINGS,
    ),
    "work_markers_large_x": work_markers_large_x,
    "work_recovery": work_recovery,
    "work_recovery_residual": partial(
        work_recovery,
        dataset="work_recovery_residual",
        phase_fraction=WORK_RESIDUAL_PHASE_FRACTION,
        modes=("ekera",),
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", metavar="DATASET", help=", ".join(JOBS))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    selected = args.datasets or JOBS
    unknown = set(selected).difference(JOBS)
    if args.workers < 1 or unknown:
        parser.error("use a positive worker count and dataset names from --help")

    DATA.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name in selected:
            print(f"Generating {name}", flush=True)
            JOBS[name](pool)


if __name__ == "__main__":
    main()
