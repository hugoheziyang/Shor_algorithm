"""Random-base N sweeps, exact orders, independent error sites, and exports."""

from collections import Counter
from dataclasses import replace
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from graphs.control_error.common import RecoveryEvaluator, SweepConfig
from graphs.control_error.number_sweep import (
    NumberSweepConfig,
    candidate_specs,
    draw_site_indices,
    load_numbers,
    run_number_sweep,
)
from graphs.control_error.order_oracle import (
    ExactOrderOracle,
    prime_factorization,
    sample_coprime_bases,
)
from graphs.control_error.plot_average_loss_ratio_vs_number import DEFAULT_NUMBERS_FILE
from graphs.control_error.single_x_sampling import single_x_paths
from graphs.control_error.slope_sweep import SlopeSweepConfig, run_slope_sweep
from shor_common.classical_post import EkeraPostprocessingConfig
from shor_common.control_errors import ControlError
from shor_standard.analytic_sampling import multiplicative_order


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "graphs/control_error/plot_average_loss_ratio_vs_number.py"


def config():
    return NumberSweepConfig(
        (21,),
        trials=5000,
        seed=123,
        postprocess_mode="ekera",
        ekera_config=EkeraPostprocessingConfig(0, 1),
    )


@pytest.mark.parametrize("N", [5, 8, 9, 12, 15, 21, 35, 45, 72, 77, 209, 1437, 10307])
def test_factorization_assisted_orders_match_direct_orders(N):
    oracle = ExactOrderOracle(N)
    eligible = [a for a in range(2, N - 1) if math.gcd(a, N) == 1]
    assert oracle.eligible_base_count == len(eligible)
    assert math.prod(prime**power for prime, power in oracle.factors.items()) == N
    selected = (
        eligible if len(eligible) < 100 else eligible[:: max(1, len(eligible) // 30)]
    )
    for a in selected:
        assert oracle.order(a) == multiplicative_order(a, N)
        assert oracle.order(a) == oracle.cache[a]
    assert oracle.cache_hits == len(selected)


def test_rejection_sampler_is_uniform_and_excludes_trivial_bases():
    bases = sample_coprime_bases(21, 100_000, np.random.default_rng(78))
    assert len(bases) == 100_000
    assert np.all((bases >= 2) & (bases <= 19)) and np.all(np.gcd(bases, 21) == 1)
    counts = Counter(map(int, bases))
    assert len(counts) == 10
    assert max(abs(count - 10000) for count in counts.values()) < 500
    with pytest.raises(ValueError, match="no eligible"):
        sample_coprime_bases(6, 1, np.random.default_rng(2))


def test_starter_config_has_ten_semiprimes_at_strictly_increasing_t():
    numbers = load_numbers(DEFAULT_NUMBERS_FILE)
    assert len(numbers) == len(set(numbers)) == 10
    assert [(N - 1).bit_length() for N in numbers] == list(range(5, 15))
    assert [2 * (N - 1).bit_length() + 1 for N in numbers] == list(range(11, 30, 2))
    assert all(
        len(prime_factorization(N)) == 2 and set(prime_factorization(N).values()) == {1}
        for N in numbers
    )


def test_both_kitaev_site_draws_are_independent_of_standard_and_each_other():
    counts = {"standard": 15, "expanded": 15, "compiled": 3}
    streams = {
        model: np.random.default_rng(202 + index) for index, model in enumerate(counts)
    }
    sampled = draw_site_indices(counts, 100_000, streams)
    for first, second in (
        ("standard", "expanded"),
        ("standard", "compiled"),
        ("expanded", "compiled"),
    ):
        joint = np.bincount(
            sampled[first] * counts[second] + sampled[second],
            minlength=counts[first] * counts[second],
        )
        expected = 100_000 / (counts[first] * counts[second])
        assert np.max(np.abs(joint - expected)) < 0.25 * expected
    assert abs(np.mean(sampled["standard"] == sampled["expanded"]) - 1 / 15) < 0.003


def test_expanded_candidates_preserve_original_opportunities_and_3b_multiplicity():
    t = 6
    standard, unchanged = candidate_specs(t)
    original, mapped = candidate_specs(t, "expanded")
    compiled, _ = candidate_specs(t, "compiled")
    assert len(standard) == len(original) == t * t - 1
    assert len(compiled) == t - 1
    np.testing.assert_array_equal(standard, unchanged)
    np.testing.assert_array_equal(standard, original)
    late = (original[:, 0] == 3) & (original[:, 2] > t - original[:, 1] + 1)
    assert np.sum(late) == t * (t - 1) // 2
    np.testing.assert_array_equal(mapped[~late], original[~late])
    np.testing.assert_array_equal(mapped[late, 2], t - original[late, 1] + 2)
    assert len(set(map(tuple, mapped[late]))) < np.sum(late)


def test_expanded_sampler_matches_full_iterative_work_register_distributions():
    t, r = 4, 6
    original, mapped = candidate_specs(t, "expanded")
    final_bits = np.array(
        [[(y >> (t - k - 1)) & 1 for k in range(t)] for y in range(2**t)]
    )
    evaluator = RecoveryEvaluator(SweepConfig(21, 11, t, 3))
    for source, coherent in zip(original, mapped, strict=True):
        case, wire, slot = map(int, source)
        error = ControlError(case, wire, "X", slot or None)
        reference = evaluator.probabilities("kitaev", error)
        distributions = []
        for numerator in range(r):
            _, probabilities = single_x_paths(
                np.full(2**t, numerator),
                r,
                t,
                np.full(2**t, coherent[0]),
                np.full(2**t, coherent[1]),
                np.full(2**t, coherent[2]),
                outcomes=final_bits,
            )
            distributions.append(probabilities)
        np.testing.assert_allclose(
            np.mean(distributions, axis=0), reference, atol=2e-14
        )


def test_random_base_losses_match_exhaustive_base_averaged_exact_slopes():
    cfg = replace(config(), trials=30_000)
    actual = run_number_sweep(cfg)
    exact = run_slope_sweep(
        SlopeSweepConfig(
            21,
            None,
            (11,),
            base_mode="all",
            kitaev_models=cfg.kitaev_models,
            postprocess_mode=cfg.postprocess_mode,
            ekera_config=cfg.ekera_config,
        )
    )
    for row, reference in zip(actual.rows, exact.rows, strict=True):
        assert row["base_mode"] == "random" and row["trials_per_N"] == 30_000
        for algorithm in ("standard", "kitaev"):
            truth = (
                reference[f"{algorithm}_loss_rate"]
                / reference[f"{algorithm}_candidate_x_sites"]
            )
            assert (
                abs(row[f"{algorithm}_mean_loss_per_site"] - truth)
                <= 5 * row[f"{algorithm}_mean_loss_standard_error"]
            )
        truth = reference["slope_ratio"] / reference["counting_reference_ratio"]
        assert abs(row["q"] - truth) <= 5 * row["q_standard_error"]
        assert row["q_ci95_low"] <= row["q"] <= row["q_ci95_high"]
        factor = 1 if row["kitaev_model"] == "expanded" else 12
        assert row["slope_ratio"] == pytest.approx(factor * row["q"])


def test_trial_counts_site_counts_base_counts_and_paired_numerators_are_consistent():
    cfg = replace(config(), numbers=(8, 21), trials=1500)
    result = run_number_sweep(cfg)
    assert len(result.rows) == 4
    for N in cfg.numbers:
        records = [row for row in result.rows if row["N"] == N]
        assert (
            records[0]["standard_mean_loss_per_site"]
            == records[1]["standard_mean_loss_per_site"]
        )
        assert records[0]["num_phase_bits"] == (7 if N == 8 else 11)
        bases = [row for row in result.base_rows if row["N"] == N]
        assert sum(row["sampled_trials"] for row in bases) == cfg.trials
        assert len(bases) == records[0]["sampled_distinct_bases"]
        for model in ("", *cfg.kitaev_models):
            sites = [
                row
                for row in result.site_rows
                if row["N"] == N and row["kitaev_model"] == model
            ]
            assert sum(row["sampled_trials"] for row in sites) == cfg.trials
            count = 6 if model == "compiled" and N == 8 else None
            if count is not None:
                assert all(
                    row["site_sampling_probability"] == 1 / count for row in sites
                )
    assert result.metadata["sampled_quantum_paths"] == 4 * 2 * cfg.trials
    assert all(
        record["order_cache_hits"] == cfg.trials - record["sampled_distinct_bases"]
        for record in result.metadata["number_records"]
    )


def test_filtered_number_sweep_retains_only_bases_with_non_power_of_two_orders():
    cfg = replace(config(), numbers=(55,), trials=1000, order_filter="non-power-of-two")
    result = run_number_sweep(cfg)
    assert {row["order_filter"] for row in result.rows} == {"non-power-of-two"}
    assert {row["eligible_base_count"] for row in result.rows} == {32}
    assert sum(row["sampled_trials"] for row in result.base_rows) == cfg.trials
    assert {row["true_order"] for row in result.base_rows} == {5, 10, 20}
    assert result.metadata["number_records"][0]["sampled_orders"] == [5, 10, 20]
    with pytest.raises(ValueError, match="no eligible coprime bases"):
        run_number_sweep(replace(cfg, numbers=(15,)))


def test_seed_and_points_are_reproducible_when_models_or_other_N_change():
    cfg = replace(config(), numbers=(21, 55), trials=300)
    first = run_number_sweep(cfg)
    second = run_number_sweep(cfg)
    assert (
        first.rows == second.rows
        and first.base_rows == second.base_rows
        and first.site_rows == second.site_rows
    )
    single = run_number_sweep(replace(cfg, numbers=(55,), kitaev_models=("compiled",)))
    assert single.rows == [
        row
        for row in first.rows
        if row["N"] == 55 and row["kitaev_model"] == "compiled"
    ]
    first = run_number_sweep(replace(cfg, numbers=(21,), seed=None))
    second = run_number_sweep(replace(cfg, numbers=(21,), seed=None))
    assert first.metadata["seed"] is second.metadata["seed"] is None
    assert first.metadata["seed_entropy"] != second.metadata["seed_entropy"]


def test_new_sweep_does_not_enumerate_bases_or_call_statevectors(monkeypatch):
    import graphs.control_error.base_averaging as base_averaging
    import graphs.control_error.slope_sweep as slopes

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "random-base sweep must not enumerate bases or statevectors"
        )

    monkeypatch.setattr(base_averaging, "coprime_bases", forbidden)
    monkeypatch.setattr(slopes, "standard_eigenphase_probabilities", forbidden)
    result = run_number_sweep(replace(config(), numbers=(10307,), trials=100))
    assert result.rows[0]["num_phase_bits"] == 29
    assert result.rows[0]["sampled_distinct_bases"] <= 100
    assert result.rows[0]["eligible_base_count"] == 9358
    json.dumps(result.rows, allow_nan=False)


@pytest.mark.parametrize(
    "changes",
    [
        {"numbers": ()},
        {"numbers": (21, 21)},
        {"numbers": (6,)},
        {"numbers": (True,)},
        {"numbers": (21.5,)},
        {"kitaev_models": ()},
        {"kitaev_models": ("unknown",)},
        {"trials": 1},
        {"seed": -1},
        {"batch_size": 0},
        {"order_filter": "unknown"},
        {"zero_slope_tolerance": float("nan")},
    ],
)
def test_invalid_configurations_are_rejected(changes):
    with pytest.raises((ValueError, TypeError)):
        replace(config(), **changes)


@pytest.mark.parametrize("axis", ["t", "N"])
def test_cli_exports_configured_points_random_bases_and_independent_sites(
    tmp_path, axis
):
    numbers = tmp_path / "numbers.json"
    numbers.write_text(json.dumps({"numbers": [21, 77]}))
    figure, data = tmp_path / "figure.png", tmp_path / "data.csv"
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--numbers-file",
            str(numbers),
            "--trials",
            "500",
            "--seed",
            "231",
            "--x-axis",
            axis,
            "--postprocess",
            "ekera",
            "--ekera-frequency-bound",
            "0",
            "--ekera-smoothness-multiplier",
            "1",
            "--output",
            str(figure),
            "--data-output",
            str(data),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert figure.read_bytes().startswith(b"\x89PNG")
    metadata = json.loads(data.with_suffix(".json").read_text())
    assert metadata["numbers"] == [21, 77] and metadata["trials_per_N"] == 500
    assert (
        metadata["kitaev_models"] == ["expanded", "compiled"]
        and metadata["x_axis"] == axis
    )
    assert metadata["seed"] == 231
    assert "independent" in metadata["location_sampling"]
    with data.open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4 and {int(row["num_phase_bits"]) for row in rows} == {11, 15}
    with data.with_name(data.stem + "_bases.csv").open() as handle:
        bases = list(csv.DictReader(handle))
    assert sum(int(row["sampled_trials"]) for row in bases) == 1000
    assert data.with_name(data.stem + "_sites.csv").is_file()
    assert "time_taken_seconds:" in completed.stdout


def test_invalid_config_file_and_output_collisions_fail_before_writing(tmp_path):
    numbers = tmp_path / "numbers.json"
    numbers.write_text(json.dumps({"numbers": [21, 21]}))
    figure = tmp_path / "unused.png"
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--numbers-file",
            str(numbers),
            "--output",
            str(figure),
        ],
        capture_output=True,
        text=True,
    )
    assert (
        completed.returncode == 2
        and "duplicates" in completed.stderr
        and not figure.exists()
    )
    numbers.write_text(json.dumps({"numbers": [21]}))
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--numbers-file",
            str(numbers),
            "--output",
            str(figure),
            "--data-output",
            str(figure),
        ],
        capture_output=True,
        text=True,
    )
    assert (
        completed.returncode == 2
        and "must be different" in completed.stderr
        and not figure.exists()
    )
