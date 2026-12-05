from collections import Counter
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from graphs.coherent_error import base_sampling
from graphs.coherent_error import common
from graphs.coherent_error import (
    plot_order_recovery_success_vs_gaussian_angle_error as gaussian,
)
from graphs.coherent_error import (
    plot_order_recovery_success_vs_overrotation as systematic,
)
from graphs.coherent_error import plot_phase_estimation_distribution as distribution
from shor_common.classical_post import EkeraPostprocessingConfig
from shor_standard.analytic_sampling import multiplicative_order


MODULES = (distribution, systematic, gaussian)
EKERA = EkeraPostprocessingConfig(0, 1.0, None, 0.65)


@pytest.mark.parametrize("N", (21, 30))
def test_random_trials_are_uniform_over_eligible_bases_and_cache_true_orders(
    N, monkeypatch
):
    calls = []

    def tracked_order(a, modulus):
        calls.append(a)
        return multiplicative_order(a, modulus)

    monkeypatch.setattr(base_sampling, "multiplicative_order", tracked_order)
    schedule = base_sampling.RandomBaseSchedule.sample(N, 30000, seed=100)
    eligible = {a for a in range(2, N - 1) if math.gcd(a, N) == 1}
    counts = Counter(schedule.bases)
    assert set(counts) == eligible
    assert set(calls) == eligible and len(calls) == len(eligible)
    expected = len(schedule.bases) / len(eligible)
    deviation = math.sqrt(expected * (1 - 1 / len(eligible)))
    assert all(abs(count - expected) < 6 * deviation for count in counts.values())
    assert set(schedule.true_orders) == eligible
    for a, order in schedule.true_orders.items():
        assert order == multiplicative_order(a, N)


def test_random_bases_repeat_only_with_a_fixed_seed_and_default_fixed_base_is_preserved():
    first = base_sampling.RandomBaseSchedule.sample(21, 30, seed=123)
    second = base_sampling.RandomBaseSchedule.sample(21, 30, seed=123)
    np.testing.assert_array_equal(first.bases, second.bases)
    assert not first.bases.flags.writeable
    fresh = [base_sampling.RandomBaseSchedule.sample(21, 30) for _ in range(2)]
    assert fresh[0].seed_entropy != fresh[1].seed_entropy
    assert base_sampling.validate_base_selection(21, None, 5, "fixed") == 2
    assert base_sampling.base_filename_token(11, None) == "a11"
    token = base_sampling.base_filename_token(None, first)
    assert "bases_random" in token and "trials30" in token and "seed123" in token


@pytest.mark.parametrize("algorithm", ("standard", "kitaev"))
@pytest.mark.parametrize("module", (systematic, gaussian))
@pytest.mark.parametrize("postprocess", ("one_shot", "rescue", "ekera"))
def test_each_trial_is_checked_against_its_own_bases_true_order(
    algorithm, module, postprocess
):
    schedule = base_sampling.RandomBaseSchedule.sample(21, 24, seed=735)
    assert len(set(schedule.true_orders.values())) > 1
    runner = (
        common.run_gaussian_angle_error_order_attempt
        if module is gaussian
        else common.run_order_attempt
    )
    noise = {"angle_error_stddev" if module is gaussian else "overrotation": 0.13}
    rng = np.random.default_rng(127)
    successes = 0
    for a in schedule.bases:
        a = int(a)
        result = runner(
            algorithm,
            21,
            a,
            5,
            rng=rng,
            postprocess_mode=postprocess,
            ekera_config=EKERA,
            **noise,
        )
        successes += result["order"] == multiplicative_order(a, 21)
    actual = module.estimate_exact_order_success(
        algorithm,
        21,
        None,
        None,
        5,
        trials=24,
        rng=np.random.default_rng(127),
        postprocess_mode=postprocess,
        ekera_config=EKERA,
        base_schedule=schedule,
        **noise,
    )
    assert actual[0] == successes
    assert actual[1] == successes / 24
    assert actual[2] == math.sqrt(actual[1] * (1 - actual[1]) / 24)


@pytest.mark.parametrize("algorithm", ("standard", "kitaev"))
def test_random_base_phase_histogram_matches_direct_trials_and_is_postprocessor_independent(
    algorithm,
):
    schedule = base_sampling.RandomBaseSchedule.sample(21, 24, seed=735)
    rng = np.random.default_rng(127)
    counts = np.zeros(32)
    for a in schedule.bases:
        result = common.run_order_attempt(algorithm, 21, int(a), 5, 0.13, rng)
        counts[common.bits_to_integer(result["bits"])] += 1
    for mode in ("one_shot", "rescue", "ekera"):
        actual = distribution.sample_phase_distribution(
            algorithm,
            21,
            None,
            5,
            0.13,
            24,
            np.random.default_rng(127),
            postprocess_mode=mode,
            ekera_config=EKERA,
            base_schedule=schedule,
        )
        np.testing.assert_array_equal(actual, counts / 24)


@pytest.mark.parametrize("module", MODULES)
@pytest.mark.parametrize("postprocess", ("one_shot", "ekera"))
def test_random_base_cli_exports_same_schedule_for_every_algorithm_and_point(
    tmp_path, module, postprocess
):
    noise_flag = "--sigma" if module is gaussian else "--overrotation"
    config_args = (
        [
            "--postprocess",
            "ekera",
            "--ekera-frequency-bound",
            "0",
            "--ekera-smoothness-multiplier",
            "1",
            "--ekera-cutoff-exponent",
            "0.65",
        ]
        if postprocess == "ekera"
        else []
    )
    output, data = tmp_path / "plot.png", tmp_path / "results.csv"
    completed = subprocess.run(
        [
            sys.executable,
            str(Path(module.__file__).resolve()),
            "21",
            "--base-mode",
            "random",
            "--bits",
            "5",
            "--trials",
            "12",
            noise_flag,
            "0",
            "0.13",
            "--seed",
            "735",
            *config_args,
            "--output",
            str(output),
            "--data-output",
            str(data),
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert output.read_bytes().startswith(b"\x89PNG")
    assert "total_elapsed_seconds:" in completed.stdout
    with data.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    metadata_path = tmp_path / "results_bases.json"
    metadata = json.loads(metadata_path.read_text())
    schedule = base_sampling.RandomBaseSchedule.sample(21, 12, seed=735)
    assert metadata["base_sequence"] == schedule.bases.tolist()
    assert metadata["seed_entropy"] == metadata["requested_seed"] == 735
    assert metadata["trials_per_point_per_algorithm"] == 12
    assert metadata["sampled_base_count"] == len(schedule.true_orders)
    assert metadata["algorithms"] == ["kitaev", "standard"]
    assert sum(row["trials_per_point"] for row in metadata["base_records"]) == 12
    for record in metadata["base_records"]:
        assert record["true_order"] == multiplicative_order(record["a"], 21)
    assert all(row["base_mode"] == "random" and row["a"] == "" for row in rows)
    assert all(row["base_metadata_file"] == str(metadata_path) for row in rows)
    assert {row["algorithm"] for row in rows} == {"standard", "kitaev"}
    seed_rng = np.random.default_rng(735)
    for algorithm in ("kitaev", "standard"):
        for noise in (0.0, 0.13):
            rng = np.random.default_rng(int(seed_rng.integers(0, 2**63 - 1)))
            if module is distribution:
                expected = distribution.sample_phase_distribution(
                    algorithm,
                    21,
                    None,
                    5,
                    noise,
                    12,
                    rng,
                    base_schedule=schedule,
                )
                selected = [
                    row
                    for row in rows
                    if row["algorithm"] == algorithm
                    and float(row["coherent_overrotation"]) == noise
                ]
                np.testing.assert_array_equal(
                    [float(row["probability"]) for row in selected], expected
                )
                assert sum(int(row["count"]) for row in selected) == 12
            else:
                expected = module.estimate_exact_order_success(
                    algorithm,
                    21,
                    None,
                    None,
                    5,
                    noise,
                    12,
                    rng,
                    postprocess_mode=postprocess,
                    ekera_config=EKERA,
                    base_schedule=schedule,
                )
                noise_column = (
                    "sigma_radians" if module is gaussian else "coherent_overrotation"
                )
                row = next(
                    row
                    for row in rows
                    if row["algorithm"] == algorithm
                    and float(row[noise_column]) == noise
                )
                assert row["true_order"] == "" and row["trials"] == "12"
                assert int(row["successful_trials"]) == expected[0]
                assert float(row["success_probability"]) == expected[1]


@pytest.mark.parametrize("module", MODULES)
@pytest.mark.parametrize(
    "arguments",
    [
        ["21", "--base-mode", "random", "--a", "11"],
        ["4", "--base-mode", "random"],
        ["6", "--base-mode", "random"],
        ["21", "--base-mode", "random", "--trials", "0"],
    ],
)
def test_invalid_random_base_runs_fail_before_simulation(
    module, arguments, monkeypatch
):
    def forbidden(*args, **kwargs):
        pytest.fail("invalid base selection must fail before simulation")

    monkeypatch.setattr(sys, "argv", ["plot.py", *arguments])
    monkeypatch.setattr(
        module,
        "sample_phase_distribution"
        if module is distribution
        else "estimate_exact_order_success",
        forbidden,
    )
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 2


def test_reusing_a_schedule_for_a_different_instance_or_trial_count_is_rejected():
    schedule = base_sampling.RandomBaseSchedule.sample(21, 12, seed=123)
    for N, trials in ((21, 11), (15, 12)):
        with pytest.raises(ValueError, match="base schedule must match"):
            schedule.validate_run(N, trials)
