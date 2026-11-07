"""Equal finite-base weights, independent strata, pair maps, and both CLIs."""

from dataclasses import replace
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from graphs.control_error.base_averaging import coprime_bases, seed_for_base
from graphs.control_error.cli import build_argument_parser as location_parser
from graphs.control_error.cli import config_from_args as location_config
from graphs.control_error.common import SweepConfig, run_sweep
from graphs.control_error.probability_cli import (
    build_argument_parser as probability_parser,
)
from graphs.control_error.probability_cli import config_from_args as probability_config
from graphs.control_error.probability_sweep import (
    ProbabilitySweepConfig,
    run_probability_sweep,
)
from shor_common.classical_post import EkeraPostprocessingConfig
from shor_standard.analytic_sampling import multiplicative_order


ROOT = Path(__file__).resolve().parents[1]
LOCATION_SCRIPT = ROOT / "graphs/control_error/plot_order_recovery_vs_location.py"
PROBABILITY_SCRIPT = (
    ROOT / "graphs/control_error/plot_order_recovery_vs_error_probability.py"
)


def fixed_results(cfg, runner, seed_entropy=None):
    sampled = getattr(cfg, "method", "monte-carlo") == "monte-carlo"
    return [
        runner(
            replace(
                cfg,
                a=a,
                base_mode="fixed",
                seed=seed_for_base(seed_entropy, a) if sampled else cfg.seed,
            )
        )
        for a in coprime_bases(cfg.N)
    ]


def assert_average_matches_strata(result, strata):
    count = len(strata)
    for index, row in enumerate(result.rows):
        members = [stratum.rows[index] for stratum in strata]
        assert row["a"] is None and row["true_order"] is None
        assert row["base_mode"] == "all" and row["base_count"] == count
        probabilities = [member["success_probability"] for member in members]
        assert json.loads(row["base_success_probabilities"]) == probabilities
        assert json.loads(row["base_successful_trials"]) == [
            member["successful_trials"] for member in members
        ]
        if probabilities[0] is None:
            assert all(
                row[field] is None
                for field in (
                    "success_probability",
                    "standard_error",
                    "ci95_low",
                    "ci95_high",
                    "trials",
                    "successful_trials",
                )
            )
            continue
        expected = math.fsum(probabilities) / count
        assert row["success_probability"] == pytest.approx(expected, abs=2e-14)
        assert row["standard_error"] == pytest.approx(
            math.sqrt(sum(member["standard_error"] ** 2 for member in members)) / count
        )
        lower = (
            expected
            - math.sqrt(
                sum(
                    (member["success_probability"] - member["ci95_low"]) ** 2
                    for member in members
                )
            )
            / count
        )
        upper = (
            expected
            + math.sqrt(
                sum(
                    (member["ci95_high"] - member["success_probability"]) ** 2
                    for member in members
                )
            )
            / count
        )
        assert row["ci95_low"] == pytest.approx(
            max(-1 if row["algorithm"] == "difference" else 0, lower)
        )
        assert row["ci95_high"] == pytest.approx(min(1, upper))
        if members[0]["trials"] is None:
            assert row["trials"] is None
            assert row["successful_trials"] is None
        else:
            assert row["trials_per_base"] == members[0]["trials"]
            assert row["trials"] == sum(member["trials"] for member in members)
            if row["algorithm"] != "difference":
                assert row["successful_trials"] == sum(
                    member["successful_trials"] for member in members
                )
        if row.get("sampled_faults_total") is not None:
            assert row["sampled_faults_total"] == sum(
                member["sampled_faults_total"] for member in members
            )
            assert row["mean_faults_per_trial"] == pytest.approx(
                row["sampled_faults_total"] / row["trials"]
            )


@pytest.mark.parametrize("case", [1, 2, 3])
@pytest.mark.parametrize("postprocess", ["one_shot", "ekera"])
def test_exact_location_average_is_arithmetic_mean_of_every_base(case, postprocess):
    cfg = SweepConfig(
        21,
        None,
        4,
        case,
        pauli="Y",
        base_mode="all",
        postprocess_mode=postprocess,
        ekera_config=EkeraPostprocessingConfig(0, 1),
    )
    result = run_sweep(cfg)
    assert_average_matches_strata(result, fixed_results(cfg, run_sweep))
    assert result.metadata["bases"] == [2, 4, 5, 8, 10, 11, 13, 16, 17, 19]
    assert result.metadata["seed_entropy"] is None
    assert result.metadata["trials_per_base"] is None
    assert {
        item["a"]: item["true_order"] for item in result.metadata["base_records"]
    } == {a: multiplicative_order(a, 21) for a in coprime_bases(21)}


@pytest.mark.parametrize("case,region", [(1, "all"), (3, ("3A", "3B")), (3, "all")])
def test_two_fault_maps_keep_regions_masks_and_site_lookup_when_averaging(case, region):
    cfg = SweepConfig(
        15,
        None,
        3,
        case,
        base_mode="all",
        num_errors=2,
        region=region,
        distinct_qubits=True,
        paulis=("X", "Z"),
    )
    result = run_sweep(cfg)
    strata = fixed_results(cfg, run_sweep)
    assert_average_matches_strata(result, strata)
    assert result.metadata["site_lookup1"] == strata[0].metadata["site_lookup1"]
    assert result.metadata["site_lookup2"] == strata[0].metadata["site_lookup2"]
    assert any(row["is_masked"] for row in result.rows)


def test_location_mc_uses_equal_independent_base_strata_and_reproduces_from_saved_seed():
    cfg = SweepConfig(
        15, None, 3, 2, base_mode="all", method="monte-carlo", trials=30, seed=None
    )
    result = run_sweep(cfg)
    root = result.metadata["seed_entropy"]
    assert_average_matches_strata(result, fixed_results(cfg, run_sweep, root))
    assert result.rows == run_sweep(replace(cfg, seed=root)).rows
    assert "stratified" in result.metadata["confidence_intervals"]
    assert (
        len({item["seed_entropy"] for item in result.metadata["base_records"]})
        == result.metadata["base_count"]
    )
    assert result.metadata["trials_per_averaged_point_per_algorithm"] == 180


def test_probability_mc_averages_each_base_and_sums_fault_diagnostics():
    cfg = ProbabilitySweepConfig(
        15, None, 3, (0, 0.2), base_mode="all", pauli="all", trials=30, seed=18
    )
    result = run_probability_sweep(cfg)
    assert_average_matches_strata(result, fixed_results(cfg, run_probability_sweep, 18))
    assert result.metadata["base_count"] == 6
    assert result.metadata["total_simulated_trials"] == 6 * 2 * 2 * 30
    filtered = run_probability_sweep(
        replace(cfg, probabilities=(0.2,), algorithms=("kitaev",))
    )
    assert [
        row
        for row in result.rows
        if row["algorithm"] == "kitaev"
        and (row["is_baseline"] or row["error_probability"] == 0.2)
    ] == filtered.rows


def test_all_base_mc_intervals_exclude_between_base_sampling_variance():
    # For fixed strata, standard errors combine within-base sampling variance.
    # The heterogeneity of base probabilities is not another random draw.
    cfg = SweepConfig(
        21, None, 5, 1, base_mode="all", method="monte-carlo", trials=100, seed=29
    )
    result = run_sweep(cfg)
    row = next(
        row
        for row in result.rows
        if row["is_baseline"] and row["algorithm"] == "standard"
    )
    ps = np.array(json.loads(row["base_success_probabilities"]))
    expected_se = np.sqrt(np.sum(ps * (1 - ps) / 100)) / len(ps)
    assert row["standard_error"] == pytest.approx(expected_se)
    assert ps.max() - ps.min() > 0.1


@pytest.mark.parametrize(
    "parser,parse_config,tail",
    [
        (location_parser, location_config, ["--case", "1"]),
        (probability_parser, probability_config, []),
    ],
)
def test_both_parsers_support_all_base_mode_and_reject_conflicting_selection(
    parser, parse_config, tail
):
    cfg = parse_config(parser().parse_args(["21", "--base-mode", "all", *tail]))
    assert cfg.base_mode == "all" and cfg.a is None
    with pytest.raises(ValueError, match="omit --a"):
        parse_config(
            parser().parse_args(["21", "--base-mode", "all", "--a", "11", *tail])
        )
    with pytest.raises(ValueError, match="--a is required"):
        parse_config(parser().parse_args(["21", *tail]))
    with pytest.raises(ValueError, match="no eligible coprime bases"):
        parse_config(parser().parse_args(["6", "--base-mode", "all", *tail]))


@pytest.mark.parametrize(
    "script,tail",
    [
        (LOCATION_SCRIPT, ["--case", "1", "--method", "exact"]),
        (
            LOCATION_SCRIPT,
            [
                "--case",
                "3",
                "--method",
                "monte-carlo",
                "--num-errors",
                "2",
                "--region",
                "3A",
                "3B",
            ],
        ),
        (PROBABILITY_SCRIPT, ["--probabilities", "0", "0.1", "--pauli", "all"]),
    ],
)
def test_both_clis_export_base_metadata_plots_and_per_base_contributions(
    tmp_path, script, tail
):
    figure, data, metadata = (
        tmp_path / name for name in ("plot.png", "data.csv", "metadata.json")
    )
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "15",
            "--base-mode",
            "all",
            "--bits",
            "3",
            "--trials",
            "10",
            "--seed",
            "9",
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
            "--metadata-output",
            str(metadata),
            *tail,
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert figure.read_bytes().startswith(b"\x89PNG")
    meta = json.loads(metadata.read_text())
    assert meta["base_mode"] == "all" and meta["base_count"] == 6
    assert meta["bases"] == [2, 4, 7, 8, 11, 13]
    assert "equal weight over 6 coprime bases" in completed.stdout
    assert "true_orders_by_base:" in completed.stdout
    assert "time_taken_seconds:" in completed.stdout
    with data.open() as handle:
        rows = list(csv.DictReader(handle))
    assert all(row["base_count"] == "6" for row in rows)
    assert all(len(json.loads(row["base_success_probabilities"])) == 6 for row in rows)
    assert all(row["a"] == "" and row["true_order"] == "" for row in rows)


def test_progress_counts_every_base_without_resetting():
    cfg = ProbabilitySweepConfig(15, None, 2, (0.1,), base_mode="all", trials=3, seed=7)
    updates = []
    run_probability_sweep(
        cfg, progress=lambda completed, total, *rest: updates.append((completed, total))
    )
    assert updates[-1] == (72, 72)
    assert [completed for completed, total in updates] == sorted(
        completed for completed, total in updates
    )
