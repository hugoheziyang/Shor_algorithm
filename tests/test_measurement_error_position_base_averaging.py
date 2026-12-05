"""Coprime-base weighting, random-base sampling, and averaged uncertainty."""

from collections import Counter, defaultdict
from dataclasses import replace
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from graphs.control_error.order_oracle import ExactOrderOracle
from graphs.measurement_error.initial_slope import MeasurementSlopeConfig
from graphs.measurement_error.position_base_averaging import (
    eligible_base_count,
    sample_filtered_bases,
)
from graphs.measurement_error.position_loss import run_position_loss
from shor_common.classical_post import EkeraPostprocessingConfig
from shor_common.shor_utils import recover_order_with_mode
from shor_standard.phase_estimation import integer_to_bits


ROOT = Path(__file__).resolve().parents[1]


def config(**kwargs):
    return replace(
        MeasurementSlopeConfig(
            55,
            None,
            (8,),
            base_mode="all",
            postprocess_mode="ekera",
            ekera_config=EkeraPostprocessingConfig(0, 1),
        ),
        **kwargs,
    )


def eligible_bases(cfg):
    oracle = ExactOrderOracle(cfg.N)
    return [
        a
        for a in range(2, cfg.N - 1)
        if math.gcd(a, cfg.N) == 1
        and (cfg.order_filter == "all" or oracle.order(a) & (oracle.order(a) - 1))
    ]


@pytest.mark.parametrize("order_filter", ["all", "non-power-of-two"])
@pytest.mark.parametrize(
    "mode,cutoff_exponent",
    [("one_shot", 0.5), ("ekera", 0.5), ("ekera", 0.3), ("ekera", 0.8)],
)
def test_complete_exact_average_equals_explicit_mean_over_every_base(
    order_filter, mode, cutoff_exponent
):
    cfg = config(
        t_values=(6,), order_filter=order_filter, postprocess_mode=mode,
        ekera_config=EkeraPostprocessingConfig(0, 1, cutoff_exponent=cutoff_exponent),
    )
    result = run_position_loss(cfg)
    bases = eligible_bases(cfg)
    individual = [
        run_position_loss(replace(cfg, a=a, base_mode="fixed")) for a in bases
    ]
    for index, row in enumerate(result.site_rows):
        for field in (
            "clean_success_probability",
            "single_flip_success_probability",
            "loss_contribution",
            "cumulative_loss",
            "cumulative_difference",
        ):
            assert row[field] == pytest.approx(
                sum(part.site_rows[index][field] for part in individual) / len(bases),
                abs=1e-12,
            )
    assert result.metadata["base_count"] == len(bases)
    assert sum(record["count"] for record in result.metadata["order_records"]) == len(
        bases
    )
    assert sum(
        record["weight"] for record in result.metadata["order_records"]
    ) == pytest.approx(1)
    if order_filter == "non-power-of-two":
        assert len(bases) == 32
        assert result.metadata["mean_m"] == 4.375
        assert {
            row["true_order"]: row["count"] for row in result.metadata["order_records"]
        } == {5: 4, 10: 12, 20: 16}
    for algorithm in ("standard", "kitaev"):
        endpoint = [row for row in result.site_rows if row["algorithm"] == algorithm][
            -1
        ]
        assert endpoint["cumulative_loss"] == pytest.approx(
            result.rows[0][f"{algorithm}_loss_rate"]
        )


@pytest.mark.parametrize("mode", ["one_shot", "rescue", "ekera"])
def test_same_order_reuse_preserves_each_bases_actual_postprocessing_mask(mode):
    N, t = 55, 8
    oracle = ExactOrderOracle(N)
    masks = {}
    for a in range(2, N - 1):
        if math.gcd(a, N) != 1:
            continue
        r = oracle.order(a)
        mask = [
            recover_order_with_mode(
                integer_to_bits(y, t), a, N, mode, EkeraPostprocessingConfig(0, 1)
            )
            == r
            for y in range(1 << t)
        ]
        if r in masks:
            assert mask == masks[r]
        masks[r] = mask


@pytest.mark.parametrize("base_mode", ["all", "random"])
def test_sampled_base_averages_and_difference_intervals_agree_with_exact(base_mode):
    cfg = config()
    truth = run_position_loss(cfg)
    actual = run_position_loss(
        replace(cfg, base_mode=base_mode, method="monte-carlo", trials=18000, seed=31)
    )
    for row, reference in zip(actual.site_rows, truth.site_rows, strict=True):
        for value, error in (
            ("loss_contribution", "loss_standard_error"),
            ("cumulative_loss", "cumulative_loss_standard_error"),
            ("cumulative_difference", "cumulative_difference_standard_error"),
        ):
            assert abs(row[value] - reference[value]) <= 5 * row[error] + 1e-12
    for algorithm in ("standard", "kitaev"):
        endpoint = [row for row in actual.site_rows if row["algorithm"] == algorithm][
            -1
        ]
        assert endpoint["cumulative_loss"] == pytest.approx(
            actual.rows[0][f"{algorithm}_loss_rate"]
        )
        assert endpoint["cumulative_difference"] == pytest.approx(
            actual.rows[0]["difference_initial_slope"]
        )
    if base_mode == "random":
        assert (
            sum(record["sampled_trials"] for record in actual.metadata["base_records"])
            == 18000
        )


def test_all_mode_uncertainty_counts_shared_order_samples_as_correlated():
    cfg = config(method="monte-carlo", trials=1000, seed=8)
    result = run_position_loss(cfg)
    groups = defaultdict(list)
    for record in result.metadata["base_records"]:
        groups[record["true_order"]].append(record)
    expected_variance = 0
    wrong_variance = 0
    for members in groups.values():
        first = members[0]
        part = run_position_loss(
            replace(
                cfg, a=first["a"], base_mode="fixed", seed=first["shared_order_seed"]
            )
        )
        se = part.site_rows[-1]["cumulative_difference_standard_error"]
        weight = len(members) / result.metadata["base_count"]
        expected_variance += weight**2 * se**2
        wrong_variance += len(members) * (se / result.metadata["base_count"]) ** 2
    actual_se = result.site_rows[-1]["cumulative_difference_standard_error"]
    assert actual_se**2 == pytest.approx(expected_variance)
    assert expected_variance > wrong_variance


@pytest.mark.parametrize("order_filter", ["all", "non-power-of-two"])
def test_filtered_random_base_draws_are_uniform_over_bases_not_orders(order_filter):
    oracle = ExactOrderOracle(55)
    size = 50000
    bases, orders = sample_filtered_bases(
        oracle, size, np.random.default_rng(67), order_filter
    )
    cfg = config(order_filter=order_filter)
    eligible = eligible_bases(cfg)
    counts = Counter(map(int, bases))
    assert set(counts) == set(eligible)
    assert eligible_base_count(oracle, order_filter) == len(eligible)
    expected = size / len(eligible)
    se = math.sqrt(expected * (1 - 1 / len(eligible)))
    assert all(abs(count - expected) < 6 * se for count in counts.values())
    assert all(
        oracle.order(int(a)) == int(r) for a, r in zip(bases, orders, strict=True)
    )


def test_random_mode_never_calls_complete_base_enumeration(monkeypatch):
    import graphs.measurement_error.position_base_averaging as averaging

    def forbidden(*args, **kwargs):
        raise AssertionError("random mode cannot enumerate the entire base population")

    monkeypatch.setattr(averaging, "_all_bases", forbidden)
    cfg = config(N=4353, base_mode="random", method="monte-carlo", trials=200, seed=1)
    result = run_position_loss(cfg)
    assert result.metadata["total_base_draws"] == 200
    first = run_position_loss(replace(cfg, N=55))
    second = run_position_loss(replace(cfg, N=55))
    assert first.rows == second.rows and first.site_rows == second.site_rows


def test_order_filter_all_handles_population_with_only_power_of_two_orders():
    with pytest.raises(ValueError, match="power of two"):
        config(N=15)
    result = run_position_loss(config(N=15, order_filter="all"))
    assert result.metadata["base_count"] == 6
    assert {record["true_order"] for record in result.metadata["order_records"]} == {
        2,
        4,
    }


def test_averaged_mode_validation_checks_base_and_order_bound():
    with pytest.raises(ValueError, match="omit --a"):
        config(a=2)
    with pytest.raises(ValueError, match="requires --method monte-carlo"):
        config(base_mode="random")
    with pytest.raises(ValueError, match=r"2\*\*M > r"):
        config(ekera_config=EkeraPostprocessingConfig(0, 1, 4))


@pytest.mark.parametrize(
    "base_mode,method",
    [("all", "exact"), ("all", "monte-carlo"), ("random", "monte-carlo")],
)
def test_cli_exports_averaged_curves_and_auditable_base_weights(
    tmp_path, base_mode, method
):
    figure, data = tmp_path / "averaged.png", tmp_path / "averaged.csv"
    command = [
        sys.executable,
        str(ROOT / "graphs/measurement_error/plot_position_loss_and_cumulative.py"),
        "55",
        "--base-mode",
        base_mode,
        "--method",
        method,
        "--bits",
        "8",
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
    ]
    if method == "monte-carlo":
        command += ["--trials", "500", "--seed", "123"]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert figure.stat().st_size > 1000
    metadata = json.loads(data.with_suffix(".json").read_text())
    assert metadata["base_mode"] == base_mode
    assert metadata["base_count"] == 32
    assert metadata["order_filter"] == "non-power-of-two"
    with data.with_name(data.stem + "_sites.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 16
