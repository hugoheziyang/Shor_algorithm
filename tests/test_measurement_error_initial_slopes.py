"""Readout-fault derivatives against full quantum branches and paired sampling."""

from dataclasses import replace
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from graphs.measurement_error.initial_slope import (
    MeasurementSlopeConfig,
    _labels,
    _ratio,
    run_measurement_slope_sweep,
    sample_kitaev_paths,
)
from graphs.measurement_error.kitaev_eigenphase_sampling import (
    sample_kitaev_phase_bits_for_eigenphase,
)
from graphs.measurement_error.slope_cli import build_argument_parser, config_from_args
from shor_common.classical_post import EkeraPostprocessingConfig
from shor_common.modular_unitaries import work_dim
from shor_common.shor_utils import (
    make_basis_state,
    make_controlled_power_factory,
    recover_order_with_mode,
)
from shor_one_qubit.kitaev_pe import iterative_pe_round_state
from shor_standard.phase_estimation import (
    control_register_probabilities,
    integer_to_bits,
    standard_phase_estimation_state,
)


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "graphs/measurement_error"


def _config(**changes):
    return replace(
        MeasurementSlopeConfig(
            21,
            11,
            (7,),
            postprocess_mode="ekera",
            ekera_config=EkeraPostprocessingConfig(0, 1),
        ),
        **changes,
    )


def _full_kitaev_distribution(config, t, *, position=0, probability=None):
    """Independently enumerate raw quantum measurements and corrupted readouts."""
    bits = [None] * t
    distribution = np.zeros(1 << t)
    factory = make_controlled_power_factory(config.a, config.N)

    def visit(j, work, label, weight):
        if j == 0:
            distribution[label] += weight * float(np.vdot(work, work).real)
            return
        joint = iterative_pe_round_state(work, factory(1 << (j - 1)), j, t, bits)
        flips = (
            ((int(j == position), 1.0),)
            if probability is None
            else ((0, 1 - probability), (1, probability))
        )
        for raw in (0, 1):
            for flip, error_weight in flips:
                recorded = raw ^ flip
                bits[j - 1] = recorded
                visit(
                    j - 1,
                    joint[raw],
                    label | (recorded << (t - j)),
                    weight * error_weight,
                )
        bits[j - 1] = None

    visit(t, make_basis_state(1, work_dim(config.N)), 0, 1.0)
    assert distribution.sum() == pytest.approx(1, abs=2e-13)
    return distribution


def _success_mask(config, t):
    return np.array(
        [
            recover_order_with_mode(
                integer_to_bits(y, t),
                config.a,
                config.N,
                config.postprocess_mode,
                config.ekera_config,
            )
            == config.true_order
            for y in range(1 << t)
        ]
    )


@pytest.mark.parametrize("N,a,t", [(21, 4, 5), (21, 11, 7), (55, 2, 5)])
@pytest.mark.parametrize("postprocess", ["one_shot", "ekera"])
def test_every_single_position_matches_full_modular_work_register(N, a, t, postprocess):
    config = _config(N=N, a=a, t_values=(t,), postprocess_mode=postprocess)
    result = run_measurement_slope_sweep(config)
    successful = _success_mask(config, t)
    state = standard_phase_estimation_state(
        make_basis_state(1, work_dim(N)), make_controlled_power_factory(a, N), t
    )
    clean = control_register_probabilities(state)
    baseline = float(clean @ successful)
    assert result.rows[0]["clean_success_probability"] == pytest.approx(
        baseline, abs=2e-13
    )
    labels = np.arange(1 << t)
    for site in result.site_rows:
        i = site["bit_position"]
        probabilities = (
            clean[labels ^ (1 << (t - i))]
            if site["algorithm"] == "standard"
            else _full_kitaev_distribution(config, t, position=i)
        )
        probability = float(probabilities @ successful)
        assert site["single_flip_success_probability"] == pytest.approx(
            probability, abs=2e-13
        )
        assert site["loss_contribution"] == pytest.approx(
            baseline - probability, abs=2e-13
        )


def test_signed_derivatives_match_full_independent_flip_channels():
    config = _config(a=4, t_values=(5,))
    row = run_measurement_slope_sweep(config).rows[0]
    successful = _success_mask(config, 5)
    clean = _full_kitaev_distribution(config, 5)
    p = 1e-7
    standard = np.zeros(32)
    labels = np.arange(32)
    for mask in range(32):
        count = mask.bit_count()
        standard += p**count * (1 - p) ** (5 - count) * clean[labels ^ mask]
    kitaev = _full_kitaev_distribution(config, 5, probability=p)
    for algorithm, distribution in (("standard", standard), ("kitaev", kitaev)):
        derivative = (float(distribution @ successful) - float(clean @ successful)) / p
        assert derivative == pytest.approx(row[f"{algorithm}_initial_slope"], abs=3e-6)


def test_tail_correction_and_ratio_orientation_hold_below_and_above_2m():
    result = run_measurement_slope_sweep(_config(t_values=(3, 6, 9)))
    for row in result.rows:
        t, n = row["num_phase_bits"], row["head_positions"]
        H, T, K = (
            row["standard_head_loss_rate"],
            row["standard_tail_loss_rate"],
            row["kitaev_loss_rate"],
        )
        assert n == min(6, t)
        if abs(H + T) <= result.config.zero_slope_tolerance:
            assert row["slope_ratio"] is None
            assert not row["slope_ratio_defined"]
            assert row["q"] is None
            continue
        assert row["slope_ratio"] == pytest.approx(K / (H + T))
        assert row["head_only_slope_ratio"] == pytest.approx((t / n) * row["q"])
        assert row["slope_ratio"] == pytest.approx((t / n) * row["q"] / (1 + T / H))
        assert row["difference_initial_slope"] == pytest.approx(K - H - T)
        if t <= 6:
            assert row["tail_positions"] == 0
            assert row["standard_tail_loss_rate"] == row["kitaev_tail_loss_rate"] == 0


def test_batch_sampler_matches_existing_kitaev_backend_with_identical_randomness():
    order, t, size = 20, 15, 40
    rng = np.random.default_rng(345)
    numerators = rng.integers(order, size=size)
    positions = rng.integers(0, t + 1, size=size)
    uniforms = rng.random((size, t))
    actual = sample_kitaev_paths(numerators, order, t, positions, uniforms)

    class Replay:
        def __init__(self, row):
            self.draws = iter(row[::-1])

        def random(self):
            return next(self.draws)

    for index in range(size):
        mask = [j == positions[index] for j in range(1, t + 1)]
        expected = sample_kitaev_phase_bits_for_eigenphase(
            int(numerators[index]), order, t, mask, Replay(uniforms[index])
        )
        assert actual[index].tolist() == expected


@pytest.mark.parametrize("postprocess", ["one_shot", "ekera"])
def test_sampled_coefficients_and_fieller_intervals_agree_with_exact(postprocess):
    config = _config(postprocess_mode=postprocess)
    truth = run_measurement_slope_sweep(config).rows[0]
    result = run_measurement_slope_sweep(
        replace(config, method="monte-carlo", trials=30000, seed=123)
    )
    row = result.rows[0]
    for metric in (
        "clean_success_probability",
        "standard_head_loss_rate",
        "standard_tail_loss_rate",
        "kitaev_head_loss_rate",
        "kitaev_tail_loss_rate",
        "difference_initial_slope",
    ):
        assert (
            abs(row[metric] - truth[metric])
            < 5 * row[f"{metric}_standard_error"] + 1e-12
        )
    for ratio in ("q", "slope_ratio"):
        assert row[f"{ratio}_ci_bounded"]
        assert row[f"{ratio}_ci95_low"] < truth[ratio] < row[f"{ratio}_ci95_high"]
    for algorithm in ("standard", "kitaev"):
        for region in ("head", "tail"):
            sites = [
                site
                for site in result.site_rows
                if site["algorithm"] == algorithm and site["head_or_tail"] == region
            ]
            assert sum(site["sampled_trials"] for site in sites) == result.config.trials


def test_exact_is_rng_free_and_seeded_sampling_reproduces_results(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("exact mode must not sample")

    with monkeypatch.context() as patch:
        patch.setattr(np.random, "default_rng", forbidden)
        patch.setattr(np.random, "SeedSequence", forbidden)
        first = run_measurement_slope_sweep(_config(t_values=(5,)))
        second = run_measurement_slope_sweep(_config(t_values=(5,)))
    assert first.rows == second.rows and first.site_rows == second.site_rows
    config = _config(method="monte-carlo", trials=500, seed=7)
    first, second = (
        run_measurement_slope_sweep(config),
        run_measurement_slope_sweep(config),
    )
    assert first.rows == second.rows and first.site_rows == second.site_rows


def test_fieller_preserves_zero_numerators_and_masks_small_denominators():
    assert _ratio("q", 0, 2, None, 1e-10)["q"] == 0
    assert _ratio("q", 2, 0, None, 1e-10)["q"] is None
    covariance = np.array([[0.02, 0.01], [0.01, 0.03]])
    row = _ratio("q", 1.1, 0.1, covariance, 1e-10)
    assert row["q_defined"] and not row["q_ci_bounded"]
    assert "unbounded" in row["q_ci_undefined_reason"]
    independent = _ratio("q", 2, 1, np.diag([0.02, 0.03]), 1e-10)
    paired = _ratio("q", 2, 1, covariance, 1e-10)
    assert paired["q_ci_bounded"] and independent["q_ci_bounded"]
    assert paired["q_standard_error"] < independent["q_standard_error"]


def test_monte_carlo_handles_large_phase_registers_and_exact_integer_labels(
    monkeypatch,
):
    import graphs.measurement_error.initial_slope as engine

    def forbidden(*args, **kwargs):
        raise AssertionError("Monte Carlo cannot use exhaustive outcome evaluation")

    monkeypatch.setattr(engine, "_exact_point", forbidden)
    result = run_measurement_slope_sweep(
        _config(t_values=(30, 80), method="monte-carlo", trials=100, seed=3)
    )
    assert len(result.rows) == 2
    json.dumps(result.metadata, allow_nan=False)
    for t in (30, 63, 64, 80):
        bits = np.ones((1, t), dtype=np.int8)
        assert int(_labels(bits)[0]) == (1 << t) - 1


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"a": 3}, "coprime"),
        ({"N": 15, "a": 2}, "power of two"),
        ({"t_values": ()}, "at least one"),
        ({"t_values": (19,)}, "max-exact-outcomes"),
        ({"trials": 1}, "trials"),
        ({"zero_slope_tolerance": float("nan")}, "tolerance"),
        ({"ekera_config": EkeraPostprocessingConfig(0, 1, 2)}, r"2\*\*M > r"),
    ],
)
def test_invalid_configurations_are_rejected(changes, match):
    with pytest.raises(ValueError, match=match):
        _config(**changes)


def test_parser_checks_sampling_flags_and_fixed_ekera_order_bound():
    parser = build_argument_parser("average_loss_ratio")
    args = parser.parse_args(
        [
            "55",
            "--a",
            "2",
            "--bits-values",
            "10",
            "12",
            "--postprocess",
            "ekera",
            "--ekera-order-bit-bound",
            "5",
        ]
    )
    config = config_from_args(args)
    assert config.m == config.ekera_config.order_bit_bound == 5
    assert config.t_values == (10, 12)
    args.trials = 100
    with pytest.raises(ValueError, match="require --method monte-carlo"):
        config_from_args(args)


@pytest.mark.parametrize("kind", ["initial_slope", "average_loss_ratio"])
@pytest.mark.parametrize("method", ["exact", "monte-carlo"])
def test_cli_exports_figures_summary_site_data_and_metadata(tmp_path, kind, method):
    output, data = tmp_path / f"{kind}.png", tmp_path / f"{kind}.csv"
    command = [
        sys.executable,
        str(SCRIPTS / f"plot_{kind}_vs_control_qubits.py"),
        "21",
        "--a",
        "11",
        "--bits-values",
        "6",
        "8",
        "--method",
        method,
        "--postprocess",
        "ekera",
        "--ekera-frequency-bound",
        "0",
        "--ekera-smoothness-multiplier",
        "1",
        "--output",
        str(output),
        "--data-output",
        str(data),
    ]
    if method == "monte-carlo":
        command += ["--trials", "200", "--seed", "5"]
    if kind == "average_loss_ratio":
        command += ["--reference-c", "1", "--q-y-min", "0", "--q-y-max", "2"]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert output.is_file() and output.stat().st_size > 1000
    with data.open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    with data.with_name(data.stem + "_sites.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 2 * (6 + 8)
    metadata = json.loads(data.with_suffix(".json").read_text())
    assert metadata["base_mode"] == "fixed"
    assert metadata["method"] == method
    assert metadata["true_order"] == 6 and metadata["m"] == 3
    assert "L_Kit/L_std" in metadata["slope_ratio_definition"]
