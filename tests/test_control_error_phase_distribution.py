"""Full-distribution validation of multi-fault Standard/compiled phase plots."""

from dataclasses import replace
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from graphs.control_error.compiled_kitaev import compiled_kitaev_round_state
from graphs.control_error.common import (
    RecoveryEvaluator,
    SweepConfig,
    sampled_estimate,
    difference_estimate,
)
from graphs.control_error.distribution_plotting import plot_phase_distribution
from graphs.control_error.distribution_sampling import (
    PhaseNoiseLayout,
    noisy_phase_paths,
    outcome_bins,
)
from graphs.control_error.phase_distribution import (
    PhaseDistributionConfig,
    bin_edges,
    distribution_rows,
    exact_clean_histogram,
    run_phase_distribution,
)
from graphs.control_error.probability_sweep import (
    ProbabilitySweepConfig,
    eigenphase_power_factory,
    native_error_sites,
    standard_eigenphase_probabilities,
)
from graphs.control_error.plot_phase_estimation_distribution import (
    build_argument_parser,
    config_from_args,
    output_paths,
)
from graphs.control_error.plotting import COLORS, plt
from shor_common.control_errors import ControlError


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "graphs/control_error/plot_phase_estimation_distribution.py"


def final_bits(t):
    return np.array([[(y >> (t - k - 1)) & 1 for k in range(t)] for y in range(2**t)])


def compiled_probabilities(t, faults, *, s=1, order=7, full_work=False):
    probabilities = np.zeros(2**t)
    history = [None] * t
    if full_work:
        evaluator = RecoveryEvaluator(SweepConfig(21, 11, t, 3))
        work, factory = evaluator.work, evaluator.power_factory
    else:
        work, factory = np.ones(1, complex), eigenphase_power_factory(s, order)

    def visit(j, state, label):
        if not j:
            probabilities[label] = np.vdot(state, state).real
            return
        joint = compiled_kitaev_round_state(
            state, factory(2 ** (j - 1)), j, t, history, faults
        )
        for bit in (0, 1):
            history[j - 1] = bit
            visit(j - 1, joint[bit], label | bit << (t - j))
        history[j - 1] = None

    visit(t, work, 0)
    return probabilities


@pytest.mark.parametrize("t", [1, 3, 5])
@pytest.mark.parametrize("pauli", ["X", "Z"])
@pytest.mark.parametrize("algorithm", ["standard", "kitaev"])
def test_arbitrary_multi_faults_match_every_complete_outcome(t, pauli, algorithm):
    rng = np.random.default_rng(881)
    cfg = ProbabilitySweepConfig(21, 11, t, (0,), kitaev_model="compiled")
    sites = native_error_sites(cfg, algorithm)
    layout = PhaseNoiseLayout(algorithm, t, sites)
    masks = [np.zeros(len(sites), bool), np.ones(len(sites), bool)]
    masks += [rng.random(len(sites)) < 0.35 for _ in range(15)]
    masks += [np.arange(len(sites)) == index for index in range(len(sites))]
    for mask in masks:
        faults = tuple(
            replace(site, pauli=pauli)
            for site, yes in zip(sites, mask, strict=True)
            if yes
        )
        for s in (0, 1, 5):
            bits, actual = noisy_phase_paths(
                layout,
                np.full(2**t, s),
                7,
                np.tile(mask, (2**t, 1)),
                pauli,
                outcomes=final_bits(t),
            )
            reference = (
                standard_eigenphase_probabilities(s, 7, t, faults)
                if algorithm == "standard"
                else compiled_probabilities(t, faults, s=s)
            )
            np.testing.assert_array_equal(bits, final_bits(t))
            np.testing.assert_allclose(actual, reference, atol=3e-14)
            assert actual.sum() == pytest.approx(1, abs=3e-14)


@pytest.mark.parametrize("pauli", ["X", "Z"])
def test_multi_fault_eigenphase_mixture_matches_full_modular_work_register(pauli):
    t, order = 4, 6
    cfg = ProbabilitySweepConfig(21, 11, t, (0,), kitaev_model="compiled")
    evaluator = RecoveryEvaluator(SweepConfig(21, 11, t, 3))
    rng = np.random.default_rng(11)
    for algorithm in ("standard", "kitaev"):
        sites = native_error_sites(cfg, algorithm)
        layout = PhaseNoiseLayout(algorithm, t, sites)
        for _ in range(12):
            mask = rng.random(len(sites)) < 0.4
            faults = tuple(
                replace(site, pauli=pauli)
                for site, yes in zip(sites, mask, strict=True)
                if yes
            )
            branches = [
                noisy_phase_paths(
                    layout,
                    np.full(2**t, s),
                    order,
                    np.tile(mask, (2**t, 1)),
                    pauli,
                    outcomes=final_bits(t),
                )[1]
                for s in range(order)
            ]
            reference = (
                evaluator.probabilities("standard", faults)
                if algorithm == "standard"
                else compiled_probabilities(t, faults, full_work=True)
            )
            np.testing.assert_allclose(np.mean(branches, axis=0), reference, atol=4e-14)


def test_two_post_h_flips_retain_standard_gate_timing():
    t, order = 5, 7
    faults = (ControlError(3, 5, "X", 3), ControlError(3, 5, "X", 5))
    layout = PhaseNoiseLayout("standard", t, faults)
    _, actual = noisy_phase_paths(
        layout,
        np.ones(2**t, dtype=int),
        order,
        np.ones((2**t, 2), bool),
        "X",
        outcomes=final_bits(t),
    )
    reference = standard_eigenphase_probabilities(1, order, t, faults)
    clean = standard_eigenphase_probabilities(1, order, t)
    np.testing.assert_allclose(actual, reference, atol=2e-14)
    assert np.max(np.abs(actual - clean)) > 0.01


@pytest.mark.parametrize("t", [1, 3, 6])
@pytest.mark.parametrize("order", [1, 2, 3, 6, 7, 71])
def test_exact_clean_reference_and_nonuniform_bins_match_eigenphase_average(t, order):
    full = np.mean(
        [standard_eigenphase_probabilities(s, order, t) for s in range(order)], axis=0
    )
    for bins in (1, min(3, 2**t), 2**t):
        expected = np.bincount(
            np.arange(2**t) * bins // 2**t, weights=full, minlength=bins
        )
        np.testing.assert_allclose(
            exact_clean_histogram(order, t, bins), expected, atol=3e-14
        )


@pytest.mark.parametrize("t,bins", [(4, 3), (17, 1000), (64, 7), (80, 513)])
def test_outcome_binning_uses_integer_boundaries_without_float_rounding(t, bins):
    edges = bin_edges(t, bins)
    labels = sorted(set([0, 2**t - 1, *edges[:-1], *[edge - 1 for edge in edges[1:]]]))
    bits = np.array(
        [[(label >> (t - k - 1)) & 1 for k in range(t)] for label in labels]
    )
    actual = outcome_bins(bits, bins)
    assert actual.tolist() == [label * bins // 2**t for label in labels]


@pytest.mark.parametrize("pauli", ["X", "Z"])
def test_sampled_noisy_distributions_match_exhaustive_fault_pattern_average(pauli):
    cfg = PhaseDistributionConfig(
        21,
        4,
        3,
        probabilities=(0.19,),
        paulis=(pauli,),
        cases=(2, 3),
        region="3B",
        trials=60_000,
        seed=141,
    )
    result = run_phase_distribution(cfg)
    for algorithm in ("standard", "kitaev"):
        sites = native_error_sites(cfg.site_config(), algorithm)
        expected = np.zeros(8)
        for mask in range(2 ** len(sites)):
            faults = tuple(
                replace(site, pauli=pauli)
                for index, site in enumerate(sites)
                if mask >> index & 1
            )
            weight = 0.19 ** len(faults) * 0.81 ** (len(sites) - len(faults))
            for s in range(3):
                branch = (
                    standard_eigenphase_probabilities(s, 3, 3, faults)
                    if algorithm == "standard"
                    else compiled_probabilities(3, faults, s=s, order=3)
                )
                expected += weight * branch / 3
        actual = result.counts[pauli, 0.19, algorithm] / cfg.trials
        np.testing.assert_allclose(expected.sum(), 1, atol=2e-14)
        assert np.all(
            np.abs(actual - expected)
            <= 5 * np.sqrt(expected * (1 - expected) / cfg.trials) + 5 / cfg.trials
        )


def test_counts_noise_audits_csv_and_intervals_are_consistent():
    cfg = PhaseDistributionConfig(
        21, 11, 5, probabilities=(0, 0.1, 1), trials=1500, seed=77, bins=13
    )
    result = run_phase_distribution(cfg)
    assert result.metadata["site_counts"]["standard"]["total"] == 35
    assert result.metadata["site_counts"]["kitaev"]["total"] == 14
    assert all(count.sum() == cfg.trials for count in result.counts.values())
    for record in result.metadata["noise_audit"]:
        count = result.metadata["site_counts"][record["algorithm"]]["total"]
        if record["error_probability"] == 0:
            assert record["sampled_faults_total"] == record["trials_with_faults"] == 0
        elif record["error_probability"] == 1:
            assert record["sampled_faults_total"] == count * cfg.trials
            assert record["trials_with_faults"] == cfg.trials
    assert result.metadata["sampled_quantum_paths"] == 2 * 2 * 3 * cfg.trials
    rows = list(distribution_rows(result))
    assert len(rows) == 2 * 3 * 13
    for row in rows:
        s = sampled_estimate(row["standard_count"], cfg.trials)
        k = sampled_estimate(row["kitaev_count"], cfg.trials)
        d = difference_estimate(s, k)
        assert row["standard_ci95_low"] == pytest.approx(s.ci95_low)
        assert row["kitaev_ci95_high"] == pytest.approx(k.ci95_high)
        assert row["difference_ci95_low"] == pytest.approx(d.ci95_low)
        assert row["difference_ci95_high"] == pytest.approx(d.ci95_high)


def test_seeded_series_unchanged_by_selecting_other_paulis_or_probabilities():
    cfg = PhaseDistributionConfig(
        21, 11, 6, probabilities=(0.01, 0.1), trials=500, seed=56
    )
    result = run_phase_distribution(cfg)
    repeat = run_phase_distribution(cfg)
    single = run_phase_distribution(replace(cfg, probabilities=(0.1,), paulis=("Z",)))
    for key, counts in result.counts.items():
        np.testing.assert_array_equal(counts, repeat.counts[key])
    for key, counts in single.counts.items():
        np.testing.assert_array_equal(counts, result.counts[key])
    fresh = run_phase_distribution(replace(cfg, seed=None, trials=20))
    another = run_phase_distribution(replace(cfg, seed=None, trials=20))
    assert (
        fresh.metadata["seed"] is None
        and fresh.metadata["seed_entropy"] != another.metadata["seed_entropy"]
    )


def test_large_t_and_sampled_clean_reference_need_no_statevector(monkeypatch):
    import graphs.control_error.probability_sweep as old

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "batched sampler must not allocate a full control statevector"
        )

    monkeypatch.setattr(old, "standard_eigenphase_probabilities", forbidden)
    cfg = PhaseDistributionConfig(
        21, 11, 80, probabilities=(0.03,), bins=127, trials=200, seed=2
    )
    result = run_phase_distribution(cfg)
    assert result.metadata["reference_method"] == "monte-carlo"
    assert result.reference_counts.sum() == cfg.trials
    assert result.metadata["sampled_quantum_paths"] == 5 * cfg.trials
    assert result.reference.sum() == pytest.approx(1)


def test_plot_colors_zoom_and_binning_keep_probability_normalization(
    tmp_path, monkeypatch
):
    result = run_phase_distribution(
        PhaseDistributionConfig(21, 11, 5, trials=400, seed=7, bins=13)
    )
    before = {key: value.copy() for key, value in result.counts.items()}
    captured = []
    monkeypatch.setattr(
        plt.Figure, "savefig", lambda fig, *args, **kwargs: captured.append(fig)
    )
    plot_phase_distribution(
        result,
        0.01,
        tmp_path / "plot.png",
        phase_window=(0.1, 0.4),
        confidence_bands=True,
    )
    figure = captured[0]
    assert len(figure.axes) == 4
    for index, pauli in enumerate(("X", "Z")):
        main, difference = figure.axes[index * 2 : index * 2 + 2]
        np.testing.assert_allclose(
            main.patches[0].get_edgecolor()[:3],
            plt.matplotlib.colors.to_rgb(COLORS["standard"]),
        )
        np.testing.assert_allclose(
            main.patches[1].get_edgecolor()[:3],
            plt.matplotlib.colors.to_rgb(COLORS["kitaev"]),
        )
        assert main.get_xlim() == pytest.approx((0.1, 0.4))
        assert "Probability mass per bin" == main.get_ylabel()
        assert difference.patches[0].get_label().startswith(pauli)
    for key in before:
        np.testing.assert_array_equal(before[key], result.counts[key])


@pytest.mark.parametrize(
    "changes",
    [
        {"paulis": ()},
        {"paulis": ("Y",)},
        {"probabilities": (-0.1,)},
        {"trials": 0},
        {"seed": -1},
        {"bins": 0},
        {"bins": 33},
        {"max_bins": 4},
        {"region": "other"},
        {"num_bits": 25},
        {"reference_method": "other"},
        {"reference_method": "exact", "max_exact_reference_outcomes": 4},
    ],
)
def test_invalid_configs_fail_before_sampling(changes):
    with pytest.raises((ValueError, TypeError)):
        replace(PhaseDistributionConfig(21, 11, 5), **changes)


@pytest.mark.parametrize("bad", ["uniforms", "active", "numerator", "outcomes"])
def test_sampler_rejects_invalid_inputs(bad):
    layout = PhaseNoiseLayout("standard", 3, (ControlError(3, 3, "X", 2),))
    args = dict(
        layout=layout,
        numerators=np.array([1]),
        order=3,
        active=np.ones((1, 1), bool),
        pauli="X",
        uniforms=np.zeros((1, 3)),
    )
    if bad == "uniforms":
        args["uniforms"] = np.ones((1, 3))
    elif bad == "active":
        args["active"] = np.ones((1, 2), bool)
    elif bad == "numerator":
        args["numerators"] = np.array([3])
    else:
        args.pop("uniforms")
        args["outcomes"] = np.full((1, 3), 2)
    with pytest.raises(ValueError):
        noisy_phase_paths(**args)


def test_cli_exports_all_points_and_paulis_from_an_external_directory(tmp_path):
    figure, data = tmp_path / "plot.png", tmp_path / "data.csv"
    done = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "21",
            "--a",
            "11",
            "--bits",
            "5",
            "--pauli",
            "X",
            "Z",
            "--probabilities",
            "0",
            ".1",
            "--trials",
            "600",
            "--seed",
            "67",
            "--bins",
            "13",
            "--phase-window",
            ".1",
            ".5",
            "--confidence-bands",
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
    assert (tmp_path / "plot_p0p0.png").read_bytes().startswith(b"\x89PNG")
    assert (tmp_path / "plot_p0p1.png").read_bytes().startswith(b"\x89PNG")
    with data.open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2 * 2 * 13 and {row["pauli"] for row in rows} == {"X", "Z"}
    meta = json.loads(data.with_suffix(".json").read_text())
    assert meta["kitaev_model"] == "compiled" and meta["reference_method"] == "exact"
    assert meta["compiled_measurement_gap"] == "excluded"
    assert meta["phase_window"] == [0.1, 0.5] and meta["seed"] == 67
    assert "time_taken_seconds:" in done.stdout
    assert "case 3B=10" in done.stdout and "case 3B=0" in done.stdout


@pytest.mark.parametrize(
    "extra",
    [["--phase-window", ".5", ".1"], ["--bins", "0"], ["--probabilities", "1.2"]],
)
def test_cli_validation_fails_before_writing(tmp_path, extra):
    output = tmp_path / "unused.png"
    done = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "21",
            "--a",
            "11",
            "--output",
            str(output),
            *extra,
        ],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 2 and not output.exists()


def test_cli_rejects_output_collisions_and_preserves_default_seed(tmp_path):
    parser = build_argument_parser()
    args = parser.parse_args(
        [
            "21",
            "--a",
            "11",
            "--output",
            str(tmp_path / "same.csv"),
            "--data-output",
            str(tmp_path / "same.csv"),
        ]
    )
    config = config_from_args(args)
    assert config.seed is None and config.paulis == ("X", "Z")
    with pytest.raises(ValueError, match="different"):
        output_paths(args, config, 1)
