"""Native site counts, eigenphase reduction, stochastic channels, and CLI exports."""

from collections import Counter
from dataclasses import replace
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import graphs.control_error.probability_sweep as probability_sweep

from graphs.control_error.common import (
    RecoveryEvaluator,
    SweepConfig,
    exact_kitaev_probabilities,
)
from graphs.control_error.probability_cli import build_argument_parser, config_from_args
from graphs.control_error.probability_sweep import (
    ProbabilitySweepConfig,
    eigenphase_power_factory,
    native_error_sites,
    run_probability_sweep,
    sample_control_faults,
    site_counts,
    standard_eigenphase_probabilities,
)


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "graphs/control_error/plot_order_recovery_vs_error_probability.py"
PAULIS = {
    "X": np.array([[0, 1], [1, 0]], complex),
    "Y": np.array([[0, -1j], [1j, 0]], complex),
    "Z": np.diag([1, -1]).astype(complex),
}


def config(**kwargs):
    return ProbabilitySweepConfig(15, 2, 3, (0.0, 0.2), trials=40, seed=1234, **kwargs)


@pytest.mark.parametrize("t", [1, 4, 11])
def test_native_site_counts_and_case3_mapping_policy(t):
    cfg = replace(config(), num_bits=t)
    standard = native_error_sites(cfg, "standard")
    kitaev = native_error_sites(cfg, "kitaev")
    assert len(standard) == t * t + 2 * t
    assert kitaev == standard
    assert site_counts(standard, t) == {
        "1": t,
        "2": t,
        "3A": t * (t + 1) // 2,
        "3B": t * (t - 1) // 2,
        "total": t * t + 2 * t,
    }
    assert site_counts(kitaev, t)["3B"] == t * (t - 1) // 2


@pytest.mark.parametrize(
    "cases,region",
    [((1,), "all"), ((2,), "all"), ((3,), "3A"), ((3,), "3B"), ((1, 3), "3B")],
)
def test_case_and_region_selection(cases, region):
    cfg = replace(config(), cases=cases, region=region)
    for algorithm in cfg.algorithms:
        for site in native_error_sites(cfg, algorithm):
            assert site.case in cases
            if site.case == 3:
                actual = "3A" if site.l <= cfg.num_bits - site.k + 1 else "3B"
                assert region == "all" or actual == region
    if cases == (3,) and region == "3B":
        assert native_error_sites(cfg, "kitaev") == native_error_sites(cfg, "standard")


def test_probability_pipeline_passes_every_original_3b_opportunity_to_kitaev(
    monkeypatch,
):
    cfg = replace(
        config(),
        N=21,
        a=11,
        num_bits=6,
        probabilities=(1,),
        cases=(3,),
        region="3B",
        algorithms=("kitaev",),
        trials=3,
    )
    original = probability_sweep.sample_eigenphase_outcome
    observed = []

    def record(algorithm, numerator, order, num_bits, errors, rng, **kwargs):
        if errors:
            observed.append(tuple((fault.k, fault.l) for fault in errors))
        return original(algorithm, numerator, order, num_bits, errors, rng, **kwargs)

    monkeypatch.setattr(probability_sweep, "sample_eigenphase_outcome", record)
    result = run_probability_sweep(cfg)
    expected = tuple(
        (k, local) for k in range(1, 7) for local in range(1, 7) if local > 6 - k + 1
    )
    assert len(expected) == 15
    assert observed == [expected] * 3
    assert result.metadata["noise_model_version"] == 2
    assert len(result.metadata["eligible_locations"]["kitaev"]) == 15
    assert all(
        "before measurement" in item["kitaev_position"]
        for item in result.metadata["eligible_locations"]["kitaev"]
    )


@pytest.mark.parametrize("pauli", ["X", "Y", "Z"])
def test_expanded_catalogue_keeps_distinct_3b_labels_and_mapped_faults_cancel(pauli):
    cfg = replace(
        config(), N=21, a=11, num_bits=6, cases=(3,), region="3B", pauli=pauli
    )
    sites = {
        (site.k, site.l): replace(site, pauli=pauli)
        for site in native_error_sites(cfg, "kitaev")
    }
    faults = (sites[6, 2], sites[6, 5])
    evaluator = RecoveryEvaluator(SweepConfig(21, 11, 6, 3))
    clean = evaluator.probabilities("kitaev")
    np.testing.assert_allclose(
        evaluator.probabilities("kitaev", faults), clean, atol=2e-13
    )
    np.testing.assert_allclose(
        evaluator.probabilities("kitaev", faults[:1]),
        evaluator.probabilities("kitaev", faults[1:]),
        atol=2e-13,
    )
    if pauli != "Z":
        assert abs(evaluator.probabilities("standard", faults) - clean).max() > 1e-4


@pytest.mark.parametrize("pauli", ["X", "Y", "Z", "all"])
@pytest.mark.parametrize("N,a,t", [(15, 2, 3), (21, 11, 4)])
def test_eigenphase_mixture_matches_full_modular_work_register(N, a, t, pauli):
    cfg = ProbabilitySweepConfig(N, a, t, (0.4,), pauli=pauli, seed=8)
    evaluator = RecoveryEvaluator(SweepConfig(N, a, t, 3))
    rng = np.random.default_rng(38)
    order = evaluator.true_order
    for algorithm in cfg.algorithms:
        sites = native_error_sites(cfg, algorithm)
        # Dense and sparse patterns exercise faults before CU and on both IQFT endpoints.
        for p in (0, 0.4, 1):
            faults = sample_control_faults(sites, p, pauli, rng)
            if algorithm == "standard":
                conditional = [
                    standard_eigenphase_probabilities(s, order, t, faults)
                    for s in range(order)
                ]
            else:
                conditional = [
                    exact_kitaev_probabilities(
                        np.ones(1), eigenphase_power_factory(s, order), t, faults
                    )
                    for s in range(order)
                ]
            expected = evaluator.probabilities(algorithm, faults)
            np.testing.assert_allclose(
                np.mean(conditional, axis=0), expected, atol=3e-13
            )


def dense_case3_channel_probabilities(order, t, p, pauli, algorithm):
    """Independent density-matrix Pauli channels, with no fault-pattern sampling."""
    Q = 2**t
    labels = np.arange(Q)
    bits = [[(x >> (t - k)) & 1 for k in range(1, t + 1)] for x in labels]
    reverse = [int(f"{x:0{t}b}"[::-1], 2) for x in labels]
    hadamard = np.array([[1, 1], [1, -1]], complex) / np.sqrt(2)

    def lift(matrix, k):
        out = np.ones((1, 1), complex)
        for wire in range(1, t + 1):
            out = np.kron(out, matrix if wire == k else np.eye(2))
        return out

    lifted = {
        (k, name): lift(matrix, k)
        for k in range(1, t + 1)
        for name, matrix in PAULIS.items()
    }

    def channel(rho, k):
        names = tuple(PAULIS) if pauli == "all" else (pauli,)
        return (1 - p) * rho + p * sum(
            lifted[k, name] @ rho @ lifted[k, name].conj().T for name in names
        ) / len(names)

    probabilities = np.zeros(Q)
    for s in range(order):
        state = np.exp(2j * np.pi * ((s * labels) % order) / order) / np.sqrt(Q)
        state = state[reverse]
        rho = np.outer(state, state.conj())
        for k in range(t, 0, -1):
            for partner in range(t, k, -1):
                rho = channel(rho, k)
                if algorithm == "standard":
                    rho = channel(rho, partner)
                phases = np.array(
                    [
                        np.exp(
                            -2j
                            * np.pi
                            * b[k - 1]
                            * b[partner - 1]
                            / 2 ** (partner - k + 1)
                        )
                        for b in bits
                    ]
                )
                rho = phases[:, None] * rho * phases.conj()[None, :]
            gate = lift(hadamard, k)
            rho = gate @ channel(rho, k) @ gate.conj().T
            if algorithm == "kitaev":
                # All k-1 original 3B channels move to this shared post-H gap.
                for _ in range(k - 1):
                    rho = channel(rho, k)
        probabilities += np.diag(rho).real / order
    return probabilities


@pytest.mark.parametrize("pauli", ["X", "all"])
def test_monte_carlo_agrees_with_independent_noisy_density_channels(pauli):
    cfg = replace(config(), probabilities=(0.19,), cases=(3,), pauli=pauli, trials=2500)
    result = run_probability_sweep(cfg)
    evaluator = RecoveryEvaluator(SweepConfig(15, 2, 3, 3))
    successful = np.array([evaluator.is_success(y) for y in range(8)])
    for algorithm in cfg.algorithms:
        probabilities = dense_case3_channel_probabilities(4, 3, 0.19, pauli, algorithm)
        expected = probabilities[successful].sum()
        row = next(
            row
            for row in result.rows
            if row["algorithm"] == algorithm and not row["is_baseline"]
        )
        assert row["success_probability"] == pytest.approx(expected, abs=0.045)
        assert row["ci95_low"] <= row["success_probability"] <= row["ci95_high"]
        assert row["trials"] == cfg.trials


def test_pure_z_extra_3b_channels_leave_output_distribution_unchanged():
    for p in (0.0, 0.07, 0.5, 1.0):
        standard = dense_case3_channel_probabilities(6, 3, p, "Z", "standard")
        kitaev = dense_case3_channel_probabilities(6, 3, p, "Z", "kitaev")
        np.testing.assert_allclose(standard, kitaev, atol=2e-14)


def test_independent_faults_and_uniform_pauli_choice_at_each_site():
    sites = native_error_sites(replace(config(), cases=(1,), num_bits=2), "standard")
    rng = np.random.default_rng(901)
    counts, both = Counter(), 0
    trials = 20000
    for _ in range(trials):
        faults = sample_control_faults(sites, 0.3, "all", rng)
        counts.update((fault.k, fault.pauli) for fault in faults)
        both += len(faults) == 2
    for k in (1, 2):
        for pauli in PAULIS:
            assert counts[k, pauli] / trials == pytest.approx(0.1, abs=0.008)
    assert both / trials == pytest.approx(0.3**2, abs=0.008)


def test_seed_reproduces_grid_subsets_algorithm_order_and_fresh_run():
    cfg = config()
    full = run_probability_sweep(cfg)
    assert full.rows == run_probability_sweep(cfg).rows
    filtered = run_probability_sweep(
        replace(cfg, probabilities=(0.2,), algorithms=("kitaev",))
    )
    assert [
        row
        for row in full.rows
        if row["algorithm"] == "kitaev"
        and (row["is_baseline"] or row["error_probability"] == 0.2)
    ] == filtered.rows
    reordered = run_probability_sweep(replace(cfg, algorithms=("kitaev", "standard")))

    def key(row):
        return row["is_baseline"], row["error_probability"], row["algorithm"]

    assert sorted(full.rows, key=key) == sorted(reordered.rows, key=key)
    fresh = run_probability_sweep(replace(cfg, seed=None))
    another = run_probability_sweep(replace(cfg, seed=None))
    assert fresh.metadata["seed_entropy"] != another.metadata["seed_entropy"]
    assert (
        fresh.rows
        == run_probability_sweep(replace(cfg, seed=fresh.metadata["seed_entropy"])).rows
    )


def test_probability_endpoints_counts_and_baseline_reuse():
    cfg = replace(config(), probabilities=(0.0, 1.0), pauli="all")
    result = run_probability_sweep(cfg)
    assert result.metadata["total_simulated_trials"] == 2 * 2 * cfg.trials
    assert result.metadata["baseline_reuses_p0_samples"] is True
    for algorithm in cfg.algorithms:
        rows = [row for row in result.rows if row["algorithm"] == algorithm]
        baseline = next(row for row in rows if row["is_baseline"])
        zero = next(
            row
            for row in rows
            if row["error_probability"] == 0 and not row["is_baseline"]
        )
        assert {k: v for k, v in baseline.items() if k != "is_baseline"} == {
            k: v for k, v in zero.items() if k != "is_baseline"
        }
        assert zero["sampled_faults_total"] == 0
        one = next(row for row in rows if row["error_probability"] == 1)
        assert one["sampled_faults_total"] == one["eligible_sites"] * cfg.trials
        assert one["mean_faults_per_trial"] == one["expected_faults_per_trial"]
    assert result.metadata["site_counts"]["kitaev"]["3B"] == 3


@pytest.mark.parametrize("mode", ["one_shot", "rescue", "ekera"])
def test_all_postprocessors_used_and_difference_is_standard_minus_kitaev(mode):
    result = run_probability_sweep(replace(config(), postprocess_mode=mode))
    for p in result.config.probabilities:
        rows = {
            row["algorithm"]: row
            for row in result.rows
            if not row["is_baseline"] and row["error_probability"] == p
        }
        assert rows["difference"]["success_probability"] == pytest.approx(
            rows["standard"]["success_probability"]
            - rows["kitaev"]["success_probability"]
        )
        assert rows["difference"]["successful_trials"] is None
        assert all(row["postprocess"] == mode for row in rows.values())


@pytest.mark.parametrize(
    "overrides",
    [
        {"probabilities": ()},
        {"probabilities": (float("nan"),)},
        {"probabilities": (1.01,)},
        {"probabilities": (-0.1,)},
        {"probabilities": (True,)},
        {"trials": 0},
        {"seed": -1},
        {"cases": ()},
        {"cases": (4,)},
        {"cases": (True,)},
        {"cases": (1,), "region": "3A"},
        {"region": "other"},
        {"pauli": "I"},
        {"algorithms": ("other",)},
        {"max_statevector_amplitudes": 4},
        {"N": 21, "a": 3},
        {"num_bits": 1, "region": "3B"},
    ],
)
def test_invalid_configurations_rejected(overrides):
    with pytest.raises(ValueError):
        replace(config(), **overrides)


def test_kitaev_only_allows_large_t_without_allocating_standard_control_register():
    cfg = replace(
        config(), num_bits=29, algorithms=("kitaev",), trials=2, probabilities=(0.01,)
    )
    result = run_probability_sweep(cfg)
    assert result.metadata["total_simulated_trials"] == 4
    assert result.metadata["site_counts"]["kitaev"]["total"] == 29 * 31


def test_parser_defaults_and_explicit_probability_grid():
    parser = build_argument_parser()
    cfg = config_from_args(parser.parse_args(["21", "--a", "11"]))
    assert cfg.num_bits == 11
    assert cfg.seed is None
    assert cfg.cases == (1, 2, 3)
    assert len(cfg.probabilities) == 11
    assert cfg.probabilities[0] == 0
    assert cfg.probabilities[-1] == 0.1
    cfg = config_from_args(
        parser.parse_args(
            [
                "21",
                "--a",
                "11",
                "--case",
                "3",
                "--pauli",
                "ALL",
                "--probabilities",
                "0.1",
                "0",
                "0.1",
            ]
        )
    )
    assert cfg.pauli == "all"
    assert cfg.cases == (3,)
    assert cfg.probabilities == (0, 0.1)


@pytest.mark.parametrize(
    "extra",
    [
        ["--max-p", "1.1"],
        ["--min-p", "0.2", "--max-p", "0.1"],
        ["--num-points", "0"],
        ["--num-points", "1"],
        ["--probabilities", "0.1", "--num-points", "2"],
    ],
)
def test_invalid_cli_grids_rejected(extra):
    args = build_argument_parser().parse_args(["21", "--a", "11", *extra])
    with pytest.raises(ValueError):
        config_from_args(args)


@pytest.mark.parametrize("algorithm", [[], ["--algorithm", "kitaev"]])
def test_cli_generates_plot_csv_metadata_and_reports_locations(tmp_path, algorithm):
    figure, data, metadata = (
        tmp_path / name for name in ("curve.png", "curve.csv", "curve.json")
    )
    command = [
        sys.executable,
        str(SCRIPT),
        "21",
        "--a",
        "11",
        "--bits",
        "5",
        "--pauli",
        "all",
        "--probabilities",
        "0",
        "0.03",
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
        *algorithm,
    ]
    completed = subprocess.run(
        command, cwd=tmp_path, check=True, capture_output=True, text=True
    )
    assert figure.read_bytes().startswith(b"\x89PNG")
    meta = json.loads(metadata.read_text())
    assert meta["ekera_config"]["frequency_search_bound"] == 0
    assert meta["ekera_config"]["smoothness_multiplier"] == 1
    assert meta["requested_seed"] == 9
    assert meta["site_counts"]["kitaev"] == {
        "1": 5,
        "2": 5,
        "3A": 15,
        "3B": 10,
        "total": 35,
    }
    assert "case 1=5, case 2=5, case 3A=15, case 3B=10" in completed.stdout
    assert "time_taken_seconds:" in completed.stdout
    with data.open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == (3 if not algorithm else 1) * 3
    assert all(row["trials"] == "10" for row in rows)
    assert set(meta["pauli_probabilities_given_fault"]) == set(PAULIS)


def test_output_collisions_rejected_before_simulation(tmp_path):
    output = tmp_path / "same.png"
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "15",
            "--a",
            "2",
            "--output",
            str(output),
            "--data-output",
            str(output),
        ],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 2
    assert "must be different" in completed.stderr
    assert "Progress" not in completed.stdout
    assert not output.exists()
