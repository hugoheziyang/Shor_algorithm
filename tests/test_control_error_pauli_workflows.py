"""Z physics, Pauli-specific normalizations, combined plots, and X compatibility."""

from collections import Counter
import csv
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from graphs.control_error.average_loss_ratio import run_average_loss_ratio_sweep
from graphs.control_error.average_loss_sampling import AverageLossSamplingConfig
from graphs.control_error.common import RecoveryEvaluator, SweepConfig
from graphs.control_error.compiled_kitaev import compiled_kitaev_round_state
from graphs.control_error.number_sweep import NumberSweepConfig, run_number_sweep
from graphs.control_error.pauli_series import run_pauli_series, split_pauli_results
from graphs.control_error.pauli_sites import candidate_count, candidate_specs
from graphs.control_error.probability_sweep import (
    ProbabilitySweepConfig,
    native_error_sites,
    run_probability_sweep,
    standard_eigenphase_probabilities,
)
from graphs.control_error.single_x_sampling import single_pauli_paths
from graphs.control_error.slope_sweep import SlopeSweepConfig, run_slope_sweep
from shor_common.classical_post import EkeraPostprocessingConfig
from shor_common.control_errors import ControlError


ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "graphs/control_error"
EKERA = EkeraPostprocessingConfig(0, 1)


def outcomes(t):
    return np.array([[(y >> (t - k - 1)) & 1 for k in range(t)] for y in range(2**t)])


@pytest.mark.parametrize("t", [1, 3, 5])
@pytest.mark.parametrize("order", [1, 3, 6])
def test_every_original_z_site_matches_complete_coherent_distribution(t, order):
    bits = outcomes(t)
    faults = [None] + [
        ControlError(case, k, "Z") for case in (1, 2) for k in range(1, t + 1)
    ]
    faults += [
        ControlError(3, k, "Z", slot)
        for k in range(1, t + 1)
        for slot in range(1, t + 1)
    ]
    for s in range(order):
        for fault in faults:
            case, wire, slot = (
                (0, 0, 0) if fault is None else (fault.case, fault.k, fault.l or 0)
            )
            actual_bits, mass = single_pauli_paths(
                np.full(2**t, s),
                order,
                t,
                np.full(2**t, case),
                np.full(2**t, wire),
                np.full(2**t, slot),
                outcomes=bits,
                pauli="Z",
            )
            expected = standard_eigenphase_probabilities(
                s, order, t, () if fault is None else (fault,)
            )
            np.testing.assert_array_equal(actual_bits, bits)
            np.testing.assert_allclose(mass, expected, atol=2e-14)


def test_compiled_z_candidate_deferral_matches_full_work_register():
    t, order = 4, 6
    evaluator = RecoveryEvaluator(SweepConfig(21, 11, t, 3))
    point = ProbabilitySweepConfig(21, 11, t, (0,), pauli="Z", kitaev_model="compiled")
    sites = native_error_sites(point, "kitaev")
    original, coherent = candidate_specs(t, "compiled", "Z")
    assert len(sites) == len(original) == 3 * t - 1
    for site, spec in zip(sites, coherent, strict=True):
        fault = replace(site, pauli="Z")
        expected = np.zeros(2**t)
        bits = [None] * t

        def visit(j, work, label):
            if j == 0:
                expected[label] = np.vdot(work, work).real
                return
            state = compiled_kitaev_round_state(
                work, evaluator.power_factory(2 ** (j - 1)), j, t, bits, (fault,)
            )
            for bit in (0, 1):
                bits[j - 1] = bit
                visit(j - 1, state[bit], label | (bit << (t - j)))
            bits[j - 1] = None

        visit(t, evaluator.work, 0)
        distributions = []
        for s in range(order):
            _, mass = single_pauli_paths(
                np.full(2**t, s),
                order,
                t,
                *[np.full(2**t, value) for value in spec],
                outcomes=outcomes(t),
                pauli="Z",
            )
            distributions.append(mass)
        np.testing.assert_allclose(np.mean(distributions, axis=0), expected, atol=2e-14)


@pytest.mark.parametrize("t", [1, 2, 11, 30])
def test_z_catalogues_count_every_pre_h_opportunity_and_no_post_h_sites(t):
    for model in ("standard", "expanded", "compiled"):
        original, coherent = candidate_specs(t, model, "Z")
        assert len(original) == candidate_count(t, model, "Z")
        assert len(set(map(tuple, original))) == len(original)
        np.testing.assert_array_equal(original, coherent)
        assert all(case != 3 or slot <= t - k + 1 for case, k, slot in original)
        rounds = Counter(
            int(t + 1 - k if case in (1, 2) else k) for case, k, slot in original
        )
        assert rounds == {
            j: (3 if j < t else 2) if model == "compiled" else t - j + 3
            for j in range(1, t + 1)
        }


@pytest.mark.parametrize("all_bases", [False, True])
def test_fixed_n_z_sampling_matches_exact_mean_losses_and_q(all_bases):
    cfg = AverageLossSamplingConfig(
        21,
        None if all_bases else 11,
        (6,),
        base_mode="all" if all_bases else "fixed",
        pauli="Z",
        trials=30_000,
        seed=431,
        postprocess_mode="ekera",
        ekera_config=EKERA,
    )
    actual = run_average_loss_ratio_sweep(cfg)
    exact = run_average_loss_ratio_sweep(
        SlopeSweepConfig(
            21,
            cfg.a,
            (6,),
            base_mode=cfg.base_mode,
            kitaev_models=("compiled",),
            pauli="Z",
            postprocess_mode="ekera",
            ekera_config=EKERA,
        )
    )
    row, truth = actual.rows[0], exact.rows[0]
    assert row["standard_candidate_sites"] == 33
    assert row["kitaev_candidate_sites"] == 17
    for algorithm in ("standard", "kitaev"):
        assert (
            abs(
                row[f"{algorithm}_mean_loss_per_site"]
                - truth[f"{algorithm}_mean_loss_per_site"]
            )
            <= 5 * row[f"{algorithm}_mean_loss_standard_error"]
        )
    assert abs(row["q"] - truth["q"]) <= 5 * row["q_standard_error"]
    assert row["slope_ratio"] == pytest.approx((33 / 17) * row["q"])
    sites = [r for r in actual.site_rows if r["algorithm"] == "kitaev"]
    assert {r["gap"] for r in sites} == {"before_cu", "before_feedback", "before_h"}
    assert {r["region"] for r in sites} == {"1", "2", "3A"}


def test_random_base_z_sampling_matches_exact_and_counts_trials_per_pauli():
    cfg = NumberSweepConfig(
        (21,),
        pauli="Z",
        trials=30_000,
        seed=655,
        postprocess_mode="ekera",
        ekera_config=EKERA,
    )
    actual = run_number_sweep(cfg)
    exact = run_slope_sweep(
        SlopeSweepConfig(
            21,
            None,
            (11,),
            base_mode="all",
            pauli="Z",
            kitaev_models=cfg.kitaev_models,
            postprocess_mode="ekera",
            ekera_config=EKERA,
        )
    )
    for row, reference in zip(actual.rows, exact.rows, strict=True):
        for algorithm in ("standard", "kitaev"):
            truth = (
                reference[f"{algorithm}_loss_rate"]
                / reference[f"{algorithm}_candidate_sites"]
            )
            assert (
                abs(row[f"{algorithm}_mean_loss_per_site"] - truth)
                <= 5 * row[f"{algorithm}_mean_loss_standard_error"]
            )
        truth_q = reference["slope_ratio"] / reference["counting_reference_ratio"]
        assert abs(row["q"] - truth_q) <= 5 * row["q_standard_error"]
        assert row["site_count_ratio"] == pytest.approx(
            1 if row["kitaev_model"] == "expanded" else 88 / 32
        )
        if row["kitaev_model"] == "expanded":
            assert truth_q == pytest.approx(1)
    assert sum(r["sampled_trials"] for r in actual.base_rows) == cfg.trials
    for model in ("", *cfg.kitaev_models):
        assert (
            sum(
                r["sampled_trials"]
                for r in actual.site_rows
                if r["kitaev_model"] == model
            )
            == cfg.trials
        )


@pytest.mark.parametrize("kind", ["probability", "slope", "q_exact", "q_mc", "numbers"])
def test_combined_series_preserves_standalone_seeded_x_results(kind, monkeypatch):
    if kind == "probability":
        cfg = ProbabilitySweepConfig(21, 11, 4, (0, 0.1), trials=80, seed=33)
        runner = run_probability_sweep
    elif kind in ("slope", "q_exact"):
        cfg = SlopeSweepConfig(21, 11, (4, 6), kitaev_models=("compiled",))
        runner = run_slope_sweep if kind == "slope" else run_average_loss_ratio_sweep

        def forbidden(*args, **kwargs):
            raise AssertionError("Exact combined sweeps must not sample")

        monkeypatch.setattr(np.random, "SeedSequence", forbidden)
    elif kind == "q_mc":
        cfg = AverageLossSamplingConfig(21, 11, (6,), trials=300, seed=33)
        runner = run_average_loss_ratio_sweep
    else:
        cfg = NumberSweepConfig((21,), trials=300, seed=33)
        runner = run_number_sweep
    original = runner(cfg)
    scalar = run_pauli_series(cfg, ["X"], runner)
    combined = run_pauli_series(cfg, ["X", "Z"], runner)
    x, z = split_pauli_results(combined)
    assert original.rows == scalar.rows == x.rows
    assert z.config.pauli == "Z" and {r["pauli"] for r in z.rows} == {"Z"}
    assert combined.metadata["paulis"] == ["X", "Z"]
    for counter in (
        "sampled_quantum_paths",
        "total_simulated_trials",
        "classified_outcomes",
        "evaluated_conditional_statevectors",
    ):
        if counter in combined.metadata:
            assert (
                combined.metadata[counter] == x.metadata[counter] + z.metadata[counter]
            )
    json.dumps(combined.metadata, allow_nan=False)


@pytest.mark.parametrize("kind", ["probability", "slope", "q_exact", "q_mc", "numbers"])
@pytest.mark.parametrize("paulis", [("X", "Z"), ("Z",)])
def test_cli_exports_requested_paulis_and_one_plot(tmp_path, kind, paulis):
    scripts = {
        "probability": "plot_order_recovery_vs_error_probability.py",
        "slope": "plot_initial_slope_vs_control_qubits.py",
        "q_exact": "plot_average_loss_ratio_vs_control_qubits.py",
        "q_mc": "plot_average_loss_ratio_vs_control_qubits.py",
        "numbers": "plot_average_loss_ratio_vs_number.py",
    }
    if kind == "numbers":
        numbers = tmp_path / "numbers.json"
        numbers.write_text(json.dumps({"numbers": [21, 55]}))
        args = ["--numbers-file", str(numbers), "--trials", "500", "--seed", "8"]
    else:
        args = ["21", "--a", "11"]
        if kind == "probability":
            args += [
                "--bits",
                "4",
                "--probabilities",
                "0",
                ".1",
                "--trials",
                "40",
                "--seed",
                "8",
                "--kitaev-model",
                "compiled",
            ]
        else:
            args += ["--bits-values", "4", "6"]
            if kind == "slope":
                args += ["--kitaev-model", "expanded", "compiled"]
            elif kind == "q_mc":
                args += ["--method", "monte-carlo", "--trials", "500", "--seed", "8"]
    figure, data = tmp_path / "figure.png", tmp_path / "data.csv"
    command = [
        sys.executable,
        str(DIRECTORY / scripts[kind]),
        *args,
        "--pauli",
        *paulis,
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
    done = subprocess.run(
        command, cwd=tmp_path, text=True, capture_output=True, check=True
    )
    assert figure.read_bytes().startswith(b"\x89PNG")
    with data.open() as handle:
        rows = list(csv.DictReader(handle))
    assert {r["pauli"] for r in rows} == set(paulis)
    meta = json.loads(data.with_suffix(".json").read_text())
    if len(paulis) > 1:
        assert meta["paulis"] == list(paulis)
        assert meta["pauli_results"]["Z"]["pauli"] == "Z"
    else:
        assert meta["pauli"] == "Z"
    assert "time_taken_seconds:" in done.stdout
    if kind == "numbers":
        with data.with_name("data_bases.csv").open() as handle:
            bases = list(csv.DictReader(handle))
        assert sum(int(r["sampled_trials"]) for r in bases) == 2 * len(paulis) * 500


def test_z_large_t_uses_no_statevector(monkeypatch):
    import graphs.control_error.slope_sweep as slopes

    def forbidden(*args, **kwargs):
        raise AssertionError("Sequential Z must not allocate a full statevector")

    monkeypatch.setattr(slopes, "standard_eigenphase_probabilities", forbidden)
    result = run_average_loss_ratio_sweep(
        AverageLossSamplingConfig(21, 11, (25, 80), pauli="Z", trials=200, seed=7)
    )
    assert [r["kitaev_candidate_sites"] for r in result.rows] == [74, 239]


def test_single_x_and_default_cli_names_stay_the_same():
    from graphs.control_error import probability_cli, slope_cli
    from graphs.control_error import plot_average_loss_ratio_vs_control_qubits as fixed
    from graphs.control_error import plot_average_loss_ratio_vs_number as numbers

    for module in (probability_cli, slope_cli, fixed, numbers):
        parser = module.build_argument_parser()
        prefix = [] if module is numbers else ["21", "--a", "11"]
        default, explicit = (
            parser.parse_args(prefix + extra) for extra in ([], ["--pauli", "X"])
        )
        assert module.config_from_args(default) == module.config_from_args(explicit)
        extra = [123] if module is probability_cli else []
        assert module.output_paths(
            default, module.config_from_args(default), *extra
        ) == module.output_paths(explicit, module.config_from_args(explicit), *extra)
