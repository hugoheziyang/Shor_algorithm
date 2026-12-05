"""Fixed-count masks, adaptive propagation, averaging, uncertainty and CLI."""

from dataclasses import asdict, replace
from itertools import combinations
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from graphs.control_error.order_oracle import ExactOrderOracle
from graphs.measurement_error.fixed_error_count import (
    ErrorCountConfig,
    METRICS,
    average_within_work_bits,
    error_count_batch,
    run_error_count_sweep,
    sample_flip_ranks,
    sample_masked_paths,
)
from graphs.measurement_error.initial_slope import (
    MeasurementSlopeConfig,
    _classifier,
    sample_kitaev_paths,
)
from graphs.measurement_error.kitaev_eigenphase_sampling import (
    sample_kitaev_phase_bits_for_eigenphase,
)
from graphs.measurement_error.position_loss import run_position_loss
from shor_common.classical_post import EkeraPostprocessingConfig


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (
    ROOT
    / "graphs/measurement_error/plot_base_averaged_order_recovery_vs_error_count_or_work_bits.py"
)


def fixed_config(mode="ekera", cutoff=0.5):
    return MeasurementSlopeConfig(
        21,
        11,
        (6,),
        postprocess_mode=mode,
        order_filter="all",
        ekera_config=EkeraPostprocessingConfig(0, 1, cutoff_exponent=cutoff),
    )


def exact_reference(cfg):
    """Independent scalar recorded-branch enumeration for every fixed mask."""
    t, r = cfg.t_values[0], cfg.true_order
    labels = range(1 << t)
    bits = [[(y >> (t - i - 1)) & 1 for i in range(t)] for y in labels]
    success = np.array([_classifier(cfg, t)(y) for y in labels])
    clean = np.zeros(1 << t)
    for s in range(r):
        # Direct finite Fourier sum gives standard QPE, independently of the
        # conditional-probability sampler used by the implementation.
        for y in labels:
            amplitude = np.exp(
                2j * np.pi * np.arange(1 << t) * (s / r - y / (1 << t))
            ).mean()
            clean[y] += abs(amplitude) ** 2 / r
    all_masks = {}
    for mask_label in labels:
        mask = bits[mask_label]
        kit = np.zeros(1 << t)
        for s in range(r):
            for y, recorded in enumerate(bits):
                probability = 1 / r
                for j in range(1, t + 1):
                    feedback = sum(
                        recorded[position - 1] * 2.0 ** (j - position - 1)
                        for position in range(j + 1, t + 1)
                    )
                    p0 = (
                        math.cos(math.pi * ((pow(2, j - 1, r) * s % r) / r - feedback))
                        ** 2
                    )
                    probability *= (
                        p0 if (recorded[j - 1] ^ mask[j - 1]) == 0 else 1 - p0
                    )
                kit[y] += probability
        assert kit.sum() == pytest.approx(1)
        std = clean[np.array(list(labels)) ^ mask_label]
        all_masks[mask_label] = (float(std @ success), float(kit @ success))
    reference = {}
    for k in range(t + 1):
        values = [value for mask, value in all_masks.items() if mask.bit_count() == k]
        reference[k] = np.mean(values, axis=0)
    return reference, all_masks


def test_masks_have_exact_weight_and_uniform_subset_distribution():
    ranks = sample_flip_ranks(20000, 6, np.random.default_rng(123))
    np.testing.assert_array_equal(
        np.sort(ranks, axis=1), np.broadcast_to(np.arange(6), ranks.shape)
    )
    for k in (0, 1, 2, 6):
        np.testing.assert_array_equal((ranks < k).sum(axis=1), k)
    labels = (ranks < 2) @ (1 << np.arange(6))
    expected = {sum(1 << i for i in indices) for indices in combinations(range(6), 2)}
    unique, counts = np.unique(labels, return_counts=True)
    assert set(unique) == expected
    assert np.max(abs(counts - len(ranks) / 15)) < 5 * math.sqrt(
        len(ranks) * (1 / 15) * (14 / 15)
    )


def test_arbitrary_masks_match_scalar_sampler_and_single_flip_paths():
    rng = np.random.default_rng(87)
    size, t, r = 80, 9, 6
    numerators = rng.integers(r, size=size)
    uniforms = rng.random((size, t))
    masks = sample_flip_ranks(size, t, rng) < 3

    class UniformSequence:
        def __init__(self, row):
            self.values = iter(row[::-1])

        def random(self):
            return next(self.values)

    expected = [
        sample_kitaev_phase_bits_for_eigenphase(
            int(s), r, t, list(mask), UniformSequence(row)
        )
        for s, mask, row in zip(numerators, masks, uniforms, strict=True)
    ]
    np.testing.assert_array_equal(
        sample_masked_paths(numerators, r, uniforms, masks), expected
    )
    positions = rng.integers(1, t + 1, size=size)
    single = np.arange(1, t + 1)[None, :] == positions[:, None]
    np.testing.assert_array_equal(
        sample_masked_paths(numerators, r, uniforms, single),
        sample_kitaev_paths(numerators, r, t, positions, uniforms),
    )


@pytest.mark.parametrize(
    "mode,cutoff", [("one_shot", 0.5), ("ekera", 0.5), ("ekera", 0.8)]
)
def test_sampled_counts_match_independent_exact_enumeration(mode, cutoff):
    cfg = fixed_config(mode, cutoff)
    reference, masks = exact_reference(cfg)
    rng = np.random.default_rng(911)
    size, t = 22000, cfg.t_values[0]
    values = error_count_batch(
        rng.integers(cfg.true_order, size=size),
        cfg.true_order,
        rng.random((size, t)),
        sample_flip_ranks(size, t, rng),
        tuple(range(t + 1)),
        [_classifier(cfg, t)],
    )[:, :, 0]
    means = values.mean(axis=0)
    se = values.std(axis=0, ddof=1) / math.sqrt(size)
    for k in range(t + 1):
        std, kit = reference[k]
        clean = reference[0][0]
        expected = np.array([clean, std, kit, clean - std, clean - kit, std - kit])
        assert np.all(abs(means[k] - expected) <= 5 * se[k] + 1e-12)
    np.testing.assert_array_equal(values[:, 0, 1], values[:, 0, 2])
    np.testing.assert_array_equal(values[:, 0, 3:], 0)
    position = run_position_loss(cfg)
    assert reference[1][0] - reference[1][1] == pytest.approx(
        position.rows[0]["difference_initial_slope"] / t
    )
    # Binomially mixing fixed-k probabilities recovers iid flips, including
    # adaptive feedback, not a final XOR applied to a Kitaev clean sample.
    p = 0.17
    mixture = sum(
        math.comb(t, k) * p**k * (1 - p) ** (t - k) * reference[k] for k in range(t + 1)
    )
    independent = sum(
        p ** mask.bit_count() * (1 - p) ** (t - mask.bit_count()) * np.array(value)
        for mask, value in masks.items()
    )
    np.testing.assert_allclose(mixture, independent, atol=1e-13)


def test_base_and_number_averages_reproducibility_and_stratified_variance():
    cfg = ErrorCountConfig(
        (21, 33, 35),
        (0, 1, 3),
        trials=10000,
        seed=98,
        postprocess_modes=("one_shot", "ekera"),
        ekera_config=EkeraPostprocessingConfig(0, 1),
    )
    random = run_error_count_sweep(cfg)
    repeat = run_error_count_sweep(cfg)
    assert random["number_rows"] == repeat["number_rows"]
    full = run_error_count_sweep(replace(cfg, base_mode="all", trials=800))
    for sampled, all_bases in zip(
        random["number_rows"], full["number_rows"], strict=True
    ):
        for metric in METRICS:
            combined = math.hypot(
                sampled[metric + "_standard_error"],
                all_bases[metric + "_standard_error"],
            )
            assert abs(sampled[metric] - all_bases[metric]) <= 5 * combined + 1e-12
        assert sampled["paired_trials"] == cfg.trials
        assert (
            all_bases["paired_trials"]
            == 800 * ExactOrderOracle(all_bases["N"]).eligible_base_count
        )
    L6 = next(
        row
        for row in random["rows"]
        if row["L"] == 6 and row["error_count"] == 1 and row["postprocess"] == "ekera"
    )
    members = [
        row
        for row in random["number_rows"]
        if row["L"] == 6 and row["error_count"] == 1 and row["postprocess"] == "ekera"
    ]
    assert L6["number_count"] == 2
    assert L6["difference"] == pytest.approx(
        sum(row["difference"] for row in members) / 2
    )
    assert L6["difference_standard_error"] == pytest.approx(
        math.hypot(*[row["difference_standard_error"] for row in members]) / 2
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"numbers": (17,)},
        {"numbers": (27,)},
        {"numbers": (22,)},
        {"error_counts": (100,)},
        {"error_counts": (-1,)},
        {"error_counts": (True,)},
        {"trials": 1},
        {"base_mode": "other"},
        {"postprocess_modes": ("bad",)},
        {"bits": 0},
        {"numbers": (51,), "order_filter": "non-power-of-two"},
        {
            "ekera_config": EkeraPostprocessingConfig(0, 1, 1),
            "postprocess_modes": ("ekera",),
        },
    ],
)
def test_preflight_rejects_invalid_inputs(kwargs):
    with pytest.raises((ValueError, TypeError)):
        ErrorCountConfig(**({"numbers": (21,), "error_counts": (0, 1)} | kwargs))


def test_equal_N_weight_not_pooled_trial_weight():
    rows = []
    for N, value, trials in ((33, 0.2, 50), (35, 0.8, 500)):
        row = {
            "N": N,
            "L": 6,
            "error_count": 1,
            "postprocess": "ekera",
            "num_phase_bits": 13,
            "error_fraction": 1 / 13,
            "paired_trials": trials,
        }
        for metric in METRICS:
            row[metric] = value
            row[metric + "_standard_error"] = 0.01
        rows.append(row)
    group = average_within_work_bits(rows)[0]
    assert group["difference"] == pytest.approx(0.5)


def test_cli_writes_both_views_and_replots_without_sampling(tmp_path):
    prefix = tmp_path / "fixed_count"
    run = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--numbers",
            "21",
            "33",
            "35",
            "--error-counts",
            "0",
            "1",
            "2",
            "--trials",
            "100",
            "--seed",
            "4",
            "--postprocess",
            "one_shot",
            "ekera",
            "--ekera-frequency-bound",
            "0",
            "--ekera-smoothness-multiplier",
            "1",
            "--show-individual-n",
            "--difference-y-min",
            "-0.1",
            "--difference-y-max",
            "0.2",
            "--output-prefix",
            str(prefix),
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert run.returncode == 0, run.stderr
    for mode in ("one_shot", "ekera"):
        for axis in ("errors", "L"):
            assert (
                Path(str(prefix) + f"_{mode}_vs_{axis}_loss.png").stat().st_size > 1000
            )
    data = Path(str(prefix) + ".json")
    payload = json.loads(data.read_text())
    assert len(payload["number_rows"]) == 18
    assert len(payload["rows"]) == 12
    assert all(
        row["difference"] == 0 and row["difference_standard_error"] == 0
        for row in payload["rows"]
        if row["error_count"] == 0
    )
    original = data.read_bytes()
    replot_prefix = tmp_path / "replot"
    replot = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--load-data",
            str(data),
            "--x-axis",
            "L",
            "--error-counts",
            "1",
            "--quantity",
            "success",
            "--postprocess",
            "ekera",
            "--show-individual-n",
            "--output-prefix",
            str(replot_prefix),
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert replot.returncode == 0, replot.stderr
    assert "Sampling" not in replot.stdout
    assert data.read_bytes() == original
    assert not Path(str(replot_prefix) + ".json").exists()
    assert Path(str(replot_prefix) + "_ekera_vs_L_success.png").exists()
    assert not Path(str(replot_prefix) + "_one_shot_vs_L_success.png").exists()
    changed_settings = subprocess.run(
        [sys.executable, str(SCRIPT), "--load-data", str(data), "--trials", "10"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert changed_settings.returncode == 2
    assert "reuses stored simulation settings" in changed_settings.stderr


@pytest.mark.parametrize("bits", [None, 8])
def test_scaling_view_preserves_sampling_and_uses_actual_precision(tmp_path, bits):
    result = run_error_count_sweep(
        ErrorCountConfig(
            (21, 33, 35),
            (0, 1, 2),
            trials=200,
            seed=12,
            bits=bits,
            postprocess_modes=("ekera",),
            ekera_config=EkeraPostprocessingConfig(0, 1),
        )
    )
    source = tmp_path / "source.json"
    source.write_text(json.dumps(result))
    original = source.read_bytes()
    prefix = tmp_path / "scaling"
    run = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--load-data",
            str(source),
            "--x-axis",
            "L",
            "--quantity",
            "scaling",
            "--show-individual-n",
            "--scaled-gap-y-min",
            "-3",
            "--scaled-gap-y-max",
            "3",
            "--normalized-gap-y-min",
            "-1",
            "--normalized-gap-y-max",
            "1",
            "--output-prefix",
            str(prefix),
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert run.returncode == 0, run.stderr
    assert "Sampling" not in run.stdout
    assert "Total elapsed:" in run.stdout
    assert source.read_bytes() == original
    assert not Path(str(prefix) + ".json").exists()
    assert Path(str(prefix) + "_ekera_vs_L_scaling.png").stat().st_size > 1000
    for suffix, original_rows in (
        ("", result["rows"]),
        ("_by_number", result["number_rows"]),
    ):
        with Path(str(prefix) + f"_ekera_vs_L_scaling{suffix}.csv").open() as stream:
            exported = list(csv.DictReader(stream))
        assert len(exported) == len(original_rows)
        for row, expected in zip(exported, original_rows, strict=True):
            t, L = expected["num_phase_bits"], expected["L"]
            assert int(row["num_phase_bits"]) == t
            if bits is not None:
                assert t == bits and t != 2 * L + 1
            assert float(row["rescaled_gap"]) / t == pytest.approx(
                expected["difference"]
            )
            assert float(row["rescaled_gap_standard_error"]) / t == pytest.approx(
                expected["difference_standard_error"]
            )
            assert float(row["rescaled_gap_over_L"]) * L == pytest.approx(
                float(row["rescaled_gap"])
            )
            assert float(
                row["rescaled_gap_over_L_standard_error"]
            ) * L == pytest.approx(float(row["rescaled_gap_standard_error"]))
            assert float(row["rescaled_gap_ci95_low"]) == pytest.approx(
                t * expected["difference_ci95_low"]
            )
            assert float(row["rescaled_gap_ci95_high"]) == pytest.approx(
                t * expected["difference_ci95_high"]
            )
    invalid = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--load-data",
            str(source),
            "--x-axis",
            "errors",
            "--quantity",
            "scaling",
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert invalid.returncode == 2
    assert "scaling requires --x-axis L" in invalid.stderr


@pytest.fixture
def signed_gap_data(tmp_path):
    """Controlled sign changes and a positive N mean containing a negative N."""
    numbers = {6: (33, 35), 8: (133, 143), 10: (517, 527), 12: (2059, 2183)}
    config = ErrorCountConfig(
        tuple(N for pair in numbers.values() for N in pair),
        (1, 2, 3),
        trials=1000,
        postprocess_modes=("ekera",),
        ekera_config=EkeraPostprocessingConfig(0, 1),
    )
    number_rows = []
    for L, pair in numbers.items():
        for k in (1, 2, 3):
            mean = (
                {6: 0.1, 8: 0.08, 10: 0.06, 12: 0.04}[L]
                if k == 1
                else {6: -0.03, 8: 0.02, 10: -0.005, 12: 0.004}[L]
                if k == 2
                else 0
            )
            offset = 0.014 if (L, k) == (12, 2) else 0.001 if k != 3 else 0
            group_se = 0.005 if (L, k) == (12, 2) else 0.001
            for N, sign in zip(pair, (-1, 1), strict=True):
                gap = mean + sign * offset
                row = {
                    "N": N,
                    "L": L,
                    "num_phase_bits": 2 * L + 1,
                    "error_count": k,
                    "error_fraction": k / (2 * L + 1),
                    "postprocess": "ekera",
                }
                values = (
                    0.8,
                    0.4 + gap / 2,
                    0.4 - gap / 2,
                    0.4 - gap / 2,
                    0.4 + gap / 2,
                    gap,
                )
                for metric, value in zip(METRICS, values, strict=True):
                    error = math.sqrt(2) * group_se if metric == "difference" else 0.01
                    row[metric] = value
                    row[metric + "_standard_error"] = error
                    row[metric + "_ci95_low"] = value - 1.96 * error
                    row[metric + "_ci95_high"] = value + 1.96 * error
                number_rows.append(row)
    result = {
        "schema_version": 1,
        "config": asdict(config),
        "metadata": {},
        "number_rows": number_rows,
        "rows": average_within_work_bits(number_rows),
    }
    source = tmp_path / "signed_gap.json"
    source.write_text(json.dumps(result))
    return result, source


def test_log_log_filters_after_averaging_and_preserves_signed_data(
    signed_gap_data, tmp_path
):
    _, source = signed_gap_data
    original = source.read_bytes()
    prefix = tmp_path / "loggap"
    run = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--load-data",
            str(source),
            "--x-axis",
            "L",
            "--quantity",
            "gap",
            "--log-log",
            "--min-L",
            "8",
            "--error-counts",
            "1",
            "2",
            "3",
            "--show-individual-n",
            "--output-prefix",
            str(prefix),
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert run.returncode == 0, run.stderr
    assert "Sampling" not in run.stdout
    assert "k=2: omitted 1 nonpositive mean gap point(s) at L=10" in run.stdout
    assert "k=3: omitted 3 nonpositive mean gap point(s)" in run.stdout
    assert "1 positive mean point(s) have a 95% interval reaching zero" in run.stdout
    assert source.read_bytes() == original
    assert Path(str(prefix) + "_ekera_vs_L_gap_loglog.png").stat().st_size > 1000
    with Path(str(prefix) + "_ekera_vs_L_gap_loglog.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 9
    assert {int(row["L"]) for row in rows} == {8, 10, 12}
    assert sum(row["plot_included"] == "True" for row in rows) == 5
    negative = next(
        row for row in rows if row["L"] == "10" and row["error_count"] == "2"
    )
    assert float(negative["difference"]) == pytest.approx(-0.005)
    assert negative["plot_included"] == "False"
    averaged = next(
        row for row in rows if row["L"] == "12" and row["error_count"] == "2"
    )
    assert float(averaged["difference"]) == pytest.approx(0.004)
    assert averaged["lower_ci_nonpositive"] == "True"
    with Path(str(prefix) + "_ekera_vs_L_gap_loglog_by_number.csv").open() as stream:
        individual = list(csv.DictReader(stream))
    members = [
        row for row in individual if row["L"] == "12" and row["error_count"] == "2"
    ]
    assert sorted(float(row["difference"]) for row in members) == pytest.approx(
        [-0.01, 0.018]
    )
    assert sum(float(row["difference"]) for row in members) / 2 == pytest.approx(
        float(averaged["difference"])
    )


def test_log_log_plot_breaks_sign_changes_and_keeps_log_bounds(
    signed_gap_data, tmp_path, monkeypatch
):
    from graphs.measurement_error.plot_base_averaged_order_recovery_vs_error_count_or_work_bits import (
        build_argument_parser,
        plot_result,
    )
    from matplotlib.figure import Figure

    result, _ = signed_gap_data
    args = build_argument_parser().parse_args(
        [
            "--x-axis",
            "L",
            "--quantity",
            "gap",
            "--log-log",
            "--min-L",
            "8",
        ]
    )
    captured = []
    save = Figure.savefig

    def capture(figure, *args, **kwargs):
        captured.append(figure)
        return save(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    plot_result(result, args, "L", "ekera", tmp_path / "check.png")
    axis = captured[0].axes[0]
    assert axis.get_xscale() == axis.get_yscale() == "log"
    curves = {
        line.get_label(): line
        for line in axis.lines
        if line.get_label().startswith("k = ")
    }
    assert set(curves) == {"k = 1", "k = 2"}
    np.testing.assert_array_equal(curves["k = 2"].get_xdata(), [8, 10, 12])
    np.testing.assert_allclose(
        curves["k = 2"].get_ydata(), [0.02, np.nan, 0.004], equal_nan=True
    )
    low, high = axis.get_xlim()
    assert 7 < low < 8 < 12 < high < 14


@pytest.mark.parametrize(
    "options,expected",
    [
        (["--min-L", "0"], "--min-L must be"),
        (["--quantity", "loss"], "--log-log requires --quantity gap"),
        (["--difference-y-min", "0"], "strictly positive"),
        (["--error-counts", "3"], "no positive gaps remain"),
    ],
)
def test_invalid_log_selections_are_explicit(
    signed_gap_data, tmp_path, options, expected
):
    _, source = signed_gap_data
    run = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--load-data",
            str(source),
            "--x-axis",
            "L",
            "--quantity",
            "gap",
            "--log-log",
            "--output-prefix",
            str(tmp_path / "invalid"),
            *options,
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert run.returncode == 2
    assert expected in run.stderr


def test_minimum_L_filters_numbers_before_new_simulations(tmp_path):
    prefix = tmp_path / "fresh_cutoff"
    run = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--numbers",
            "33",
            "35",
            "133",
            "143",
            "--work-bits",
            "6",
            "8",
            "--min-L",
            "8",
            "--x-axis",
            "L",
            "--quantity",
            "gap",
            "--error-counts",
            "1",
            "--trials",
            "20",
            "--seed",
            "1",
            "--output-prefix",
            str(prefix),
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert run.returncode == 0, run.stderr
    assert "Sampling 2 N values" in run.stdout
    data = json.loads(Path(str(prefix) + ".json").read_text())
    assert data["config"]["numbers"] == [133, 143]
    assert {row["L"] for row in data["rows"]} == {8}
    assert Path(str(prefix) + "_one_shot_vs_L_gap.png").exists()
