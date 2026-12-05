"""Copy the plotted columns from the selected repository sweeps into source_data."""

import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from graphs.control_error.cli import save_csv  # noqa: E402
from graphs.control_error.common import sampled_estimate  # noqa: E402
from graphs.control_error.order_oracle import ExactOrderOracle  # noqa: E402
from graphs.measurement_error.plot_mean_log_order_vs_work_bits import (  # noqa: E402
    number_statistics,
)


DATA = Path(__file__).resolve().parent / "source_data"
READOUT = ROOT / "graphs/measurement_error/data"
CONTROL = ROOT / "graphs/control_error/data"
ROTATION = ROOT / "graphs/coherent_error/data"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def stage_readout():
    modulus = 55
    order_sizes = number_statistics(
        ExactOrderOracle(modulus),
        base_mode="all",
        order_filter="non-power-of-two",
        m_definition="ceil",
    )
    probabilities, cumulative = [], []
    for t in (13, 30):
        for mode, token in (("one_shot", "one_shot"), ("ekera", "ekera_B0_c1")):
            name = (
                f"position_loss_measurement_bitflip_N{modulus}_bases_random_orders_non_power_of_two_t{t}"
                f"_monte_carlo_{token}_trials100000_seedrandom_batch1024_modelv3"
            )
            for row in read_csv(READOUT / f"{name}_sites.csv"):
                common = dict(t=t, j=row["bit_position"], postprocess=mode)
                probability = row["single_flip_success_probability"]
                trials = int(row["sampled_trials"])
                estimate = sampled_estimate(round(float(probability) * trials), trials)
                probabilities.append(
                    dict(
                        **common,
                        algorithm=row["algorithm"],
                        L=order_sizes["L"],
                        m=order_sizes["mean_m"],
                        clean=row["clean_success_probability"],
                        value=probability,
                        low=estimate.ci95_low,
                        high=estimate.ci95_high,
                        trials=trials,
                    )
                )
                # Each algorithm's row carries the same paired cumulative difference.
                if row["algorithm"] == "standard":
                    cumulative.append(
                        dict(
                            **common,
                            L=order_sizes["L"],
                            m=order_sizes["mean_m"],
                            value=row["cumulative_difference"],
                            low=row["cumulative_difference_ci95_low"],
                            high=row["cumulative_difference_ci95_high"],
                        )
                    )
    save_csv(DATA / "readout_positions.csv", probabilities)
    save_csv(DATA / "readout_cumulative.csv", cumulative)


def stage_control_phase():
    N, t, p = 55, 13, 0.01
    panels = ((16, "Z"), (16, "X"), (6, "X"))
    algorithms = ("standard", "kitaev")
    seeds = {
        16: 228438077655057170419034991389417285152,
        6: 89017940669619555482152882176267007637,
    }
    Q = 2**t
    source = {}
    for a, seed in seeds.items():
        name = (
            f"phase_estimation_distribution_N{N}_a{a}_t{t}_X_Z_cases123_all_p0p01-0p05_bins{Q}"
            f"_trials100000_refauto_seed{seed}_windowm0p05-0p95.csv"
        )
        source[a] = read_csv(CONTROL / name)
    groups = [
        sorted(
            (
                row
                for row in source[a]
                if row["pauli"] == pauli and float(row["error_probability"]) == p
            ),
            key=lambda row: int(row["bin_index"]),
        )
        for a, pauli in panels
    ]
    bins = list(range(Q))
    if any([int(row["bin_index"]) for row in group] != bins for group in groups):
        raise ValueError("Each control phase panel requires a complete outcome grid")
    counts = np.array(
        [
            [
                [int(row[f"{algorithm}_count"]) for row in group]
                for algorithm in algorithms
            ]
            for group in groups
        ]
    )
    (trials,) = {int(row["trials_per_algorithm"]) for group in groups for row in group}
    if not np.all(counts.sum(axis=-1) == trials):
        raise ValueError("Control phase counts do not sum to the recorded trial count")
    ideal = np.array(
        [[float(row["noiseless_probability"]) for row in group] for group in groups]
    )
    if not np.allclose(ideal.sum(axis=-1), 1):
        raise ValueError(
            "Control phase references must each have unit probability mass"
        )
    intervals = {
        bound: np.array(
            [
                [
                    [float(row[f"{algorithm}_ci95_{bound}"]) for row in group]
                    for algorithm in algorithms
                ]
                for group in groups
            ]
        )
        for bound in ("low", "high")
    }
    with TemporaryDirectory(dir=DATA) as directory:
        temporary = Path(directory) / "control_phase.npz"
        np.savez_compressed(
            temporary,
            N=N,
            t=t,
            p=p,
            bases=[a for a, _ in panels],
            orders=[int(group[0]["true_order"]) for group in groups],
            paulis=[pauli for _, pauli in panels],
            algorithms=algorithms,
            counts=counts,
            trials=trials,
            ideal=ideal,
            **intervals,
        )
        temporary.replace(DATA / temporary.name)


def stage_rotation_scaling():
    name = (
        "rotation_initial_slopes_n55_trials100000_seed117647528404715307606564503496249193249_95d8275cd7"
        "_per-gate_orders_non_power_of_two_mean_loss_ratio_ref0.5_ekera_B0_c1_mauto_cut0.5_individual_n.csv"
    )
    series = (
        ("cost", "standard", "standard"),
        ("cost", "kitaev", "kitaev"),
        ("ratio", "rotation", "ratio"),
        ("normalized", "rotation", "mean_loss_ratio"),
    )
    rows = []
    for row in read_csv(ROTATION / name):
        common = dict(
            L=int(float(row["L"])),
            t=row["t"],
            number_count=row["number_count"],
            order_filter=row["order_filter"],
            trials_per_N=100_000,
        )
        for quantity, label, prefix in series:
            rows.append(
                dict(
                    **common,
                    quantity=quantity,
                    series=label,
                    value=row[f"{prefix}_value"],
                    low=row[f"{prefix}_ci95_low"],
                    high=row[f"{prefix}_ci95_high"],
                )
            )
    save_csv(DATA / "rotation_scaling.csv", rows)


if __name__ == "__main__":
    stage_readout()
    stage_control_phase()
    stage_rotation_scaling()
