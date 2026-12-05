"""Uniform coprime-base trials shared across a coherent-error comparison."""

from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from shor_common.shor_utils import choose_random_a
from shor_standard.analytic_sampling import multiplicative_order

from .common import validate_instance
from .order_filters import (
    ORDER_FILTERS,
    eligible_base_count,
    sample_filtered_bases,
    validate_filtered_population,
    validate_order_filter,
)
from graphs.control_error.order_oracle import ExactOrderOracle


BASE_DATA_FIELDS = (
    "N",
    "a",
    "base_mode",
    "sampled_base_count",
    "base_metadata_file",
    "order_filter",
)


def add_base_arguments(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--a",
        type=int,
        default=None,
        help="Fixed coprime modular base (default: 2); omit in random-base mode",
    )
    parser.add_argument(
        "--base-mode",
        choices=("fixed", "random"),
        default="fixed",
        help="random draws a uniform coprime base per trial; --trials is the total per point",
    )
    parser.add_argument(
        "--order-filter",
        choices=ORDER_FILTERS,
        default="all",
        help="non-power-of-two restricts the multiplicative order r, not the numerical base a",
    )


def validate_base_selection(
    N: int, a: int | None, t: int, mode: str, order_filter="all"
) -> int | None:
    validate_order_filter(order_filter)
    if mode == "fixed":
        a = 2 if a is None else a
        validate_instance(N, a, t)
        validate_filtered_population(N, a, order_filter)
        return a
    if mode != "random":
        raise ValueError("base_mode must be fixed or random")
    if a is not None:
        raise ValueError("omit --a when using --base-mode random")
    if N < 4:
        raise ValueError("N must satisfy N >= 4")
    if t < 1:
        raise ValueError("num_phase_bits must be >= 1")
    if N in (4, 6):
        raise ValueError("N has no eligible coprime bases with 2 <= a <= N-2")
    validate_filtered_population(N, None, order_filter)
    return None


@dataclass(frozen=True)
class RandomBaseSchedule:
    N: int
    bases: np.ndarray
    true_orders: dict[int, int]
    seed_entropy: int
    requested_seed: int | None
    order_filter: str = "all"

    @classmethod
    def sample(cls, N: int, trials: int, seed: int | None = None, order_filter="all"):
        validate_base_selection(N, None, 1, "random", order_filter)
        if trials < 1:
            raise ValueError("trials must be >= 1")
        entropy = int(np.random.SeedSequence(seed).entropy)
        # Base draws never consume quantum measurement or angle-noise randomness.
        rng = np.random.default_rng(np.random.SeedSequence([entropy, 0xBA5E]))
        if order_filter == "all":
            bases = np.fromiter(
                (choose_random_a(N, rng) for _ in range(trials)),
                dtype=np.int64,
                count=trials,
            )
        else:
            oracle = ExactOrderOracle(N)
            bases = sample_filtered_bases(oracle, trials, rng)
        bases.flags.writeable = False
        orders = {
            int(a): (
                multiplicative_order(int(a), N)
                if order_filter == "all"
                else oracle.order(int(a))
            )
            for a in np.unique(bases)
        }
        return cls(N, bases, orders, entropy, seed, order_filter)

    def validate_run(self, N: int, trials: int) -> None:
        if self.N != N or len(self.bases) != trials:
            raise ValueError(
                "base schedule must match N and the requested number of trials"
            )

    def trial(self, index: int) -> tuple[int, int]:
        a = int(self.bases[index])
        return a, self.true_orders[a]

    def save_metadata(self, data_path: Path, **settings) -> Path:
        path = base_metadata_path(data_path)
        bases, counts = np.unique(self.bases, return_counts=True)
        metadata = {
            **settings,
            "N": self.N,
            "base_mode": "random",
            "order_filter": self.order_filter,
            "eligible_base_count": eligible_base_count(
                ExactOrderOracle(self.N), self.order_filter
            ),
            "requested_seed": self.requested_seed,
            "seed_entropy": self.seed_entropy,
            "trials_per_point_per_algorithm": len(self.bases),
            "sampled_base_count": len(self.true_orders),
            "base_sampling": (
                "independent uniform draws with replacement; 2 <= a <= N-2 and gcd(a,N)=1"
                + (
                    "; conditioned on non-power-of-two multiplicative order"
                    if self.order_filter == "non-power-of-two"
                    else ""
                )
            ),
            "base_sequence_policy": "same sequence for every algorithm and noise-grid point",
            "base_sequence": self.bases.tolist(),
            "base_records": [
                {
                    "a": int(a),
                    "true_order": self.true_orders[int(a)],
                    "trials_per_point": int(count),
                }
                for a, count in zip(bases, counts, strict=True)
            ],
            "success_criterion": "recovered order equals the true order of that trial's base",
            "uncertainty": "per-point Monte Carlo standard error includes random base selection; points share bases",
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        return path


def base_metadata_path(data_path: Path) -> Path:
    return data_path.with_name(f"{data_path.stem}_bases.json")


def base_selection_metadata(
    N: int,
    a: int | None,
    schedule: RandomBaseSchedule | None,
    data_path: Path,
    order_filter="all",
) -> dict:
    return {
        "N": N,
        "a": a if schedule is None else None,
        "base_mode": "fixed" if schedule is None else "random",
        "order_filter": order_filter if schedule is None else schedule.order_filter,
        "sampled_base_count": 1 if schedule is None else len(schedule.true_orders),
        "base_metadata_file": None
        if schedule is None
        else str(base_metadata_path(data_path)),
    }


def base_filename_token(a: int | None, schedule: RandomBaseSchedule | None) -> str:
    if schedule is None:
        return f"a{a}"
    return f"bases_random_trials{len(schedule.bases)}_seed{schedule.seed_entropy}"


def base_display_label(
    a: int | None, true_order: int | None = None, order_filter="all"
) -> str:
    if a is None:
        label = "random coprime bases"
    else:
        label = f"a={a}" + ("" if true_order is None else f", r={true_order}")
    return label + ("; non-power-of-two orders" if order_filter != "all" else "")
