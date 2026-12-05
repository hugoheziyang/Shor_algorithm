"""Average a designated cumulative readout-loss difference over bases and N."""

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time

import numpy as np

from graphs.control_error.order_oracle import ExactOrderOracle
from shor_common.classical_post import (
    EkeraPostprocessingConfig,
    validate_ekera_postprocessing_config,
)
from shor_common.shor_utils import validate_postprocess_mode

from .initial_slope import (
    DEFAULT_MAX_EXACT_OUTCOMES,
    MeasurementSlopeConfig,
    Z95,
    _integer,
)
from .position_loss import run_position_loss


DEFAULT_NUMBERS_FILE = (
    Path(__file__).resolve().parents[1]
    / "config/cumulative_difference_numbers_five_per_work_bits_example.json"
)


@dataclass(frozen=True)
class CumulativeDifferenceSweepConfig:
    numbers: tuple[int, ...]
    base_mode: str = "random"
    method: str = "monte-carlo"
    trials: int = 10_000
    seed: int | None = None
    batch_size: int = 1024
    order_filter: str = "non-power-of-two"
    postprocess_mode: str = "one_shot"
    ekera_config: EkeraPostprocessingConfig = field(
        default_factory=EkeraPostprocessingConfig
    )
    bits: int | None = None
    extra_bits: int = 0
    cumulative_limit: int | None = None
    max_exact_outcomes: int = DEFAULT_MAX_EXACT_OUTCOMES

    def __post_init__(self):
        values = tuple(_integer(N, "N", 9) for N in self.numbers)
        if not values or len(values) != len(set(values)):
            raise ValueError("numbers must be nonempty and distinct")
        object.__setattr__(self, "numbers", tuple(sorted(values)))
        if self.base_mode not in ("all", "random"):
            raise ValueError("base_mode must be all or random")
        if self.method not in ("exact", "monte-carlo"):
            raise ValueError("method must be exact or monte-carlo")
        if self.base_mode == "random" and self.method != "monte-carlo":
            raise ValueError("random base mode requires --method monte-carlo")
        if self.order_filter not in ("all", "non-power-of-two"):
            raise ValueError("order_filter must be all or non-power-of-two")
        validate_postprocess_mode(self.postprocess_mode)
        object.__setattr__(
            self,
            "ekera_config",
            validate_ekera_postprocessing_config(self.ekera_config),
        )
        for name, minimum in (
            ("trials", 2),
            ("batch_size", 1),
            ("extra_bits", 0),
            ("max_exact_outcomes", 1),
        ):
            object.__setattr__(self, name, _integer(getattr(self, name), name, minimum))
        for name in ("bits", "cumulative_limit", "seed"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(
                    self, name, _integer(value, name, 0 if name == "seed" else 1)
                )
        if self.bits is not None and self.extra_bits:
            raise ValueError("--bits and --extra-bits cannot be combined")


@dataclass(frozen=True)
class CumulativeTask:
    config: MeasurementSlopeConfig
    L: int
    cumulative_limit: int


@dataclass
class CumulativeDifferenceSweepResult:
    config: CumulativeDifferenceSweepConfig
    rows: list[dict]
    number_rows: list[dict]
    metadata: dict


def load_numbers_file(path):
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read numbers JSON: {path}: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("numbers"), list):
        raise ValueError('config must be an object containing a "numbers" list')
    numbers = payload["numbers"]
    if not numbers or any(
        isinstance(N, bool) or not isinstance(N, int) for N in numbers
    ):
        raise ValueError('"numbers" must be a nonempty list of integers')
    if len(numbers) != len(set(numbers)):
        raise ValueError('"numbers" must not contain duplicates')
    return tuple(numbers)


def build_tasks(config, entropy=None):
    """Preflight every N and precision/cutoff before starting simulations."""
    tasks = []
    for N in config.numbers:
        if N % 2 == 0:
            raise ValueError(f"N={N} must be an odd composite non-perfect-power")
        oracle = ExactOrderOracle(N)
        if sum(oracle.factors.values()) < 2 or math.gcd(*oracle.factors.values()) > 1:
            raise ValueError(f"N={N} must be an odd composite non-perfect-power")
        L = (N - 1).bit_length()
        conventional = 2 * L + 1
        t = config.bits if config.bits is not None else conventional + config.extra_bits
        cutoff = (
            conventional if config.cumulative_limit is None else config.cumulative_limit
        )
        if cutoff > t:
            raise ValueError(
                f"N={N}, L={L}: cumulative limit n={cutoff} exceeds QPE precision t={t}; increase --bits/--extra-bits or reduce --cumulative-limit"
            )
        seed = (
            int(
                np.random.SeedSequence([entropy, N]).generate_state(1, dtype=np.uint64)[
                    0
                ]
            )
            if entropy is not None
            else None
        )
        try:
            point = MeasurementSlopeConfig(
                N,
                None,
                (t,),
                method=config.method,
                base_mode=config.base_mode,
                order_filter=config.order_filter,
                postprocess_mode=config.postprocess_mode,
                ekera_config=config.ekera_config,
                trials=config.trials,
                seed=seed,
                batch_size=config.batch_size,
                max_exact_outcomes=config.max_exact_outcomes,
            )
        except (ValueError, TypeError) as exc:
            raise ValueError(f"N={N}: {exc}") from exc
        tasks.append(CumulativeTask(point, L, cutoff))
    return tasks


def extract_number_row(task, result):
    """Read the designated prefix of the fixed-t profile, including paired SE."""
    n = task.cumulative_limit
    selected = {
        algorithm: next(
            row
            for row in result.site_rows
            if row["algorithm"] == algorithm and row["bit_position"] == n
        )
        for algorithm in ("standard", "kitaev")
    }
    standard, kitaev = selected["standard"], selected["kitaev"]
    difference = kitaev["cumulative_loss"] - standard["cumulative_loss"]
    se = kitaev["cumulative_difference_standard_error"]
    return {
        "N": task.config.N,
        "L": task.L,
        "num_phase_bits": task.config.t_values[0],
        "cumulative_limit": n,
        "base_mode": task.config.base_mode,
        "base_count": result.metadata["base_count"],
        "distinct_bases_evaluated": result.metadata["distinct_bases_evaluated"],
        "order_filter": task.config.order_filter,
        "method": task.config.method,
        "postprocess": task.config.postprocess_mode,
        "trials": task.config.trials if task.config.method == "monte-carlo" else None,
        "seed": task.config.seed,
        "clean_success_probability": result.rows[0]["clean_success_probability"],
        "standard_cumulative_loss": standard["cumulative_loss"],
        "standard_cumulative_loss_standard_error": standard[
            "cumulative_loss_standard_error"
        ],
        "kitaev_cumulative_loss": kitaev["cumulative_loss"],
        "kitaev_cumulative_loss_standard_error": kitaev[
            "cumulative_loss_standard_error"
        ],
        "cumulative_difference": difference,
        "cumulative_difference_standard_error": se,
        "cumulative_difference_ci95_low": difference - Z95 * se
        if se is not None
        else None,
        "cumulative_difference_ci95_high": difference + Z95 * se
        if se is not None
        else None,
    }


def average_within_work_bits(number_rows):
    """Equal weight per N, after each N's own uniform coprime-base average."""
    groups = {}
    for row in number_rows:
        groups.setdefault(row["L"], []).append(row)
    rows = []
    for L, members in sorted(groups.items()):
        count = len(members)
        # All moduli at one L share the requested t and n policies.
        if (
            len({(row["num_phase_bits"], row["cumulative_limit"]) for row in members})
            != 1
        ):
            raise ValueError(
                f"L={L} mixes incompatible phase precisions or cumulative limits"
            )
        differences = [row["cumulative_difference"] for row in members]
        mean = math.fsum(differences) / count
        errors = [row["cumulative_difference_standard_error"] for row in members]
        if any(error is None for error in errors) and not all(
            error is None for error in errors
        ):
            raise ValueError(
                "cannot combine exact and sampled uncertainty within an L group"
            )
        se = (
            math.sqrt(math.fsum(error**2 for error in errors)) / count
            if errors[0] is not None
            else None
        )
        spread = (
            math.sqrt(
                math.fsum((value - mean) ** 2 for value in differences) / (count - 1)
            )
            if count > 1
            else None
        )
        rows.append(
            {
                "L": L,
                "number_count": count,
                "numbers": json.dumps([row["N"] for row in members]),
                "num_phase_bits": members[0]["num_phase_bits"],
                "cumulative_limit": members[0]["cumulative_limit"],
                "standard_cumulative_loss": math.fsum(
                    row["standard_cumulative_loss"] for row in members
                )
                / count,
                "kitaev_cumulative_loss": math.fsum(
                    row["kitaev_cumulative_loss"] for row in members
                )
                / count,
                "cumulative_difference": mean,
                "cumulative_difference_standard_error": se,
                "cumulative_difference_ci95_low": mean - Z95 * se
                if se is not None
                else None,
                "cumulative_difference_ci95_high": mean + Z95 * se
                if se is not None
                else None,
                "between_number_difference_std": spread,
                "minimum_number_difference": min(differences),
                "maximum_number_difference": max(differences),
            }
        )
    return rows


def run_cumulative_difference_sweep(config, progress=None):
    start = time.perf_counter()
    entropy = (
        int(np.random.SeedSequence(config.seed).entropy)
        if config.method == "monte-carlo"
        else None
    )
    tasks = build_tasks(config, entropy)
    number_rows, records = [], []
    for index, task in enumerate(tasks, 1):
        if progress:
            progress(index, len(tasks), task, "starting", 0, 1)

        def point_progress(t, stage, done, total):
            if progress:
                progress(index, len(tasks), task, stage, done, total)

        part = run_position_loss(task.config, progress=point_progress)
        number_rows.append(extract_number_row(task, part))
        # Retain compact per-order audit data and seeds. Per-base records can be
        # large for a multi-N study, and are reproducible from the per-N seed.
        records.append(
            {
                "N": task.config.N,
                "L": task.L,
                "seed": task.config.seed,
                "audit": {
                    key: value
                    for key, value in part.metadata.items()
                    if key
                    not in (
                        "base_records",
                        "figure_path",
                        "data_path",
                        "site_data_path",
                    )
                },
            }
        )
    rows = average_within_work_bits(number_rows)
    metadata = {
        "numbers": list(config.numbers),
        "base_mode": config.base_mode,
        "method": config.method,
        "order_filter": config.order_filter,
        "postprocess": config.postprocess_mode,
        "ekera_config": config.ekera_config.to_dict()
        if config.postprocess_mode == "ekera"
        else None,
        "phase_bits_rule": f"fixed t={config.bits}"
        if config.bits is not None
        else f"t=2L+1+{config.extra_bits}",
        "cumulative_limit_rule": "n=2L+1"
        if config.cumulative_limit is None
        else f"fixed n={config.cumulative_limit}",
        "plotted_quantity": "mean_N E_base[C_Kit(n;t)-C_std(n;t)] within each L; L=ceil(log2 N)",
        "number_weighting": "equal weight for every supplied N at the same L; base populations are not pooled between moduli",
        "cumulative_definition": "C_A(n;t)=sum_(i=1..n)(P0(t)-P_A,i(t)); QPE precision t stays fixed while forming the prefix n",
        "uncertainty": "pointwise approximate 95% Monte Carlo intervals conditional on the supplied N values; variance of the mean is sum_N(SE_N^2)/K^2 using independent per-N streams; cross-position and cross-implementation covariance retained within each N"
        if config.method == "monte-carlo"
        else "exact numerical averages conditional on the supplied N values; floating-point rounding only",
        "between_number_variation": "sample standard deviation across the supplied N values is reported separately; Monte Carlo intervals do not represent population uncertainty over other moduli",
        "trials": config.trials if config.method == "monte-carlo" else None,
        "trial_interpretation": "total base draws per N per position"
        if config.base_mode == "random"
        else "per base per N per position (same-order reuse retained)",
        "seed": config.seed if config.method == "monte-carlo" else None,
        "seed_entropy": entropy,
        "batch_size": config.batch_size,
        "max_exact_outcomes": config.max_exact_outcomes,
        "number_records": records,
        "time_taken_seconds": time.perf_counter() - start,
    }
    return CumulativeDifferenceSweepResult(config, rows, number_rows, metadata)
