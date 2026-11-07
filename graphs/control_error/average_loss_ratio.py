"""Standard/compiled Kitaev average X- or Z-error loss ratio per candidate site."""

from dataclasses import replace

from .slope_sweep import run_slope_sweep
from .pauli_sites import candidate_count, count_formulas, compiled_ratio_formula


def _validate_config(config):
    if (
        config.kitaev_models != ("compiled",)
        or config.pauli not in ("X", "Z")
        or config.cases != (1, 2, 3)
        or config.region != "all"
    ):
        raise ValueError(
            "average loss ratio requires compiled Kitaev, X noise or Z noise, and all cases/regions"
        )


def _ratio_row(original, tolerance):
    row = dict(original)
    t = row["num_phase_bits"]
    pauli = row.get("pauli", "X")
    # Old saved X rows remain readable; generic counts carry Z semantics.
    standard_count = row.get(
        "standard_candidate_sites", row.get("standard_candidate_x_sites")
    )
    kitaev_count = row.get(
        "kitaev_candidate_sites", row.get("kitaev_candidate_x_sites")
    )
    model = row.get("kitaev_model", "compiled")
    if model not in ("expanded", "compiled"):
        raise ValueError("Kitaev model must be expanded or compiled")
    expected_kitaev = candidate_count(t, model, pauli)
    if (
        standard_count != candidate_count(t, "standard", pauli)
        or kitaev_count != expected_kitaev
    ):
        raise ValueError(
            "candidate-site counts do not match the selected Pauli and circuit model"
        )
    standard_mean = (
        row["standard_loss_rate"] / standard_count if standard_count else None
    )
    kitaev_mean = row["kitaev_loss_rate"] / kitaev_count if kitaev_count else None
    defined = kitaev_count > 0 and abs(row["kitaev_loss_rate"]) > tolerance
    q = standard_mean / kitaev_mean if defined else None
    count_ratio = standard_count / kitaev_count if kitaev_count else None
    row.update(
        standard_mean_loss_per_site=standard_mean,
        kitaev_mean_loss_per_site=kitaev_mean,
        standard_candidate_sites=standard_count,
        kitaev_candidate_sites=kitaev_count,
        q=q,
        q_defined=defined,
        q_undefined_reason=(
            "t=1 has no candidate X sites"
            if not kitaev_count
            else "Kitaev loss rate is zero within tolerance"
            if not defined
            else ""
        ),
        site_count_ratio=count_ratio,
        slope_ratio_from_q=count_ratio * q if defined else None,
        positive_kitaev_loss_rate=row["kitaev_loss_rate"] > tolerance,
    )
    return row


def summarize_average_loss_ratio(slope_result):
    """Derive Q after base averaging; per-base ratios are exported separately.

    The supplied exact slope result is preserved. A common P0 normalization
    of the two per-site losses cancels from Q.
    """
    config = slope_result.config
    _validate_config(config)
    rows = [_ratio_row(row, config.zero_slope_tolerance) for row in slope_result.rows]
    base_rows = [
        _ratio_row(row, config.zero_slope_tolerance) for row in slope_result.base_rows
    ]
    defined = [row["q"] for row in rows if row["q_defined"]]
    metadata = dict(slope_result.metadata)
    formulas = count_formulas(config.pauli)
    metadata.update(
        plotted_quantity=f"Q(t) = [L_std(t)/({formulas['standard']})] / [L_Kit(t)/({formulas['compiled']})]",
        q_definition=f"standard mean loss per candidate {config.pauli} site / compiled Kitaev mean loss per candidate {config.pauli} site",
        q_aggregation="average standard and Kitaev loss rates equally over bases before taking the per-site ratio; do not average per-base ratios",
        slope_ratio_relation=f"L_std/L_Kit = {compiled_ratio_formula(config.pauli)}, nonzero Kitaev loss rate",
        candidate_site_counts={
            "standard": formulas["standard"],
            "kitaev_compiled": formulas["compiled"],
        },
        P0_normalization=False,
        P0_cancellation="dividing both mean losses by the same positive clean recovery probability leaves Q unchanged",
        q_undefined_policy=(
            "no candidate X sites at t=1, or " if config.pauli == "X" else ""
        )
        + "absolute Kitaev loss rate <= zero_slope_tolerance; numerator zero alone remains a defined zero",
        minimum_over_plotted_t=min(defined) if defined else None,
        asymptotic_interpretation="if Kitaev loss is positive and Q(t)>=c>0 for all sufficiently large t, the slope ratio is Omega(t); a finite plot supplies numerical evidence only",
    )
    return replace(slope_result, rows=rows, base_rows=base_rows, metadata=metadata)


def run_average_loss_ratio_sweep(config, progress=None):
    """Exact slopes or sequential single-fault Monte Carlo for compiled Q."""
    _validate_config(config)
    if getattr(config, "method", "exact") == "monte-carlo":
        from .average_loss_sampling import run_average_loss_sampling

        return run_average_loss_sampling(config, progress=progress)
    return summarize_average_loss_ratio(run_slope_sweep(config, progress=progress))
