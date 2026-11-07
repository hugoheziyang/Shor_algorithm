"""Run separate Pauli experiments while preserving scalar configuration APIs."""

from dataclasses import replace

import numpy as np


def pauli_choices(value):
    values = (value,) if isinstance(value, str) else value
    choices = tuple(
        dict.fromkeys("all" if p.lower() == "all" else p.upper() for p in values)
    )
    if not choices or any(p not in ("X", "Y", "Z", "all") for p in choices):
        raise ValueError("select at least one Pauli: X, Y, Z, or all")
    return choices


def pauli_token(args):
    return "_".join(pauli_choices(args.pauli))


def run_pauli_series(config, choices, runner, progress=None):
    choices = pauli_choices(choices)
    if len(choices) == 1:
        return runner(replace(config, pauli=choices[0]), progress=progress)
    # One saved entropy makes an unseeded combined run reproducible. With an
    # explicit seed, a series is identical whether run alone or in a group.
    entropy = (
        int(np.random.SeedSequence(config.seed).entropy)
        if hasattr(config, "seed")
        else None
    )
    results = []
    for index, pauli in enumerate(choices):
        point = replace(
            config, pauli=pauli, **({"seed": entropy} if entropy is not None else {})
        )

        def report(done, total, *details):
            if progress is not None:
                progress(index * total + done, len(choices) * total, *details)

        result = runner(point, progress=report if progress is not None else None)
        if entropy is not None:
            if "seed" in result.metadata:
                result.metadata["seed"] = config.seed
            if "requested_seed" in result.metadata:
                result.metadata["requested_seed"] = config.seed
        results.append(result)
    first = results[0]
    fields = {}
    for name in ("rows", "base_rows", "site_rows"):
        if hasattr(first, name):
            fields[name] = [
                dict(row, pauli=pauli)
                for pauli, result in zip(choices, results, strict=True)
                for row in getattr(result, name)
            ]
    metadata = dict(first.metadata)
    metadata.update(
        pauli=" ".join(choices),
        paulis=list(choices),
        pauli_results={p: r.metadata for p, r in zip(choices, results, strict=True)},
        pauli_experiments="separate noise experiments, not a mixed noise channel",
    )
    for name in (
        "pauli_probabilities_given_fault",
        "candidate_site_counts",
        "slope_ratio_relation",
        "plotted_quantity",
        "q_definition",
    ):
        if name in metadata:
            metadata[name] = {
                p: r.metadata[name] for p, r in zip(choices, results, strict=True)
            }
    if "minimum_over_plotted_t" in metadata:
        values = [row["q"] for row in fields["rows"] if row.get("q_defined")]
        metadata["minimum_over_plotted_t"] = min(values) if values else None
    if "number_records" in metadata:
        metadata["number_records"] = [
            dict(record, pauli=p)
            for p, r in zip(choices, results, strict=True)
            for record in r.metadata["number_records"]
        ]
    for name in (
        "sampled_quantum_paths",
        "total_simulated_trials",
        "classified_outcomes",
        "evaluated_conditional_statevectors",
        "statevector_evaluations_without_base_reuse",
        "calculation_elapsed_seconds",
    ):
        if name in metadata:
            metadata[name] = sum(r.metadata[name] for r in results)
    return replace(first, config=config, metadata=metadata, **fields)


def split_pauli_results(result):
    if "pauli_results" not in result.metadata:
        return [result]
    parts = []
    for pauli in result.metadata["paulis"]:
        fields = {
            name: [row for row in getattr(result, name) if row["pauli"] == pauli]
            for name in ("rows", "base_rows", "site_rows")
            if hasattr(result, name)
        }
        parts.append(
            replace(
                result,
                config=replace(result.config, pauli=pauli),
                metadata=result.metadata["pauli_results"][pauli],
                **fields,
            )
        )
    return parts
