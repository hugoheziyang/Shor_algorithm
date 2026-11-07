"""Structural single-fault catalogues and counting references for X and Z."""

import numpy as np

from .compiled_kitaev import CompiledKitaevSite


def harmless_site(site, t, pauli):
    if pauli == "X":
        if isinstance(site, CompiledKitaevSite):
            return site.gap in ("before_cu", "before_h")
        return (
            site.case == 1
            or (site.case == 2 and site.k == 1)
            or (site.case == 3 and site.l == t - site.k + 1)
        )
    return (
        pauli == "Z"
        and not isinstance(site, CompiledKitaevSite)
        and site.case == 3
        and site.l > t - site.k + 1
    )


def candidate_count(t, model, pauli):
    if pauli not in ("X", "Z"):
        raise ValueError("single-error loss ratios support X or Z")
    if model not in ("standard", "expanded", "compiled"):
        raise ValueError("unknown model")
    if pauli == "Z":
        return 3 * t - 1 if model == "compiled" else t * (t + 5) // 2
    return t - 1 if model == "compiled" else t * t - 1


def count_formulas(pauli):
    return (
        {"standard": "t^2-1", "expanded": "t^2-1", "compiled": "t-1"}
        if pauli == "X"
        else {"standard": "t(t+5)/2", "expanded": "t(t+5)/2", "compiled": "3t-1"}
    )


def compiled_ratio_formula(pauli):
    return "(t+1)*Q(t)" if pauli == "X" else "t(t+5)/(2(3t-1))*Q(t)"


def candidate_specs(t, model="standard", pauli="X"):
    """Keep distinct opportunities, even when they have the same propagator."""
    candidate_count(t, model, pauli)
    if model == "compiled":
        if pauli == "X":
            values = [(2, k, 0) for k in range(2, t + 1)]
        else:
            values = []
            for j in range(t, 0, -1):
                values.append((1, t + 1 - j, 0))
                if j < t:
                    values.append((2, t + 1 - j, 0))
                values.append((3, j, t - j + 1))
        specs = np.asarray(values, dtype=np.int64).reshape(-1, 3)
        return specs, specs.copy()
    if pauli == "X":
        values = [(2, k, 0) for k in range(2, t + 1)] + [
            (3, k, slot)
            for k in range(1, t + 1)
            for slot in range(1, t + 1)
            if slot != t - k + 1
        ]
    else:
        values = [(case, k, 0) for case in (1, 2) for k in range(1, t + 1)] + [
            (3, k, slot) for k in range(1, t + 1) for slot in range(1, t - k + 2)
        ]
    specs = np.asarray(values, dtype=np.int64).reshape(-1, 3)
    coherent = specs.copy()
    if model == "expanded" and pauli == "X":
        late = (coherent[:, 0] == 3) & (coherent[:, 2] > t - coherent[:, 1] + 1)
        coherent[late, 2] = t - coherent[late, 1] + 2
    return specs, coherent


def compiled_spec_location(spec, t):
    case, wire, _ = map(int, spec)
    j = wire if case == 3 else t + 1 - wire
    gap = {1: "before_cu", 2: "before_feedback", 3: "before_h"}[case]
    region = "1" if case == 1 else "2" if case == 2 or j == t else "3A"
    return region, j, gap
