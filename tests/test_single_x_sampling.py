"""Compare the sequential trajectory probabilities to complete coherent circuits."""

import numpy as np
import pytest

from graphs.control_error.probability_sweep import standard_eigenphase_probabilities
from graphs.control_error.single_x_sampling import single_x_paths
from shor_common.control_errors import ControlError


def final_bits(t):
    return np.array([[(y >> (t - k - 1)) & 1 for k in range(t)] for y in range(2**t)])


@pytest.mark.parametrize("t", [2, 4, 6])
@pytest.mark.parametrize("order", [1, 3, 6])
def test_every_original_x_site_matches_full_distributions(t, order):
    outcomes = final_bits(t)
    faults = [None] + [
        ControlError(case, k, "X") for case in (1, 2) for k in range(1, t + 1)
    ]
    faults += [
        ControlError(3, k, "X", slot)
        for k in range(1, t + 1)
        for slot in range(1, t + 1)
    ]
    for s in range(order):
        for fault in faults:
            case, wire, slot = (
                (0, 0, 0) if fault is None else (fault.case, fault.k, fault.l or 0)
            )
            bits, masses = single_x_paths(
                np.full(2**t, s),
                order,
                t,
                np.full(2**t, case),
                np.full(2**t, wire),
                np.full(2**t, slot),
                outcomes=outcomes,
            )
            reference = standard_eigenphase_probabilities(
                s, order, t, () if fault is None else (fault,)
            )
            np.testing.assert_array_equal(bits, outcomes)
            np.testing.assert_allclose(masses, reference, atol=2e-14, rtol=2e-13)
            assert masses.sum() == pytest.approx(1, abs=2e-14)


def test_mixed_faults_and_eigenphases_in_one_batch_match_coherent_probabilities():
    rng = np.random.default_rng(25)
    t, order, size = 6, 7, 200
    s = rng.integers(order, size=size)
    cases = rng.integers(4, size=size)
    wires = rng.integers(1, t + 1, size=size)
    slots = rng.integers(1, t + 1, size=size)
    labels = rng.integers(2**t, size=size)
    outcomes = final_bits(t)[labels]
    _, masses = single_x_paths(s, order, t, cases, wires, slots, outcomes=outcomes)
    for index in range(size):
        fault = (
            ()
            if cases[index] == 0
            else (
                ControlError(
                    int(cases[index]),
                    int(wires[index]),
                    "X",
                    int(slots[index]) if cases[index] == 3 else None,
                ),
            )
        )
        reference = standard_eigenphase_probabilities(int(s[index]), order, t, fault)
        assert masses[index] == pytest.approx(reference[labels[index]], abs=2e-14)


def test_sampling_frequencies_match_full_distribution_for_late_3b_fault():
    t, order, s, size = 5, 7, 1, 100_000
    fault = ControlError(3, 5, "X", 5)
    rng = np.random.default_rng(903)
    bits, masses = single_x_paths(
        np.full(size, s),
        order,
        t,
        np.full(size, 3),
        np.full(size, 5),
        np.full(size, 5),
        uniforms=rng.random((size, t)),
    )
    assert masses is None
    labels = bits @ (2 ** np.arange(t - 1, -1, -1))
    measured = np.bincount(labels, minlength=2**t) / size
    reference = standard_eigenphase_probabilities(s, order, t, (fault,))
    np.testing.assert_allclose(measured, reference, atol=0.005)
    earliest_post_h = standard_eigenphase_probabilities(
        s, order, t, (ControlError(3, 5, "X", 2),)
    )
    assert np.max(np.abs(reference - earliest_post_h)) > 0.01


@pytest.mark.parametrize(
    "bad", ["uniform_shape", "uniform_range", "both_modes", "bad_slot"]
)
def test_invalid_sampling_inputs_are_rejected(bad):
    args = dict(
        numerators=np.array([1]),
        order=3,
        num_bits=4,
        cases=np.array([3]),
        wires=np.array([2]),
        slots=np.array([2]),
        uniforms=np.full((1, 4), 0.5),
    )
    if bad == "uniform_shape":
        args["uniforms"] = np.zeros((1, 3))
    elif bad == "uniform_range":
        args["uniforms"] = np.full((1, 4), 1.0)
    elif bad == "both_modes":
        args["outcomes"] = np.zeros((1, 4))
    else:
        args["slots"] = np.array([5])
    with pytest.raises(ValueError):
        single_x_paths(**args)
