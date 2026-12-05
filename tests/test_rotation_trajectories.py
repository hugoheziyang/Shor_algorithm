"""Independent circuit and channel checks for the rotation trajectory backend."""

import itertools
import math

import numpy as np
import pytest

from graphs.coherent_error.rotation_sampling import (
    bits_to_labels,
    probability_from_sigma,
    rotation_paths,
    rotation_sites,
    sigma_from_probability,
)
from graphs.coherent_error.rotation_experiments import (
    Moments,
    TrajectoryConfig,
    ratio_estimate,
    run_baselines,
    run_slopes,
    slope_summary,
)
from shor_common.classical_post import EkeraPostprocessingConfig
from shor_common.shor_utils import recover_order_with_mode
from shor_one_qubit.gates import H, phase
from shor_one_qubit.kitaev_pe import feedback_angle
from shor_standard.qft import (
    _apply_control_hadamard,
    _apply_controlled_phase,
    _swap_control_qubits,
    inverse_qft_rotation_locations,
)


def outcomes(t):
    return np.array(
        [[(y >> k) & 1 for k in range(t - 1, -1, -1)] for y in range(1 << t)]
    )


def standard_distribution(s, order, t, errors):
    state = np.exp(2j * np.pi * np.arange(1 << t) * s / order) / np.sqrt(1 << t)
    for k in range(t // 2):
        state = _swap_control_qubits(state, k, t - 1 - k, t)
    index = 0
    for k in range(t - 1, -1, -1):
        for target, partner, angle in inverse_qft_rotation_locations(t):
            if target == k:
                state = _apply_controlled_phase(
                    state, target, partner, angle + errors[index], t
                )
                index += 1
        state = _apply_control_hadamard(state, k, t)
    return abs(state) ** 2


def kitaev_distribution(s, order, t, errors):
    probabilities = np.empty(1 << t)
    for y, output in enumerate(outcomes(t)):
        bits, mass = [None] * t, 1.0
        for j in range(t, 0, -1):
            state = H() @ np.array([1.0, 0.0], dtype=complex)
            state = phase(2 * np.pi * pow(2, j - 1, order) * s / order) @ state
            angle = feedback_angle(bits, j) + (errors[t - 1 - j] if j < t else 0)
            state = H() @ phase(angle) @ state
            bit = int(output[j - 1])
            mass *= abs(state[bit]) ** 2
            bits[j - 1] = bit
        probabilities[y] = mass
    return probabilities


@pytest.mark.parametrize("algorithm", ("standard", "kitaev"))
@pytest.mark.parametrize("t", (1, 3, 5))
def test_every_conditional_path_matches_full_circuits_for_multiple_errors(algorithm, t):
    rng = np.random.default_rng(123)
    n = len(rotation_sites(t, algorithm))
    reference = (
        standard_distribution if algorithm == "standard" else kitaev_distribution
    )
    for errors in (
        np.zeros(n),
        np.full(n, np.pi),
        rng.normal(0, 0.45, n),
        rng.integers(2, size=n) * np.pi,
    ):
        for s, order in ((0, 1), (1, 6), (7, 13)):
            expected = reference(s, order, t, errors)
            _, actual = rotation_paths(
                np.full(1 << t, s),
                order,
                t,
                algorithm,
                outcomes=outcomes(t),
                angle_errors=np.tile(errors, (1 << t, 1)),
            )
            np.testing.assert_allclose(actual, expected, atol=3e-14)
            assert np.isclose(actual.sum(), 1)


@pytest.mark.parametrize("algorithm", ("standard", "kitaev"))
def test_every_single_fault_and_discrete_mask_matches_circuit(algorithm):
    t = 4
    n = len(rotation_sites(t, algorithm))
    reference = (
        standard_distribution if algorithm == "standard" else kitaev_distribution
    )
    for site in range(n):
        errors = np.zeros(n)
        errors[site] = np.pi
        _, actual = rotation_paths(
            np.full(1 << t, 1),
            6,
            t,
            algorithm,
            outcomes=outcomes(t),
            single_sites=np.full(1 << t, site),
        )
        np.testing.assert_allclose(actual, reference(1, 6, t, errors), atol=2e-14)
        _, discrete = rotation_paths(
            np.full(1 << t, 1),
            6,
            t,
            algorithm,
            outcomes=outcomes(t),
            faults=np.tile(errors != 0, (1 << t, 1)),
        )
        np.testing.assert_allclose(discrete, actual, atol=2e-14)


@pytest.mark.parametrize("algorithm", ("standard", "kitaev"))
def test_gaussian_quadrature_matches_exact_discrete_ensemble(algorithm):
    t, sigma = 3, 0.31
    n = len(rotation_sites(t, algorithm))
    reference = (
        standard_distribution if algorithm == "standard" else kitaev_distribution
    )
    nodes, weights = np.polynomial.hermite.hermgauss(8)
    gaussian = np.zeros(1 << t)
    for indices in itertools.product(range(8), repeat=n):
        angles = np.array([math.sqrt(2) * sigma * nodes[i] for i in indices])
        weight = np.prod([weights[i] / np.sqrt(np.pi) for i in indices])
        gaussian += weight * reference(1, 6, t, angles)
    p = probability_from_sigma(sigma)
    discrete = np.zeros(1 << t)
    for mask in itertools.product((0, 1), repeat=n):
        hits = sum(mask)
        discrete += (
            p**hits * (1 - p) ** (n - hits) * reference(1, 6, t, np.array(mask) * np.pi)
        )
    np.testing.assert_allclose(gaussian, discrete, atol=2e-12)


def test_zero_angle_feedback_rotations_still_have_noise_and_first_round_has_none():
    assert rotation_sites(4, "kitaev") == ((3, 0), (2, 0), (1, 0))
    clean, _ = rotation_paths(
        np.array([0]), 1, 4, "kitaev", uniforms=np.full((1, 4), 0.5)
    )
    faulty, _ = rotation_paths(
        np.array([0]),
        1,
        4,
        "kitaev",
        uniforms=np.full((1, 4), 0.5),
        single_sites=np.array([0]),
    )
    assert clean.tolist() == [[0, 0, 0, 0]]
    assert faulty[0, 3] == 0 and faulty[0, 2] == 1


def test_large_t_mixed_orders_and_labels_do_not_allocate_full_statevector():
    t = 80
    orders = np.array([6, 13, 4_000_000_007])
    numerators = np.array([1, 7, 4_000_000_005])
    uniforms = np.random.default_rng(3).random((3, t))
    bits, _ = rotation_paths(
        numerators,
        orders,
        t,
        "standard",
        uniforms=uniforms,
        single_sites=np.array([0, 5, 100]),
    )
    labels = bits_to_labels(bits)
    assert labels.dtype == object
    assert all(0 <= int(label) < 2**80 for label in labels)
    _, masses = rotation_paths(
        numerators,
        orders,
        t,
        "standard",
        outcomes=bits,
        single_sites=np.array([0, 5, 100]),
    )
    assert np.all((masses > 0) & (masses <= 1))


def test_sigma_probability_mapping_is_stable_and_domain_is_explicit():
    assert probability_from_sigma(0) == 0
    assert np.isclose(probability_from_sigma(1e-10), 2.5e-21)
    for sigma in (0.01, 0.2, 2):
        assert np.isclose(sigma_from_probability(probability_from_sigma(sigma)), sigma)
    assert math.isinf(sigma_from_probability(0.5))
    for bad in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            probability_from_sigma(bad)
    with pytest.raises(ValueError):
        sigma_from_probability(0.6)


def exact_slopes(N, a, t, mode, ekera):
    from shor_standard.analytic_sampling import multiplicative_order

    order = multiplicative_order(a, N)
    mask = np.array(
        [
            recover_order_with_mode(bits.tolist(), a, N, mode, ekera) == order
            for bits in outcomes(t)
        ]
    )
    clean = np.mean(
        [
            standard_distribution(s, order, t, np.zeros(t * (t - 1) // 2)) @ mask
            for s in range(order)
        ]
    )
    losses = []
    for alg in ("standard", "kitaev"):
        reference = standard_distribution if alg == "standard" else kitaev_distribution
        n = len(rotation_sites(t, alg))
        total = 0
        for site in range(n):
            angles = np.zeros(n)
            angles[site] = np.pi
            recovery = np.mean(
                [reference(s, order, t, angles) @ mask for s in range(order)]
            )
            total += clean - recovery
        losses.append(total)
    return clean, losses


@pytest.mark.parametrize("mode", ("one_shot", "ekera"))
def test_sampled_initial_slopes_match_exhaustive_circuit_sum(mode):
    ekera = EkeraPostprocessingConfig(0, 1.0, None, 0.5)
    config = TrajectoryConfig(
        21,
        5,
        11,
        "fixed",
        trials=50000,
        seed=42,
        postprocess_mode=mode,
        ekera_config=ekera,
    )
    result = run_slopes(config)
    clean, slopes = exact_slopes(21, 11, 5, mode, ekera)
    mean, covariance = np.array(result["mean"]), np.array(result["covariance"])
    for index, expected in enumerate((clean, *slopes)):
        assert (
            abs(mean[index] - expected) < 6 * np.sqrt(covariance[index, index]) + 2e-12
        )
    assert all(
        sum(c) == config.trials
        for c in result["metadata"]["sampled_gate_counts"].values()
    )


def test_covariance_normalization_and_ratio_calculations_preserve_signed_losses():
    observations = np.array([[1, 3, 2], [0, -3, -2], [1, 0, 2], [1, 3, 0]], dtype=float)
    moments = Moments(3)
    moments.add(observations[:2])
    moments.add(observations[2:])
    mean, covariance = moments.finish()
    np.testing.assert_allclose(mean, observations.mean(axis=0))
    np.testing.assert_allclose(
        covariance, np.cov(observations.T, ddof=1) / len(observations)
    )
    summary = slope_summary(mean, covariance, 4)
    assert summary["standard"]["gaussian_coefficient"] == mean[1] / 4
    assert summary["ratio"]["value"] == mean[1] / mean[2]
    assert summary["gate_count_ratio"] == 2
    assert not ratio_estimate(1, 0, np.eye(2))["ci_bounded"]
    negative = slope_summary(np.array([0.5, -0.1, 0.2]), np.zeros((3, 3)), 4, "p0")
    assert negative["standard"]["display"]["value"] == -0.2


def test_random_base_baselines_are_reproducible_and_zero_noise_difference_is_exact():
    config = TrajectoryConfig(21, 5, trials=500, seed=17)
    first = run_baselines(config, (0, 0.2))
    second = run_baselines(config, (0, 0.2))
    assert first == second
    assert all(
        r["value"] == r["standard_error"] == 0
        for r in first["differences"]
        if r["x"] == 0
    )
    assert first["metadata"]["site_counts"] == {"standard": 10, "kitaev": 4}
    assert len(set(r["true_order"] for r in first["metadata"]["base_records"])) > 1
    for row in first["rows"]:
        assert 0 <= row["value"] <= 1
    direct = run_baselines(config, (0, 0.8), x_axis="p", representations=("discrete",))
    assert direct["rows"][-1]["sigma_radians"] is None
    with pytest.raises(ValueError, match="p < 1/2"):
        run_baselines(config, (0.5,), x_axis="p")
