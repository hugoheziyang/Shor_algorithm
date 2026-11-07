import numpy as np
import pytest

import shor_one_qubit.kitaev_pe as kitaev_module
from shor_common.errors import ErrorConfig
from shor_one_qubit.kitaev_pe import (
    apply_inverse_qft_feedback_angle_error,
    feedback_angle,
    inverse_qft_feedback_rotation_angle,
    iterative_phase_estimation,
)
from shor_standard.qft import apply_inverse_qft_gatewise_to_control


def make_phase_operator_factory(phi: float):
    """
    Return a factory for a 1D work register with eigenphase phi.
    U^power acts by multiplication with exp(2πi * power * phi).
    """

    def factory(power: int):
        def work_op(work_state: np.ndarray) -> np.ndarray:
            return np.exp(2j * np.pi * power * phi) * work_state

        return work_op

    return factory


def test_feedback_angle_simple_case():
    # bits = [b1, b2, b3] and extracting j=2 should subtract only b3/4
    bits = [1, 0, 1]
    angle = feedback_angle(bits, 2)
    expected = -2 * np.pi * (1 / 4)
    assert np.isclose(angle, expected)


def test_iterative_phase_estimation_phi_zero():
    initial_work_state = np.array([1.0 + 0.0j])
    factory = make_phase_operator_factory(0.0)

    bits, phase_estimate, final_work_state = iterative_phase_estimation(
        initial_work_state=initial_work_state,
        controlled_power_factory=factory,
        num_bits=3,
        rng=np.random.default_rng(123),
    )

    assert bits == [0, 0, 0]
    assert np.isclose(phase_estimate, 0.0)
    np.testing.assert_allclose(final_work_state, np.array([1.0 + 0.0j]))


def test_iterative_phase_estimation_phi_one_half():
    # 0.1 in binary
    initial_work_state = np.array([1.0 + 0.0j])
    factory = make_phase_operator_factory(0.5)

    bits, phase_estimate, _ = iterative_phase_estimation(
        initial_work_state=initial_work_state,
        controlled_power_factory=factory,
        num_bits=3,
        rng=np.random.default_rng(123),
    )

    assert bits == [1, 0, 0]
    assert np.isclose(phase_estimate, 0.5)


def test_iterative_phase_estimation_phi_one_quarter():
    # 0.01 in binary
    initial_work_state = np.array([1.0 + 0.0j])
    factory = make_phase_operator_factory(0.25)

    bits, phase_estimate, _ = iterative_phase_estimation(
        initial_work_state=initial_work_state,
        controlled_power_factory=factory,
        num_bits=3,
        rng=np.random.default_rng(123),
    )

    assert bits == [0, 1, 0]
    assert np.isclose(phase_estimate, 0.25)


def test_iterative_phase_estimation_with_single_measurement_bitflip_on_msb(monkeypatch):
    initial_work_state = np.array([1.0 + 0.0j])
    factory = make_phase_operator_factory(0.0)

    monkeypatch.setattr(
        kitaev_module,
        "choose_measurement_bitflip_mask",
        lambda num_bits, error_config=None, rng=None: [True, False, False],
    )

    bits, phase_estimate, final_work_state = kitaev_module.iterative_phase_estimation(
        initial_work_state=initial_work_state,
        controlled_power_factory=factory,
        num_bits=3,
        rng=np.random.default_rng(123),
        error_config=ErrorConfig(measurement_bitflip=True),
    )

    assert bits == [1, 0, 0]
    assert np.isclose(phase_estimate, 0.5)
    np.testing.assert_allclose(final_work_state, np.array([1.0 + 0.0j]))


def test_iterative_phase_estimation_applies_measurement_bitflip_to_exactly_one_index(
    monkeypatch,
):
    initial_work_state = np.array([1.0 + 0.0j])
    factory = make_phase_operator_factory(0.0)
    flip_flags = []

    monkeypatch.setattr(
        kitaev_module,
        "choose_measurement_bitflip_mask",
        lambda num_bits, error_config=None, rng=None: [False, False, True, False],
    )

    original_apply = kitaev_module.apply_measurement_bitflip

    def tracking_apply_measurement_bitflip(bit, should_flip):
        flip_flags.append(should_flip)
        return original_apply(bit, should_flip)

    monkeypatch.setattr(
        kitaev_module,
        "apply_measurement_bitflip",
        tracking_apply_measurement_bitflip,
    )

    bits, phase_estimate, final_work_state = kitaev_module.iterative_phase_estimation(
        initial_work_state=initial_work_state,
        controlled_power_factory=factory,
        num_bits=4,
        rng=np.random.default_rng(123),
        error_config=ErrorConfig(measurement_bitflip=True),
    )

    assert flip_flags.count(True) == 1
    assert flip_flags.count(False) == 3
    assert bits == [0, 0, 1, 0]
    assert np.isclose(phase_estimate, 0.125)
    assert final_work_state.shape == (1,)
    np.testing.assert_allclose(np.abs(final_work_state), np.array([1.0]))


def test_iterative_phase_estimation_applies_depolarizing_error_after_controlled_unitary(
    monkeypatch,
):
    initial_work_state = np.array([1.0 + 0.0j])
    factory = make_phase_operator_factory(0.0)
    calls = []

    def tracking_depolarizing_error(psi, error_config=None, rng=None):
        calls.append(error_config)
        return psi

    monkeypatch.setattr(
        kitaev_module,
        "apply_controlled_unitary_depolarizing_error",
        tracking_depolarizing_error,
    )

    error_config = ErrorConfig(controlled_unitary_depolarizing_probability=0.25)
    bits, phase_estimate, final_work_state = kitaev_module.iterative_phase_estimation(
        initial_work_state=initial_work_state,
        controlled_power_factory=factory,
        num_bits=3,
        rng=np.random.default_rng(123),
        error_config=error_config,
    )

    assert len(calls) == 3
    assert all(call == error_config for call in calls)
    assert bits == [0, 0, 0]
    assert np.isclose(phase_estimate, 0.0)
    np.testing.assert_allclose(final_work_state, np.array([1.0 + 0.0j]))


def test_iterative_phase_estimation_filters_depolarizing_error_by_phase_bit(
    monkeypatch,
):
    initial_work_state = np.array([1.0 + 0.0j])
    factory = make_phase_operator_factory(0.0)
    calls = []

    def tracking_depolarizing_error(psi, error_config=None, rng=None):
        calls.append(error_config)
        return psi

    monkeypatch.setattr(
        kitaev_module,
        "apply_controlled_unitary_depolarizing_error",
        tracking_depolarizing_error,
    )

    error_config = ErrorConfig(
        controlled_unitary_depolarizing_probability=0.25,
        controlled_unitary_depolarizing_allowed_phase_bits=(1, 3),
    )
    bits, phase_estimate, final_work_state = kitaev_module.iterative_phase_estimation(
        initial_work_state=initial_work_state,
        controlled_power_factory=factory,
        num_bits=3,
        rng=np.random.default_rng(123),
        error_config=error_config,
    )

    assert len(calls) == 2
    assert all(call == error_config for call in calls)
    assert bits == [0, 0, 0]
    assert np.isclose(phase_estimate, 0.0)
    np.testing.assert_allclose(final_work_state, np.array([1.0 + 0.0j]))


def test_feedback_angle_scales_each_inverse_qft_rotation():
    bits = [1, 1, 0, 1]
    ideal = feedback_angle(bits, 1)
    noisy = feedback_angle(bits, 1, coherent_overrotation=0.2)

    assert np.isclose(noisy, 1.2 * ideal)
    assert np.isclose(
        inverse_qft_feedback_rotation_angle(1, 4, 0.2),
        1.2 * (-2.0 * np.pi / 16),
    )


def test_iterative_phase_estimation_passes_coherent_error_to_feedback(monkeypatch):
    calls = []
    original_feedback_angle = kitaev_module.feedback_angle

    def tracking_feedback_angle(bits, j, coherent_overrotation=0.0):
        calls.append(coherent_overrotation)
        return original_feedback_angle(bits, j, coherent_overrotation)

    monkeypatch.setattr(kitaev_module, "feedback_angle", tracking_feedback_angle)

    iterative_phase_estimation(
        initial_work_state=np.array([1.0 + 0.0j]),
        controlled_power_factory=make_phase_operator_factory(0.0),
        num_bits=4,
        rng=np.random.default_rng(123),
        error_config=ErrorConfig(inverse_qft_coherent_overrotation=0.2),
    )

    assert calls == [0.2, 0.2, 0.2]


def test_standard_and_kitaev_coherent_iqft_distributions_match():
    num_bits = 4
    phase = 0.37
    coherent_overrotation = 0.15
    Q = 2**num_bits
    labels = np.arange(Q)
    phase_state = np.exp(2j * np.pi * labels * phase) / np.sqrt(Q)
    standard_state = apply_inverse_qft_gatewise_to_control(
        phase_state,
        num_bits,
        coherent_overrotation=coherent_overrotation,
    )
    standard_probabilities = np.abs(standard_state) ** 2

    kitaev_probabilities = np.zeros(Q)

    def add_branches(j, bits, branch_probability):
        if j == 0:
            label = sum(
                bit * (2 ** (num_bits - 1 - index)) for index, bit in enumerate(bits)
            )
            kitaev_probabilities[label] += branch_probability
            return

        angle = 2.0 * np.pi * (2 ** (j - 1)) * phase + feedback_angle(
            bits,
            j,
            coherent_overrotation=coherent_overrotation,
        )
        step_probabilities = (
            np.cos(angle / 2.0) ** 2,
            np.sin(angle / 2.0) ** 2,
        )
        for bit, probability in enumerate(step_probabilities):
            next_bits = list(bits)
            next_bits[j - 1] = bit
            add_branches(
                j - 1,
                next_bits,
                branch_probability * probability,
            )

    add_branches(num_bits, [None] * num_bits, 1.0)
    np.testing.assert_allclose(
        kitaev_probabilities,
        standard_probabilities,
        atol=1e-12,
    )


class TrackingKitaevRng:
    def __init__(self, seed=123):
        self.base_rng = np.random.default_rng(seed)
        self.normal_calls = []

    def normal(self, location, scale):
        self.normal_calls.append((location, scale))
        return 0.0

    def choice(self, *args, **kwargs):
        return self.base_rng.choice(*args, **kwargs)


def test_iterative_phase_estimation_samples_t_minus_one_compiled_rotation_errors():
    num_bits = 4
    sigma = 0.125
    rng = TrackingKitaevRng()

    iterative_phase_estimation(
        initial_work_state=np.array([1.0 + 0.0j]),
        controlled_power_factory=make_phase_operator_factory(0.0),
        num_bits=num_bits,
        rng=rng,
        error_config=ErrorConfig(inverse_qft_single_qubit_angle_error_stddev=sigma),
    )

    assert rng.normal_calls == [(0.0, sigma)] * (num_bits - 1)


def test_kitaev_feedback_angle_error_is_additive_in_radians():
    class FixedNormalRng:
        def normal(self, location, scale):
            assert location == 0.0
            assert scale == 0.2
            return -0.03

    actual = apply_inverse_qft_feedback_angle_error(
        0.4,
        error_config=ErrorConfig(inverse_qft_single_qubit_angle_error_stddev=0.2),
        rng=FixedNormalRng(),
    )

    assert np.isclose(actual, 0.37)


def test_kitaev_rejects_standard_two_qubit_angle_error_model():
    with pytest.raises(ValueError, match="two-qubit angle noise"):
        iterative_phase_estimation(
            initial_work_state=np.array([1.0 + 0.0j]),
            controlled_power_factory=make_phase_operator_factory(0.0),
            num_bits=1,
            error_config=ErrorConfig(inverse_qft_two_qubit_angle_error_stddev=0.1),
        )
