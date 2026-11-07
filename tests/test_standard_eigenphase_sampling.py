import numpy as np

from shor_standard.analytic_sampling import (
    qpe_outcome_probability,
    sample_qpe_bits_for_eigenphase_sequential,
    sample_standard_phase_bits_from_order_eigenphase,
)
from shor_standard.phase_estimation import (
    apply_controlled_power_superposition,
    apply_inverse_qft_to_control,
    control_register_probabilities,
)


def bits_to_integer(bits):
    value = 0
    for bit in bits:
        value = (2 * value) + bit
    return value


def make_phase_operator_factory(phi: float):
    def factory(power: int):
        def work_op(work_state: np.ndarray) -> np.ndarray:
            return np.exp(2j * np.pi * power * phi) * work_state

        return work_op

    return factory


def test_power_of_two_eigenphases_are_exact():
    expected_by_numerator = {
        0: [0, 0, 0, 0],
        1: [0, 1, 0, 0],
        2: [1, 0, 0, 0],
        3: [1, 1, 0, 0],
    }

    for numerator, expected_bits in expected_by_numerator.items():
        assert sample_qpe_bits_for_eigenphase_sequential(
            eigenphase_numerator=numerator,
            order=4,
            num_control_qubits=4,
            rng=np.random.default_rng(123),
        ) == expected_bits


def test_sampled_distribution_matches_formula_and_statevector():
    order = 3
    eigenphase_numerator = 1
    num_control_qubits = 4
    num_trials = 40_000

    state = apply_controlled_power_superposition(
        initial_work_state=np.array([1.0 + 0.0j]),
        controlled_power_factory=make_phase_operator_factory(
            eigenphase_numerator / order
        ),
        num_control_qubits=num_control_qubits,
    )
    state = apply_inverse_qft_to_control(state, num_control_qubits)
    statevector_probabilities = control_register_probabilities(state)
    formula_probabilities = np.array([
        qpe_outcome_probability(
            y=y,
            eigenphase_numerator=eigenphase_numerator,
            order=order,
            num_control_qubits=num_control_qubits,
        )
        for y in range(2**num_control_qubits)
    ])
    np.testing.assert_allclose(
        statevector_probabilities,
        formula_probabilities,
        atol=1e-14,
    )

    counts = np.zeros(2**num_control_qubits, dtype=int)
    rng = np.random.default_rng(123)
    for _ in range(num_trials):
        bits = sample_qpe_bits_for_eigenphase_sequential(
            eigenphase_numerator=eigenphase_numerator,
            order=order,
            num_control_qubits=num_control_qubits,
            rng=rng,
        )
        counts[bits_to_integer(bits)] += 1

    np.testing.assert_allclose(
        counts / num_trials,
        statevector_probabilities,
        atol=0.006,
    )


def test_measurement_flips_are_applied_only_to_final_bits():
    bits, phase_estimate, clean_y, eigenphase_numerator = (
        sample_standard_phase_bits_from_order_eigenphase(
            order=1,
            num_control_qubits=4,
            rng=np.random.default_rng(123),
            measurement_bitflip_mask=[False, True, False, False],
        )
    )

    assert bits == [0, 1, 0, 0]
    assert phase_estimate == 0.25
    assert clean_y == 0
    assert eigenphase_numerator == 0
