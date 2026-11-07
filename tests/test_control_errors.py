"""Independent dense-circuit checks of the standard-to-Kitaev fault mapping."""

from itertools import product
from pathlib import Path
import re
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest

from shor_common import ControlError, ErrorConfig, control_error_locations
from shor_common.control_errors import control_error_location, validate_control_errors
from shor_common.errors import validate_error_config
from shor_common.shor_utils import make_controlled_power_factory
from shor_one_qubit.kitaev_pe import (
    iterative_pe_round_state,
    iterative_phase_estimation,
)
import shor_standard.phase_estimation as standard
from shor_standard.shor import shor_order_finding_attempt


PAULIS = {
    "X": np.array([[0, 1], [1, 0]], complex),
    "Y": np.array([[0, -1j], [1j, 0]], complex),
    "Z": np.diag([1, -1]).astype(complex),
}
H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)


def lift(gate, k, t):
    out = np.ones((1, 1), complex)
    for wire in range(1, t + 1):
        out = np.kron(out, gate if wire == k else np.eye(2))
    return out


def generic_instance():
    unitary = H @ np.diag(np.exp(2j * np.pi * np.array([0.137, 0.371]))) @ H
    work = np.array([1, 0.4j], complex)
    return unitary, work / np.linalg.norm(work)


def factory(unitary):
    return lambda power: np.linalg.matrix_power(unitary, power)


def all_faults(t):
    for pauli in PAULIS:
        for case in (1, 2):
            for k in range(1, t + 1):
                yield ControlError(case, k, pauli)
        for k, local_index in product(range(1, t + 1), repeat=2):
            yield ControlError(3, k, pauli, local_index)


def dense_standard(unitary, work, t, errors, epsilon=0.0):
    """Reference using Kronecker matrices and independent local gate counters."""
    Q = 2**t
    bitstrings = [tuple(map(int, f"{x:0{t}b}")) for x in range(Q)]
    state = np.tile(work, (Q, 1)) / np.sqrt(Q)

    def insert(state, case, k, local_index=None):
        for error in errors:
            if (error.case, error.k, error.l) == (case, k, local_index):
                state = lift(PAULIS[error.pauli], k, t) @ state
        return state

    for k in range(1, t + 1):
        state = insert(state, 1, k)
        power = np.linalg.matrix_power(unitary, 2 ** (t - k))
        state = np.array(
            [
                power @ row if bits[k - 1] else row
                for bits, row in zip(bitstrings, state)
            ]
        )
    for k in range(1, t + 1):
        state = insert(state, 2, k)
    reversal = [int("".join(map(str, bits[::-1])), 2) for bits in bitstrings]
    state = state[reversal]
    counts = [0] * t

    def gate(state, matrix, wires):
        for k in wires:
            counts[k - 1] += 1
            state = insert(state, 3, k, counts[k - 1])
        return matrix @ state

    for k in range(t, 0, -1):
        for partner in range(t, k, -1):
            angle = -(1 + epsilon) * 2 * np.pi / 2 ** (partner - k + 1)
            diagonal = [
                np.exp(1j * angle * bits[k - 1] * bits[partner - 1])
                for bits in bitstrings
            ]
            state = gate(state, np.diag(diagonal), (k, partner))
        state = gate(state, lift(H, k, t), (k,))
    assert counts == [t] * t
    return state


def dense_iterative(unitary, work, t, errors, epsilon=0.0):
    """Reference using a 2M vector, explicit matrices, and all measurement branches."""
    M = len(work)
    branches = np.zeros((2**t, M), complex)

    def insert(state, case, k, local_index=None):
        for error in errors:
            if (error.case, error.k, error.l) == (case, k, local_index):
                state = np.kron(PAULIS[error.pauli], np.eye(M)) @ state
        return state

    def visit(k, bits, work):
        if k == 0:
            branches[int("".join(map(str, bits)), 2)] = work
            return
        state = np.kron(np.array([1, 1]) / np.sqrt(2), work)
        state = insert(state, 1, t + 1 - k)
        state[M:] = np.linalg.matrix_power(unitary, 2 ** (k - 1)) @ state[M:]
        state = insert(state, 2, t + 1 - k)
        for local_index, partner in enumerate(range(t, k, -1), 1):
            state = insert(state, 3, k, local_index)
            angle = (
                -(1 + epsilon) * 2 * np.pi * bits[partner - 1] / 2 ** (partner - k + 1)
            )
            state[M:] *= np.exp(1j * angle)
        state = insert(state, 3, k, t - k + 1)
        state = np.kron(H, np.eye(M)) @ state
        for local_index in range(t - k + 2, t + 1):
            state = insert(state, 3, k, local_index)
        for bit in (0, 1):
            next_bits = bits.copy()
            next_bits[k - 1] = bit
            visit(k - 1, next_bits, state[bit * M : (bit + 1) * M].copy())

    visit(t, [0] * t, work)
    return branches


def production_standard(unitary, work, t, errors, epsilon=0.0):
    captured = []

    def measure(state, rng=None):
        captured.append(state.copy())
        p = np.sum(np.abs(state) ** 2, axis=1)
        y = int(np.argmax(p))
        return y, state[y] / np.sqrt(p[y])

    with patch.object(standard, "measure_control_register", measure):
        standard.standard_phase_estimation(
            work,
            factory(unitary),
            t,
            rng=np.random.default_rng(2),
            error_config=ErrorConfig(
                control_errors=errors, inverse_qft_coherent_overrotation=epsilon
            ),
        )
    return captured[0]


def production_iterative(unitary, work, t, errors, epsilon=0.0):
    branches = np.zeros((2**t, len(work)), complex)
    config = ErrorConfig(
        control_errors=errors, inverse_qft_coherent_overrotation=epsilon
    )

    def visit(k, bits, work):
        if not k:
            branches[int("".join(map(str, bits)), 2)] = work
            return
        state = iterative_pe_round_state(
            work,
            np.linalg.matrix_power(unitary, 2 ** (k - 1)),
            k,
            t,
            bits,
            error_config=config,
        )
        for bit in (0, 1):
            next_bits = bits.copy()
            next_bits[k - 1] = bit
            visit(k - 1, next_bits, state[bit])

    visit(t, [None] * t, work)
    return branches


@pytest.mark.parametrize("t", [1, 2, 3, 4, 5])
def test_every_single_fault_against_independent_dense_circuits(t):
    unitary, work = generic_instance()
    for error in all_faults(t):
        errors = (error,)
        expected_std = dense_standard(unitary, work, t, errors)
        expected_kit = dense_iterative(unitary, work, t, errors)
        np.testing.assert_allclose(
            production_standard(unitary, work, t, errors),
            expected_std,
            atol=2e-12,
            err_msg=str(error),
        )
        np.testing.assert_allclose(
            production_iterative(unitary, work, t, errors),
            expected_kit,
            atol=2e-12,
            err_msg=str(error),
        )
        different_site = error.case == 3 and error.l >= t - error.k + 3
        if not different_site or error.pauli == "Z":
            np.testing.assert_allclose(
                expected_std, expected_kit, atol=2e-12, err_msg=str(error)
            )


@pytest.mark.parametrize("pauli", ["X", "Y", "Z"])
def test_exactly_the_expected_four_bit_sites_can_differ(pauli):
    unitary, work = generic_instance()
    different = []
    for error in all_faults(4):
        if error.pauli != pauli:
            continue
        std = production_standard(unitary, work, 4, (error,))
        kit = production_iterative(unitary, work, 4, (error,))
        if not np.allclose(
            np.sum(abs(std) ** 2, axis=1), np.sum(abs(kit) ** 2, axis=1)
        ):
            different.append(control_error_location(error, 4)["site_label"])
    assert different == ([] if pauli == "Z" else [12, 15, 16])


@pytest.mark.parametrize("seed", range(10))
def test_mixed_and_repeated_faults_retain_order(seed):
    unitary, work = generic_instance()
    rng = np.random.default_rng(seed)
    candidates = list(all_faults(4))
    errors = tuple(candidates[int(i)] for i in rng.integers(len(candidates), size=12))
    # Include duplicate faults at one original site, in a noncommuting order.
    errors += (ControlError(3, 4, "X", 3), ControlError(3, 4, "Y", 3))
    for epsilon in (0.0, 0.13):
        np.testing.assert_allclose(
            production_standard(unitary, work, 4, errors, epsilon),
            dense_standard(unitary, work, 4, errors, epsilon),
            atol=2e-12,
        )
        np.testing.assert_allclose(
            production_iterative(unitary, work, 4, errors, epsilon),
            dense_iterative(unitary, work, 4, errors, epsilon),
            atol=2e-12,
        )


@pytest.mark.parametrize("N,a", [(15, 2), (21, 11)])
def test_modular_unitary_mapping(N, a):
    M = 2 ** (N - 1).bit_length()
    op = make_controlled_power_factory(a, N)(1)
    unitary = np.column_stack([op(row) for row in np.eye(M)])
    work = np.eye(M, dtype=complex)[1]
    for error in all_faults(4):
        std = production_standard(unitary, work, 4, (error,))
        kit = production_iterative(unitary, work, 4, (error,))
        np.testing.assert_allclose(
            std, dense_standard(unitary, work, 4, (error,)), atol=2e-12
        )
        np.testing.assert_allclose(
            kit, dense_iterative(unitary, work, 4, (error,)), atol=2e-12
        )


class ForcedOutcomeRng:
    def __init__(self, bits):
        self.bits = iter(reversed(bits))
        self.probability = 1.0

    def choice(self, values, p):
        bit = next(self.bits)
        self.probability *= p[bit]
        return bit


def test_actual_iterative_sampler_uses_faults_before_measurement_and_feedback():
    unitary, work = generic_instance()
    errors = (
        ControlError(1, 2, "Y"),
        ControlError(2, 4, "X"),
        ControlError(3, 4, "X", 3),
        ControlError(3, 2, "Y", 2),
    )
    expected = dense_iterative(unitary, work, 4, errors)
    for label, branch in enumerate(expected):
        bits = list(map(int, f"{label:04b}"))
        rng = ForcedOutcomeRng(bits)
        measured, phase, final = iterative_phase_estimation(
            work,
            factory(unitary),
            4,
            rng=rng,
            error_config=ErrorConfig(control_errors=errors),
        )
        probability = np.vdot(branch, branch).real
        assert measured == bits
        assert phase == label / 16
        assert rng.probability == pytest.approx(probability)
        np.testing.assert_allclose(final, branch / np.sqrt(probability), atol=2e-12)


def test_explicit_bitflip_mask_preserves_quantum_faults_and_work_state():
    unitary, work = generic_instance()
    errors = (
        ControlError(1, 3, "Z"),
        ControlError(2, 2, "Y"),
        ControlError(3, 4, "X", 3),
    )
    expected = dense_standard(unitary, work, 4, errors)
    probabilities = np.sum(abs(expected) ** 2, axis=1)

    class MeasurementRng:
        def choice(self, labels, p):
            np.testing.assert_allclose(p, probabilities, atol=2e-12)
            return 5

    bits, phase, final = standard.standard_phase_estimation_with_bitflip_mask(
        work,
        factory(unitary),
        4,
        measurement_bitflip_mask=[True, False, True, False],
        measurement_rng=MeasurementRng(),
        error_config=ErrorConfig(control_errors=errors),
    )
    assert bits == [1, 1, 1, 1]  # quantum outcome 0101, then classical mask 1010
    assert phase == 15 / 16
    np.testing.assert_allclose(
        final, expected[5] / np.sqrt(probabilities[5]), atol=2e-12
    )


def test_identity_control_fault_preserves_existing_compiled_gaussian_noise_model():
    unitary, work = generic_instance()
    baseline = ErrorConfig(
        inverse_qft_coherent_overrotation=0.12,
        inverse_qft_single_qubit_angle_error_stddev=0.15,
    )
    with_fault = ErrorConfig(
        inverse_qft_coherent_overrotation=0.12,
        inverse_qft_single_qubit_angle_error_stddev=0.15,
        control_errors=(ControlError(1, 2, "X"),),  # X|+> = |+>
    )

    class TrackingRng:
        def __init__(self, seed):
            self.base = np.random.default_rng(seed)
            self.draws = []

        def normal(self, location, scale):
            value = self.base.normal(location, scale)
            self.draws.append(value)
            return value

        def choice(self, *args, **kwargs):
            return self.base.choice(*args, **kwargs)

    for seed in range(5):
        clean_rng, fault_rng = TrackingRng(seed), TrackingRng(seed)
        clean = iterative_phase_estimation(
            work, factory(unitary), 4, clean_rng, baseline
        )
        fault = iterative_phase_estimation(
            work, factory(unitary), 4, fault_rng, with_fault
        )
        assert fault[:2] == clean[:2]
        assert fault_rng.draws == clean_rng.draws
        assert len(fault_rng.draws) == 3
        np.testing.assert_allclose(fault[2], clean[2], atol=2e-12)


def test_catalogue_and_serialization():
    locations = control_error_locations(4)
    assert [item["site_label"] for item in locations] == list(range(1, 25))
    assert [item["region"] for item in locations[12:16]] == ["3A", "3B", "3B", "3B"]
    assert [item["kitaev_round"] for item in locations[16:20]] == [4, 3, 2, 1]
    errors = [ControlError(1, 2, "x"), ControlError(3, 4, "Z", 3)]
    for readout in (False, True):
        config = validate_error_config(
            ErrorConfig(
                control_errors=errors,
                measurement_bitflip=readout,
                measurement_bitflip_probability=0.2 if readout else None,
            )
        )
        assert config.control_errors == tuple(errors)
        assert config.to_dict()["control_errors"] == [
            error.to_dict() for error in errors
        ]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"case": 0, "k": 1, "pauli": "X"},
        {"case": True, "k": 1, "pauli": "X"},
        {"case": 1, "k": 0, "pauli": "X"},
        {"case": 1, "k": 1.0, "pauli": "X"},
        {"case": 1, "k": 1, "pauli": "A"},
        {"case": 2, "k": 1, "pauli": "X", "l": 2},
        {"case": 3, "k": 1, "pauli": "X"},
        {"case": 3, "k": 1, "pauli": "X", "l": 0},
    ],
)
def test_reject_invalid_specifications(kwargs):
    with pytest.raises(ValueError):
        ControlError(**kwargs)


@pytest.mark.parametrize("error", [ControlError(1, 5, "X"), ControlError(3, 1, "X", 5)])
def test_reject_out_of_range_at_both_simulators(error):
    unitary, work = generic_instance()
    config = ErrorConfig(control_errors=(error,))
    with pytest.raises(ValueError):
        standard.standard_phase_estimation(
            work, factory(unitary), 4, error_config=config
        )
    with pytest.raises(ValueError):
        iterative_phase_estimation(work, factory(unitary), 4, error_config=config)
    with pytest.raises(ValueError):
        validate_control_errors((error,), 4)


@pytest.mark.parametrize("backend", ["analytic", "eigenphase"])
def test_order_based_backends_reject_control_faults(backend):
    with pytest.raises(ValueError, match="statevector"):
        shor_order_finding_attempt(
            15,
            2,
            4,
            standard_backend=backend,
            error_config=ErrorConfig(control_errors=(ControlError(1, 1, "X"),)),
        )


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("script", ["main.py", "standard_shor.py"])
def test_cli_prints_all_cases_and_elapsed_time(script):
    args = [
        "--control-error-case1",
        "2",
        "X",
        "--control-error-case1",
        "4",
        "Z",
        "--control-error-case2",
        "3",
        "Y",
        "--control-error-case3",
        "4",
        "3",
        "X",
        "--control-error-case3",
        "2",
        "2",
        "Z",
    ]
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / script),
            "21",
            "--a",
            "11",
            "--bits",
            "4",
            "--seed",
            "2",
            *args,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    for region in ("1", "2", "3A", "3B"):
        assert f"Case {region}:\n" in completed.stdout
    for label in (18, 20, 23, 15, 6):
        assert f"site {label}:" in completed.stdout
    assert "Kitaev round 3, before CU" in completed.stdout
    assert re.search(r"time_taken_seconds: \d+\.\d+", completed.stdout)


@pytest.mark.parametrize("script", ["main.py", "standard_shor.py"])
@pytest.mark.parametrize(
    "args",
    [
        ["--control-error-case1", "5", "X"],
        ["--control-error-case3", "1", "5", "X"],
        ["--control-error-case2", "1", "Q"],
    ],
)
def test_cli_rejects_invalid_faults_without_traceback(script, args):
    completed = subprocess.run(
        [sys.executable, str(ROOT / script), "21", "--bits", "4", *args],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 2
    assert "error:" in completed.stderr
    assert "Traceback" not in completed.stderr
