# -*- coding: utf-8 -*-
"""
Created on Friday Dec 04, 2026

State-vector core: every gate against a dense reference, on every backend
"""
import numpy as np
import pytest
from Qsun import Qbackend
from Qsun.Qcircuit import Qubit
from Qsun.Qwave import Wavefunction
from Qsun import Qgates
from Qsun.Qgates import H, X, RX, CNOT, OR, Unitary, Diagonal
from Qsun.Qmeas import (measure_all, measure_one, collapse_one, pauli_expectation, register_probabilities,
                        measure_register, pauli_string_expectation)
from reference import random_circuit, run, gate_matrix

_PAULI = {'I': np.eye(2), 'X': np.array([[0, 1], [1, 0]]), 'Y': np.array([[0, -1j], [1j, 0]]), 'Z': np.diag([1, -1])}

@pytest.mark.parametrize('n', [1, 2, 3, 5])
@pytest.mark.parametrize('dtype', [complex, np.complex64])
def test_random_circuits(backend, n, dtype):
    rng = np.random.default_rng(100*n)
    for trial in range(4):
        circuit, psi = run(random_circuit(rng, n, 16), n, dtype)
        amplitude = np.asarray(circuit.amplitude)
        assert amplitude.dtype == dtype
        assert np.allclose(amplitude, psi, atol=1e-9 if dtype is complex else 3e-4)

def test_large_register_matches_numpy(backend):
    """15 qubits: multithreaded kernels (numba) and thread-pool blocks (numpy threads > 1)"""
    n = 15
    ops = random_circuit(np.random.default_rng(7), n, 25)
    circuit = Qubit(n)
    for name, args in ops:
        getattr(Qgates, name)(circuit, *args)
    result = np.array(circuit.amplitude)
    settings = Qbackend.get_backend()
    Qbackend.set_backend('numpy', threads=1, fusion=False)
    reference = Qubit(n)
    for name, args in ops:
        getattr(Qgates, name)(reference, *args)
    Qbackend.set_backend(settings['name'], threads=settings['threads'], fusion=settings['fusion'])
    assert np.allclose(result, reference.amplitude, atol=1e-9)
    assert abs(np.linalg.norm(result) - 1) < 1e-9

def test_measurements(backend):
    rng = np.random.default_rng(3)
    n = 4
    circuit, psi = run(random_circuit(rng, n, 20), n)
    probs = np.abs(psi)**2
    assert np.allclose(circuit.probabilities(), probs)
    tensor = probs.reshape([2]*n)
    for q in range(n):
        p0 = tensor.take(0, axis=q).sum()
        assert abs(measure_one(circuit, q)[0] - p0) < 1e-9
        for pauli in 'XYZ':
            string = 'I'*q + pauli + 'I'*(n - q - 1)
            assert abs(pauli_expectation(circuit, q, pauli) - pauli_string_expectation(circuit, string)) < 1e-9
    marginal = register_probabilities(circuit, [3, 1])
    expected = tensor.sum(axis=(0, 2)).T.reshape(-1)            # axes (1, 3) -> order (3, 1)
    assert np.allclose(marginal, expected)
    for string in ['XYZI', 'ZZZZ', 'IYIY', 'XXXX']:
        P = np.array([[1.0]])
        for ch in string:
            P = np.kron(P, _PAULI[ch])
        assert abs(pauli_string_expectation(circuit, string) - np.vdot(psi, P @ psi).real) < 1e-9
    states, counts = measure_all(circuit, 2000)
    assert counts.sum() == 2000 and all(len(s) == n for s in states)
    states, counts = measure_register(circuit, [0, 2], 500)
    assert counts.sum() == 500 and all(len(s) == 2 for s in states)

def test_collapse(backend):
    for trial in range(10):
        circuit = Qubit(2)
        H(circuit, 0)
        CNOT(circuit, 0, 1)
        outcome = collapse_one(circuit, 0)
        assert outcome in (0, 1)
        expected = np.zeros(4)
        expected[3*outcome] = 1                                 # Bell state: |00> or |11>
        assert np.allclose(circuit.amplitude, expected)
        assert collapse_one(circuit, 1) == outcome

def test_gate_log_has_every_gate(backend):
    ops = random_circuit(np.random.default_rng(11), 4, 60)
    circuit, psi = run(ops, 4)
    assert len(circuit.visual) == len(ops)

def test_errors():
    circuit = Qubit(3)
    with pytest.raises(TypeError):
        H(circuit, 3)
    with pytest.raises(TypeError):
        H(circuit, -1)
    with pytest.raises(TypeError):
        CNOT(circuit, 1, 1)
    with pytest.raises(TypeError):
        OR(circuit, 0, 0, 1)
    with pytest.raises(TypeError):
        Unitary(circuit, [0, 1], np.eye(2))
    with pytest.raises(TypeError):
        Unitary(circuit, [0], np.eye(2), controls=[0])
    with pytest.raises(TypeError):
        Diagonal(circuit, np.ones(4))
    with pytest.raises(TypeError):
        register_probabilities(circuit, [0, 0])
    with pytest.raises(TypeError):
        pauli_string_expectation(circuit, 'XX')
    assert np.allclose(circuit.amplitude, [1] + [0]*7)          # nothing was applied

def test_copy_is_independent(backend):
    circuit = Qubit(3)
    H(circuit, 0)
    RX(circuit, 1, 0.4)
    clone = circuit.copy()
    X(clone, 2)
    assert len(circuit.visual) == 2 and len(clone.visual) == 3
    assert abs(circuit.probabilities()[1::2].sum()) < 1e-12     # qubit 2 of the original is still |0>
    assert abs(clone.probabilities()[1::2].sum() - 1) < 1e-12

def test_custom_start_state(backend):
    psi = np.array([0.6, 0, 0, 0.8j])
    circuit = Wavefunction(None, psi.copy())
    CNOT(circuit, 0, 1)
    H(circuit, 0)
    expected = gate_matrix(2, 'H', (0,)) @ gate_matrix(2, 'CNOT', (0, 1)) @ psi
    assert np.allclose(circuit.amplitude, expected)
