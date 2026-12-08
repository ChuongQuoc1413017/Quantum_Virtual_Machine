# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 08, 2026

Core simulator: gates against their matrices, measurements, wavefunction helpers, backends
"""
import cmath
import numpy as np
import pytest
from Qsun.Qcircuit import Qubit
from Qsun.Qwave import Wavefunction, basis_states
from Qsun import Qgates as G
from Qsun.Qmeas import (measure_all, measure_one, collapse_one, pauli_expectation, register_probabilities,
                        measure_register, pauli_string_expectation)
from Qsun.Qverify import circuit_unitary, unitary_distance

I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1]).astype(complex)
H = np.array([[1, 1], [1, -1]])/np.sqrt(2)

def kron(*ms):
    out = np.array([[1.0 + 0j]])
    for m in ms:
        out = np.kron(out, m)
    return out

def controlled(U, n_controls=1):
    d = len(U)
    M = np.eye(d*2**n_controls, dtype=complex)
    M[-d:, -d:] = U
    return M

def rx(t): return np.array([[np.cos(t/2), -1j*np.sin(t/2)], [-1j*np.sin(t/2), np.cos(t/2)]])
def ry(t): return np.array([[np.cos(t/2), -np.sin(t/2)], [np.sin(t/2), np.cos(t/2)]])
def rz(t): return np.diag([np.exp(-1j*t/2), np.exp(1j*t/2)])

SINGLE = [(lambda w: G.H(w, 0), H), (lambda w: G.X(w, 0), X), (lambda w: G.Y(w, 0), Y), (lambda w: G.Z(w, 0), Z),
          (lambda w: G.S(w, 0), np.diag([1, 1j])), (lambda w: G.T(w, 0), np.diag([1, cmath.exp(1j*np.pi/4)])),
          (lambda w: G.Xsquare(w, 0), np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]])/2),
          (lambda w: G.RX(w, 0, 0.7), rx(0.7)), (lambda w: G.RY(w, 0, -1.1), ry(-1.1)), (lambda w: G.RZ(w, 0, 2.3), rz(2.3)),
          (lambda w: G.Phase(w, 0, 0.4), np.diag([1, np.exp(0.4j)]))]

@pytest.mark.parametrize('gate, matrix', SINGLE)
def test_single_qubit_gates(gate, matrix):
    assert np.allclose(circuit_unitary(gate, 1), matrix)

def test_gate_acts_on_the_right_qubit():
    # qubit 0 is the most significant bit
    assert np.allclose(circuit_unitary(lambda w: G.X(w, 0), 2), kron(X, I2))
    assert np.allclose(circuit_unitary(lambda w: G.X(w, 1), 2), kron(I2, X))

TWO = [(lambda w: G.CNOT(w, 0, 1), controlled(X)), (lambda w: G.CRX(w, 0, 1, 0.3), controlled(rx(0.3))),
       (lambda w: G.CRY(w, 0, 1, 0.3), controlled(ry(0.3))), (lambda w: G.CRZ(w, 0, 1, 0.3), controlled(rz(0.3))),
       (lambda w: G.CPhase(w, 0, 1, 0.3), controlled(np.diag([1, np.exp(0.3j)]))),
       (lambda w: G.SWAP(w, 0, 1), np.eye(4)[[0, 2, 1, 3]]),
       (lambda w: G.ISWAP(w, 0, 1), np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]])),
       (lambda w: G.SISWAP(w, 0, 1), np.array([[1, 0, 0, 0], [0, 2**-0.5, 1j*2**-0.5, 0], [0, 1j*2**-0.5, 2**-0.5, 0], [0, 0, 0, 1]]))]

@pytest.mark.parametrize('gate, matrix', TWO)
def test_two_qubit_gates(gate, matrix):
    assert np.allclose(circuit_unitary(gate, 2), matrix)

def test_reversed_control():
    reversed_cnot = kron(I2, np.diag([1, 0])) + kron(X, np.diag([0, 1]))
    assert np.allclose(circuit_unitary(lambda w: G.CNOT(w, 1, 0), 2), reversed_cnot)

def test_three_qubit_gates():
    assert np.allclose(circuit_unitary(lambda w: G.CCNOT(w, 0, 1, 2), 3), controlled(X, 2))
    OR = np.eye(8)[[0, 1, 3, 2, 5, 4, 7, 6]]                       # target flipped unless both controls are 0
    assert np.allclose(circuit_unitary(lambda w: G.OR(w, 0, 1, 2), 3), OR)
    fredkin = np.eye(8)[[0, 1, 2, 3, 4, 6, 5, 7]]
    assert np.allclose(circuit_unitary(lambda w: G.CSWAP(w, 0, 1, 2), 3), fredkin)

def test_unitary_permutation_diagonal():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(4, 4)) + 1j*rng.normal(size=(4, 4))
    U, _ = np.linalg.qr(A)
    assert np.allclose(circuit_unitary(lambda w: G.Unitary(w, [1, 2], U), 3), kron(I2, U))
    assert np.allclose(circuit_unitary(lambda w: G.CUnitary(w, 0, [1], H), 2), controlled(H))
    perm = [2, 0, 3, 1]
    P = np.zeros((4, 4)); P[perm, np.arange(4)] = 1
    assert np.allclose(circuit_unitary(lambda w: G.Permutation(w, [0, 1], perm), 2), P)
    d = np.exp(1j*np.arange(4))
    assert np.allclose(circuit_unitary(lambda w: G.Diagonal(w, d), 2), np.diag(d))

def test_every_gate_is_logged_and_replayable():
    """drawings, density matrices, OpenQASM and Qverify all read the gate log: it must describe the circuit"""
    from Qsun.Qverify import replay
    from Qsun.Qnoise import density_matrix
    from Qsun.Qalgorithms import phase_oracle, diffusion
    c = Qubit(4)
    G.H(c, 0); G.X(c, 1); G.Y(c, 2); G.Z(c, 3); G.S(c, 0); G.T(c, 1); G.Xsquare(c, 2); G.RX(c, 0, .3); G.RY(c, 1, .2)
    G.RZ(c, 2, .1); G.Phase(c, 3, .5); G.CNOT(c, 0, 1); G.CCNOT(c, 0, 1, 2); G.OR(c, 0, 1, 3); G.CRX(c, 0, 1, .2)
    G.CRY(c, 1, 2, .3); G.CRZ(c, 2, 3, .4); G.CPhase(c, 3, 0, .5); G.SWAP(c, 0, 3); G.CSWAP(c, 0, 1, 2); G.ISWAP(c, 1, 2)
    G.SISWAP(c, 2, 3); G.Unitary(c, [0, 1], np.eye(4)[[1, 0, 3, 2]]); G.CUnitary(c, 0, [2], X)
    G.Permutation(c, [1, 2], [1, 2, 3, 0]); G.Diagonal(c, np.exp(1j*np.arange(16))); phase_oracle(c, [3]); diffusion(c)
    w = Qubit(4)
    replay(c.visual, w)
    assert abs(np.vdot(w.amplitude, c.amplitude))**2 == pytest.approx(1)
    assert density_matrix(c).fidelity(c) == pytest.approx(1)
    assert 'OR' in c.circuit_text(max_width=None)

def test_invalid_gates():
    w = Qubit(2)
    with pytest.raises(TypeError):
        G.CNOT(w, 0, 0)
    with pytest.raises(TypeError):
        G.H(w, 5)
    with pytest.raises(TypeError):
        G.Unitary(w, [0], np.eye(4))

def test_measurement_functions():
    w = Qubit(3)
    G.H(w, 0); G.CNOT(w, 0, 1); G.X(w, 2)
    assert np.allclose(w.probabilities(), [0, 0.5, 0, 0, 0, 0, 0, 0.5])
    assert np.allclose(measure_one(w, 0), [0.5, 0.5])
    assert np.allclose(register_probabilities(w, [2, 0]), [0, 0, 0.5, 0.5])
    states, counts = measure_all(w, 1000)
    assert set(states) <= {'001', '111'} and counts.sum() == 1000
    states, counts = measure_register(w, [0, 1], 500)
    assert set(states) <= {'00', '11'}
    assert pauli_expectation(w, 2, 'Z') == pytest.approx(-1)
    assert pauli_string_expectation(w, 'ZZI') == pytest.approx(1)
    assert pauli_string_expectation(w, 'XXI') == pytest.approx(1)
    assert pauli_string_expectation(w, 'YYI') == pytest.approx(-1)
    collapse_one(w, 0)
    p = np.asarray(w.probabilities())
    assert np.isclose(p.sum(), 1)
    assert np.isclose(p[1], 1) or np.isclose(p[7], 1)          # collapsed onto |001> or |111>

def test_wavefunction_helpers():
    assert list(basis_states(2)) == ['00', '01', '10', '11']
    w = Qubit(2)
    G.H(w, 0)
    assert w.qubit_num == 2
    assert '|00>' in w.print_state()
    assert 'H' in w.circuit_text()
    assert 'h q[0];' in w.to_qasm()

def test_depolarizing_E_keeps_norm():
    w = Qubit(2); G.H(w, 0); G.CNOT(w, 0, 1)
    G.E_all(w, 0.1, 2)
    assert np.isclose(np.sum(w.probabilities()), 1)

def _random_circuit(w, seed=0):
    rng = np.random.default_rng(seed)
    n = w.qubit_num
    for layer in range(6):
        for q in range(n):
            G.RY(w, q, rng.uniform(0, 3)); G.RZ(w, q, rng.uniform(0, 3)); G.H(w, q)
        for q in range(layer % 2, n - 1, 2):
            G.CNOT(w, q, q + 1)
        G.CCNOT(w, 0, 1, n - 1); G.SWAP(w, 0, n - 1); G.CPhase(w, 1, 2, 0.3)

@pytest.mark.parametrize('n', [5, 13])
def test_numba_backend_and_fusion_agree_with_numpy(n):
    pytest.importorskip('numba')
    from Qsun.Qbackend import set_backend
    reference = Qubit(n); _random_circuit(reference)
    for fusion in (False, True):
        set_backend('numba', fusion=fusion)
        w = Qubit(n); _random_circuit(w)
        assert abs(np.vdot(np.asarray(w.amplitude), np.asarray(reference.amplitude)))**2 == pytest.approx(1, abs=1e-10)
    set_backend('numpy', threads=4)
    w = Qubit(n); _random_circuit(w)
    assert np.allclose(w.amplitude, reference.amplitude)
