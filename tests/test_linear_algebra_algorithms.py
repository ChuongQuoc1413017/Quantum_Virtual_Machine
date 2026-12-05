# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

Tests of HHL, Quantum Signal Processing and Quantum Singular Value Transformation (Qsun.Qalgorithms)
"""
import numpy as np
import pytest
from Qsun.Qalgorithms import (hhl, qsp_phases, qsp_polynomial, qsp_unitary, qsp_circuit, w_to_reflection,
                              block_encoding, qsvt_sequence, qsvt_circuit, qsvt_transform, qsvt_linear_solver)

def test_qsp_response_and_circuit():
    phases = np.random.default_rng(0).uniform(-1, 1, 6)
    for x in (-0.8, 0.1, 0.37, 1.0):
        P = qsp_unitary(phases, x)[0, 0]
        assert abs(qsp_polynomial(phases, x)[0] - P) < 1e-12
        assert abs(qsp_circuit(phases, x).amplitude[0] - P) < 1e-12
    # zero phases give the Chebyshev polynomial T_d
    x = np.linspace(-1, 1, 11)
    assert np.allclose(qsp_polynomial(np.zeros(6), x).real, np.cos(5*np.arccos(x)))

def test_reflection_convention():
    phases = np.random.default_rng(1).uniform(-1, 1, 5)
    x = 0.42
    R = np.array([[x, np.sqrt(1 - x**2)], [np.sqrt(1 - x**2), -x]])
    psi = w_to_reflection(phases)
    M = np.diag(np.exp([1j*psi[0], -1j*psi[0]]))
    for p in psi[1:]:
        M = M @ R @ np.diag(np.exp([1j*p, -1j*p]))
    assert abs(M[0, 0] - (-1j)**4*qsp_polynomial(phases, x)[0]) < 1e-12

@pytest.mark.parametrize('f, degree', [(lambda x: 0.8*np.cos(3*x), 20), (lambda x: 0.9*np.sin(2*x), 21),
                                       (lambda x: 0.9*x**3, 3)])
def test_qsp_phases(f, degree):
    phases, error = qsp_phases(f, degree)
    assert len(phases) == degree + 1 and error < 1e-9
    x = np.linspace(-1, 1, 201)
    assert np.max(np.abs(qsp_polynomial(phases, x).real - f(x))) < 1e-6

def test_qsp_phases_reject_bad_targets():
    with pytest.raises(ValueError):
        qsp_phases(lambda x: 1.5*x, 1)
    with pytest.raises(ValueError):
        qsp_phases([0.0, 0.5, 0.2], 2)                  # odd coefficient for an even degree

def test_block_encoding():
    A = np.random.default_rng(2).normal(size=(3, 3))
    U, alpha = block_encoding(A)
    assert np.allclose(U @ U.conj().T, np.eye(8))
    assert np.allclose(U[:3, :3]*alpha, A)

@pytest.mark.parametrize('degree', [3, 4])
def test_qsvt_singular_values(degree):
    rng = np.random.default_rng(3)
    A = rng.normal(size=(4, 4)) + 1j*rng.normal(size=(4, 4))
    U, alpha = block_encoding(A)
    W, s, Vh = np.linalg.svd(A/alpha)
    phases = rng.uniform(-1, 1, degree + 1)
    block = qsvt_sequence(U, w_to_reflection(phases))[:4, :4]
    P = (-1j)**degree*qsp_polynomial(phases, s)
    expected = (W*P) @ Vh if degree % 2 else (Vh.conj().T*P) @ Vh
    assert np.allclose(block, expected)
    state = rng.normal(size=4) + 0j
    state /= np.linalg.norm(state)
    assert np.allclose(qsvt_circuit(U, phases, state, real_part=False).amplitude[:4], block @ state)

def test_qsvt_eigenvalue_transform():
    rng = np.random.default_rng(4)
    H = rng.normal(size=(4, 4))
    H = H + H.T
    lam, V = np.linalg.eigh(H)
    alpha = np.abs(lam).max()
    f = lambda x: 0.9*np.sin(2*x)
    assert np.allclose(qsvt_transform(H, f, 21), (V*f(lam/alpha)) @ V.T)
    b = rng.normal(size=4)
    result = qsvt_transform(H, f, 21, state=b)
    assert np.allclose(result['vector'], (V*f(lam/alpha)) @ V.T @ b)
    assert abs(result['success'] - np.linalg.norm((V*f(lam/alpha)) @ V.T @ b/np.linalg.norm(b))**2) < 1e-12

def test_hhl_exact_on_the_clock_grid():
    result = hhl([[1.5, 0.5], [0.5, 1.5]], [1, 0], n_clock=4)
    assert np.allclose(result['x'], [0.75, -0.25]) and result['qubits'] == 6
    result = hhl([[2, 0], [0, -1]], [1, 1], n_clock=4)          # a negative eigenvalue
    assert np.allclose(result['x'], [0.5, -1])

def test_hhl_general_systems():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(4, 4))
    A = A + A.T + 6*np.eye(4)
    b = rng.normal(size=4)
    assert hhl(A, b, n_clock=8)['fidelity'] > 0.999
    A = rng.normal(size=(3, 3)) + 3*np.eye(3)                   # not Hermitian, not a power of 2
    assert hhl(A, rng.normal(size=3), n_clock=7)['fidelity'] > 0.999

def test_qsvt_linear_solver():
    result = qsvt_linear_solver([[1.5, 0.5], [0.5, 1.5]], [1, 0])
    assert np.allclose(result['x'], [0.75, -0.25], atol=1e-3)
    rng = np.random.default_rng(5)
    A = rng.normal(size=(3, 3)) + 3*np.eye(3)
    result = qsvt_linear_solver(A, rng.normal(size=3))
    assert result['relative_error'] < 1e-2 and result['fidelity'] > 0.9999
