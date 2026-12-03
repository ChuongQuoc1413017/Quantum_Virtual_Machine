# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Quantum Monte Carlo integration with Quantum Amplitude Estimation (QAE)
    A|0> = sqrt(1-a)|bad> + sqrt(a)|good>    ->   estimate a with error O(1/M) using M calls of A,
    while classical Monte Carlo sampling needs O(1/M^2) samples for the same error (quadratic speed-up).

Expectation of a function f(x) in [0, 1] under a distribution p(x) on n qubits (+1 objective qubit):
    A|0>|0> = sum_x sqrt(p(x)) |x> (sqrt(1-f(x))|0> + sqrt(f(x))|1>),   a = P(objective = 1) = E[f]

Grover operator Q = A S_0 A^dagger S_good has eigenvalues exp(+-2i*theta) with a = sin^2(theta):
phase estimation of Q on A|0> gives y with pi*y/2^t ~ theta (or pi - theta), so a_est = sin^2(pi*y/2^t).

References: G. Brassard, P. Hoyer, M. Mosca, A. Tapp, Contemp. Math. 305, 53 (2002), arXiv:quant-ph/0005055;
            A. Montanaro, Proc. R. Soc. A 471, 20150301 (2015);
            S. Woerner and D. J. Egger, npj Quantum Inf. 5, 15 (2019)
"""
import numpy as np
from Qsun.Qmeas import register_probabilities
from Qsun.Qalgorithms.Qphase_estimation import QPE

def state_preparation_matrix(state, seed=0):
    """a unitary matrix A with A|0> = state (first column = state)"""
    state = np.asarray(state, dtype=complex)
    state = state/np.linalg.norm(state)
    rng = np.random.default_rng(seed)
    d = len(state)
    M = np.column_stack([state, rng.normal(size=(d, d-1)) + 1j*rng.normal(size=(d, d-1))])
    Q, R = np.linalg.qr(M)
    Q[:, 0] *= R[0, 0]/abs(R[0, 0])            # fix the phase so that Q[:, 0] = state exactly
    return Q

def grover_operator(A, good):
    """Q = A S_0 A^dagger S_good, with S_0 = I - 2|0><0| and S_good = I - 2*(projector on good states)"""
    d = len(A)
    S_good = np.ones(d)
    S_good[np.asarray(good)] = -1
    S_0 = np.ones(d)
    S_0[0] = -1
    return -(A * S_0) @ (A.conj().T * S_good)

def amplitude_estimation(state, good, n_count):
    """estimate a = sum_{x in good} |state[x]|^2 with n_count counting qubits
    return (a_est, probabilities of the counting register, estimates a(y) for every outcome y)"""
    A = state_preparation_matrix(state)
    Q = grover_operator(A, good)
    circuit = QPE(Q, A[:, 0], n_count)
    probs = register_probabilities(circuit, range(n_count))
    estimates = np.sin(np.pi*np.arange(2**n_count)/2**n_count)**2
    # y and 2^t - y give the same estimate: combine them and take the most probable estimate
    values, inverse = np.unique(np.round(estimates, 12), return_inverse=True)
    weight = np.bincount(inverse, weights=probs)
    return float(values[np.argmax(weight)]), probs, estimates

def monte_carlo_state(probabilities, values):
    """amplitudes of sum_x sqrt(p(x)) |x> (sqrt(1-f(x))|0> + sqrt(f(x))|1>), f(x) = values[x] in [0, 1]"""
    probabilities = np.asarray(probabilities, dtype=float)
    values = np.asarray(values, dtype=float)
    if np.any(values < 0) or np.any(values > 1):
        raise ValueError("values must be in [0, 1] (rescale f before calling)")
    if len(probabilities) & (len(probabilities) - 1):
        raise ValueError("the number of points must be a power of 2")
    probabilities = probabilities/np.sum(probabilities)
    state = np.zeros((len(probabilities), 2))
    state[:, 0] = np.sqrt(probabilities*(1 - values))
    state[:, 1] = np.sqrt(probabilities*values)
    return state.reshape(-1)

def monte_carlo_expectation(probabilities, values, n_count=6):
    """Quantum Monte Carlo estimate of E[f] = sum_x p(x) f(x), with f(x) in [0, 1]
    the last qubit is the objective qubit, the 'good' states are the ones where it is |1>"""
    state = monte_carlo_state(probabilities, values)
    good = np.arange(1, len(state), 2)
    estimate, probs, estimates = amplitude_estimation(state, good, n_count)
    return estimate, probs, estimates
