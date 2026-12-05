# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

HHL algorithm for linear systems A x = b (Harrow, Hassidim, Lloyd)
    A Hermitian with eigenpairs (lambda_j, |u_j>), |b> = sum_j beta_j |u_j>
    1. phase estimation of U = exp(i A t) on |b> with a clock register of n_clock qubits:
           sum_j beta_j |lambda~_j>|u_j>,   lambda~ = 2 pi y / (t 2^n_clock), y read as a signed integer
    2. rotation of an ancilla controlled by the clock register:
           |0> -> sqrt(1 - C^2/lambda~^2) |0> + C/lambda~ |1>
    3. inverse phase estimation (uncomputes the clock register)
    4. post-selection of the ancilla on |1> (and of the clock on |0>):  C sum_j beta_j/lambda_j |u_j> = C A^-1 |b>
    success probability C^2 ||A^-1 b||^2 ~ 1/kappa^2 (amplitude amplification: O(kappa) repetitions)
A non-Hermitian A is replaced by the Hermitian dilation [[0, A], [A^+, 0]] acting on [b; 0] (solution [0; x]).
The output is the quantum state |x> (reading all its amplitudes costs O(N) repetitions): useful for
expectation values <x|M|x>. Exact here when every eigenvalue lies on the clock grid; otherwise the error
falls with n_clock. Cost O(log(N) s^2 kappa^2 / epsilon) for an s-sparse A (vs O(N s kappa log(1/epsilon))
for conjugate gradient); QSVT (qsvt_linear_solver) improves the dependence to O(kappa log(kappa/epsilon)).

Layout: qubit 0 = ancilla, qubits 1..n_clock = clock register (qubit 1 most significant), then the system.

References: A. W. Harrow, A. Hassidim, S. Lloyd, Phys. Rev. Lett. 103, 150502 (2009);
            S. Aaronson, Nat. Phys. 11, 291 (2015) (caveats: input, output, condition number, sparsity)
"""
import numpy as np
from Qsun.Qwave import Wavefunction
from Qsun.Qgates import H, CUnitary, Unitary
from Qsun.Qalgorithms.Qfourier import QFT, IQFT

def _hermitian_system(A, b):
    """(M, rhs, hermitian, n): M Hermitian of size 2^m, rhs zero-padded"""
    A = np.asarray(A, dtype=complex)
    b = np.asarray(b, dtype=complex)
    n = len(b)
    if A.shape != (n, n):
        raise TypeError("A must be square with the size of b")
    hermitian = np.allclose(A, A.conj().T)
    if hermitian:
        M, rhs = A, b
    else:
        M = np.block([[np.zeros((n, n)), A], [A.conj().T, np.zeros((n, n))]])
        rhs = np.concatenate([b, np.zeros(n)])
    m = max(int(np.ceil(np.log2(len(M)))), 1)
    padded = np.zeros((2**m, 2**m), dtype=complex)
    padded[:len(M), :len(M)] = M
    vector = np.zeros(2**m, dtype=complex)
    vector[:len(rhs)] = rhs
    return padded, vector, hermitian, n

def _evolution(M, t):
    """exp(i M t) for Hermitian M (on hardware: Hamiltonian simulation, e.g. Trotter or QSVT)"""
    lam, V = np.linalg.eigh(M)
    return (V*np.exp(1j*lam*t)) @ V.conj().T

def hhl_circuit(A, b, n_clock=4, t=None, C=None):
    """build the HHL circuit (before post-selection) and return (circuit, info)
    t: evolution time, default maps the largest |eigenvalue| to the clock value 2^(n_clock-2) (half the range,
       leaving room for the signed values and for the tails of the phase estimation peaks)
    C: rotation constant, default the smallest non-zero |lambda~| = 2 pi/(t 2^n_clock) (so |C/lambda~| <= 1)
    info: dict(t, C, m (system qubits), n_clock, hermitian, n, norm_b)"""
    M, rhs, hermitian, n = _hermitian_system(A, b)
    norm_b = float(np.linalg.norm(rhs))
    if norm_b == 0:
        raise ValueError("b must be non-zero")
    m = int(np.log2(len(M)))
    if n_clock < 2:
        raise ValueError("n_clock must be at least 2 (one sign bit)")
    lam = np.linalg.eigvalsh(M)
    lam_max = np.max(np.abs(lam))
    if t is None:
        t = 2*np.pi*2**(n_clock - 2)/(2**n_clock*lam_max)
    resolution = 2*np.pi/(t*2**n_clock)
    if C is None:
        C = resolution
    N_clock = 2**n_clock
    amplitude = np.zeros(2**(1 + n_clock + m), dtype=complex)
    amplitude[:2**m] = rhs/norm_b
    circuit = Wavefunction(None, amplitude)
    clock = list(range(1, n_clock + 1))
    system = list(range(n_clock + 1, n_clock + 1 + m))
    U = _evolution(M, t)
    # 1. phase estimation
    for q in clock:
        H(circuit, q)
    powers = [U]
    for k in range(n_clock - 1):
        powers.append(powers[-1] @ powers[-1])
    for k, q in enumerate(reversed(clock)):            # clock qubit q has weight 2^k
        CUnitary(circuit, q, system, powers[k])
    IQFT(circuit, clock)
    # 2. controlled rotation: one RY per clock value (a uniformly controlled rotation)
    y = np.arange(N_clock)
    signed = np.where(y < N_clock//2, y, y - N_clock)
    estimates = resolution*signed
    ratio = np.where(signed != 0, C/np.where(signed != 0, estimates, 1), 0.0)
    if np.any(np.abs(ratio) > 1 + 1e-12):
        raise ValueError("C must be at most the smallest |eigenvalue estimate| 2 pi/(t 2^n_clock)")
    angle = 2*np.arcsin(np.clip(ratio, -1, 1))
    rotation = np.zeros((2*N_clock, 2*N_clock))
    for value in range(N_clock):
        c, s = np.cos(angle[value]/2), np.sin(angle[value]/2)
        rotation[2*value:2*value + 2, 2*value:2*value + 2] = [[c, -s], [s, c]]
    Unitary(circuit, clock + [0], rotation)
    # 3. inverse phase estimation
    QFT(circuit, clock)
    for k, q in reversed(list(enumerate(reversed(clock)))):
        CUnitary(circuit, q, system, powers[k].conj().T)
    for q in clock:
        H(circuit, q)
    info = {'t': float(t), 'C': float(C), 'm': m, 'n_clock': n_clock, 'hermitian': hermitian, 'n': n,
            'norm_b': norm_b, 'eigenvalues': lam, 'resolution': resolution}
    return circuit, info

def hhl(A, b, n_clock=4, t=None, C=None):
    """solve A x = b with HHL; return dict with
    x: solution read from the post-selected amplitudes (rescaled by ||b||/C), state: normalized |x>,
    exact: numpy solution, fidelity |<x|x_exact>|^2, relative_error, success: post-selection probability,
    qubits, circuit, t, C"""
    circuit, info = hhl_circuit(A, b, n_clock, t, C)
    m, n = info['m'], info['n']
    offset = 2**(n_clock + m)                       # ancilla = |1>, clock = |0...0>
    vector = np.asarray(circuit.amplitude)[offset:offset + 2**m].copy()
    success = float(np.vdot(vector, vector).real)
    x = vector*info['norm_b']/info['C']
    x = x[:n] if info['hermitian'] else x[n:2*n]
    exact = np.linalg.solve(np.asarray(A, dtype=complex), np.asarray(b, dtype=complex))
    norm_x = np.linalg.norm(x)
    fidelity = float(abs(np.vdot(x, exact))**2/(norm_x**2*np.vdot(exact, exact).real)) if norm_x > 0 else 0.0
    return {'x': x, 'state': x/norm_x if norm_x > 0 else x, 'exact': exact, 'fidelity': fidelity,
            'relative_error': float(np.linalg.norm(x - exact)/np.linalg.norm(exact)), 'success': success,
            'qubits': circuit.qubit_num, 'circuit': circuit, 't': info['t'], 'C': info['C']}
