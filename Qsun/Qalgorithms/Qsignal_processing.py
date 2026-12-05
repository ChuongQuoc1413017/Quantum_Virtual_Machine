# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

Quantum Signal Processing (QSP)
    one qubit, a signal x in [-1, 1] encoded in the rotation W(x) = exp(i arccos(x) X) = [[x, i sqrt(1-x^2)],
                                                                                        [i sqrt(1-x^2), x]]
    and d + 1 phases Phi = (phi_0, ..., phi_d):
        U_Phi(x) = exp(i phi_0 Z) W(x) exp(i phi_1 Z) W(x) ... W(x) exp(i phi_d Z)
    <0|U_Phi(x)|0> = P(x) is a polynomial of degree <= d and parity d mod 2 with |P(x)| <= 1 on [-1, 1];
    conversely, every real polynomial f of degree d, parity d mod 2 and |f| <= 1 on [-1, 1] is Re P(x) for
    some phases (this "W_x convention" is the one used by QSPPACK and pyqsp).

    Phases of a target function are found numerically (no closed form exists in general): f is interpolated by
    a Chebyshev series of the right parity, and the symmetric phases phi_k = phi_{d-k} solving
    Re P(x_j) = f(x_j) at ceil((d+1)/2) positive Chebyshev nodes are found by Newton's method, starting from
    (pi/4, 0, ..., 0, pi/4) (Dong, Meng, Whaley, Lin 2021). Convergence is fast when max |f| <= 1 - delta.

    Reflection convention (used by QSVT): R(x) = [[x, sqrt(1-x^2)], [sqrt(1-x^2), -x]]
    = -i exp(i pi/4 Z) W(x) exp(i pi/4 Z), so W-convention phases Phi give R-convention phases
    Psi = Phi - (pi/4, pi/2, ..., pi/2, pi/4), with P_R(x) = (-i)^d P_W(x).

References: G. H. Low and I. L. Chuang, Phys. Rev. Lett. 118, 010501 (2017);
            A. Gilyen, Y. Su, G. H. Low, N. Wiebe, STOC 2019, arXiv:1806.01838;
            J. M. Martyn, Z. M. Rossi, A. K. Tan, I. L. Chuang, PRX Quantum 2, 040203 (2021);
            Y. Dong, X. Meng, K. B. Whaley, L. Lin, Phys. Rev. A 103, 042419 (2021)
"""
import numpy as np
from numpy.polynomial import chebyshev as C
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import RX, RZ

def signal_operator(x):
    """W(x) = exp(i arccos(x) X)"""
    s = np.sqrt(max(1 - x**2, 0.0))
    return np.array([[x, 1j*s], [1j*s, x]])

def qsp_unitary(phases, x):
    """U_Phi(x) as a 2 x 2 matrix (W convention)"""
    U = np.diag(np.exp([1j*phases[0], -1j*phases[0]]))
    W = signal_operator(x)
    for phi in phases[1:]:
        U = U @ W @ np.diag(np.exp([1j*phi, -1j*phi]))
    return U

def qsp_polynomial(phases, x):
    """P(x) = <0|U_Phi(x)|0> for an array of x in [-1, 1] (vectorized, complex)"""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    s = np.sqrt(np.clip(1 - x**2, 0, None))
    phases = np.asarray(phases, dtype=float)
    # row vector <0| U_Phi built from the left: (a, b) -> (a, b) exp(i phi Z), then W(x)
    a = np.full_like(x, np.exp(1j*phases[0]), dtype=complex)
    b = np.zeros_like(a)
    for phi in phases[1:]:
        a, b = a*x + b*1j*s, a*1j*s + b*x
        a, b = a*np.exp(1j*phi), b*np.exp(-1j*phi)
    return a

def qsp_circuit(phases, x):
    """the QSP sequence on one Qsun qubit (gates RZ and RX), started in |0>: amplitude[0] = P(x)
    exp(i phi Z) = RZ(-2 phi), W(x) = RX(-2 arccos x); the gates act right to left, so phi_d comes first"""
    circuit = Qubit(1)
    theta = np.arccos(np.clip(x, -1, 1))
    for k in range(len(phases) - 1, 0, -1):
        RZ(circuit, 0, -2*phases[k])
        RX(circuit, 0, -2*theta)
    RZ(circuit, 0, -2*phases[0])
    return circuit

def w_to_reflection(phases):
    """W-convention phases -> reflection-convention phases (P_R = (-i)^d P_W)"""
    psi = np.asarray(phases, dtype=float) - np.pi/2
    psi[0] += np.pi/4
    psi[-1] += np.pi/4
    if len(psi) == 1:
        psi[0] = phases[0]
    return psi

def chebyshev_coefficients(f, degree, parity=None):
    """Chebyshev coefficients c_k of the interpolant of f at degree+1 Chebyshev nodes,
    f(x) ~ sum_k c_k T_k(x); the coefficients of the wrong parity are set to 0 (parity: 0 even, 1 odd)"""
    if parity is None:
        parity = degree % 2
    coefficients = C.chebinterpolate(f, degree)
    coefficients[(np.arange(degree + 1) % 2) != parity] = 0
    return coefficients

def _full_phases(reduced, degree):
    """symmetric phases (phi_0, ..., phi_d) with phi_k = phi_{d-k} from the first ceil((d+1)/2) of them"""
    phases = np.empty(degree + 1)
    half = len(reduced)
    phases[:half] = reduced
    phases[half:] = reduced[:degree + 1 - half][::-1]
    return phases

def qsp_phases(f, degree, parity=None, tol=1e-12, max_iter=100):
    """phases Phi (W convention, degree + 1 of them) with Re <0|U_Phi(x)|0> ~ f(x) on [-1, 1]
    f: callable (interpolated at Chebyshev nodes) or Chebyshev coefficients of a polynomial
    the polynomial must have the parity of degree (parity = degree % 2) and |f| < 1 on [-1, 1]
    return (phases, maximum error of Re P against the polynomial on a fine grid)"""
    if parity is None:
        parity = degree % 2
    if parity != degree % 2:
        raise ValueError("the parity of the polynomial must be degree % 2")
    if callable(f):
        coefficients = chebyshev_coefficients(f, degree, parity)
    else:
        coefficients = np.zeros(degree + 1)
        given = np.asarray(f, dtype=float)
        coefficients[:min(len(given), degree + 1)] = given[:degree + 1]
        if np.any(given[degree + 1:] != 0) or np.any(coefficients[(np.arange(degree + 1) % 2) != parity] != 0):
            raise ValueError("the Chebyshev coefficients must have degree <= degree and the parity degree % 2")
    grid = np.cos(np.linspace(0, np.pi, 1001))
    if np.max(np.abs(C.chebval(grid, coefficients))) > 1 + 1e-9:
        raise ValueError("|f| must be <= 1 on [-1, 1] (rescale the function)")
    n = degree//2 + 1                                            # number of free (symmetric) phases
    nodes = np.cos((2*np.arange(1, n + 1) - 1)*np.pi/(4*n))      # positive Chebyshev nodes
    target = C.chebval(nodes, coefficients)
    reduced = np.zeros(n)
    reduced[0] = np.pi/4
    residual = lambda r: qsp_polynomial(_full_phases(r, degree), nodes).real - target
    res = residual(reduced)
    for iteration in range(max_iter):
        if np.max(np.abs(res)) < tol:
            break
        h = 1e-7
        J = np.empty((n, n))
        for k in range(n):
            e = np.zeros(n)
            e[k] = h
            J[:, k] = (residual(reduced + e) - residual(reduced - e))/(2*h)
        step = np.linalg.lstsq(J, -res, rcond=None)[0]
        scale = 1.0
        while scale > 1e-4:                                      # backtracking line search
            trial = residual(reduced + scale*step)
            if np.linalg.norm(trial) < np.linalg.norm(res):
                break
            scale /= 2
        reduced = reduced + scale*step
        res = trial
    phases = _full_phases(reduced, degree)
    error = float(np.max(np.abs(qsp_polynomial(phases, grid).real - C.chebval(grid, coefficients))))
    return phases, error
