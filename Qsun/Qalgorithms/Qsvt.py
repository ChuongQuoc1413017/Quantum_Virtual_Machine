# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

Quantum Singular Value Transformation (QSVT)
    block encoding: a unitary U on 1 + m qubits with (<0| x I) U (|0> x I) = A / alpha   (ancilla = qubit 0)
        here built as the unitary dilation U = [[A, sqrt(I - A A^+)], [sqrt(I - A^+ A), -A^+]] of A / alpha
        (on hardware U comes from the problem: LCU of Pauli strings, sparse-access oracles, qRAM, ...)
    QSVT sequence with d + 1 reflection-convention phases psi_0..psi_d, Pi = |0><0| on the ancilla:
        U_Psi = exp(i psi_0 (2 Pi - I)) U exp(i psi_1 (2 Pi - I)) U^+ exp(i psi_2 (2 Pi - I)) U ...  exp(i psi_d (2 Pi - I))
    (U and U^+ alternate, U acts first). By Jordan's lemma U acts as R(sigma) on a 2-dimensional subspace for
    every singular value sigma of A/alpha, and exp(i psi (2 Pi - I)) = exp(i psi Z_ancilla) acts as exp(i psi Z), so
        d odd : top-left block = sum_k P(sigma_k) |u_k><v_k| = P^(SV)(A/alpha)
        d even: top-left block = sum_k P(sigma_k) |v_k><v_k|
    where P is the QSP polynomial of the phases in the reflection convention. For Hermitian A and a polynomial
    of definite parity the block is P(A/alpha) (eigenvalue transformation).

    A real target f (|f| <= 1, parity d mod 2) is Re P_W for W-convention phases Phi (Qsignal_processing);
    -Phi gives conj(P_W), so the average of the two sequences, made with one more qubit (H, controlled phases,
    H: a linear combination of unitaries), block-encodes (-i)^d f(A/alpha) exactly.

Applications here: any polynomial transformation (qsvt_transform), matrix functions of Hermitian matrices,
and the linear-system solver with a polynomial approximation of 1/x (qsvt_linear_solver; query complexity
O(kappa log(kappa/epsilon)) instead of O(kappa^2/epsilon) for HHL with phase estimation).

References: A. Gilyen, Y. Su, G. H. Low, N. Wiebe, STOC 2019, arXiv:1806.01838;
            J. M. Martyn, Z. M. Rossi, A. K. Tan, I. L. Chuang, PRX Quantum 2, 040203 (2021);
            A. M. Childs, R. Kothari, R. D. Somma, SIAM J. Comput. 46, 1920 (2017) (polynomial approximations of 1/x)
"""
import numpy as np
from Qsun.Qwave import Wavefunction
from Qsun.Qgates import H, X, RZ, CRZ, Unitary
from Qsun.Qalgorithms.Qsignal_processing import qsp_phases, w_to_reflection

def _pad(A):
    """square matrix of size 2^m holding A in its top-left corner"""
    A = np.asarray(A, dtype=complex)
    if A.ndim != 2:
        raise TypeError("A must be a matrix")
    m = int(np.ceil(np.log2(max(A.shape + (2,)))))
    padded = np.zeros((2**m, 2**m), dtype=complex)
    padded[:A.shape[0], :A.shape[1]] = A
    return padded, m

def block_encoding(A, alpha=None):
    """unitary U on 1 + m qubits with A/alpha in its top-left block (A zero-padded to 2^m x 2^m)
    alpha: normalization, default the spectral norm of A (it must be >= the spectral norm)
    return (U, alpha)"""
    padded, m = _pad(A)
    norm = np.linalg.norm(padded, 2)
    alpha = float(norm) if alpha is None else float(alpha)
    if alpha <= 0 or norm > alpha*(1 + 1e-12):
        raise ValueError("alpha must be at least the spectral norm of A")
    B = padded/alpha
    W, s, Vh = np.linalg.svd(B)
    s = np.clip(s, 0, 1)
    c = np.sqrt(1 - s**2)
    top_right = (W*c) @ W.conj().T                 # sqrt(I - B B^+)
    bottom_left = (Vh.conj().T*c) @ Vh             # sqrt(I - B^+ B)
    U = np.block([[B, top_right], [bottom_left, -B.conj().T]])
    return U, alpha

def qsvt_sequence(U, psi):
    """the QSVT unitary for the block encoding U (ancilla = most significant qubit) and reflection-convention
    phases psi_0..psi_d, as a matrix (for checks; qsvt_circuit applies the same sequence with gates)"""
    U = np.asarray(U, dtype=complex)
    half = len(U)//2
    phase = lambda p: np.concatenate([np.full(half, np.exp(1j*p)), np.full(half, np.exp(-1j*p))])
    V = np.diag(phase(psi[-1]))
    for k, p in enumerate(reversed(psi[:-1])):
        V = (U if k % 2 == 0 else U.conj().T) @ V
        V = phase(p)[:, None]*V
    return V

def qsvt_circuit(U, phases, state, real_part=True):
    """apply the QSVT sequence of U with W-convention phases to |0>_lcu |0>_anc |state> with Qsun gates
    real_part=True: an extra qubit (qubit 0) averages the sequences of Phi and -Phi, so that post-selecting
    qubit 0 and the block-encoding ancilla (qubit 1) on |0> leaves (-i)^d f(A/alpha)|state>, f = Re P_W
    real_part=False: no extra qubit (ancilla = qubit 0), the post-selected state is P_R(A/alpha)|state>
    return the wavefunction"""
    U = np.asarray(U, dtype=complex)
    state = np.asarray(state, dtype=complex)
    m = int(np.log2(len(U))) - 1
    if len(state) != 2**m:
        raise TypeError("the state must have 2^m amplitudes for a block encoding on 1 + m qubits")
    extra = 1 if real_part else 0
    amplitude = np.zeros(2**(1 + m + extra), dtype=complex)
    amplitude[:2**m] = state/np.linalg.norm(state)
    circuit = Wavefunction(None, amplitude)
    anc = extra
    targets = list(range(extra, extra + 1 + m))
    psi_plus = w_to_reflection(phases)
    psi_minus = w_to_reflection(-np.asarray(phases, dtype=float))
    U_dagger = U.conj().T

    def projector_phase(k):
        """exp(i psi (2 Pi - I)) = exp(i psi Z_anc) = RZ(-2 psi), psi depending on the LCU qubit"""
        if not real_part:
            RZ(circuit, anc, -2*psi_plus[k])
            return
        RZ(circuit, anc, -2*psi_minus[k])                     # LCU qubit |1>: -Phi
        X(circuit, 0)
        CRZ(circuit, 0, anc, -2*(psi_plus[k] - psi_minus[k]))   # LCU qubit |0>: +Phi
        X(circuit, 0)

    if real_part:
        H(circuit, 0)
    d = len(phases) - 1
    projector_phase(d)
    for j, k in enumerate(range(d - 1, -1, -1)):
        Unitary(circuit, targets, U if j % 2 == 0 else U_dagger)
        projector_phase(k)
    if real_part:
        H(circuit, 0)
    return circuit

def _postselect(circuit, m):
    """amplitudes of the system register with all ancillas (the first qubits) in |0>, and their probability"""
    vector = np.asarray(circuit.amplitude)[:2**m]
    return vector, float(np.vdot(vector, vector).real)

def qsvt_transform(A, f, degree, state=None, alpha=None):
    """f^(SV)(A/alpha) by QSVT, f real with parity degree % 2 and |f| <= 1 on [-1, 1]
    (Hermitian A: the eigenvalue transformation f(A/alpha))
    state=None: return the block-encoded matrix (computed from the QSVT unitary sequence),
    otherwise run the circuit on |state> and return dict(state = normalized post-selected state,
    vector = f(A/alpha)|state>, success = post-selection probability, circuit, phases, phase_error, alpha)"""
    U, alpha = block_encoding(A, alpha)
    phases, error = qsp_phases(f, degree)
    m = int(np.log2(len(U))) - 1
    correction = 1j**degree                       # the LCU block is (-i)^d f(A/alpha)
    if state is None:
        plus = qsvt_sequence(U, w_to_reflection(phases))[:2**m, :2**m]
        minus = qsvt_sequence(U, w_to_reflection(-phases))[:2**m, :2**m]
        matrix = correction*(plus + minus)/2
        n_rows, n_cols = np.shape(A)
        return matrix[:n_cols, :n_cols] if degree % 2 == 0 else matrix[:n_rows, :n_cols]
    padded = np.zeros(2**m, dtype=complex)
    padded[:len(state)] = state
    norm = np.linalg.norm(padded)
    circuit = qsvt_circuit(U, phases, padded, real_part=True)
    vector, success = _postselect(circuit, m)
    vector = correction*vector
    return {'state': vector/np.sqrt(success) if success > 0 else vector, 'vector': vector*norm,
            'success': success, 'circuit': circuit, 'phases': phases, 'phase_error': error, 'alpha': alpha,
            'queries': degree}

def inverse_polynomial(kappa, epsilon=1e-3):
    """odd function g(x) ~ 1/(kappa x) on [1/kappa, 1] with |g| <= 1 on [-1, 1] (Childs, Kothari, Somma):
    g(x) = (1 - (1 - x^2)^b)/(kappa x), b = ceil(kappa^2 log(kappa/epsilon)); also return the degree
    d = 2 ceil(sqrt(b log(4b/epsilon))) + 1 of an epsilon-accurate polynomial approximation"""
    b = int(np.ceil(kappa**2*np.log(kappa/epsilon)))
    degree = 2*int(np.ceil(np.sqrt(b*np.log(4*b/epsilon)))) + 1
    def g(x):
        x = np.asarray(x, dtype=float)
        safe = np.where(np.abs(x) < 1e-12, 1.0, x)
        value = (1 - (1 - safe**2)**b)/(kappa*safe)
        return np.where(np.abs(x) < 1e-12, 0.0, value)
    peak = np.max(np.abs(g(np.linspace(1e-6, 1, 20001))))
    return (lambda x: g(x)/max(peak, 1.0)*0.99), degree, 0.99/max(peak, 1.0)

def qsvt_linear_solver(A, b, kappa=None, epsilon=1e-3, degree=None):
    """solve A x = b with QSVT: an odd polynomial approximation of 1/(kappa x) is applied to the block encoding
    of A (A Hermitian), or of its Hermitian dilation [[0, A], [A^+, 0]], whose inverse maps [b; 0] to [0; A^-1 b]
    kappa: bound on the condition number (default: computed classically), epsilon: accuracy of the polynomial,
    degree: override the degree of the polynomial (it is made odd)
    return dict(x, exact, fidelity, relative_error, success, degree (= queries to U and U^+), kappa, qubits, phase_error)"""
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
    alpha = float(np.linalg.norm(M, 2))
    if kappa is None:
        s = np.linalg.svd(M, compute_uv=False)
        kappa = float(s[0]/s[-1])
    g, auto_degree, scale = inverse_polynomial(kappa, epsilon)
    degree = auto_degree if degree is None else degree + (1 - degree % 2)
    result = qsvt_transform(M, g, degree, state=rhs, alpha=alpha)
    # g(M/alpha) ~ scale * alpha M^-1 / kappa  ->  M^-1 rhs ~ kappa/(scale alpha) * g(M/alpha) rhs
    x = result['vector']*kappa/(scale*alpha)
    x = x[:len(rhs)]
    if not hermitian:
        x = x[n:2*n]                                 # M^-1 [b; 0] = [0; A^-1 b]
    exact = np.linalg.solve(A, b)
    fidelity = float(abs(np.vdot(x, exact))**2/(np.vdot(x, x).real*np.vdot(exact, exact).real))
    return {'x': x, 'exact': exact, 'fidelity': fidelity, 'relative_error': float(np.linalg.norm(x - exact)/np.linalg.norm(exact)),
            'success': result['success'], 'degree': degree, 'kappa': kappa, 'qubits': result['circuit'].qubit_num,
            'phase_error': result['phase_error']}
