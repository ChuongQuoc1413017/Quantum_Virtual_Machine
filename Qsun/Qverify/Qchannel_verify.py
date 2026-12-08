# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 08, 2026

Noise-aware verification: comparing quantum channels (noisy gates and circuits) with their ideal versions
    choi_matrix          : J(E) = (I (x) E)(|Omega><Omega|), |Omega> = sum_i |ii>/sqrt(d) (trace 1)
    chi_matrix           : process matrix in the Pauli basis, E(rho) = sum_ab chi_ab P_a rho P_b
    process_fidelity     : F_pro = F(J(E), J(target)) (= sum_k |tr(U^dagger K_k)|^2 / d^2 for a unitary target)
    average_gate_fidelity: (d F_pro + 1)/(d + 1) (target unitary)
    diamond_distance     : ||E - F||_diamond = max over rho_SA of ||((E - F) (x) I)(rho_SA)||_1
                           exact for two unitaries (numerical range of U^dagger V), for two Pauli channels
                           (sum |p_a - q_a|) and for a unitary V vs a channel E with V^dagger E Pauli; otherwise Choi bounds ||J_E - J_F||_1 <= ||E - F||_diamond <= d ||J_E - J_F||_1
    circuit_choi         : Choi matrix of a Qsun circuit under a Qsun.Qnoise NoiseModel (exact density matrices)
    verify_channel       : accept if the (upper bound of the) diamond distance is <= tolerance

Channels are given as a Qsun.Qnoise Channel, a list of Kraus matrices or a unitary matrix.

References: J. Watrous, The Theory of Quantum Information (2018), Chapter 3; M. Horodecki, P. Horodecki,
            R. Horodecki, Phys. Rev. A 60, 1888 (1999); A. Gilchrist, N. K. Langford, M. A. Nielsen, Phys. Rev. A 71,
            062310 (2005); E. Magesan, J. Gambetta, J. Emerson, Phys. Rev. A 85, 042311 (2012) (Pauli channels)
"""
import itertools
import numpy as np
from Qsun.Qverify.Qresult import VerificationResult
from Qsun.Qverify.Qstate_verify import fidelity

_P = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex),
      'Y': np.array([[0, -1j], [1j, 0]]), 'Z': np.diag([1, -1]).astype(complex)}

def kraus_operators(channel):
    """Kraus matrices of a Qnoise Channel, a list of Kraus matrices, a unitary, or {'choi': J} (from circuit_choi)"""
    if isinstance(channel, dict) and 'choi' in channel:
        J = np.asarray(channel['choi'], dtype=complex)
        d = int(round(np.sqrt(len(J))))
        w, V = np.linalg.eigh(d*(J + J.conj().T)/2)
        return [np.sqrt(x)*V[:, k].reshape(d, d).T for k, x in enumerate(w) if x > 1e-12]
    if hasattr(channel, 'kraus'):
        return [np.asarray(K, dtype=complex) for K in channel.kraus]
    if isinstance(channel, np.ndarray) and channel.ndim == 2:
        return [channel.astype(complex)]
    return [np.asarray(K, dtype=complex) for K in channel]

def choi_matrix(channel):
    """normalized Choi matrix (d^2 x d^2, trace 1): sum_k |K_k>><<K_k| / d with |K>> = vec(K) (column stacking of
    the input index first): J = sum_ij |i><j| (x) E(|i><j|) / d"""
    if isinstance(channel, dict) and 'choi' in channel:
        return np.asarray(channel['choi'], dtype=complex)
    kraus = kraus_operators(channel)
    d = len(kraus[0])
    J = np.zeros((d*d, d*d), dtype=complex)
    for K in kraus:
        v = K.T.reshape(-1)                               # v[i*d + a] = K[a, i]: |i> (x) K|i>
        J += np.outer(v, v.conj())
    return J/d

def pauli_basis(n):
    labels = [''.join(t) for t in itertools.product('IXYZ', repeat=n)]
    mats = []
    for l in labels:
        M = np.array([[1.0 + 0j]])
        for c in l:
            M = np.kron(M, _P[c])
        mats.append(M)
    return labels, mats

def chi_matrix(channel):
    """chi_ab with E(rho) = sum_ab chi_ab P_a rho P_b (trace 1 for trace-preserving channels)"""
    kraus = kraus_operators(channel)
    d = len(kraus[0])
    n = d.bit_length() - 1
    labels, mats = pauli_basis(n)
    C = np.array([[np.trace(P.conj().T @ K)/d for P in mats] for K in kraus])     # K = sum_a C[k, a] P_a
    return labels, C.T @ C.conj()

def process_fidelity(channel, target):
    """F_pro = fidelity of the Choi states (target: unitary, channel or Kraus list)"""
    J, T = choi_matrix(channel), choi_matrix(target)
    return fidelity(J, T)

def average_gate_fidelity(channel, target_unitary):
    """mean over pure inputs of <psi|U^dagger E(|psi><psi|) U|psi> = (d F_pro + 1)/(d + 1)"""
    d = int(round(np.sqrt(len(choi_matrix(channel)))))
    return (d*process_fidelity(channel, target_unitary) + 1)/(d + 1)

def _is_unitary_channel(channel):
    kraus = kraus_operators(channel)
    nonzero = [K for K in kraus if np.linalg.norm(K) > 1e-12]
    if len(nonzero) == 1 and np.allclose(nonzero[0].conj().T @ nonzero[0], np.eye(len(nonzero[0])), atol=1e-10):
        return nonzero[0]
    return None

def _pauli_probabilities(channel):
    """Pauli error probabilities if the chi matrix is diagonal, else None"""
    labels, chi = chi_matrix(channel)
    if np.allclose(chi, np.diag(np.diag(chi)), atol=1e-10):
        return np.real(np.diag(chi))
    return None

def diamond_distance(channel_1, channel_2):
    """returns dict: value (exact, or None), lower, upper, exact (bool)
    ||E - F||_diamond is unitarily invariant, so when one channel is a unitary V the other is first rotated back:
    ||E - V||_diamond = ||V^dagger E - id||_diamond (exact whenever V^dagger E is a Pauli channel, e.g. Pauli noise
    on a Clifford circuit)"""
    if choi_matrix(channel_1).shape != choi_matrix(channel_2).shape:
        raise ValueError("the two channels act on different numbers of qubits")
    U, V = _is_unitary_channel(channel_1), _is_unitary_channel(channel_2)
    if U is not None and V is not None:
        eigenvalues = np.linalg.eigvals(U.conj().T @ V)
        angles = np.sort(np.angle(eigenvalues))
        gaps = np.diff(np.concatenate([angles, [angles[0] + 2*np.pi]]))
        g = gaps.max()
        delta = 0.0 if g <= np.pi + 1e-12 else abs(np.cos(g/2))           # distance from 0 to the convex hull
        value = 2*np.sqrt(max(0.0, 1 - delta**2))
        return {'value': float(value), 'lower': float(value), 'upper': float(value), 'exact': True}
    if U is not None or V is not None:
        W, other = (V, channel_1) if V is not None else (U, channel_2)
        rotated = [W.conj().T @ K for K in kraus_operators(other)]
        channel_1, channel_2 = rotated, np.eye(len(W), dtype=complex)
    p, q = _pauli_probabilities(channel_1), _pauli_probabilities(channel_2)
    if p is not None and q is not None:
        value = float(np.sum(np.abs(p - q)))
        return {'value': value, 'lower': value, 'upper': value, 'exact': True}
    J1, J2 = choi_matrix(channel_1), choi_matrix(channel_2)
    D = J1 - J2
    lower = float(np.sum(np.abs(np.linalg.eigvalsh((D + D.conj().T)/2))))
    d = int(round(np.sqrt(len(J1))))
    return {'value': None, 'lower': lower, 'upper': min(2.0, d*lower), 'exact': False}

def circuit_choi(circuit, noise_model=None):
    """Choi matrix (trace 1) of the channel of a Qsun circuit (its gate log) with the errors of a NoiseModel
    built from density-matrix runs on |i>, |j>, (|i> + |j>)/sqrt(2), (|i> + i|j>)/sqrt(2): small circuits only"""
    from Qsun.Qnoise import density_matrix
    n = circuit.qubit_num
    if n > 4:
        raise ValueError("circuit_choi is limited to 4 qubits (d^2 density-matrix runs)")
    d = 2**n
    basis = np.eye(d, dtype=complex)
    run = lambda psi: density_matrix(circuit, noise_model, initial_state=psi).rho
    diag = [run(basis[i]) for i in range(d)]
    J = np.zeros((d*d, d*d), dtype=complex)
    for i in range(d):
        for j in range(d):
            if i == j:
                E = diag[i]
            else:
                plus = run((basis[i] + basis[j])/np.sqrt(2))
                plus_i = run((basis[i] + 1j*basis[j])/np.sqrt(2))
                E = plus + 1j*plus_i - (1 + 1j)/2*(diag[i] + diag[j])
            J[i*d:(i + 1)*d, j*d:(j + 1)*d] = E
    return {'choi': J/d}

def verify_channel(channel, target, tolerance=1e-2):
    """accept if the diamond distance to the target is at most tolerance (its upper bound when it is not exact)"""
    dd = diamond_distance(channel, target)
    value = dd['value'] if dd['exact'] else dd['upper']
    return VerificationResult(value <= tolerance, 'diamond_distance', value, (dd['lower'], dd['upper']),
                              threshold=tolerance, exact=dd['exact'], process_fidelity=process_fidelity(channel, target))
