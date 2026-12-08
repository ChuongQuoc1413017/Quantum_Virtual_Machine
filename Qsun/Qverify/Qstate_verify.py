# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 08, 2026

Exact verification of quantum states (the simulator gives the full state)
    as_density                 : a Wavefunction, a vector, a density matrix or a Qnoise DensityMatrix -> rho
    fidelity                   : F(rho, sigma) = (tr sqrt(sqrt(rho) sigma sqrt(rho)))^2  (= <psi|rho|psi> if one is pure)
    trace_distance             : T = ||rho - sigma||_1 / 2 (Fuchs-van de Graaf: 1 - sqrt(F) <= T <= sqrt(1 - F))
    purity, reduced_state
    verify_state               : accept if F >= 1 - tolerance
    verify_reduced             : the same on a subsystem
    verify_stabilizers         : all given Pauli operators have expectation +1 (stabilizer states)
    ghz_witness                : W = I/2 - |GHZ><GHZ|, <W> < 0 certifies genuine multipartite entanglement
    local_marginals, local_distance : what can be seen from k-qubit marginals only (local-to-global verification;
                                 e.g. GHZ+ and GHZ- have the same marginals for every k < n)

References: M. A. Nielsen and I. L. Chuang, Chapter 9; R. Jozsa, J. Mod. Opt. 41, 2315 (1994);
            O. Guhne and G. Toth, Phys. Rep. 474, 1 (2009) (entanglement witnesses);
            N. Linden, S. Popescu, W. Wootters, Phys. Rev. Lett. 89, 207901 (2002) (states determined by marginals)
"""
import itertools
import numpy as np
from Qsun.Qverify.Qresult import VerificationResult

def as_density(state):
    """density matrix of a Qsun Wavefunction, a state vector, a density matrix or a Qnoise DensityMatrix
    Updated on Wednesday Dec 09, 2026: a matrix must be Hermitian with trace 1 (2|0><0| or a triangular matrix were
    accepted as states and gave fidelity 1)"""
    if hasattr(state, 'rho'):
        state = state.rho
    if hasattr(state, 'amplitude'):
        state = state.amplitude
    if hasattr(state, 'get'):                      # CuPy array
        state = state.get()
    a = np.asarray(state, dtype=complex)
    if a.ndim == 1:
        norm = np.linalg.norm(a)
        if norm == 0:
            raise ValueError("the zero vector is not a state")
        a = a/norm
        return np.outer(a, a.conj())
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("a state is a vector or a square density matrix")
    if np.abs(a - a.conj().T).max() > 1e-8 or abs(np.trace(a) - 1) > 1e-8:
        raise ValueError("a density matrix must be Hermitian with trace 1")
    return a

def as_vector(state):
    """state vector, normalized (None if the state is mixed)"""
    if hasattr(state, 'amplitude'):
        state = state.amplitude
    if hasattr(state, 'get'):
        state = state.get()
    a = np.asarray(state.rho if hasattr(state, 'rho') else state, dtype=complex)
    if a.ndim == 1:
        norm = np.linalg.norm(a)
        if norm == 0:
            raise ValueError("the zero vector is not a state")
        return a/norm
    w, V = np.linalg.eigh(as_density(a))
    if w[-1] > 1 - 1e-10:
        return V[:, -1]
    return None

def _sqrtm(rho):
    w, V = np.linalg.eigh((rho + rho.conj().T)/2)
    return (V*np.sqrt(np.clip(w, 0, None))) @ V.conj().T

def fidelity(state_1, state_2):
    """Uhlmann fidelity (squared convention: 1 for equal states, |<a|b>|^2 for pure states)"""
    _same_size(as_density(state_1), as_density(state_2))
    a, b = as_vector(state_1), as_vector(state_2)
    if a is not None and b is not None:
        return float(abs(np.vdot(a, b))**2)
    if a is not None:
        return float(np.real(np.vdot(a, as_density(state_2) @ a)))
    if b is not None:
        return float(np.real(np.vdot(b, as_density(state_1) @ b)))
    s = _sqrtm(as_density(state_1))
    return float(np.clip(np.sum(np.sqrt(np.clip(np.linalg.eigvalsh(s @ as_density(state_2) @ s), 0, None)))**2, 0, 1))

def _same_size(a, b):
    if a.shape != b.shape:
        raise ValueError(f"the two states have different sizes ({len(a)} and {len(b)} amplitudes)")

def trace_distance(state_1, state_2):
    """T(rho, sigma) = sum |eigenvalues of rho - sigma| / 2"""
    rho, sigma = as_density(state_1), as_density(state_2)
    _same_size(rho, sigma)
    D = rho - sigma
    return float(np.sum(np.abs(np.linalg.eigvalsh((D + D.conj().T)/2)))/2)

def purity(state):
    rho = as_density(state)
    return float(np.real(np.trace(rho @ rho)))

def reduced_state(state, qubits):
    """reduced density matrix on the qubits (in the given order)"""
    rho = as_density(state)
    n = len(rho).bit_length() - 1
    qubits = list(qubits)
    others = [q for q in range(n) if q not in qubits]
    r = rho.reshape([2]*(2*n)).transpose(qubits + others + [n + q for q in qubits] + [n + q for q in others])
    d, e = 2**len(qubits), 2**len(others)
    return np.einsum('aibi->ab', r.reshape(d, e, d, e))

def verify_state(state, target, tolerance=1e-8):
    """exact test: accept if F(state, target) >= 1 - tolerance"""
    _check_tolerance(tolerance)
    F = fidelity(state, target)
    return VerificationResult(F >= 1 - tolerance, 'exact_fidelity', F, threshold=1 - tolerance,
                              trace_distance=trace_distance(state, target))

def verify_reduced(state, target, qubits, tolerance=1e-8):
    """exact test on the subsystem `qubits`; target is the expected reduced state (vector or density matrix)"""
    _check_tolerance(tolerance)
    F = fidelity(reduced_state(state, qubits), target)
    return VerificationResult(F >= 1 - tolerance, 'exact_reduced_fidelity', F, threshold=1 - tolerance, qubits=list(qubits))

def pauli_expectation(state, pauli):
    """<P> for a Pauli string (qubit 0 first) on a state vector or density matrix"""
    from Qsun.Qwave import Wavefunction
    from Qsun.Qmeas import pauli_string_expectation
    if hasattr(state, 'amplitude'):
        return pauli_string_expectation(state, pauli)
    if not hasattr(state, 'rho') and np.ndim(state) == 1:
        return pauli_string_expectation(Wavefunction(None, as_vector(state).copy()), pauli)
    rho = as_density(state)
    P = np.array([[1.0 + 0j]])
    for c in pauli:
        P = np.kron(P, _PAULI[c])
    return float(np.real(np.trace(rho @ P)))

_PAULI = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex),
          'Y': np.array([[0, -1j], [1j, 0]]), 'Z': np.diag([1, -1]).astype(complex)}

def verify_stabilizers(state, stabilizers, tolerance=1e-8):
    """exact test: <S> = +1 (within tolerance) for every Pauli string S (a sign '-' in front is allowed)"""
    _check_tolerance(tolerance)
    values = []
    for s in stabilizers:
        sign = -1 if s.startswith('-') else 1
        values.append(sign*pauli_expectation(state, s.lstrip('+-')))
    values = np.array(values)
    return VerificationResult(np.all(values >= 1 - tolerance), 'exact_stabilizers', values.min(),
                              threshold=1 - tolerance, values=values, stabilizers=list(stabilizers))

def _check_tolerance(tolerance):
    if not 0 <= tolerance <= 1:
        raise ValueError("the tolerance must be in [0, 1]")

def ghz_witness(state):
    """<W> with W = I/2 - |GHZ><GHZ|: negative => genuinely multipartite entangled (fidelity with GHZ > 1/2)
    Updated on Wednesday Dec 09, 2026: a state with F = 1/2 exactly (|000>, separable mixtures) gave -1e-16 from
    rounding and was certified as entangled; the value must now be below -1e-9, and n >= 2"""
    rho = as_density(state)
    n = len(rho).bit_length() - 1
    if n < 2:
        raise ValueError("the GHZ witness needs at least 2 qubits")
    ghz = np.zeros(2**n, dtype=complex)
    ghz[0] = ghz[-1] = 2**-0.5
    value = 0.5 - float(np.real(np.vdot(ghz, rho @ ghz)))
    return VerificationResult(value < -1e-9, 'ghz_witness', value, threshold=0.0)

def local_marginals(state, k):
    """{qubits: reduced density matrix} for every set of k qubits"""
    rho = as_density(state)
    n = len(rho).bit_length() - 1
    return {qubits: reduced_state(rho, qubits) for qubits in itertools.combinations(range(n), k)}

def local_distance(state_1, state_2, k):
    """largest trace distance between corresponding k-qubit marginals: what a verifier who only sees k qubits at a
    time can detect (0 means the two states look identical locally)"""
    m1, m2 = local_marginals(state_1, k), local_marginals(state_2, k)
    return float(max(trace_distance(m1[q], m2[q]) for q in m1))
