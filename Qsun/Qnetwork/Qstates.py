# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 08, 2026

Two-qubit entangled pairs shared by two network nodes (4x4 density matrices, qubit 0 = first node)
    Bell states  |Phi+-> = (|00> +- |11>)/sqrt(2),  |Psi+-> = (|01> +- |10>)/sqrt(2)
    Werner state rho_W = w |Phi+><Phi+| + (1 - w) I/4,  fidelity F = <Phi+|rho_W|Phi+> = (1 + 3w)/4
                 (the state of a perfect Bell pair after one of its qubits went through a depolarizing channel
                  with p = 1 - w: Werner parameters multiply under swapping, depolarizing and memory decay)
    Bell-diagonal state: sum_i lambda_i |B_i><B_i| with the DEJMPS order (Phi+, Psi-, Psi+, Phi-) = (A, B, C, D)

References: R. F. Werner, Phys. Rev. A 40, 4277 (1989); C. H. Bennett et al., Phys. Rev. A 54, 3824 (1996);
            D. Deutsch et al., Phys. Rev. Lett. 77, 2818 (1996)
"""
import numpy as np

_S = 2**-0.5
BELL_STATES = {'phi+': np.array([_S, 0, 0, _S], dtype=complex), 'psi-': np.array([0, _S, -_S, 0], dtype=complex),
               'psi+': np.array([0, _S, _S, 0], dtype=complex), 'phi-': np.array([_S, 0, 0, -_S], dtype=complex)}
BELL_ORDER = ['phi+', 'psi-', 'psi+', 'phi-']           # (A, B, C, D) of the DEJMPS protocol

_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]])
_Z = np.diag([1, -1]).astype(complex)
PAULI = {'I': _I, 'X': _X, 'Y': _Y, 'Z': _Z}

def bell_state(name='phi+', density=True):
    """one of the four Bell states 'phi+', 'phi-', 'psi+', 'psi-' (density matrix or vector)"""
    psi = BELL_STATES[name.lower()]
    return np.outer(psi, psi.conj()) if density else psi.copy()

def werner_parameter(fidelity):
    """w such that F = (1 + 3w)/4"""
    return (4*fidelity - 1)/3

def werner_fidelity(w):
    """F = (1 + 3w)/4"""
    return (1 + 3*w)/4

def werner_state(fidelity):
    """rho_W = w |Phi+><Phi+| + (1 - w) I/4 with Bell fidelity F (0 <= F <= 1, i.e. -1/3 <= w <= 1;
    entangled iff F > 1/2)"""
    if fidelity < -1e-12 or fidelity > 1 + 1e-12:
        raise ValueError("the fidelity of a Werner state must be in [0, 1]")
    w = werner_parameter(fidelity)
    return w*bell_state('phi+') + (1 - w)*np.eye(4)/4

def bell_diagonal_state(coefficients):
    """sum_i lambda_i |B_i><B_i| with coefficients (A, B, C, D) for (Phi+, Psi-, Psi+, Phi-)"""
    coefficients = np.asarray(coefficients, dtype=float)
    if len(coefficients) != 4 or np.any(coefficients < -1e-12) or abs(coefficients.sum() - 1) > 1e-9:
        raise ValueError("four non-negative coefficients summing to 1 are needed")
    return sum(c*bell_state(name) for c, name in zip(coefficients, BELL_ORDER))

def bell_coefficients(rho):
    """<B_i|rho|B_i> in the order (Phi+, Psi-, Psi+, Phi-)"""
    rho = np.asarray(rho, dtype=complex)
    return np.array([np.real(np.vdot(BELL_STATES[name], rho @ BELL_STATES[name])) for name in BELL_ORDER])

def pair_fidelity(rho, target='phi+'):
    """<B|rho|B> with a Bell state"""
    psi = BELL_STATES[target.lower()]
    return float(np.real(np.vdot(psi, np.asarray(rho, dtype=complex) @ psi)))

def concurrence(rho):
    """Wootters concurrence of a two-qubit density matrix (0: separable, 1: maximally entangled)"""
    rho = np.asarray(rho, dtype=complex)
    YY = np.kron(_Y, _Y)
    eigenvalues = np.sort(np.sqrt(np.abs(np.linalg.eigvals(rho @ YY @ rho.conj() @ YY))))[::-1]
    return float(max(0.0, eigenvalues[0] - eigenvalues[1] - eigenvalues[2] - eigenvalues[3]))

def is_entangled(rho):
    """a two-qubit state is entangled iff its partial transpose has a negative eigenvalue (Peres-Horodecki)"""
    return bool(np.min(np.linalg.eigvalsh(partial_transpose(rho))) < -1e-12)

def partial_transpose(rho, qubit=1):
    """partial transpose of a two-qubit density matrix on the given qubit"""
    r = np.asarray(rho, dtype=complex).reshape(2, 2, 2, 2)           # (a, b, a', b')
    r = r.transpose(0, 3, 2, 1) if qubit == 1 else r.transpose(2, 1, 0, 3)
    return r.reshape(4, 4)

def apply_local_channel(rho, channel, qubit):
    """apply a one-qubit Qsun.Qnoise channel (or a list of 2x2 Kraus matrices) on one qubit of a pair"""
    kraus = channel.kraus if hasattr(channel, 'kraus') else channel
    out = np.zeros((4, 4), dtype=complex)
    for K in kraus:
        M = np.kron(K, _I) if qubit == 0 else np.kron(_I, K)
        out += M @ rho @ M.conj().T
    return out

def apply_local_unitary(rho, U, qubit):
    """U rho U^dagger with U on one qubit of the pair"""
    M = np.kron(U, _I) if qubit == 0 else np.kron(_I, U)
    return M @ rho @ M.conj().T

def depolarize_pair(rho, w, qubit=1):
    """one qubit of the pair goes through rho -> w rho + (1 - w) I/2 (Werner parameter multiplies by w)"""
    from Qsun.Qnoise import depolarizing
    return apply_local_channel(rho, depolarizing(1 - w), qubit)

def twirl(rho):
    """depolarizing (twirling) map: a Werner state with the same fidelity (the 'Bennett' bilateral twirl)"""
    return werner_state(pair_fidelity(rho))
