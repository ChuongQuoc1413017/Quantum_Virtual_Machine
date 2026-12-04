# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Exact noisy simulation with density matrices (small circuits, about n <= 12 qubits)
    rho is stored as the 2n-qubit vector vec(rho) (row qubits 0..n-1, column qubits n..2n-1), so the
    vectorized Qsun kernels apply:   U rho U^dagger = (U on the row qubits) and (U* on the column qubits)
                                     E(rho) = sum_k K rho K^dagger = (sum_k K (x) K*) on (row, column) qubits
    density_matrix(circuit, noise_model) replays the gate log of a Qsun circuit, adding the errors of the model

References: M. A. Nielsen and I. L. Chuang, Chapters 2.4 and 8; C. Wood, J. Biamonte, D. Cory,
            Quantum Inf. Comput. 15, 759 (2015) (vectorization and superoperators)
"""
import numbers
import numpy as np
from Qsun.Qwave import Wavefunction, basis_states
from Qsun.Qgates import _matrix_on
from Qsun.Qnoise.Qnoise_model import entry_qubits

_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]])
_Z = np.diag([1, -1]).astype(complex)

def _rotation(name, phi):
    c, s = np.cos(phi/2), np.sin(phi/2)
    if name == 'RX':
        return np.array([[c, -1j*s], [-1j*s, c]])
    if name == 'RY':
        return np.array([[c, -s], [s, c]], dtype=complex)
    if name == 'RZ':
        return np.diag([np.exp(-1j*phi/2), np.exp(1j*phi/2)])
    return np.diag([1, np.exp(1j*phi)])                           # P

def _controlled(U, n_controls):
    d = len(U)
    M = np.eye(d*2**n_controls, dtype=complex)
    M[-d:, -d:] = U
    return M

def _bit_permutation(k, mapping):
    """matrix of the basis permutation |b> -> |mapping(b)> on k qubits (b = tuple of bits, first = most significant)"""
    M = np.zeros((2**k, 2**k), dtype=complex)
    for i in range(2**k):
        bits = tuple((i >> (k - 1 - j)) & 1 for j in range(k))
        out = mapping(bits)
        M[int(''.join(map(str, out)), 2), i] = 1
    return M

def gate_matrix(entry):
    """(qubits, matrix) of a gate-log entry; the matrix acts on the qubits in the listed order"""
    name, qubits = entry_qubits(entry)
    extras = entry[len(qubits) + 1:]
    angles = [x for x in extras if isinstance(x, numbers.Number) and not isinstance(x, bool)]
    meta = next((x for x in extras if isinstance(x, dict)), {})
    phi = complex(angles[0]).real if angles else None
    fixed = {'H': np.array([[1, 1], [1, -1]])/np.sqrt(2), 'X': _X, 'Y': _Y, 'Z': _Z, 'S': np.diag([1, 1j]),
             'T': np.diag([1, np.exp(1j*np.pi/4)]), 'XS': np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]])/2}
    if name in fixed:
        return qubits, fixed[name].astype(complex)
    if name in ('RX', 'RY', 'RZ', 'P'):
        if phi is None:
            raise ValueError(f"the log entry {entry} has no angle (circuit made before Qsun 2.0)")
        return qubits, _rotation(name, phi)
    if name in ('CRX', 'CRY', 'CRZ', 'CP'):
        return qubits, _controlled(_rotation(name[1:], phi), 1)
    if name == 'CX':
        return qubits, _controlled(_X, 1)
    if name == 'CCX':
        return qubits, _controlled(_X, 2)
    if name == 'OR':                                              # log order: control_1, control_2, target
        return qubits, _bit_permutation(3, lambda b: (b[0], b[1], b[2] ^ (b[0] | b[1])))
    if name == 'SWAP':
        return qubits, _bit_permutation(2, lambda b: (b[1], b[0]))
    if name == 'CSWAP':                                           # log order: target_1, target_2, control
        return qubits, _bit_permutation(3, lambda b: (b[1], b[0], b[2]) if b[2] else b)
    if name in ('ISWAP', 'SISWAP'):
        c = 1/np.sqrt(2)
        a, b = (0, 1j) if name == 'ISWAP' else (c, 1j*c)
        return qubits, np.array([[1, 0, 0, 0], [0, a, b, 0], [0, b, a, 0], [0, 0, 0, 1]], dtype=complex)
    if name == 'U' and 'matrix' in meta:
        return qubits, _controlled(np.asarray(meta['matrix'], dtype=complex), meta.get('controls', 0))
    if name == 'Perm' and 'permutation' in meta:
        perm = np.asarray(meta['permutation'])
        P = np.zeros((len(perm), len(perm)), dtype=complex)
        P[perm, np.arange(len(perm))] = 1
        return qubits, _controlled(P, meta.get('controls', 0))
    if name in ('Diag', 'Oracle') and ('diagonal' in meta or 'marked' in meta):
        if 'diagonal' in meta:
            d = np.asarray(meta['diagonal'], dtype=complex)
        else:
            d = np.ones(2**len(qubits), dtype=complex)
            d[np.asarray(meta['marked'], dtype=int)] = -1
        return qubits, ('diagonal', d)
    if name == 'Diffusion':
        return qubits, ('diffusion', None)
    raise ValueError(f"gate {name} cannot be replayed on a density matrix (no matrix data in the log)")

class DensityMatrix:
    def __init__(self, rho):
        self.rho = np.asarray(rho, dtype=complex)
        self.qubit_num = len(self.rho).bit_length() - 1

    def probabilities(self):
        return np.clip(np.real(np.diag(self.rho)), 0, None)

    def expectation(self, pauli_string):
        """tr(rho P) for a Pauli string such as 'XZI'"""
        P = np.array([[1.0]])
        for ch in pauli_string:
            P = np.kron(P, {'I': _I, 'X': _X, 'Y': _Y, 'Z': _Z}[ch])
        return float(np.real(np.trace(self.rho @ P)))

    def purity(self):
        """tr(rho^2): 1 for a pure state, 1/2^n for the maximally mixed state"""
        return float(np.real(np.trace(self.rho @ self.rho)))

    def fidelity(self, wavefunction):
        """<psi|rho|psi> with a pure (ideal) state"""
        psi = np.asarray(wavefunction.amplitude if hasattr(wavefunction, 'amplitude') else wavefunction, dtype=complex)
        return float(np.real(np.vdot(psi, self.rho @ psi)))

    def entropy(self):
        """von Neumann entropy in bits"""
        w = np.linalg.eigvalsh(self.rho)
        w = w[w > 1e-12]
        return float(-np.sum(w*np.log2(w)))

    def sample(self, n_samples, noise_model=None, seed=None):
        """measurement samples (bitstrings, counts), with the readout errors of noise_model"""
        from Qsun.Qnoise.Qreadout import apply_readout_error
        probs = self.probabilities()
        if noise_model is not None:
            probs = apply_readout_error(probs, noise_model)
        rng = np.random.default_rng(seed)
        inds = rng.choice(len(probs), n_samples, p=probs/probs.sum())
        inds, counts = np.unique(inds, return_counts=True)
        return basis_states(self.qubit_num, inds), counts

def _apply_on_rho(vec, n, qubits, M):
    """rho -> M rho M^dagger on vec(rho) (2n qubits)"""
    if isinstance(M, tuple):
        kind, d = M
        rho = vec.amplitude.reshape(2**n, 2**n)
        if kind == 'diagonal':
            rho *= np.outer(d, d.conj())
        else:                                                   # Grover diffusion G = 2|s><s| - I
            mean_rows = rho.mean(axis=0, keepdims=True)
            rho[...] = 2*mean_rows - rho                        # G rho
            mean_cols = rho.mean(axis=1, keepdims=True)
            rho[...] = 2*mean_cols - rho                        # (G rho) G
        return
    _matrix_on(vec, list(qubits), M)
    _matrix_on(vec, [q + n for q in qubits], M.conj())

def density_matrix(circuit, noise_model=None, initial_state=None):
    """exact density matrix of a Qsun circuit (its gate log) with the gate errors of noise_model
    circuit       : a Wavefunction built with Qsun gates (only its log is used)
    initial_state : starting state (default |0...0>); give it when the circuit started from a prepared state"""
    n = circuit.qubit_num
    if n > 13:
        raise ValueError("density matrices need 4^n memory: use trajectories (Qubit(n, noise=model)) for n > 13")
    if initial_state is None:
        psi0 = np.zeros(2**n, dtype=complex)
        psi0[0] = 1
    else:
        psi0 = np.asarray(initial_state.amplitude if hasattr(initial_state, 'amplitude') else initial_state, dtype=complex)
    vec = Wavefunction(None, np.outer(psi0, psi0.conj()).reshape(-1))
    for entry in circuit.visual:
        qubits, M = gate_matrix(entry)
        _apply_on_rho(vec, n, qubits, M)
        if noise_model is not None:
            for channel, targets in noise_model.errors_after(entry):
                _matrix_on(vec, list(targets) + [q + n for q in targets], channel.superoperator())
    return DensityMatrix(vec.amplitude.reshape(2**n, 2**n))
