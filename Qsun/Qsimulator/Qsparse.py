# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

Sparse state simulator: only the basis states with a non-zero amplitude are stored (index -> amplitude)
    memory and time O(number of non-zero amplitudes) per gate instead of O(2^n): suited to "mostly classical"
    circuits on many qubits, where few gates create superpositions:
        reversible arithmetic and oracles (X, CNOT, Toffoli, SWAP, Permutation), phase oracles and diagonal gates
        (Z, S, T, P, RZ, CP, Diagonal) keep the number of terms; a gate on k qubits multiplies it by at most 2^k
        (H on m qubits gives 2^m terms)
    e.g. quantum adders, Grover oracles applied to basis states, the modular arithmetic of Shor's algorithm
    (n <= 62 qubits: indices are 64-bit integers)

Reference: the sparse representation used by quantum computer-algebra and reversible-circuit simulators,
           e.g. K. De Raedt et al., Comput. Phys. Commun. 176, 121 (2007) (massively parallel simulators)
"""
import numpy as np
from Qsun.Qsimulator.Qgates_log import entry_matrix
from Qsun.Qsimulator.Qpauli import parse_pauli

class SparseSimulator:
    """sparse state on n <= 62 qubits, starting in |0...0>"""
    method = 'sparse'

    def __init__(self, n, max_terms=2**24, tol=1e-14):
        if n > 62:
            raise ValueError("the sparse simulator stores 64-bit indices: n <= 62")
        self.n = n
        self.index = np.zeros(1, np.int64)
        self.amp = np.ones(1, complex)
        self.max_terms = max_terms
        self.tol = tol
        self.max_terms_reached = 1

    @property
    def terms(self):
        return len(self.amp)

    def _bit(self, q):
        return np.int64(self.n - 1 - q)

    def run(self, log):
        for entry in log:
            self.apply(entry)
        return self

    def apply(self, entry):
        qubits, M = entry_matrix(entry)
        if isinstance(M, tuple):                                  # diagonal on the listed qubits
            self.amp = self.amp*np.asarray(M[1])[self._sub_index(qubits)]
            return
        self.apply_matrix(qubits, M)

    def _sub_index(self, qubits):
        """value of the listed qubits (first = most significant) for every stored basis state"""
        sub = np.zeros(len(self.index), np.int64)
        for q in qubits:
            sub = (sub << 1) | ((self.index >> self._bit(q)) & 1)
        return sub

    def apply_matrix(self, qubits, M):
        qubits = list(qubits)
        k = len(qubits)
        M = np.asarray(M, dtype=complex)
        sub = self._sub_index(qubits)
        mask = np.int64(0)
        for q in qubits:
            mask |= np.int64(1) << self._bit(q)
        rest = self.index & ~mask
        columns = M[:, sub]                                       # (2^k outputs, terms)
        nonzero = np.nonzero(np.abs(columns) > self.tol)
        out, term = nonzero
        new_index = rest[term].copy()
        for i, q in enumerate(qubits):
            new_index |= ((out >> (k - 1 - i)) & 1).astype(np.int64) << self._bit(q)
        new_amp = columns[out, term]*self.amp[term]
        keys, inverse = np.unique(new_index, return_inverse=True)
        amp = np.zeros(len(keys), complex)
        np.add.at(amp, inverse.reshape(-1), new_amp)
        keep = np.abs(amp) > self.tol
        self.index, self.amp = keys[keep], amp[keep]
        self.max_terms_reached = max(self.max_terms_reached, len(self.amp))
        if len(self.amp) > self.max_terms:
            raise MemoryError(f"{len(self.amp)} non-zero amplitudes > max_terms = {self.max_terms}")

    # ---- outputs
    def _rows_to_index(self, bits):
        if isinstance(bits, str):
            bits = [c == '1' for c in bits]
        rows = np.atleast_2d(np.asarray(bits, dtype=np.int64))
        return rows @ (np.int64(1) << np.arange(self.n - 1, -1, -1, dtype=np.int64))

    def amplitude(self, bits):
        single = isinstance(bits, str) or np.ndim(bits) == 1
        index = self._rows_to_index(bits)
        pos = np.searchsorted(self.index, index)
        pos = np.minimum(pos, len(self.index) - 1)
        out = np.where(self.index[pos] == index, self.amp[pos], 0)
        return out[0] if single else out

    def probability(self, bits):
        return np.abs(self.amplitude(bits))**2

    def norm(self):
        return float(np.sqrt(np.sum(np.abs(self.amp)**2)))

    def sample(self, shots, seed=None):
        rng = np.random.default_rng(seed)
        p = np.abs(self.amp)**2
        picks = self.index[rng.choice(len(p), shots, p=p/p.sum())]
        strings = [format(int(i), f'0{self.n}b') for i in picks]
        states, counts = np.unique(strings, return_counts=True)
        return list(states), counts

    def expectation(self, pauli):
        """<psi|P|psi> for a Pauli string (qubit 0 first)"""
        px, pz, pk = parse_pauli(pauli)
        if len(px) != self.n:
            raise ValueError("the Pauli string needs one letter per qubit")
        weights = np.int64(1) << np.arange(self.n - 1, -1, -1, dtype=np.int64)
        xmask, zmask = np.int64(px.astype(np.int64) @ weights), np.int64(pz.astype(np.int64) @ weights)
        # P|i> = i^k X^x Z^z |i> = i^k (-1)^{|z & i|} |i ^ x>
        parity = np.array([bin(int(v)).count('1') & 1 for v in (self.index & zmask)])
        target = self.index ^ xmask
        pos = np.minimum(np.searchsorted(self.index, target), len(self.index) - 1)
        found = self.index[pos] == target
        value = np.sum(np.conj(self.amp[pos][found])*(1j**pk)*np.where(parity[found], -1, 1)*self.amp[found])
        return float((value/np.sum(np.abs(self.amp)**2)).real)

    def statevector(self, max_qubits=26):
        if self.n > max_qubits:
            raise MemoryError(f"a state vector of {self.n} qubits needs 2^{self.n} amplitudes")
        psi = np.zeros(2**self.n, complex)
        psi[self.index] = self.amp
        return psi/np.linalg.norm(psi)
