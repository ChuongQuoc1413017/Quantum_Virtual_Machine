# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

Matrix product state (MPS) simulator for low-entanglement circuits
    |psi> = sum_x A_0[x_0] A_1[x_1] ... A_{n-1}[x_{n-1}] |x>,   A_j[x] a chi_{j} x chi_{j+1} matrix
    memory O(n chi^2), a two-qubit gate costs O(chi^3): exponentially cheaper than a state vector when the
    entanglement entropy across every cut stays small (chi >= 2^S); exact while chi stays below max_bond
    - an orthogonality centre is kept, so every truncation is optimal (it discards the smallest Schmidt values)
    - gates on k > 1 qubits: the qubits are moved next to each other with SWAPs, the k sites are contracted, the
      gate is applied, and the block is split again by SVDs; the SWAPs are then undone
    - truncation: keep at most max_bond singular values and drop those with s_i^2 < cutoff * sum s^2;
      truncation_error = sum of the discarded weights (the fidelity is at least about 1 - truncation_error)
    - outputs: amplitudes, exact sampling (left to right with a right-canonical MPS), Pauli expectations
      (transfer matrices), bond dimensions and entanglement entropies, the state vector for small n

References: G. Vidal, Phys. Rev. Lett. 91, 147902 (2003); U. Schollwoeck, Ann. Phys. 326, 96 (2011);
            Y. Zhou, E. M. Stoudenmire, X. Waintal, Phys. Rev. X 10, 041038 (2020)
"""
import numpy as np
from Qsun.Qsimulator.Qgates_log import entry_matrix
from Qsun.Qsimulator.Qpauli import parse_pauli

_SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)

class MPSSimulator:
    """MPS on n qubits, starting in |0...0>"""
    method = 'mps'

    def __init__(self, n, max_bond=256, cutoff=1e-12, max_block=6):
        self.n = n
        self.max_bond = max_bond
        self.cutoff = cutoff
        self.max_block = max_block
        self.tensors = [np.zeros((1, 2, 1), complex) for _ in range(n)]
        for A in self.tensors:
            A[0, 0, 0] = 1
        self.center = 0
        self.truncation_error = 0.0
        self.max_bond_reached = 1

    # ---- canonical form
    def _move_center(self, site):
        while self.center < site:
            j = self.center
            A = self.tensors[j]
            Q, R = np.linalg.qr(A.reshape(-1, A.shape[2]))
            self.tensors[j] = Q.reshape(A.shape[0], 2, -1)
            self.tensors[j + 1] = np.tensordot(R, self.tensors[j + 1], axes=(1, 0))
            self.center += 1
        while self.center > site:
            j = self.center
            A = self.tensors[j]
            Q, R = np.linalg.qr(A.reshape(A.shape[0], -1).T)
            self.tensors[j] = Q.T.reshape(-1, 2, A.shape[2])
            self.tensors[j - 1] = np.tensordot(self.tensors[j - 1], R.T, axes=(2, 0))
            self.center -= 1

    def _split(self, theta, first):
        """split theta (chi_l, 2, ..., 2, chi_r) over consecutive sites starting at `first`, centre at the last site"""
        k = theta.ndim - 2
        for i in range(k - 1):
            chi_l = theta.shape[0]
            M = theta.reshape(chi_l*2, -1)
            U, s, Vh = np.linalg.svd(M, full_matrices=False)
            weight = s**2
            total = weight.sum()
            keep = max(1, min(self.max_bond, int(np.sum(weight > self.cutoff*total))))
            self.truncation_error += float(weight[keep:].sum()/total) if total > 0 else 0.0
            U, s, Vh = U[:, :keep], s[:keep], Vh[:keep]
            s = s/np.linalg.norm(s)
            self.max_bond_reached = max(self.max_bond_reached, keep)
            self.tensors[first + i] = U.reshape(chi_l, 2, keep)
            theta = (s[:, None]*Vh).reshape((keep,) + theta.shape[2:])
        self.tensors[first + k - 1] = theta.reshape(theta.shape[0], 2, theta.shape[-1])
        self.center = first + k - 1

    def _apply_block(self, first, M, k):
        """apply the 2^k x 2^k matrix M on the sites first .. first+k-1 (first site = most significant)"""
        self._move_center(first)
        theta = self.tensors[first]
        for j in range(1, k):
            theta = np.tensordot(theta, self.tensors[first + j], axes=(-1, 0))
        shape = theta.shape
        theta = theta.reshape(shape[0], 2**k, shape[-1])
        theta = np.einsum('ij,ajb->aib', M, theta).reshape(shape)
        self._split(theta, first)

    def _swap_sites(self, j):
        self._apply_block(j, _SWAP, 2)

    # ---- gates
    def run(self, log):
        for entry in log:
            self.apply(entry)
        return self

    def apply(self, entry):
        qubits, M = entry_matrix(entry)
        if isinstance(M, tuple):                         # diagonal on all the listed qubits
            M = np.diag(M[1])
        self.apply_matrix(qubits, M)

    def apply_matrix(self, qubits, M):
        """apply the matrix M on the listed qubits (first listed = most significant bit of M)"""
        qubits = list(qubits)
        k = len(qubits)
        M = np.asarray(M, dtype=complex)
        if k == 1:
            j = qubits[0]
            self.tensors[j] = np.einsum('ij,ajb->aib', M, self.tensors[j])
            return
        if k > self.max_block:
            raise ValueError(f"gates on {k} > max_block = {self.max_block} qubits are not supported by the MPS simulator")
        # reorder M to increasing qubit order
        order = np.argsort(qubits)
        sorted_q = [qubits[i] for i in order]
        T = M.reshape([2]*(2*k))
        T = np.transpose(T, list(order) + [k + i for i in order]).reshape(2**k, 2**k)
        # bring the qubits next to the first one with SWAPs (site of qubit q: q, the order is restored afterwards)
        swaps = []
        first = sorted_q[0]
        for i, q in enumerate(sorted_q[1:], start=1):
            for s in range(q - 1, first + i - 1, -1):
                self._swap_sites(s)
                swaps.append(s)
        self._apply_block(first, T, k)
        for s in reversed(swaps):
            self._swap_sites(s)

    # ---- outputs
    def bond_dimensions(self):
        return [A.shape[2] for A in self.tensors[:-1]]

    def norm(self):
        self._move_center(self.center)
        return float(np.linalg.norm(self.tensors[self.center]))

    def entanglement_entropy(self, cut, base=2):
        """entropy across the cut between qubits cut-1 and cut (1 <= cut <= n-1), from the Schmidt values"""
        self._move_center(cut - 1)
        A = self.tensors[cut - 1]
        s = np.linalg.svd(A.reshape(-1, A.shape[2]), compute_uv=False)
        p = s**2/np.sum(s**2)
        p = p[p > 1e-15]
        return float(-np.sum(p*np.log(p))/np.log(base))

    def amplitude(self, bits):
        """<x|psi> for one bitstring or an array of bit rows"""
        single = isinstance(bits, str) or np.ndim(bits) == 1
        if isinstance(bits, str):
            bits = [c == '1' for c in bits]
        rows = np.atleast_2d(np.asarray(bits, dtype=int))
        out = np.empty(len(rows), complex)
        for r, row in enumerate(rows):
            v = self.tensors[0][:, row[0], :]
            for j in range(1, self.n):
                v = v @ self.tensors[j][:, row[j], :]
            out[r] = v[0, 0]
        return out[0] if single else out

    def probability(self, bits):
        return np.abs(self.amplitude(bits))**2

    def statevector(self, max_qubits=24):
        if self.n > max_qubits:
            raise MemoryError(f"a state vector of {self.n} qubits needs 2^{self.n} amplitudes")
        psi = self.tensors[0].reshape(2, -1)
        for j in range(1, self.n):
            A = self.tensors[j]
            psi = (psi @ A.reshape(A.shape[0], -1)).reshape(-1, A.shape[2])
        psi = psi.reshape(-1)
        return psi/np.linalg.norm(psi)

    def sample(self, shots, seed=None):
        """exact samples of all qubits: (bitstrings, counts)"""
        rng = np.random.default_rng(seed)
        self._move_center(0)                               # sites 1..n-1 right-normalized
        norm = np.linalg.norm(self.tensors[0])
        left = np.ones((shots, 1), complex)/norm
        bits = np.zeros((shots, self.n), dtype=np.int8)
        for j in range(self.n):
            A = self.tensors[j]
            branches = [left @ A[:, b, :] for b in (0, 1)]
            p0 = np.sum(np.abs(branches[0])**2, axis=1)
            p1 = np.sum(np.abs(branches[1])**2, axis=1)
            one = rng.random(shots)*(p0 + p1) >= p0
            bits[:, j] = one
            chosen = np.where(one[:, None], branches[1], branches[0])
            p = np.where(one, p1, p0)
            left = chosen/np.sqrt(np.maximum(p, 1e-300))[:, None]
        strings = [''.join(map(str, row)) for row in bits]
        states, counts = np.unique(strings, return_counts=True)
        return list(states), counts

    def expectation(self, pauli):
        """<psi|P|psi> for a Pauli string such as 'XZIY' (qubit 0 first)"""
        px, pz, pk = parse_pauli(pauli)
        if len(px) != self.n:
            raise ValueError("the Pauli string needs one letter per qubit")
        single = {(False, False): np.eye(2), (True, False): np.array([[0, 1], [1, 0]]),
                  (False, True): np.diag([1, -1]), (True, True): np.array([[0, -1], [1, 0]])}   # X Z = -iY
        E = np.ones((1, 1), complex)
        norm = np.ones((1, 1), complex)
        for j in range(self.n):
            A = self.tensors[j]
            O = single[(bool(px[j]), bool(pz[j]))]
            E = np.einsum('ab,asc,st,btd->cd', E, A.conj(), O, A)
            norm = np.einsum('ab,asc,btd,st->cd', norm, A.conj(), A, np.eye(2))
        return float(((1j**pk)*E[0, 0]/norm[0, 0]).real)
