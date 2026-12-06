# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

Stabilizer and Clifford+T simulators
    StabilizerState: a stabilizer state |S> on n qubits stored by n generators g_1..g_n (g_i |S> = |S>), as Pauli
        rows; a Clifford gate U updates every generator to U g U^dagger: O(n) per gate, any number of qubits
        (Gottesman-Knill). Amplitudes: the support of |S> is x_0 + span(X parts of the generators) (2^r points with
        |<x|S>| = 2^{-r/2}); the phase of <x|S> comes from the product of generators that maps x_0 to x.
        Pauli expectations <S|P|S> are 0 (P anticommutes with a generator) or a phase (P = phase * product of
        generators). Exact sampling: x_0 + a uniformly random combination of the X parts.
    CliffordTSimulator: |psi> = (sum_b c_b Q_b) |S>, with Pauli operators Q_b and one stabilizer state |S>
        - Clifford gate U:      U psi = (sum_b c_b U Q_b U^dagger) U|S>   (conjugate the terms, update |S>)
        - non-Clifford gate M:  M = sum_P alpha_P P  (T = e^{i pi/8} (cos(pi/8) I - i sin(pi/8) Z)), so
                                M psi = sum_{P, b} alpha_P c_b (P Q_b) |S>   (terms are merged when equal)
        every Q_b |S> is a stabilizer state, so this is a stabilizer-rank decomposition with at most 2^t terms for
        t T gates (or rotations with arbitrary angles); Clifford gates never add terms. Exact amplitudes and Pauli
        expectations for any n; exact sampling while the support (union of the cosets x_0 + a_b + span) is small.
        (Optimal decompositions reach 2^{0.468 t} terms exactly and 2^{0.228 t} approximately: Bravyi, Smith,
        Smolin 2016; Bravyi, Gosset 2016; here terms are merged but not compressed.)
    Results are exact up to a global phase.

References: D. Gottesman, arXiv:quant-ph/9807006 (1998); S. Aaronson and D. Gottesman, Phys. Rev. A 70, 052328 (2004);
            S. Bravyi, G. Smith, J. A. Smolin, Phys. Rev. X 6, 021043 (2016);
            S. Bravyi et al., Quantum 3, 181 (2019) (simulation by low-rank stabilizer decompositions)
"""
import numpy as np
from Qsun.Qsimulator.Qpauli import (multiply, parse_pauli, clifford_table, conjugate, pauli_decomposition,
                                    diagonal_decomposition)
from Qsun.Qsimulator.Qgates_log import entry_matrix, entry_name_qubits

_TABLES = {}

def _gate_table(entry):
    """(qubits, clifford table or None, matrix) of a log entry, with caching of the Clifford tables"""
    name, qubits = entry_name_qubits(entry)
    qubits_, M = entry_matrix(entry)
    if isinstance(M, tuple):                       # ('diagonal', d)
        return qubits_, None, M
    key = (len(qubits_), M.tobytes())
    if key not in _TABLES:
        _TABLES[key] = clifford_table(M) if len(qubits_) <= 4 else None
    return qubits_, _TABLES[key], M

def is_clifford_entry(entry):
    try:
        return _gate_table(entry)[1] is not None
    except ValueError:
        return False

class StabilizerState:
    """stabilizer state on n qubits (starts in |0...0>)"""
    def __init__(self, n):
        self.n = n
        self.x = np.zeros((n, n), bool)
        self.z = np.eye(n, dtype=bool)
        self.k = np.zeros(n, np.int64)
        self._canonical = None

    def copy(self):
        s = StabilizerState(self.n)
        s.x, s.z, s.k = self.x.copy(), self.z.copy(), self.k.copy()
        return s

    def apply_clifford(self, qubits, table):
        self.k = conjugate(self.x, self.z, self.k, qubits, table)
        self._canonical = None

    # ---- canonical form: X-pivot rows, then pure-Z rows (Gaussian elimination with phase tracking)
    def _canonicalize(self):
        if self._canonical is not None:
            return self._canonical
        x, z, k = self.x.copy(), self.z.copy(), self.k.copy()
        n = self.n
        def rowmul(i, j):                          # row i <- row j * row i
            x[i], z[i], k[i] = multiply(x[j], z[j], k[j], x[i], z[i], k[i])
        row = 0
        x_pivots = []
        for col in range(n):
            hits = np.nonzero(x[row:, col])[0]
            if len(hits) == 0:
                continue
            p = row + hits[0]
            for arr in (x, z, k):
                arr[[row, p]] = arr[[p, row]]
            for i in range(n):
                if i != row and x[i, col]:
                    rowmul(i, row)
            x_pivots.append(col)
            row += 1
            if row == n:
                break
        r = row
        z_pivots = []
        zrow = r
        for col in range(n):
            if zrow == n:
                break
            hits = np.nonzero(z[zrow:, col])[0]
            if len(hits) == 0:
                continue
            p = zrow + hits[0]
            for arr in (x, z, k):
                arr[[zrow, p]] = arr[[p, zrow]]
            for i in range(r, n):
                if i != zrow and z[i, col]:
                    rowmul(i, zrow)
            z_pivots.append(col)
            zrow += 1
        # x0: solve z_i . x0 = k_i / 2 (mod 2) on the pure-Z rows (reduced echelon: back substitution)
        x0 = np.zeros(n, bool)
        for i in range(n - 1, r - 1, -1):
            col = z_pivots[i - r]
            x0[col] = bool(((k[i]//2) + int(np.sum(z[i] & x0))) % 2)
        self._canonical = (x, z, k, r, np.array(x_pivots, int), np.array(z_pivots, int), x0)
        return self._canonical

    @property
    def rank(self):
        """r: the state is supported on 2^r basis states"""
        return self._canonicalize()[3]

    def amplitudes(self, bits):
        """<y|S> for every row y of bits (shape (m, n)), with <x_0|S> = 2^{-r/2} (global phase convention)"""
        x, z, k, r, xp, zp, x0 = self._canonicalize()
        bits = np.atleast_2d(np.asarray(bits, bool))
        d = bits ^ x0
        gx = np.zeros_like(d)
        gz = np.zeros_like(d)
        gk = np.zeros(len(d), np.int64)
        for i in range(r):
            use = d[:, xp[i]].copy()
            if not use.any():
                continue
            nx, nz, nk = multiply(gx, gz, gk, np.broadcast_to(x[i], d.shape), np.broadcast_to(z[i], d.shape), k[i])
            gx[use], gz[use], gk[use] = nx[use], nz[use], nk[use]
            d[use] ^= x[i]
        inside = ~d.any(axis=1)
        sign = np.where(np.sum(gz & x0, axis=1) % 2, -1, 1)
        return np.where(inside, (1j**gk)*sign*2**(-r/2), 0)

    def pauli_values(self, px, pz, pk):
        """<S|P|S> for Pauli rows (px, pz, pk) (arrays (m, n), (m, n), (m,))"""
        x, z, k, r, xp, zp, x0 = self._canonicalize()
        px, pz = np.atleast_2d(px).astype(bool), np.atleast_2d(pz).astype(bool)
        pk = np.atleast_1d(pk)
        anti = ((px.astype(np.int64) @ z.T.astype(np.int64)) + (pz.astype(np.int64) @ x.T.astype(np.int64))) % 2
        commuting = ~anti.any(axis=1)
        rx, rz = px.copy(), pz.copy()
        gx, gz = np.zeros_like(rx), np.zeros_like(rz)
        gk = np.zeros(len(rx), np.int64)
        for i in range(r):                                         # X part
            use = rx[:, xp[i]].copy()
            nx, nz, nk = multiply(gx, gz, gk, np.broadcast_to(x[i], rx.shape), np.broadcast_to(z[i], rx.shape), k[i])
            gx[use], gz[use], gk[use] = nx[use], nz[use], nk[use]
            rx[use] ^= x[i]
            rz[use] ^= z[i]
        for i in range(r, self.n):                                 # Z part
            use = rz[:, zp[i - r]].copy()
            nx, nz, nk = multiply(gx, gz, gk, np.broadcast_to(x[i], rx.shape), np.broadcast_to(z[i], rx.shape), k[i])
            gx[use], gz[use], gk[use] = nx[use], nz[use], nk[use]
            rz[use] ^= z[i]
        ok = commuting & ~rx.any(axis=1) & ~rz.any(axis=1)
        return np.where(ok, 1j**((pk - gk) % 4), 0)

    def support_basis(self):
        """x_0 and the X parts spanning the support"""
        x, z, k, r, xp, zp, x0 = self._canonicalize()
        return x0, x[:r]

class CliffordTSimulator:
    """|psi> = sum_b c_b Q_b |S>  (Clifford+T, or Clifford + any small non-Clifford gates)
    clifford_only=True: the stabilizer simulator (non-Clifford gates raise an error)
    max_terms: error when the decomposition grows beyond it"""
    def __init__(self, n, clifford_only=False, max_terms=2**16, tol=1e-12):
        self.n = n
        self.state = StabilizerState(n)
        self.tx = np.zeros((1, n), bool)
        self.tz = np.zeros((1, n), bool)
        self.c = np.ones(1, complex)
        self.clifford_only = clifford_only
        self.max_terms = max_terms
        self.tol = tol
        self.non_clifford_gates = 0

    @property
    def method(self):
        return 'stabilizer' if self.clifford_only else 'clifford_t'

    @property
    def terms(self):
        return len(self.c)

    def run(self, log):
        for entry in log:
            self.apply(entry)
        return self

    def apply(self, entry):
        qubits, table, M = _gate_table(entry)
        if table is not None:
            k = conjugate(self.tx, self.tz, np.zeros(len(self.c), np.int64), qubits, table)
            self.c = self.c*(1j**k)
            self.state.apply_clifford(qubits, table)
            return
        if self.clifford_only:
            raise ValueError(f"gate {entry_name_qubits(entry)[0]} is not a Clifford gate: use the Clifford+T simulator")
        if isinstance(M, tuple):
            px, pz, alpha = diagonal_decomposition(M[1], self.tol)
        else:
            if len(qubits) > 4:
                raise ValueError("non-Clifford gates on more than 4 qubits are not decomposed into Paulis")
            px, pz, alpha = pauli_decomposition(M, self.tol)
        self.non_clifford_gates += 1
        m = len(self.c)
        qubits = list(qubits)
        new_x = np.repeat(self.tx[None], len(alpha), axis=0)
        new_z = np.repeat(self.tz[None], len(alpha), axis=0)
        # (P on qubits) * Q_b: sign (-1)^{P_z . Q_x} on the gate's qubits
        sign = (pz.astype(np.int64) @ self.tx[:, qubits].T.astype(np.int64)) % 2          # (terms of P, m)
        new_x[:, :, qubits] ^= px[:, None, :]
        new_z[:, :, qubits] ^= pz[:, None, :]
        new_c = alpha[:, None]*self.c[None, :]*np.where(sign, -1, 1)
        self._merge(new_x.reshape(-1, self.n), new_z.reshape(-1, self.n), new_c.reshape(-1))

    def _merge(self, x, z, c):
        packed = np.concatenate([np.packbits(x, axis=1), np.packbits(z, axis=1)], axis=1)
        keys, first, inverse = np.unique(packed, axis=0, return_index=True, return_inverse=True)
        inverse = inverse.reshape(-1)
        total = np.zeros(len(keys), complex)
        np.add.at(total, inverse, c)
        keep = np.abs(total) > self.tol
        self.tx, self.tz, self.c = x[first][keep], z[first][keep], total[keep]
        if len(self.c) > self.max_terms:
            raise MemoryError(f"{len(self.c)} stabilizer terms > max_terms = {self.max_terms}")

    # ---- outputs (exact, up to a global phase)
    def amplitude(self, bits):
        """<x|psi> for one bitstring (str or bits) or an array of bit rows"""
        single = isinstance(bits, str) or np.ndim(bits) == 1
        rows = _rows(bits, self.n)
        total = np.zeros(len(rows), complex)
        for b in range(len(self.c)):
            # <x| X^a Z^b |S> = (-1)^{b.(x + a)} <x + a|S>
            shifted = rows ^ self.tx[b]
            sign = np.where(np.sum(shifted & self.tz[b], axis=1) % 2, -1, 1)
            total += self.c[b]*sign*self.state.amplitudes(shifted)
        return total[0] if single else total

    def probability(self, bits):
        return np.abs(self.amplitude(bits))**2

    def _bilinear(self, px, pz, pk):
        """sum_{b, b'} conj(c_b) c_b' <S| Q_b^dagger P Q_b' |S>"""
        m = len(self.c)
        total = 0j
        for start in range(0, m, 256):
            b = np.arange(start, min(m, start + 256))
            dag = np.where(np.sum(self.tx[b] & self.tz[b], axis=1) % 2, -1, 1)       # Q^dagger = (-1)^{a.b} Q
            ax, az, ak = multiply(self.tx[b][:, None], self.tz[b][:, None], 0, px, pz, pk)          # Q_b P
            rx, rz, rk = multiply(ax, az, ak, self.tx[None], self.tz[None], 0)                       # Q_b P Q_b'
            vals = self.state.pauli_values(rx.reshape(-1, self.n), rz.reshape(-1, self.n),
                                           np.broadcast_to(rk, rx.shape[:2]).reshape(-1)).reshape(len(b), m)
            total += np.sum((self.c[b].conj()*dag)[:, None]*self.c[None, :]*vals)
        return total

    def norm(self):
        zero = np.zeros(self.n, bool)
        return float(self._bilinear(zero, zero, 0).real)

    def expectation(self, pauli):
        """<psi|P|psi> for a Pauli string such as 'XZIY' (qubit 0 first)"""
        px, pz, pk = parse_pauli(pauli)
        if len(px) != self.n:
            raise ValueError("the Pauli string needs one letter per qubit")
        return float((self._bilinear(px, pz, pk)/self.norm()).real)

    def support(self, max_points=2**22):
        """all basis states with a possibly non-zero amplitude (rows of bits)"""
        x0, basis = self.state.support_basis()
        r = len(basis)
        _, _, _, _, xp, _, _ = self.state._canonicalize()
        reps = self.tx.copy()
        for i in range(r):                                   # coset representatives of a_b modulo the span
            use = reps[:, xp[i]].copy()
            reps[use] ^= basis[i]
        reps = np.unique(reps, axis=0)
        if len(reps)*2**r > max_points:
            raise MemoryError(f"support of {len(reps)} x 2^{r} basis states > max_points = {max_points}")
        span = np.zeros((2**r, self.n), bool)
        for i in range(r):
            span[2**i:2**(i + 1)] = span[:2**i] ^ basis[i]
        return (x0 ^ reps[:, None, :] ^ span[None, :, :]).reshape(-1, self.n)

    def sample(self, shots, seed=None, max_points=2**22):
        """measure every qubit `shots` times: (bitstrings, counts)"""
        rng = np.random.default_rng(seed)
        if len(self.c) == 1:                                 # one stabilizer term: uniform on its support
            x0, basis = self.state.support_basis()
            coefficients = rng.integers(0, 2, (shots, len(basis))).astype(bool)
            rows = x0 ^ ((coefficients.astype(np.int64) @ basis.astype(np.int64)) % 2).astype(bool)
            rows ^= self.tx[0]
        else:
            points = self.support(max_points)
            p = self.probability(points)
            rows = points[rng.choice(len(points), shots, p=p/p.sum())]
        strings = [''.join('1' if v else '0' for v in row) for row in rows]
        states, counts = np.unique(strings, return_counts=True)
        return list(states), counts

    def statevector(self, max_qubits=22):
        if self.n > max_qubits:
            raise MemoryError(f"a state vector of {self.n} qubits needs 2^{self.n} amplitudes")
        index = np.arange(2**self.n)
        rows = ((index[:, None] >> np.arange(self.n - 1, -1, -1)) & 1).astype(bool)
        psi = self.amplitude(rows)
        return psi/np.linalg.norm(psi)

def _rows(bits, n):
    if isinstance(bits, str):
        bits = [c == '1' for c in bits]
    rows = np.atleast_2d(np.asarray(bits, bool))
    if rows.shape[1] != n:
        raise ValueError(f"a basis state has {n} bits")
    return rows
