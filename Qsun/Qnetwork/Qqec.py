# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 08, 2026

Quantum error correction for quantum networks
    StabilizerCode : a [[n, 1, d]] stabilizer code given by its stabilizer generators and logical operators
        .logical_states / .encode   : |0_L>, |1_L> (projection onto the code space) and a|0_L> + b|1_L> as a Qsun
                                      Wavefunction
        .syndrome / .decoder        : syndrome of a Pauli error (symplectic form) and a minimum-weight lookup decoder
        .logical_error_rate         : Pauli-frame Monte Carlo (fast, like Stim): independent Pauli errors per qubit,
                                      optional erasures (heralded losses, decoded with their positions),
                                      noisy syndrome measurement repeated `rounds` times (majority vote)
        .logical_fidelity           : state-vector trajectories with any Qsun.Qnoise channel (amplitude damping, ...),
                                      projective syndrome measurement, correction, fidelity with the ideal state
    codes        : repetition_code (bit or phase flip), shor_code [[9,1,3]], steane_code [[7,1,3]],
                   five_qubit_code [[5,1,3]]; StabilizerGroup / css_code / bivariate_bicycle_code: any k, erasure
                   analysis only (e.g. the [[72, 12, 6]] bivariate bicycle code)
    network level: path_pauli_channel (a qubit sent along a path), teleportation_channel (a qubit teleported with
                   a Bell-diagonal pair), transmit_logical (encoded vs unencoded transmission between two nodes),
                   DistributedQEC (physical qubits of one logical qubit stored on different nodes)
    imperfect nodes (correlated faults): a failing node erases every physical qubit stored on it or routed through it
                   .erasure_correctable : exact GF(2) test of an erasure pattern (no lookup table, any code size)
                   exposure             : {node: qubits lost if the node fails} from a placement and routes
                   node_disjoint_routes : greedy node-disjoint routes from an encoding node to the storage nodes
                   node_erasure_distance: network distance d_node, the smallest number of failing nodes that destroys
                                          the logical qubit, ceil(d / c_max) <= d_node <= d
                   node_failure_rate    : probability that independent node failures are not correctable
                                          (exact enumeration or Monte Carlo)
                   leading_failure_rate : sum over the smallest fatal node sets of the product of their q_v
                   correlated_logical_error_rate : Monte Carlo with node failures (heralded erasures) and independent
                                          Pauli noise, erasure-aware decoding
                   qubit_pauli_noise, placement_exposure : per-qubit noise and exposure of a placement
                                          ('teleport' or 'direct' delivery)
                   estimated_logical_error_rate : leading-order estimate (node failures, failure + Pauli, Pauli pairs)
                   delivery_noise, block_error_rate : delivery of a block in time (pairs built in parallel, waiting,
                                          rebuilds after relay failures, memory decay) or direct sending (losses)
                   calibrate_extraction : constants of the extraction term of the estimate (optimize_placement(extraction=))
                   extraction_plan, circuit_logical_error_rate : circuit-level syndrome extraction across the nodes
                                          (one ancilla per stabilizer, remote gates consume Bell pairs, noisy local
                                          gates and readout), Pauli-frame simulation
                   nearest_placement / optimize_placement : baseline (best-fidelity nodes first) and local search
                                          (moves, swaps, restarts) under node memory capacities

References: D. Gottesman, PhD thesis, arXiv:quant-ph/9705052 (1997); P. W. Shor, Phys. Rev. A 52, R2493 (1995);
            A. M. Steane, Phys. Rev. Lett. 77, 793 (1996); R. Laflamme et al., Phys. Rev. Lett. 77, 198 (1996);
            C. Gidney, Quantum 5, 497 (2021) (Stim); S. Bravyi et al., Nature 627, 778 (2024) (bivariate bicycle codes); J. Eisert et al., Phys. Rev. A 62, 052317 (2000) (remote CNOT); M. Grassl et al., Phys. Rev. A 56, 33 (1997) (erasures);
            S. Muralidharan et al., Sci. Rep. 6, 20463 (2016) (QEC-based quantum networks)
"""
import itertools
import numpy as np
from Qsun.Qnetwork.Qstates import PAULI, bell_coefficients
from Qsun.Qnetwork.Qmodels import _gf2_rank

_INDEX = {'I': 0, 'X': 1, 'Y': 2, 'Z': 3}

def pauli_bits(pauli):
    """symplectic form (x bits, z bits) of a Pauli string"""
    x = np.array([c in 'XY' for c in pauli], dtype=np.uint8)
    z = np.array([c in 'ZY' for c in pauli], dtype=np.uint8)
    return x, z

def bits_to_pauli(x, z):
    return ''.join('IXZY'[int(a) + 2*int(b)] for a, b in zip(x, z))

def pauli_matrix(pauli):
    M = np.array([[1.0 + 0j]])
    for c in pauli:
        M = np.kron(M, PAULI[c])
    return M

def commutes(p, q):
    """True if the Pauli strings p and q commute"""
    px, pz = pauli_bits(p)
    qx, qz = pauli_bits(q)
    return int(np.sum(px & qz) + np.sum(pz & qx)) % 2 == 0

class StabilizerCode:
    def __init__(self, name, stabilizers, logical_x, logical_z, distance=None):
        """
        stabilizers : n - 1 independent commuting Pauli strings (one character per qubit, qubit 0 first)
        logical_x, logical_z : logical operators (commute with the stabilizers, anticommute with each other)
        """
        self.name = name
        self.stabilizers = list(stabilizers)
        self.logical_x, self.logical_z = logical_x, logical_z
        self.n = len(logical_x)
        for s in self.stabilizers + [logical_z]:
            if len(s) != self.n:
                raise ValueError("every operator must act on n qubits")
        for a, b in itertools.combinations(self.stabilizers, 2):
            if not commutes(a, b):
                raise ValueError(f"the stabilizers {a} and {b} do not commute")
        for s in self.stabilizers:
            if not (commutes(s, logical_x) and commutes(s, logical_z)):
                raise ValueError(f"the logical operators must commute with the stabilizer {s}")
        if commutes(logical_x, logical_z):
            raise ValueError("the logical X and Z must anticommute")
        self._sx = np.array([pauli_bits(s)[0] for s in self.stabilizers], dtype=np.uint8)
        self._sz = np.array([pauli_bits(s)[1] for s in self.stabilizers], dtype=np.uint8)
        self._lx = pauli_bits(logical_x)
        self._lz = pauli_bits(logical_z)
        self.distance = distance
        self._table = None
        self._erasure_tables = {}
        self._correctable = {}
        self._failure_cache = {}
        self._states = None

    def __repr__(self):
        d = f', {self.distance}' if self.distance else ''
        return f"StabilizerCode('{self.name}', [[{self.n}, 1{d}]])"

    """
    code space
    """
    def logical_states(self):
        """|0_L> (stabilizers and Z_L equal +1) and |1_L> = X_L |0_L>, as 2^n vectors"""
        if self._states is None:
            d = 2**self.n
            P = np.eye(d, dtype=complex)
            for s in self.stabilizers + [self.logical_z]:
                P = P @ (np.eye(d) + pauli_matrix(s))/2
            column = int(np.argmax(np.linalg.norm(P, axis=0)))
            zero = P[:, column]/np.linalg.norm(P[:, column])
            one = pauli_matrix(self.logical_x) @ zero
            self._states = (zero, one)
        return self._states

    def encode(self, alpha=1.0, beta=0.0):
        """Qsun Wavefunction of a|0_L> + b|1_L>"""
        from Qsun.Qcircuit import Qubit
        zero, one = self.logical_states()
        norm = np.sqrt(abs(alpha)**2 + abs(beta)**2)
        circuit = Qubit(self.n)
        circuit.amplitude = (alpha*zero + beta*one)/norm
        return circuit

    """
    syndromes and decoding
    """
    def syndrome(self, error):
        """syndrome bits of a Pauli error (1 = the stabilizer anticommutes with the error)"""
        x, z = pauli_bits(error)
        return tuple(int(b) for b in (self._sx @ z + self._sz @ x) % 2)

    def _syndrome_index(self, x, z):
        """integer syndromes of arrays of errors (shots, n)"""
        s = (x.astype(np.int64) @ self._sz.T.astype(np.int64) + z.astype(np.int64) @ self._sx.T.astype(np.int64)) % 2
        return s @ (1 << np.arange(s.shape[1] - 1, -1, -1)), s

    def is_logical_error(self, residual):
        """True if a Pauli with trivial syndrome acts as a non-trivial logical operator"""
        x, z = pauli_bits(residual)
        return bool(self._logical_flips(x[None], z[None])[0])

    def _logical_flips(self, x, z):
        flips_x = (x.astype(np.int64) @ self._lz[1] + z.astype(np.int64) @ self._lz[0]) % 2     # anticommutes with Z_L
        flips_z = (x.astype(np.int64) @ self._lx[1] + z.astype(np.int64) @ self._lx[0]) % 2     # anticommutes with X_L
        return (flips_x + flips_z) > 0

    def _build_table(self, free=(), max_weight=None):
        """minimum-weight correction for every syndrome; errors on the `free` qubits (erasures) cost nothing"""
        n, m = self.n, len(self.stabilizers)
        free = tuple(sorted(free))
        others = [q for q in range(n) if q not in free]
        max_weight = n if max_weight is None else max_weight
        table_x = np.zeros((2**m, n), dtype=np.uint8)
        table_z = np.zeros((2**m, n), dtype=np.uint8)
        found = np.zeros(2**m, dtype=bool)
        for w in range(0, max_weight + 1):
            for support in itertools.combinations(others, w):
                for paulis in itertools.product('XYZ', repeat=w):
                    for free_paulis in itertools.product('IXYZ', repeat=len(free)):
                        e = ['I']*n
                        for q, p in zip(support, paulis):
                            e[q] = p
                        for q, p in zip(free, free_paulis):
                            e[q] = p
                        x, z = pauli_bits(''.join(e))
                        index = int(self._syndrome_index(x[None], z[None])[0][0])
                        if not found[index]:
                            found[index] = True
                            table_x[index], table_z[index] = x, z
            if found.all():
                break
        return table_x, table_z

    def _erasure_table(self, free, max_weight=1):
        """vectorized minimum-weight table when the qubits in `free` are erased: any Pauli on them costs nothing,
        up to max_weight errors on the other qubits (fewest first)
        Updated on Wednesday Dec 09, 2026: replaces _build_table(free) for erasures (vectorized: correlated node
        failures erase whole groups of qubits, so many patterns occur)"""
        n, m = self.n, len(self.stabilizers)
        free = list(free)
        others = [q for q in range(n) if q not in free]
        on_free = np.array(list(itertools.product(range(4), repeat=len(free))), dtype=np.uint8).reshape(-1, len(free))
        table_x = np.zeros((2**m, n), dtype=np.uint8)
        table_z = np.zeros((2**m, n), dtype=np.uint8)
        found = np.zeros(2**m, dtype=bool)
        for w in range(0, max_weight + 1):
            outside = [(support, paulis) for support in itertools.combinations(others, w)
                       for paulis in itertools.product((1, 2, 3), repeat=w)]
            kind = np.zeros((len(outside)*len(on_free), n), dtype=np.uint8)
            kind[:, free] = np.tile(on_free, (len(outside), 1))
            for i, (support, paulis) in enumerate(outside):
                kind[i*len(on_free):(i + 1)*len(on_free), list(support)] = paulis
            x = ((kind == 1) | (kind == 2)).astype(np.uint8)
            z = ((kind == 2) | (kind == 3)).astype(np.uint8)
            index = self._syndrome_index(x, z)[0]
            first = np.unique(index, return_index=True)[1]
            new = first[~found[index[first]]]
            table_x[index[new]], table_z[index[new]] = x[new], z[new]
            found[index[new]] = True
            if found.all():
                break
        return table_x, table_z

    def decoder(self):
        """lookup table {syndrome tuple: minimum-weight Pauli correction}"""
        if self._table is None:
            self._table = self._build_table()
        tx, tz = self._table
        m = len(self.stabilizers)
        return {tuple((i >> (m - 1 - k)) & 1 for k in range(m)): bits_to_pauli(tx[i], tz[i]) for i in range(2**m)}

    def decode(self, syndrome):
        return self.decoder()[tuple(syndrome)]

    def erasure_failure_probability(self, erased=(), extra=None):
        """probability that erasure-aware decoding fails when the qubits in `erased` are replaced by maximally mixed
        ones (uniformly random Paulis on them) and the Pauli `extra` ({qubit: 'X', 'Y' or 'Z'}) acts on other qubits
        (exact average over the 4^|erased| replacements)"""
        E = tuple(sorted(set(int(q) for q in erased)))
        extra = tuple(sorted((int(q), c) for q, c in (extra or {}).items()))
        key = (E, extra)
        if key not in self._failure_cache:
            kind = np.array(list(itertools.product(range(4), repeat=len(E))), dtype=np.uint8).reshape(4**len(E), len(E))
            full = np.zeros((len(kind), self.n), dtype=np.uint8)
            full[:, list(E)] = kind
            for q, c in extra:
                full[:, q] = 'IXYZ'.index(c)
            x = ((full == 1) | (full == 2)).astype(np.uint8)
            z = ((full == 2) | (full == 3)).astype(np.uint8)
            index = self._syndrome_index(x, z)[0]
            if E:
                if E not in self._erasure_tables:
                    self._erasure_tables[E] = self._erasure_table(E, max_weight=1)
                tx, tz = self._erasure_tables[E]
            else:
                if self._table is None:
                    self._table = self._build_table()
                tx, tz = self._table
            rx, rz = x ^ tx[index], z ^ tz[index]
            failed = self._logical_flips(rx, rz) | self._syndrome_index(rx, rz)[1].any(axis=1)
            self._failure_cache[key] = float(failed.mean())
        return self._failure_cache[key]

    def erasure_correctable(self, erased):
        """True if the logical qubit survives the loss of the qubits in `erased` (positions known): no nontrivial
        logical operator is supported on them. Exact GF(2) test, no lookup table (works for any code size):
            dim{Paulis on E commuting with every stabilizer} = 2|E| - rank(S restricted to E)
            dim{stabilizers supported on E}                  = m - rank(S restricted to the other qubits)
        the erasure is correctable iff the two dimensions are equal (Grassl et al. 1997)"""
        E = tuple(sorted(set(int(q) for q in erased)))
        if E not in self._correctable:
            if any(q < 0 or q >= self.n for q in E):
                raise ValueError(f"qubits must be in 0..{self.n - 1}")
            rest = [q for q in range(self.n) if q not in E]
            S = np.hstack([self._sx, self._sz])
            on_E = S[:, list(E) + [self.n + q for q in E]]
            on_rest = S[:, rest + [self.n + q for q in rest]]
            m = len(self.stabilizers)
            commuting = 2*len(E) - (_gf2_rank(on_E) if E else 0)
            stabilizers = m - (_gf2_rank(on_rest) if rest else 0)
            self._correctable[E] = commuting == stabilizers
        return self._correctable[E]

    """
    simulations
    """
    def logical_error_rate(self, p_x, p_y=None, p_z=None, n_shots=100000, erasure=0.0, erasure_aware=True,
                           measurement_error=0.0, rounds=1, erased=None, seed=None):
        """Pauli-frame Monte Carlo of one block
        p_x, p_y, p_z : per-qubit Pauli error probabilities (numbers, arrays of length n, or arrays (n_shots, n);
                        p_y, p_z default 0);
                        a depolarizing channel with parameter p is p_x = p_y = p_z = p/4
        erasure       : per-qubit loss probability (number or array of length n); a lost qubit is replaced by a
                        maximally mixed one (random Pauli) and its position is known (decoded with it if erasure_aware)
        measurement_error, rounds : every syndrome bit is read wrong with this probability in each of the rounds,
                        the majority vote is used (phenomenological model of noisy syndrome extraction)
        erased        : explicit erasure pattern of every shot (bool array (n_shots, n)), e.g. correlated node failures;
                        replaces the independent sampling of `erasure`
        returns dict: logical_error_rate, stderr, physical_error_rate (probability of any error on one qubit)"""
        rng = np.random.default_rng(seed)
        n = self.n
        p_y = 0.0 if p_y is None else p_y
        p_z = 0.0 if p_z is None else p_z
        # Updated on Wednesday Dec 09, 2026: p_x, p_y, p_z may also be arrays (n_shots, n): one noise level per shot
        # (the waiting time of a delivery changes from shot to shot, and is shared by the qubits of the block)
        shape = (n_shots, n) if any(np.ndim(v) == 2 for v in (p_x, p_y, p_z)) else (n,)
        P = np.stack([np.broadcast_to(np.asarray(v, dtype=float), shape) for v in (p_x, p_y, p_z)])      # (3, ...)
        cumulative = np.cumsum(P, axis=0)
        u = rng.random((n_shots, n))
        kind = np.where(u < cumulative[0], 1, np.where(u < cumulative[1], 2, np.where(u < cumulative[2], 3, 0)))
        # Updated on Wednesday Dec 09, 2026: erasure can be one probability per qubit (heralded losses of DistributedQEC)
        erasure = np.broadcast_to(np.asarray(erasure, dtype=float), (n,))
        if erased is not None:
            erased = np.asarray(erased, dtype=bool)
            if erased.shape != (n_shots, n):
                raise ValueError(f"erased must have shape ({n_shots}, {n})")
            lossy = bool(erased.any())
        else:
            lossy = bool(np.any(erasure > 0))
            erased = rng.random((n_shots, n)) < erasure[None, :] if lossy else np.zeros((n_shots, n), dtype=bool)
        kind = np.where(erased, rng.integers(0, 4, (n_shots, n)), kind)
        x = ((kind == 1) | (kind == 2)).astype(np.uint8)
        z = ((kind == 2) | (kind == 3)).astype(np.uint8)
        index, s = self._syndrome_index(x, z)
        if measurement_error > 0:
            votes = np.zeros_like(s)
            for r in range(rounds):
                votes += s ^ (rng.random(s.shape) < measurement_error)
            s = (2*votes > rounds).astype(np.int64)
            index = s @ (1 << np.arange(s.shape[1] - 1, -1, -1))
        if self._table is None:
            self._table = self._build_table()
        cx, cz = self._table[0][index], self._table[1][index]
        if lossy and erasure_aware:
            # Updated on Wednesday Dec 09, 2026: shots grouped by erasure pattern (one table per pattern, vectorized),
            # every pattern decoded with its positions (the limit of 4 erased qubits is gone)
            rows = np.nonzero(erased.any(axis=1))[0]
            patterns, inverse = np.unique(erased[rows], axis=0, return_inverse=True)
            inverse = np.ravel(inverse)
            for i, mask in enumerate(patterns):
                pattern = tuple(int(q) for q in np.nonzero(mask)[0])
                if pattern not in self._erasure_tables:
                    self._erasure_tables[pattern] = self._erasure_table(pattern, max_weight=1)
                tx, tz = self._erasure_tables[pattern]
                shots = rows[inverse == i]
                cx[shots], cz[shots] = tx[index[shots]], tz[index[shots]]
        rx, rz = x ^ cx, z ^ cz
        _, residual_syndrome = self._syndrome_index(rx, rz)
        failed = self._logical_flips(rx, rz) | residual_syndrome.any(axis=1)
        rate = float(failed.mean())
        return {'logical_error_rate': rate, 'stderr': float(np.sqrt(rate*(1 - rate)/n_shots)),
                'physical_error_rate': float(np.mean(kind != 0)), 'n_shots': n_shots}

    def logical_fidelity(self, channels, alpha=1/np.sqrt(2), beta=1/np.sqrt(2), n_trajectories=200, correct=True, seed=None):
        """state-vector simulation with Qsun: encode a|0_L> + b|1_L>, apply channels[q] (Qsun.Qnoise channel, one per
        qubit, or one for all) as quantum trajectories, measure every stabilizer (projective), apply the decoder's
        correction, return the mean fidelity with the ideal encoded state (and its standard error)"""
        from Qsun.Qnoise import apply_channel
        from Qsun.Qgates import X, Y, Z
        rng = np.random.default_rng(seed)
        channels = channels if isinstance(channels, (list, tuple)) else [channels]*self.n
        zero, one = self.logical_states()
        norm = np.sqrt(abs(alpha)**2 + abs(beta)**2)
        ideal = (alpha*zero + beta*one)/norm
        S = [pauli_matrix(s) for s in self.stabilizers]
        table = self.decoder()
        values = []
        for t in range(n_trajectories):
            circuit = self.encode(alpha, beta)
            for q, ch in enumerate(channels):
                if ch is not None:
                    apply_channel(circuit, ch, [q], rng)
            if correct:
                psi = np.asarray(circuit.amplitude, dtype=complex)
                syndrome = []
                for M in S:
                    plus = (psi + M @ psi)/2
                    p_plus = float(np.real(np.vdot(plus, plus)))
                    if rng.random() < p_plus:
                        psi, bit = plus/np.sqrt(p_plus), 0
                    else:
                        minus = psi - plus
                        psi, bit = minus/np.linalg.norm(minus), 1
                    syndrome.append(bit)
                circuit.amplitude = psi
                for q, c in enumerate(table[tuple(syndrome)]):
                    {'X': X, 'Y': Y, 'Z': Z}.get(c, lambda w, k: None)(circuit, q)
            values.append(abs(np.vdot(ideal, np.asarray(circuit.amplitude)))**2)
        values = np.array(values)
        return {'fidelity': float(values.mean()), 'stderr': float(values.std(ddof=1)/np.sqrt(len(values))) if len(values) > 1 else 0.0}

def _gf2_rank_ints(rows):
    """rank over GF(2) of rows stored as Python integers (bit b = column b): XOR basis, fast for wide matrices"""
    pivots = {}
    for v in rows:
        while v:
            top = v.bit_length() - 1
            if top in pivots:
                v ^= pivots[top]
            else:
                pivots[top] = v
                break
    return len(pivots)

class StabilizerGroup:
    def __init__(self, name, stabilizers_x, stabilizers_z, distance=None):
        """a stabilizer code with any number k of logical qubits, given by the binary matrices (x part, z part) of
        its generators (rows may be redundant, e.g. the check matrices of a CSS code); provides the exact erasure
        test used by node_erasure_distance / node_failure_rate (no decoder)
        Created on Wednesday Dec 09, 2026 (codes with k > 1, e.g. bivariate bicycle codes)"""
        Sx = np.asarray(stabilizers_x, dtype=np.uint8) % 2
        Sz = np.asarray(stabilizers_z, dtype=np.uint8) % 2
        if Sx.shape != Sz.shape:
            raise ValueError("the x and z parts must have the same shape")
        self.name = name
        self.n = Sx.shape[1]
        self._rows = [int(''.join(map(str, np.concatenate([z[::-1], x[::-1]]))), 2) for x, z in zip(Sx, Sz)]
        # bit q: x on qubit q, bit n + q: z on qubit q
        commute = (Sx.astype(np.int64) @ Sz.T.astype(np.int64) + Sz.astype(np.int64) @ Sx.T.astype(np.int64)) % 2
        if commute.any():
            raise ValueError("the stabilizers do not commute")
        self.rank = _gf2_rank_ints(self._rows)
        self.k = self.n - self.rank
        self.distance = distance
        self._correctable = {}

    def __repr__(self):
        d = f', {self.distance}' if self.distance else ''
        return f"StabilizerGroup('{self.name}', [[{self.n}, {self.k}{d}]])"

    def erasure_correctable(self, erased):
        """True if all k logical qubits survive the loss of the qubits in `erased` (no nontrivial logical operator
        supported on them): 2|E| - rank(S_E) = rank(S) - rank(S_notE) (the rank test of StabilizerCode, with
        rank(S) in place of the number of generators, since rows may be redundant)"""
        E = tuple(sorted(set(int(q) for q in erased)))
        if E not in self._correctable:
            mask = sum((1 << q) | (1 << (self.n + q)) for q in E)
            on_E = _gf2_rank_ints([r & mask for r in self._rows])
            on_rest = _gf2_rank_ints([r & ~mask for r in self._rows])
            self._correctable[E] = 2*len(E) - on_E == self.rank - on_rest
        return self._correctable[E]

def css_code(name, H_x, H_z, distance=None):
    """CSS code from its check matrices: X stabilizers = rows of H_x, Z stabilizers = rows of H_z"""
    H_x, H_z = np.asarray(H_x) % 2, np.asarray(H_z) % 2
    zeros_x, zeros_z = np.zeros_like(H_x), np.zeros_like(H_z)
    return StabilizerGroup(name, np.vstack([H_x, zeros_z]), np.vstack([zeros_x, H_z]), distance)

def bivariate_bicycle_code(l, m, A, B, distance=None, name=None):
    """bivariate bicycle code (Bravyi et al. 2024): x = S_l (x) I_m, y = I_l (x) S_m (S cyclic shifts),
    A, B = lists of exponent pairs (i, j) meaning sums of x^i y^j; H_X = [A | B], H_Z = [B^T | A^T];
    data qubit (u, v, w) (u = 0 for the A block, 1 for the B block) has index u l m + v m + w
    e.g. [[72, 12, 6]]: l = m = 6, A = [(3, 0), (0, 1), (0, 2)], B = [(0, 3), (1, 0), (2, 0)]"""
    S = lambda size: np.roll(np.eye(size, dtype=np.int64), 1, axis=1)
    x, y = np.kron(S(l), np.eye(m, dtype=np.int64)), np.kron(np.eye(l, dtype=np.int64), S(m))
    poly = lambda terms: sum(np.linalg.matrix_power(x, i) @ np.linalg.matrix_power(y, j) for i, j in terms) % 2
    Am, Bm = poly(A), poly(B)
    code = css_code(name or f'BB l={l} m={m}', np.hstack([Am, Bm]), np.hstack([Bm.T, Am.T]), distance)
    return code

"""
codes
"""
def repetition_code(n=3, kind='bit'):
    """n-qubit repetition code: 'bit' (corrects X errors, stabilizers Z_i Z_{i+1}) or 'phase' (X_i X_{i+1})"""
    a, b = ('Z', 'X') if kind == 'bit' else ('X', 'Z')
    stabilizers = ['I'*i + a + a + 'I'*(n - i - 2) for i in range(n - 1)]
    return StabilizerCode(f'{kind}-flip repetition', stabilizers, b*n, a + 'I'*(n - 1), distance=None)

def shor_code():
    stabilizers = ['ZZIIIIIII', 'IZZIIIIII', 'IIIZZIIII', 'IIIIZZIII', 'IIIIIIZZI', 'IIIIIIIZZ',
                   'XXXXXXIII', 'IIIXXXXXX']
    return StabilizerCode('Shor', stabilizers, 'Z'*9, 'X'*9, distance=3)

def steane_code():
    rows = ['IIIXXXX', 'IXXIIXX', 'XIXIXIX']
    stabilizers = rows + [r.replace('X', 'Z') for r in rows]
    return StabilizerCode('Steane', stabilizers, 'X'*7, 'Z'*7, distance=3)

def five_qubit_code():
    stabilizers = ['XZZXI', 'IXZZX', 'XIXZZ', 'ZXIXZ']
    return StabilizerCode('five-qubit', stabilizers, 'XXXXX', 'ZZZZZ', distance=3)

def get_code(code):
    """a StabilizerCode from its name ('bit', 'phase', 'shor', 'steane', 'five') or the code itself
    (a StabilizerGroup is also accepted: the network-distance functions only need its erasure test)"""
    if isinstance(code, (StabilizerCode, StabilizerGroup)):
        return code
    builders = {'bit': lambda: repetition_code(3, 'bit'), 'phase': lambda: repetition_code(3, 'phase'),
                'shor': shor_code, 'steane': steane_code, 'five': five_qubit_code}
    if code not in builders:
        raise ValueError(f"unknown code {code}: use one of {sorted(builders)}")
    return builders[code]()

"""
network level
"""
def path_pauli_channel(network, path):
    """a qubit physically sent along the links of path (each link = depolarizing channel with p = 1 - w):
    returns dict: p_x, p_y, p_z (= (1 - prod w)/4 each) and loss (1 - product of the link transmissions)"""
    w, eta = 1.0, 1.0
    for a, b in zip(path[:-1], path[1:]):
        w *= network.werner(a, b)
        eta *= network.success_probability(a, b)
    p = (1 - w)/4
    return {'p_x': p, 'p_y': p, 'p_z': p, 'loss': 1 - eta}

def teleportation_channel(pair):
    """teleportation with a Bell-diagonal pair acts on the message as a Pauli channel with
    P(I, X, Y, Z) = (Phi+, Psi+, Psi-, Phi-) coefficients of the pair (Bowen and Bose 2001)"""
    A, B, C, D = bell_coefficients(pair)                   # Phi+, Psi-, Psi+, Phi-
    return {'p_i': A, 'p_x': C, 'p_y': B, 'p_z': D}

def transmit_logical(network, source, target, code='steane', n_shots=50000, metric='fidelity', erasure_aware=True, seed=None):
    """send one qubit from source to target along the best path, unencoded and encoded with the code
    (each physical qubit takes the same path); returns dict: path, unencoded_error, encoded_error (logical), loss"""
    code = get_code(code)
    path = network.shortest_path(source, target, metric)
    if path is None:
        raise ValueError(f"no path between {source} and {target}")
    ch = path_pauli_channel(network, path)
    p_err = ch['p_x'] + ch['p_y'] + ch['p_z']
    unencoded = ch['loss']*3/4 + (1 - ch['loss'])*p_err                  # a lost qubit is replaced by I/2
    encoded = code.logical_error_rate(ch['p_x'], ch['p_y'], ch['p_z'], n_shots, erasure=ch['loss'],
                                      erasure_aware=erasure_aware, seed=seed)
    return {'path': path, 'unencoded_error': float(unencoded), 'encoded_error': encoded['logical_error_rate'],
            'stderr': encoded['stderr'], 'loss': ch['loss'], 'code': code.name}

class DistributedQEC:
    def __init__(self, network, code, placement, source=None):
        """the n physical qubits of one logical qubit are stored on the nodes placement[0..n-1]
        source: node where the qubits are encoded (they travel along the best-fidelity path to their node);
                None means every qubit is encoded locally on its node"""
        self.network = network
        self.code = get_code(code)
        self.placement = list(placement)
        self.source = source
        if len(self.placement) != self.code.n:
            raise ValueError(f"the {self.code.name} code needs {self.code.n} placements")
        for v in self.placement:
            if v not in network:
                raise KeyError(f"unknown node {v}")

    def qubit_error_probabilities(self, storage_time=0.0):
        """per physical qubit: depolarizing probability (transmission from the source + memory decay during
        storage_time, w = w_path exp(-t/T_node)) and loss probability"""
        p, loss = [], []
        for v in self.placement:
            w, eta = 1.0, 1.0
            if self.source is not None and v != self.source:
                path = self.network.shortest_path(self.source, v, 'fidelity')
                ch = path_pauli_channel(self.network, path)
                w, eta = 1 - 4*ch['p_x'], 1 - ch['loss']
            w *= np.exp(-storage_time/self.network.nodes[v]['coherence_time'])
            p.append(1 - w)
            loss.append(1 - eta)
        return np.array(p), np.array(loss)

    def logical_error_rate(self, storage_time=0.0, n_shots=50000, measurement_error=0.0, rounds=1, heralded=False,
                           seed=None):
        """Monte Carlo logical error rate of the distributed block
        heralded=False : a lost qubit counts as a maximally mixed one at an unknown position (Pauli error)
        heralded=True  : the loss is announced (missing photon, failed node): an erasure decoded with its position
        Updated on Wednesday Dec 09, 2026: heralded losses (they are much cheaper to correct)"""
        p, loss = self.qubit_error_probabilities(storage_time)
        if heralded:
            q = p/4
            out = self.code.logical_error_rate(q, q, q, n_shots, erasure=loss, measurement_error=measurement_error,
                                               rounds=rounds, seed=seed)
            out['qubit_error'] = (1 - loss)*3*q + loss*3/4
            return out
        q = (1 - loss)*p/4 + loss/4                     # a lost qubit is replaced by I/2 (unheralded here)
        out = self.code.logical_error_rate(q, q, q, n_shots, measurement_error=measurement_error, rounds=rounds, seed=seed)
        out['qubit_error'] = 3*q
        return out

"""
imperfect nodes: correlated faults
a node that fails (reset, crash, memory wiped) erases every physical qubit stored on it or routed through it, so the
errors of one code block are correlated by the placement and the routes, not independent per qubit
"""
def exposure(placement, routes=None, reliable=()):
    """{node: tuple of the physical qubits lost if that node fails}
    placement : storage node of each physical qubit (None: the qubit is only in transit, e.g. sent to a receiver)
    routes    : path followed by each physical qubit (list of node lists, or None: the qubits do not travel)
    reliable  : nodes assumed never to fail (typically the encoding node and the receiver)"""
    n = len(placement)
    routes = [[] for _ in range(n)] if routes is None else list(routes)
    if len(routes) != n:
        raise ValueError("one route per physical qubit is needed")
    reliable = set(reliable)
    exposed = {}
    for j in range(n):
        nodes = set(routes[j]) | ({placement[j]} if placement[j] is not None else set())
        for v in nodes - reliable:
            exposed.setdefault(v, set()).add(j)
    return {v: tuple(sorted(qs)) for v, qs in sorted(exposed.items(), key=lambda item: str(item[0]))}

def node_disjoint_routes(network, source, targets, metric='fidelity'):
    """route from source to every target, the routes sharing no inner node (greedy: best route first, its inner
    nodes are then removed; other targets are never used as relays). Several qubits sent to the same target share
    its route. Returns the list of routes (aligned with targets); raises ValueError if the greedy search fails
    (a better choice may still exist: Menger's theorem bounds the number of disjoint routes by the vertex cut)"""
    distinct = list(dict.fromkeys(targets))
    blocked, found = set(), {}
    for t in distinct:
        if t == source:
            found[t] = [source]
            continue
        net = network.copy()
        for v in blocked | (set(distinct) - {t, source}):
            if v in net and v != source:
                net.remove_node(v)
        path = net.shortest_path(source, t, metric)
        if path is None:
            raise ValueError(f"no route from {source} to {t} that avoids the previous routes")
        found[t] = path
        blocked |= set(path[1:-1])
    return [found[t] for t in targets]

def node_erasure_distance(code, exposed, max_size=None, count=False):
    """network distance d_node: the smallest number of failing nodes whose lost qubits are not correctable
    exposed  : {node: qubits lost when it fails} (from exposure)
    max_size : largest node set searched (default: all exposed nodes)
    count    : also list every fatal node set of the smallest size (fatal_sets, n_fatal); for small failure
               probabilities q_v the logical qubit is lost with probability ~ sum over these sets of prod q_v
    returns dict: distance (np.inf if no set of failures is fatal), nodes (one smallest fatal set), qubits (its lost
    qubits), c_max (most qubits lost with one node), bounds (ceil(d/c_max), d) when the code distance d is known
    Updated on Wednesday Dec 09, 2026: count"""
    code = get_code(code)
    nodes = [v for v in exposed if len(exposed[v]) > 0]
    c_max = max((len(exposed[v]) for v in nodes), default=0)
    d = code.distance
    out = {'distance': np.inf, 'nodes': None, 'qubits': None, 'c_max': c_max,
           'bounds': (int(np.ceil(d/c_max)), d) if (d and c_max) else None}
    if count:
        out.update(fatal_sets=[], n_fatal=0)
    max_size = len(nodes) if max_size is None else min(max_size, len(nodes))
    for size in range(1, max_size + 1):
        for S in itertools.combinations(nodes, size):
            lost = set().union(*(exposed[v] for v in S))
            if d is not None and len(lost) < d:
                continue                                   # fewer than d erasures are always correctable
            if not code.erasure_correctable(lost):
                if out['nodes'] is None:
                    out.update(distance=size, nodes=list(S), qubits=sorted(lost))
                if not count:
                    return out
                out['fatal_sets'].append(list(S))
        if out['nodes'] is not None:
            out['n_fatal'] = len(out['fatal_sets'])
            return out
    return out

def leading_failure_rate(fatal_sets, q):
    """leading-order probability that the logical qubit is lost: sum over the smallest fatal node sets of the
    product of their failure probabilities (q: number or {node: probability})"""
    prob = lambda v: q[v] if isinstance(q, dict) else q
    return float(sum(np.prod([prob(v) for v in S]) for S in fatal_sets))

def node_failure_rate(code, exposed, q, n_shots=None, max_exact=16, seed=None):
    """probability that independent node failures (node v fails with probability q[v], or q for all) erase an
    uncorrectable set of qubits: the logical qubit is then lost even with perfect decoding
    exact sum over the 2^N failure patterns of the N exposed nodes when N <= max_exact and n_shots is None,
    Monte Carlo otherwise; for small q it scales as (number of smallest fatal sets) * q^d_node
    returns dict: failure_rate, stderr (0 when exact), exact"""
    code = get_code(code)
    nodes = [v for v in exposed if len(exposed[v]) > 0]
    probs = np.array([q[v] if isinstance(q, dict) else q for v in nodes], dtype=float)
    if np.any(probs < 0) or np.any(probs > 1):
        raise ValueError("failure probabilities must be in [0, 1]")
    fatal = lambda mask: not code.erasure_correctable(set().union(*(exposed[v] for v, f in zip(nodes, mask) if f)))
    if n_shots is None and len(nodes) <= max_exact:
        total = 0.0
        for mask in itertools.product((0, 1), repeat=len(nodes)):
            weight = float(np.prod(np.where(mask, probs, 1 - probs)))
            if weight > 0 and fatal(mask):
                total += weight
        return {'failure_rate': total, 'stderr': 0.0, 'exact': True}
    n_shots = 100000 if n_shots is None else n_shots
    rng = np.random.default_rng(seed)
    failed = rng.random((n_shots, len(nodes))) < probs[None, :]
    patterns, counts = np.unique(failed, axis=0, return_counts=True)
    bad = sum(int(c) for m, c in zip(patterns, counts) if fatal(m))
    rate = bad/n_shots
    return {'failure_rate': rate, 'stderr': float(np.sqrt(rate*(1 - rate)/n_shots)), 'exact': False}


def estimated_logical_error_rate(code, exposed, q, p=0.0, loss=0.0, extraction=None):
    """leading-order logical error rate of a block with correlated node failures (q) and independent depolarizing
    noise (p per qubit, each Pauli with probability p/4), valid when q and p are small:
        sum over the smallest fatal node sets S of prod q_v * (decoding failure when Q(S) is erased)
      + sum over nodes v and qubits j outside Q(v) of q_v p_j/4 * (failure: Q(v) erased and a Pauli on j)
      + sum over one and two Pauli errors of their probabilities * (failure)
    loss    : independent heralded loss of every qubit, treated as a pseudo-node ('loss', j) exposing only qubit j
    extraction : syndromes measured by noisy circuits: dict with fault_rate (Lambda of extraction_plan) and the
              constants A, B, C of calibrate_extraction; adds
                  Lambda (A Lambda + B sum_{v: Q(v) correctable} q_v + C sum_j p_j)
              (two faults in the circuits; one fault with one node failure; one fault with one Pauli error)
    used as the objective of optimize_placement (a Monte Carlo inside a local search is too slow and noisy)
    Updated on Wednesday Dec 09, 2026: loss; Thursday Dec 10, 2026: extraction"""
    code = get_code(code)
    loss = np.broadcast_to(np.asarray(loss, dtype=float), (code.n,))
    if np.any(loss > 0):
        base = q
        exposed = dict(exposed)
        q = {v: (base[v] if isinstance(base, dict) else base) for v in exposed}
        for j in range(code.n):
            if loss[j] > 0:
                exposed[('loss', j)] = (j,)
                q[('loss', j)] = float(loss[j])
    prob = lambda v: q[v] if isinstance(q, dict) else q
    p = np.broadcast_to(np.asarray(p, dtype=float), (code.n,))
    r = node_erasure_distance(code, exposed, count=True)
    total = sum(np.prod([prob(v) for v in S])*code.erasure_failure_probability(set().union(*(exposed[v] for v in S)))
                for S in r['fatal_sets'])
    for v, lost in exposed.items():
        if prob(v) > 0 and lost and code.erasure_correctable(lost):
            for j in range(code.n):
                if j not in lost and p[j] > 0:
                    total += prob(v)*p[j]/4*sum(code.erasure_failure_probability(lost, {j: a}) for a in 'XYZ')
    for j in range(code.n):
        total += p[j]/4*sum(code.erasure_failure_probability((), {j: a}) for a in 'XYZ')
        for k in range(j + 1, code.n):
            if p[j] > 0 and p[k] > 0:
                total += p[j]*p[k]/16*sum(code.erasure_failure_probability((), {j: a, k: b}) for a in 'XYZ' for b in 'XYZ')
    if extraction is not None:
        lam = extraction['fault_rate']
        single = sum(prob(v) for v, lost in exposed.items() if lost and code.erasure_correctable(lost))
        total += lam*(extraction['A']*lam + extraction['B']*single + extraction['C']*float(p.sum()))
    return float(total)

def _node_erasures(n, exposed, q, n_shots, loss, rng):
    """erasure masks (n_shots, n) of independent node failures (all exposed qubits lost) and independent losses"""
    nodes = [v for v in exposed if len(exposed[v]) > 0]
    probs = np.array([q[v] if isinstance(q, dict) else q for v in nodes], dtype=float)
    incidence = np.zeros((len(nodes), n), dtype=np.int64)
    for i, v in enumerate(nodes):
        incidence[i, list(exposed[v])] = 1
    failed = (rng.random((n_shots, len(nodes))) < probs[None, :]).astype(np.int64)
    erased = (failed @ incidence) > 0
    loss = np.broadcast_to(np.asarray(loss, dtype=float), (n,))
    if np.any(loss > 0):
        erased |= rng.random((n_shots, n)) < loss[None, :]
    return erased

def correlated_logical_error_rate(code, exposed, q, p=0.0, n_shots=100000, loss=0.0, erasure_aware=True, seed=None):
    """Monte Carlo logical error rate of one block with correlated node failures and independent Pauli noise
    exposed : {node: qubits lost when it fails}; a failing node (probability q[v], or q for all) erases all of
              them, the erasure is heralded (the failure is announced) and decoded with its positions
    p       : depolarizing probability of every physical qubit (number, one per qubit, or (n_shots, n) from
              delivery_noise): transmission, teleportation with an imperfect pair, memory decay
    loss    : independent heralded loss of every physical qubit (number or one per qubit), e.g. photons sent
              directly along a route; added to the node erasures
    returns dict: logical_error_rate, stderr, erasure_rate (probability that a block has at least one erasure)
    Updated on Wednesday Dec 09, 2026: per-shot p and independent losses"""
    code = get_code(code)
    rng = np.random.default_rng(seed)
    erased = _node_erasures(code.n, exposed, q, n_shots, loss, rng)
    p = np.asarray(p, dtype=float)
    pq = (p if p.ndim == 2 else np.broadcast_to(p, (code.n,)))/4
    out = code.logical_error_rate(pq, pq, pq, n_shots, erased=erased, erasure_aware=erasure_aware,
                                  seed=int(rng.integers(2**32)))
    out['erasure_rate'] = float(erased.any(axis=1).mean())
    return out

def qubit_pauli_noise(network, source, placement, mode='teleport', storage_time=0.0):
    """depolarizing probability of every physical qubit sent from source to its storage node
    mode = 'teleport' : teleported with the end-to-end pair of the best-fidelity route (swaps included):
                        a depolarizing channel with p = 1 - w_pair (Bowen and Bose 2001)
    mode = 'direct'   : sent along the links of the best-fidelity route (path_pauli_channel)
    then memory decay w -> w exp(-storage_time/T_node) at the storage node"""
    from Qsun.Qnetwork.Qrouting import path_fidelity
    from Qsun.Qnetwork.Qstates import werner_parameter
    p = []
    for v in placement:
        w = 1.0
        if v != source:
            path = network.shortest_path(source, v, 'fidelity')
            if path is None:
                raise ValueError(f"no path between {source} and {v}")
            w = werner_parameter(path_fidelity(network, path)) if mode == 'teleport' else 1 - 4*path_pauli_channel(network, path)['p_x']
        w *= np.exp(-storage_time/network.nodes[v]['coherence_time'])
        p.append(1 - w)
    return np.array(p)

def _relay_success(path, q):
    """probability that no relay of path fails during one build of a pair (q: number or {node: probability})"""
    prob = lambda v: q[v] if isinstance(q, dict) else q
    return float(np.prod([1 - prob(v) for v in path[1:-1]]))

def _route_samples(network, source, v, q, n_samples, cutoff, rng):
    """n_samples deliveries of one pair source -> v: (time until the pair is ready, Werner parameter of the pair),
    counting the rebuilds after relay failures"""
    from Qsun.Qnetwork.Qrouting import RepeaterChain
    from Qsun.Qnetwork.Qstates import werner_parameter
    path = network.shortest_path(source, v, 'fidelity')
    if path is None:
        raise ValueError(f"no path between {source} and {v}")
    chain = RepeaterChain.from_path(network, path)
    k = rng.geometric(_relay_success(path, q), n_samples) if len(path) > 2 else np.ones(n_samples, dtype=np.int64)
    runs = chain.simulate(int(k.sum()), cutoff, seed=int(rng.integers(2**32)))
    last = np.cumsum(k) - 1
    time = np.add.reduceat(runs['time'], np.concatenate([[0], last[:-1] + 1]))
    return time, werner_parameter(runs['fidelity'][last]), float(k.mean())

def _waiting_noise(network, source, placement, T, w, storage_time=0.0):
    """depolarizing probabilities (runs, n) of teleported qubits from their pair-ready times T and pair parameters w"""
    end = T.max(axis=1)
    T_source = network.nodes[source]['coherence_time']
    T_node = np.array([network.nodes[v]['coherence_time'] for v in placement])
    return 1 - w*np.exp(-T/T_source)*np.exp(-(end[:, None] - T + storage_time)/T_node[None, :]), end

def delivery_noise(network, source, placement, q=0.0, mode='teleport', n_runs=10000, cutoff=None, storage_time=0.0,
                   seed=None):
    """per-run noise of the physical qubits of one block delivered from source to their storage nodes
    mode = 'teleport' : every qubit has its own pair, built in parallel along the best-fidelity route (RepeaterChain:
                        links retry, early pairs decay in memory, optional cutoff); when a relay fails during a build
                        (probability 1 - prod_r (1 - q_r)) the build is wasted and started again (heralded);
                        the qubit waits encoded at the source until its pair is ready (time T_j), is teleported, then
                        waits at its storage node until the whole block is delivered (T_end = max_j T_j):
                            w_j = w_pair_j exp(-T_j/T_source) exp(-(T_end - T_j + storage_time)/T_node)
    mode = 'direct'   : the qubit travels along the links (path_pauli_channel): no waiting for pairs, but a heralded
                        loss 1 - prod eta and exposure to the relays (see placement_exposure); flight time neglected
    q  : relay failure probability per build (number or {node: probability}), teleport mode only
    returns dict: p (n_runs, n) depolarizing probabilities 1 - w_j, loss (n,), time (n_runs,) delivery time T_end,
                  mean_time, rebuilds (mean number of builds per qubit)"""
    rng = np.random.default_rng(seed)
    n = len(placement)
    if mode == 'direct':
        p = qubit_pauli_noise(network, source, placement, 'direct', storage_time)
        loss = np.array([0.0 if v == source else path_pauli_channel(network, network.shortest_path(source, v, 'fidelity'))['loss']
                         for v in placement])
        return {'p': np.tile(p, (n_runs, 1)), 'loss': loss, 'time': np.zeros(n_runs), 'mean_time': 0.0, 'rebuilds': 1.0}
    if mode != 'teleport':
        raise ValueError("mode must be 'teleport' or 'direct'")
    w = np.ones((n_runs, n))
    T = np.zeros((n_runs, n))
    builds = []
    for j, v in enumerate(placement):
        if v != source:
            T[:, j], w[:, j], k = _route_samples(network, source, v, q, n_runs, cutoff, rng)
            builds.append(k)
    p, end = _waiting_noise(network, source, placement, T, w, storage_time)
    return {'p': p, 'loss': np.zeros(n), 'time': end, 'mean_time': float(end.mean()),
            'rebuilds': float(np.mean(builds)) if builds else 1.0}

def block_error_rate(code, network, source, placement, q=0.0, mode='teleport', n_shots=100000, cutoff=None,
                     storage_time=0.0, reliable=None, rounds=0, scheme='ghz', seed=None):
    """logical error rate of one block delivered and stored on the network (Monte Carlo): node failures of the exposed
    nodes (q), Pauli noise of every delivery (delivery_noise: pairs, waiting, rebuilds, memory decay) and, in direct
    mode, heralded losses
    rounds = 0 : perfect syndrome measurement (code capacity)
    rounds > 0 : the syndromes are measured by noisy circuits across the nodes (circuit_logical_error_rate, with
                 scheme 'ghz' or 'bare')
    returns the Monte Carlo dict with mean_time, mean_p, rebuilds
    Updated on Wednesday Dec 09, 2026: rounds"""
    code = get_code(code)
    rng = np.random.default_rng(seed)
    exposed, _ = placement_exposure(network, source, placement, mode, reliable)
    noise = delivery_noise(network, source, placement, q, mode, n_shots, cutoff, storage_time, seed=int(rng.integers(2**32)))
    if rounds > 0:
        erased = _node_erasures(code.n, exposed, q, n_shots, noise['loss'], rng)
        out = circuit_logical_error_rate(code, network, placement, noise['p'], erased, n_shots, rounds, scheme,
                                         seed=int(rng.integers(2**32)))
    else:
        out = correlated_logical_error_rate(code, exposed, q, noise['p'], n_shots, loss=noise['loss'],
                                            seed=int(rng.integers(2**32)))
    out.update(mean_time=noise['mean_time'], mean_p=float(noise['p'].mean()), rebuilds=noise['rebuilds'])
    return out

def placement_exposure(network, source, placement, mode='teleport', reliable=None):
    """exposure of a placement: 'teleport' exposes only the storage nodes (a relay failing while a Bell pair is
    built is heralded and the pair is built again); 'direct' also exposes the relays of node-disjoint routes
    (best-fidelity routes when the greedy disjoint search fails). Returns (exposed, routes)"""
    reliable = [source] if reliable is None else list(reliable)
    if mode == 'teleport':
        return exposure(placement, reliable=reliable), None
    if mode != 'direct':
        raise ValueError("mode must be 'teleport' or 'direct'")
    try:
        routes = node_disjoint_routes(network, source, placement)
    except ValueError:
        routes = [network.shortest_path(source, v, 'fidelity') for v in placement]
    return exposure(placement, routes, reliable=reliable), routes

def nearest_placement(network, code, source, candidates=None, capacity=None):
    """baseline: fill the nodes with the best route fidelity from source first (up to their capacity)"""
    from Qsun.Qnetwork.Qrouting import path_fidelity
    code = get_code(code)
    candidates = [v for v in (network.node_list() if candidates is None else candidates) if v != source]
    cap = {v: (network.nodes[v]['n_qubits'] if capacity is None else capacity) for v in candidates}
    order = sorted(candidates, key=lambda v: -path_fidelity(network, network.shortest_path(source, v, 'fidelity')))
    placement = []
    for v in order:
        placement += [v]*min(cap[v], code.n - len(placement))
        if len(placement) == code.n:
            return placement
    raise ValueError("not enough memory on the candidate nodes")

def optimize_placement(network, code, source, q=0.01, candidates=None, capacity=None, mode='teleport',
                       storage_time=0.0, objective='estimate', waiting=False, n_samples=400, cutoff=None,
                       extraction=None, n_restarts=10, n_steps=300, initial=None, seed=None):
    """local search (moves and swaps, random restarts) for the storage nodes of the n physical qubits
    q        : node failure probability (number or {node: probability}), used in the objective
    capacity : most qubits per node (default: the node attribute n_qubits)
    objective = 'estimate' : smallest estimated_logical_error_rate (node failures and the Pauli noise of the routes
                             and memories together)
    objective = 'nodes'    : smallest leading-order node-failure term sum_{smallest fatal sets S} prod_{v in S} q_v
                             (with equal q this is n_fatal q^d_node), ties broken by the total Pauli error: it
                             ignores that distant nodes are reached with noisier pairs
    waiting  : teleport mode only; the Pauli noise of each qubit includes the time spent waiting for the pairs, the
               rebuilds after relay failures and the memory decay until the whole block is delivered
               (n_samples delivery samples per node are drawn once, then reused for every placement)
    direct mode: the heralded losses of the routes enter the estimate
    extraction: None (perfect syndrome measurement), True (calibrate_extraction(code) with the default settings) or
               a dict from calibrate_extraction: the estimate then prices the noisy circuits that measure the
               syndromes across the chosen nodes (fault_rate of extraction_plan)
    returns dict: placement, routes, exposed, d_node, n_fatal, leading (node-failure term), estimate, pauli,
                  fault_rate (with extraction)
    Updated on Wednesday Dec 09, 2026: waiting, losses of direct sending; Thursday Dec 10, 2026: extraction"""
    code = get_code(code)
    rng = np.random.default_rng(seed)
    candidates = [v for v in (network.node_list() if candidates is None else candidates) if v != source]
    cap = {v: (network.nodes[v]['n_qubits'] if capacity is None else capacity) for v in candidates}
    if sum(cap.values()) < code.n:
        raise ValueError("not enough memory on the candidate nodes")
    if objective not in ('estimate', 'nodes'):
        raise ValueError("objective must be 'estimate' or 'nodes'")
    if extraction is True:
        extraction = calibrate_extraction(code)
    p_node = dict(zip(candidates, qubit_pauli_noise(network, source, candidates, mode, storage_time)))
    loss_node = {v: (path_pauli_channel(network, network.shortest_path(source, v, 'fidelity'))['loss']
                     if mode == 'direct' else 0.0) for v in candidates}
    samples = {}
    if waiting and mode == 'teleport':
        for v in candidates:                                   # one independent pair per qubit stored on v
            draws = [_route_samples(network, source, v, q, n_samples, cutoff, rng) for _ in range(cap[v])]
            samples[v] = (np.stack([d[0] for d in draws]), np.stack([d[1] for d in draws]))

    def noise(placement):
        if not samples:
            return np.array([p_node[v] for v in placement])
        slot = {}
        T, w = np.zeros((n_samples, code.n)), np.zeros((n_samples, code.n))
        for j, v in enumerate(placement):
            k = slot.get(v, 0)
            slot[v] = k + 1
            T[:, j], w[:, j] = samples[v][0][k], samples[v][1][k]
        return _waiting_noise(network, source, placement, T, w, storage_time)[0].mean(axis=0)
    cache = {}

    def score(placement):
        key = tuple(placement)
        if key not in cache:
            exposed, routes = placement_exposure(network, source, placement, mode)
            r = node_erasure_distance(code, exposed, count=True)
            leading = leading_failure_rate(r['fatal_sets'], q) if r['fatal_sets'] else 0.0
            pauli = noise(placement)
            terms = None
            if extraction is not None:
                plan = extraction_plan(code, network, placement, scheme=extraction['scheme'])
                terms = dict(extraction, fault_rate=plan['fault_rate'])
            estimate = estimated_logical_error_rate(code, exposed, q, pauli, [loss_node[v] for v in placement], terms)
            first = estimate if objective == 'estimate' else leading
            cache[key] = (first, float(pauli.sum()), exposed, routes, r, leading, estimate,
                          terms['fault_rate'] if terms else None)
        return cache[key][:2]

    def random_placement():
        slots = [v for v in candidates for _ in range(cap[v])]
        return [slots[i] for i in rng.choice(len(slots), code.n, replace=False)]

    def neighbour(placement):
        new = list(placement)
        if rng.random() < 0.5:                                  # move one qubit to a node with free memory
            j = rng.integers(code.n)
            free = [v for v in candidates if new.count(v) < cap[v] and v != new[j]]
            if free:
                new[j] = free[rng.integers(len(free))]
        else:                                                   # swap the nodes of two qubits
            i, j = rng.choice(code.n, 2, replace=False)
            new[i], new[j] = new[j], new[i]
        return new

    best = None
    for restart in range(n_restarts):
        current = list(initial) if (initial is not None and restart == 0) else random_placement()
        current_score = score(current)
        for step in range(n_steps):
            trial = neighbour(current)
            trial_score = score(trial)
            if trial_score <= current_score:
                current, current_score = trial, trial_score
        if best is None or current_score < score(best):
            best = current
    _, _, exposed, routes, r, leading, estimate, fault_rate = cache[tuple(best)]
    return {'placement': best, 'routes': routes, 'exposed': exposed, 'd_node': r['distance'], 'n_fatal': r.get('n_fatal', 0),
            'leading': leading, 'estimate': estimate, 'pauli': noise(best), 'fault_rate': fault_rate}


"""
circuit-level syndrome extraction across the nodes (M4)
every stabilizer is measured with one ancilla prepared in |+>, controlled-P gates from the ancilla to its data
qubits, and an X measurement. The ancilla sits on a node; a gate to a data qubit stored on another node is a remote
gate: it consumes one Bell pair (Werner parameter w of the best route between the two nodes) and the pair's errors
reach the qubits (Eisert et al. 2000): with probability (1 - w)/4 each, P on the data qubit, Z on the ancilla, or both.
Local gates are followed by two-qubit depolarizing noise 1 - gate_fidelity; readout flips with 1 - measurement_fidelity.
Errors are tracked as Pauli frames (bits x, z per qubit and shot): exact for Clifford circuits with Pauli noise.
scheme = 'bare' : the single-ancilla circuit above; it is not fault tolerant (one X error on the ancilla spreads to
                  several data qubits, one wrong outcome gives a wrong correction)
scheme = 'ghz'  : Shor-style extraction with a cat (GHZ) state spread over the nodes of the stabilizer (Nickerson,
                  Li, Benjamin 2013): one cat qubit next to every data qubit, so every gate is local and one fault
                  reaches at most one data qubit. The cat state is built at the ancilla node and every cat qubit of
                  another node is sent there through its own Bell pair (Werner w): a Werner pair is a perfect pair
                  with depolarizing noise 1 - w on one half, so that cat qubit gets a uniformly random Pauli
                  (identity included) with probability 1 - w. One pair per cat qubit (no local fan-out): a fan-out
                  would copy one X error to two data qubits of the same node and break fault tolerance.
                  The cat state is assumed verified (no correlated preparation errors at the ancilla node).
"""
def extraction_plan(code, network, placement, ancilla_nodes=None, scheme='bare'):
    """which node measures every stabilizer and which of its gates are remote
    ancilla_nodes : node of every ancilla (default: the node storing most qubits of that stabilizer, so that the
                    fewest gates are remote)
    scheme        : 'bare' (one remote gate per data qubit on another node) or 'ghz' (one Bell pair per cat qubit
                    on another node)
    returns dict: ancilla_nodes, gates (per stabilizer: list of (qubit, Pauli, remote, w)), n_remote (remote gates,
                  or Bell pairs for 'ghz'), n_local, pair_error (sum of 1 - w over the pairs used), fault_rate
                  (Lambda: expected number of faults in one round = pair errors + gate errors 1 - g + readout errors
                  1 - m), placement, scheme
    Updated on Thursday Dec 10, 2026: fault_rate"""
    from Qsun.Qnetwork.Qrouting import path_fidelity
    from Qsun.Qnetwork.Qstates import werner_parameter
    code = get_code(code)
    if len(placement) != code.n:
        raise ValueError(f"the {code.name} code needs {code.n} placements")
    pair_w = {}

    def w_between(a, b):
        key = (a, b) if str(a) <= str(b) else (b, a)
        if key not in pair_w:
            path = network.shortest_path(a, b, 'fidelity')
            if path is None:
                raise ValueError(f"no path between {a} and {b}")
            pair_w[key] = float(werner_parameter(path_fidelity(network, path)))
        return pair_w[key]

    if ancilla_nodes is None:
        ancilla_nodes = []
        for stab in code.stabilizers:
            support = [placement[j] for j, c in enumerate(stab) if c != 'I']
            ancilla_nodes.append(max(dict.fromkeys(support), key=support.count))
    if scheme not in ('bare', 'ghz'):
        raise ValueError("scheme must be 'bare' or 'ghz'")
    gates, n_remote, n_local, pair_error, fault_rate = [], 0, 0, 0.0, 0.0
    node = network.nodes
    for stab, a in zip(code.stabilizers, ancilla_nodes):
        row = []
        for j, c in enumerate(stab):
            if c == 'I':
                continue
            remote = placement[j] != a
            w = w_between(a, placement[j]) if remote else 1.0
            row.append((j, c, remote, w))
        if scheme == 'bare':
            n_remote += sum(r for _, _, r, _ in row)
            n_local += sum(not r for _, _, r, _ in row)
            pair_error += sum(1 - w for _, _, _, w in row)
            fault_rate += sum(1 - node[a]['gate_fidelity']*(node[placement[j]]['gate_fidelity'] if r else 1.0)
                              for j, _, r, _ in row) + 1 - node[a]['measurement_fidelity']
        else:
            n_remote += sum(r for _, _, r, _ in row)              # one pair per remote cat qubit
            n_local += len(row)
            pair_error += sum(1 - w for _, _, _, w in row)
            fault_rate += sum(2 - node[placement[j]]['gate_fidelity'] - node[placement[j]]['measurement_fidelity']
                              for j, _, _, _ in row)              # one gate and one readout per cat qubit
        fault_rate += sum(1 - w for _, _, _, w in row)
        gates.append(row)
    return {'ancilla_nodes': list(ancilla_nodes), 'gates': gates, 'n_remote': n_remote, 'n_local': n_local,
            'pair_error': pair_error, 'fault_rate': fault_rate, 'placement': list(placement), 'scheme': scheme}

def _controlled_pauli(x, z, c, t, pauli):
    """propagate Pauli frames through controlled-P (control column c, target column t), in place"""
    xc, xt, zt = x[:, c].copy(), x[:, t].copy(), z[:, t].copy()
    if pauli == 'X':                                   # CNOT: X_c -> X_c X_t, Z_t -> Z_c Z_t
        x[:, t] ^= xc
        z[:, c] ^= zt
    elif pauli == 'Z':                                 # CZ: X_c -> X_c Z_t, X_t -> Z_c X_t
        z[:, t] ^= xc
        z[:, c] ^= xt
    else:                                              # CY: X_c -> X_c Y_t, X_t -> Z_c X_t, Z_t -> Z_c Z_t
        x[:, t] ^= xc
        z[:, t] ^= xc
        z[:, c] ^= xt ^ zt

def _random_paulis(x, z, rows, columns, rng):
    """uniformly random Paulis (identity included) on the given columns of the selected rows, in place"""
    k = rng.integers(0, 4, (int(rows.sum()), len(columns)))
    for i, col in enumerate(columns):
        x[rows, col] ^= ((k[:, i] == 1) | (k[:, i] == 2)).astype(np.uint8)
        z[rows, col] ^= ((k[:, i] == 2) | (k[:, i] == 3)).astype(np.uint8)

def _extract(code, network, plan, x, z, rng, gate_noise=True, pair_noise=True, measurement_noise=True):
    """one noisy round of syndrome extraction on the data frames x, z (modified in place); returns the measured
    syndrome bits (shots, m)"""
    n_shots, n = x.shape
    m = len(code.stabilizers)
    X = np.concatenate([x, np.zeros((n_shots, m), dtype=np.uint8)], axis=1)
    Z = np.concatenate([z, np.zeros((n_shots, m), dtype=np.uint8)], axis=1)
    for i, (row, a) in enumerate(zip(plan['gates'], plan['ancilla_nodes'])):
        anc = n + i
        g_a = network.nodes[a]['gate_fidelity']
        for j, c, remote, w in row:
            _controlled_pauli(X, Z, anc, j, c)
            if pair_noise and remote and w < 1:
                kind = rng.integers(0, 4, n_shots)*(rng.random(n_shots) < 1 - w)       # 0: no error, 1..3
                on_data, on_anc = (kind == 1) | (kind == 3), (kind == 2) | (kind == 3)
                px, pz = c in 'XY', c in 'ZY'
                X[:, j] ^= (on_data & px).astype(np.uint8)
                Z[:, j] ^= (on_data & pz).astype(np.uint8)
                Z[:, anc] ^= on_anc.astype(np.uint8)
            if gate_noise:
                g = g_a*(network.nodes[plan['placement'][j]]['gate_fidelity'] if remote else 1.0)
                if g < 1:
                    _random_paulis(X, Z, rng.random(n_shots) < 1 - g, [anc, j], rng)
        flip = Z[:, anc].copy()
        if measurement_noise:
            flip ^= (rng.random(n_shots) < 1 - network.nodes[a]['measurement_fidelity']).astype(np.uint8)
        X[:, anc] = flip                                     # reuse the column to collect the outcome
    x[:], z[:] = X[:, :n], Z[:, :n]
    return X[:, n:].astype(np.int64)

def _extract_ghz(code, network, plan, x, z, rng, gate_noise=True, pair_noise=True, measurement_noise=True):
    """one round of cat-state (Shor-style) extraction on the data frames x, z (in place); returns the syndrome bits"""
    n_shots, n = x.shape
    out = np.zeros((n_shots, len(plan['gates'])), dtype=np.int64)
    for i, row in enumerate(plan['gates']):
        k = len(row)
        cx = np.zeros((n_shots, k), dtype=np.uint8)            # frames of the cat qubits
        cz = np.zeros((n_shots, k), dtype=np.uint8)
        if pair_noise:
            for col, (j, c, remote, w) in enumerate(row):
                if remote and w < 1:
                    kind = rng.integers(0, 4, n_shots)*(rng.random(n_shots) < 1 - w)
                    cx[:, col] = ((kind == 1) | (kind == 2)).astype(np.uint8)
                    cz[:, col] = ((kind == 2) | (kind == 3)).astype(np.uint8)
        X = np.concatenate([x, cx], axis=1)
        Z = np.concatenate([z, cz], axis=1)
        for col, (j, c, remote, w) in enumerate(row):
            _controlled_pauli(X, Z, n + col, j, c)              # local gate at the node of qubit j
            g = network.nodes[plan['placement'][j]]['gate_fidelity']
            if gate_noise and g < 1:
                _random_paulis(X, Z, rng.random(n_shots) < 1 - g, [n + col, j], rng)
        flips = Z[:, n:].copy()
        if measurement_noise:
            for col, (j, c, remote, w) in enumerate(row):
                mf = network.nodes[plan['placement'][j]]['measurement_fidelity']
                flips[:, col] ^= (rng.random(n_shots) < 1 - mf).astype(np.uint8)
        out[:, i] = flips.sum(axis=1) % 2                        # parity of the cat-qubit outcomes
        x[:], z[:] = X[:, :n], Z[:, :n]
    return out

def circuit_logical_error_rate(code, network, placement, p=0.0, erased=None, n_shots=100000, rounds=4,
                               scheme='ghz', rule='agree', ancilla_nodes=None, gate_noise=True, pair_noise=True,
                               measurement_noise=True, erasure_aware=True, seed=None):
    """Monte Carlo logical error rate of a stored block whose syndromes are measured by noisy circuits on the network
    p      : depolarizing noise of every data qubit before the extraction (number, one per qubit, or (n_shots, n))
    erased : erasure masks (n_shots, n) (node failures, losses), decoded with their positions
    scheme : 'ghz' (cat states, fault tolerant to first order) or 'bare' (one ancilla, not fault tolerant)
    rule   : 'agree' (Shor): the syndrome is measured again until two consecutive rounds agree (at most `rounds`
             rounds, per shot; a shot that stops gets no more noise), then the agreed syndrome is corrected;
             'majority': exactly `rounds` rounds, every bit is the majority vote
    success is judged after a final perfect round (residual errors of weight 1 are corrected), the usual convention
    for comparing extraction schemes
    returns dict: logical_error_rate, stderr, n_remote, n_local, pair_error (extraction_plan)"""
    code = get_code(code)
    rng = np.random.default_rng(seed)
    n = code.n
    plan = extraction_plan(code, network, placement, ancilla_nodes, scheme)
    extract = _extract_ghz if scheme == 'ghz' else _extract
    p = np.asarray(p, dtype=float)
    pq = p/4 if p.ndim == 2 else np.broadcast_to(p, (n,))[None, :]/4
    u = rng.random((n_shots, n))
    kind = np.where(u < pq, 1, np.where(u < 2*pq, 2, np.where(u < 3*pq, 3, 0)))
    erased = np.zeros((n_shots, n), dtype=bool) if erased is None else np.asarray(erased, dtype=bool)
    kind = np.where(erased, rng.integers(0, 4, (n_shots, n)), kind)
    x = ((kind == 1) | (kind == 2)).astype(np.uint8)
    z = ((kind == 2) | (kind == 3)).astype(np.uint8)
    if rule == 'majority':
        votes = 0
        for r in range(rounds):
            votes = votes + extract(code, network, plan, x, z, rng, gate_noise, pair_noise, measurement_noise)
        s = (2*votes > rounds).astype(np.int64)
    elif rule == 'agree':
        s = extract(code, network, plan, x, z, rng, gate_noise, pair_noise, measurement_noise)
        previous, done = s.copy(), np.zeros(n_shots, dtype=bool)
        for r in range(1, rounds):
            active = np.nonzero(~done)[0]
            if len(active) == 0:
                break
            xs, zs = x[active], z[active]
            new = extract(code, network, plan, xs, zs, rng, gate_noise, pair_noise, measurement_noise)
            x[active], z[active] = xs, zs
            s[active] = new
            done[active[(new == previous[active]).all(axis=1)]] = True
            previous[active] = new
    else:
        raise ValueError("rule must be 'agree' or 'majority'")
    index = s @ (1 << np.arange(s.shape[1] - 1, -1, -1))
    if code._table is None:
        code._table = code._build_table()
    cx, cz = code._table[0][index], code._table[1][index]
    if erasure_aware and erased.any():
        rows = np.nonzero(erased.any(axis=1))[0]
        patterns, inverse = np.unique(erased[rows], axis=0, return_inverse=True)
        inverse = np.ravel(inverse)
        for i, mask in enumerate(patterns):
            pattern = tuple(int(qb) for qb in np.nonzero(mask)[0])
            if pattern not in code._erasure_tables:
                code._erasure_tables[pattern] = code._erasure_table(pattern, max_weight=1)
            tx, tz = code._erasure_tables[pattern]
            shots = rows[inverse == i]
            cx[shots], cz[shots] = tx[index[shots]], tz[index[shots]]
    rx, rz = x ^ cx, z ^ cz
    final = code._syndrome_index(rx, rz)[0]                  # final perfect round
    rx, rz = rx ^ code._table[0][final], rz ^ code._table[1][final]
    failed = code._logical_flips(rx, rz)
    rate = float(failed.mean())
    return {'logical_error_rate': rate, 'stderr': float(np.sqrt(rate*(1 - rate)/n_shots)), 'n_remote': plan['n_remote'],
            'n_local': plan['n_local'], 'pair_error': plan['pair_error']}

def calibrate_extraction(code, scheme='ghz', rounds=6, n_shots=50000, seed=0):
    """constants A, B, C of the extraction term of estimated_logical_error_rate, fitted to circuit-level Monte Carlo
        P(circuits) - P(perfect measurement) ~ Lambda (A Lambda + B Q + C sum_j p_j)
    Lambda = fault_rate of extraction_plan, Q = sum of the failure probabilities of the nodes whose own failure is
    correctable. Reference settings: 4x4 grid, source 5, 4 placements (nearest, spread, 2 random), circuit error
    eps in {3e-4, 1e-3} (gates, readout, links), q in {0, 0.03}, p in {0, 0.01}; both runs share their random
    numbers, so their difference has little noise. Weighted least squares (relative errors). The constants depend on
    the code and the scheme, much less on the network (one fault pair is fatal or not whatever the pair quality).
    returns dict: A, B, C, scheme, rounds, median_error, max_error (relative, on the calibration points), n_points
    (cached on the code)
    Created on Thursday Dec 10, 2026"""
    from Qsun.Qnetwork.Qgraph import grid_network
    code = get_code(code)
    key = (scheme, rounds, n_shots, seed)
    cache = code.__dict__.setdefault('_extraction_constants', {})
    if key in cache:
        return cache[key]
    if code.n > 15:
        raise ValueError("the reference grid has 15 storage nodes")
    rng = np.random.default_rng(seed)
    others = [v for v in range(16) if v != 5]
    placements = [[[1, 4, 6, 9][j % 4] for j in range(code.n)], others[::max(1, 15//code.n)][:code.n]]
    placements += [list(rng.choice(others, code.n, replace=False)) for _ in range(2)]
    X, y = [], []
    for eps in (3e-4, 1e-3):
        net = grid_network(4, 4, length=2, fidelity=1 - 0.75*eps, gate_fidelity=1 - eps, measurement_fidelity=1 - eps)
        for placement in placements:
            plan = extraction_plan(code, net, placement, scheme=scheme)
            exposed = exposure(placement)
            for q in (0.0, 0.03):
                single = sum(q for lost in exposed.values() if code.erasure_correctable(lost))
                for p in (0.0, 0.01):
                    erased = _node_erasures(code.n, exposed, q, n_shots, 0.0, np.random.default_rng(seed + 1))
                    runs = [circuit_logical_error_rate(code, net, placement, p, erased, n_shots, rounds, scheme,
                                                       gate_noise=noisy, pair_noise=noisy, measurement_noise=noisy,
                                                       seed=seed + 2)['logical_error_rate'] for noisy in (True, False)]
                    lam = plan['fault_rate']
                    X.append([lam**2, lam*single, lam*code.n*p])
                    y.append(runs[0] - runs[1])
    X, y = np.array(X), np.array(y)
    weight = 1/np.maximum(y, 10/n_shots)
    coef = np.maximum(np.linalg.lstsq(X*weight[:, None], y*weight, rcond=None)[0], 0.0)
    big = y > 20/n_shots
    rel = np.abs(X @ coef - y)[big]/y[big]
    out = {'A': float(coef[0]), 'B': float(coef[1]), 'C': float(coef[2]), 'scheme': scheme, 'rounds': rounds,
           'median_error': float(np.median(rel)) if big.any() else np.nan,
           'max_error': float(rel.max()) if big.any() else np.nan, 'n_points': int(len(y))}
    cache[key] = out
    return out
