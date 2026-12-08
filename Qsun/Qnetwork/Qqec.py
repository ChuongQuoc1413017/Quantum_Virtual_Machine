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
                   five_qubit_code [[5,1,3]]
    network level: path_pauli_channel (a qubit sent along a path), teleportation_channel (a qubit teleported with
                   a Bell-diagonal pair), transmit_logical (encoded vs unencoded transmission between two nodes),
                   DistributedQEC (physical qubits of one logical qubit stored on different nodes)

References: D. Gottesman, PhD thesis, arXiv:quant-ph/9705052 (1997); P. W. Shor, Phys. Rev. A 52, R2493 (1995);
            A. M. Steane, Phys. Rev. Lett. 77, 793 (1996); R. Laflamme et al., Phys. Rev. Lett. 77, 198 (1996);
            C. Gidney, Quantum 5, 497 (2021) (Stim); M. Grassl et al., Phys. Rev. A 56, 33 (1997) (erasures);
            S. Muralidharan et al., Sci. Rep. 6, 20463 (2016) (QEC-based quantum networks)
"""
import itertools
import numpy as np
from Qsun.Qnetwork.Qstates import PAULI, bell_coefficients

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

    def decoder(self):
        """lookup table {syndrome tuple: minimum-weight Pauli correction}"""
        if self._table is None:
            self._table = self._build_table()
        tx, tz = self._table
        m = len(self.stabilizers)
        return {tuple((i >> (m - 1 - k)) & 1 for k in range(m)): bits_to_pauli(tx[i], tz[i]) for i in range(2**m)}

    def decode(self, syndrome):
        return self.decoder()[tuple(syndrome)]

    """
    simulations
    """
    def logical_error_rate(self, p_x, p_y=None, p_z=None, n_shots=100000, erasure=0.0, erasure_aware=True,
                           measurement_error=0.0, rounds=1, seed=None):
        """Pauli-frame Monte Carlo of one block
        p_x, p_y, p_z : per-qubit Pauli error probabilities (numbers or arrays of length n; p_y, p_z default 0);
                        a depolarizing channel with parameter p is p_x = p_y = p_z = p/4
        erasure       : per-qubit loss probability; a lost qubit is replaced by a maximally mixed one (random Pauli)
                        and its position is known (decoded with it if erasure_aware)
        measurement_error, rounds : every syndrome bit is read wrong with this probability in each of the rounds,
                        the majority vote is used (phenomenological model of noisy syndrome extraction)
        returns dict: logical_error_rate, stderr, physical_error_rate (probability of any error on one qubit)"""
        rng = np.random.default_rng(seed)
        n = self.n
        p_y = 0.0 if p_y is None else p_y
        p_z = 0.0 if p_z is None else p_z
        P = np.stack([np.broadcast_to(np.asarray(v, dtype=float), (n,)) for v in (p_x, p_y, p_z)])       # (3, n)
        cumulative = np.cumsum(P, axis=0)
        u = rng.random((n_shots, n))
        kind = np.where(u < cumulative[0], 1, np.where(u < cumulative[1], 2, np.where(u < cumulative[2], 3, 0)))
        erased = rng.random((n_shots, n)) < erasure if erasure > 0 else np.zeros((n_shots, n), dtype=bool)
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
        if erasure > 0 and erasure_aware:
            for shot in np.nonzero(erased.any(axis=1))[0]:
                pattern = tuple(np.nonzero(erased[shot])[0])
                if len(pattern) > 4:
                    continue
                if pattern not in self._erasure_tables:
                    self._erasure_tables[pattern] = self._build_table(free=pattern, max_weight=1)
                tx, tz = self._erasure_tables[pattern]
                cx[shot], cz[shot] = tx[index[shot]], tz[index[shot]]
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
    """a StabilizerCode from its name ('bit', 'phase', 'shor', 'steane', 'five') or the code itself"""
    if isinstance(code, StabilizerCode):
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

    def logical_error_rate(self, storage_time=0.0, n_shots=50000, measurement_error=0.0, rounds=1, seed=None):
        """Monte Carlo logical error rate of the distributed block (losses are not heralded: a lost qubit counts as
        a maximally mixed one)"""
        p, loss = self.qubit_error_probabilities(storage_time)
        q = (1 - loss)*p/4 + loss/4                     # a lost qubit is replaced by I/2 (unheralded here)
        out = self.code.logical_error_rate(q, q, q, n_shots, measurement_error=measurement_error, rounds=rounds, seed=seed)
        out['qubit_error'] = 3*q
        return out
