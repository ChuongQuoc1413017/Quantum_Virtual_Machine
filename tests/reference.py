# -*- coding: utf-8 -*-
"""
Created on Friday Dec 04, 2026

Dense reference for the tests: every gate as a 2^n x 2^n matrix built independently of Qsun.Qgates
(qubit 0 is the most significant bit)
"""
import numpy as np

_ONE = {'H': np.array([[1, 1], [1, -1]])/np.sqrt(2), 'X': [[0, 1], [1, 0]], 'Y': [[0, -1j], [1j, 0]], 'Z': [[1, 0], [0, -1]],
        'S': [[1, 0], [0, 1j]], 'T': [[1, 0], [0, np.exp(1j*np.pi/4)]], 'Xsquare': np.array([[1+1j, 1-1j], [1-1j, 1+1j]])/2}
_SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)

def embed(n, qubits, matrix):
    """matrix acting on the listed qubits (first = most significant) as a 2^n x 2^n matrix"""
    k = len(qubits)
    tensor = np.asarray(matrix, dtype=complex).reshape([2]*(2*k))
    full = np.eye(2**n, dtype=complex).reshape([2]*(2*n))
    out = np.tensordot(tensor, full, axes=(list(range(k, 2*k)), list(qubits)))
    return np.moveaxis(out, list(range(k)), list(qubits)).reshape(2**n, 2**n)

def _rotation(name, phi):
    c, s = np.cos(phi/2), np.sin(phi/2)
    return {'RX': [[c, -1j*s], [-1j*s, c]], 'RY': [[c, -s], [s, c]],
            'RZ': [[np.exp(-1j*phi/2), 0], [0, np.exp(1j*phi/2)]], 'Phase': [[1, 0], [0, np.exp(1j*phi)]]}[name]

def _controlled(U, n_controls):
    U = np.asarray(U, dtype=complex)
    M = np.eye(len(U)*2**n_controls, dtype=complex)
    M[-len(U):, -len(U):] = U
    return M

def gate_matrix(n, name, args):
    if name in _ONE:
        return embed(n, [args[0]], _ONE[name])
    if name in ('RX', 'RY', 'RZ', 'Phase'):
        return embed(n, [args[0]], _rotation(name, args[1]))
    if name == 'CNOT':
        return embed(n, list(args), _controlled(_ONE['X'], 1))
    if name in ('CRX', 'CRY', 'CRZ', 'CPhase'):
        return embed(n, list(args[:2]), _controlled(_rotation('Phase' if name == 'CPhase' else name[1:], args[2]), 1))
    if name == 'CCNOT':
        return embed(n, list(args), _controlled(_ONE['X'], 2))
    if name == 'OR':
        P = np.zeros((8, 8))
        for i in range(8):
            a, b, t = (i >> 2) & 1, (i >> 1) & 1, i & 1
            P[(a << 2) | (b << 1) | (t ^ (a | b)), i] = 1
        return embed(n, list(args), P)
    if name == 'SWAP':
        return embed(n, list(args), _SWAP)
    if name == 'ISWAP':
        return embed(n, list(args), [[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]])
    if name == 'SISWAP':
        r = 1/np.sqrt(2)
        return embed(n, list(args), [[1, 0, 0, 0], [0, r, 1j*r, 0], [0, 1j*r, r, 0], [0, 0, 0, 1]])
    if name == 'CSWAP':
        return embed(n, list(args), _controlled(_SWAP, 1))
    if name == 'Unitary':
        targets, U = args[0], args[1]
        controls = list(args[2]) if len(args) > 2 else []
        return embed(n, controls + list(targets), _controlled(U, len(controls)))
    if name == 'Permutation':
        targets, permutation, controls = args
        P = np.zeros((len(permutation), len(permutation)))
        P[permutation, np.arange(len(permutation))] = 1
        return embed(n, list(controls) + list(targets), _controlled(P, len(controls)))
    if name == 'Diagonal':
        return np.diag(args[0])
    raise KeyError(name)

def random_unitary(rng, d):
    return np.linalg.qr(rng.normal(size=(d, d)) + 1j*rng.normal(size=(d, d)))[0]

def random_circuit(rng, n, count):
    """list of (gate name, arguments) using every gate of Qsun.Qgates"""
    ops = []
    while len(ops) < count:
        kind = str(rng.choice(['1', '1p', 'c', 'cc', 'or', 'sw', 'csw', 'U', 'CU', 'Perm', 'Diag']))
        qs = [int(q) for q in rng.permutation(n)]
        phi = float(rng.uniform(-3, 3))
        if kind == '1':
            ops.append((str(rng.choice(['H', 'X', 'Y', 'Z', 'S', 'T', 'Xsquare'])), (qs[0],)))
        elif kind == '1p':
            ops.append((str(rng.choice(['RX', 'RY', 'RZ', 'Phase'])), (qs[0], phi)))
        elif kind == 'c' and n >= 2:
            g = str(rng.choice(['CNOT', 'CRX', 'CRY', 'CRZ', 'CPhase']))
            ops.append((g, (qs[0], qs[1]) if g == 'CNOT' else (qs[0], qs[1], phi)))
        elif kind in ('cc', 'or', 'csw') and n >= 3:
            ops.append(({'cc': 'CCNOT', 'or': 'OR', 'csw': 'CSWAP'}[kind], (qs[0], qs[1], qs[2])))
        elif kind == 'sw' and n >= 2:
            ops.append((str(rng.choice(['SWAP', 'ISWAP', 'SISWAP'])), (qs[0], qs[1])))
        elif kind == 'U':
            k = int(rng.integers(1, min(n, 3) + 1))
            ops.append(('Unitary', (qs[:k], random_unitary(rng, 2**k))))
        elif kind == 'CU' and n >= 2:
            k = int(rng.integers(1, min(n - 1, 2) + 1))
            c = min(int(rng.integers(1, n - k + 1)), 2)
            ops.append(('Unitary', (qs[:k], random_unitary(rng, 2**k), qs[k:k+c])))
        elif kind == 'Perm':
            k = int(rng.integers(1, min(n, 3) + 1))
            c = int(rng.integers(0, min(n - k, 2) + 1))
            ops.append(('Permutation', (qs[:k], rng.permutation(2**k), qs[k:k+c])))
        elif kind == 'Diag':
            ops.append(('Diagonal', (np.exp(1j*rng.uniform(0, 6, 2**n)),)))
    return ops

def run(ops, n, dtype=complex):
    """(Qsun wavefunction, reference state) after the operations"""
    from Qsun.Qcircuit import Qubit
    from Qsun import Qgates
    circuit = Qubit(n, dtype=dtype)
    psi = np.zeros(2**n, dtype=complex)
    psi[0] = 1
    for name, args in ops:
        getattr(Qgates, name)(circuit, *args)
        psi = gate_matrix(n, name, args) @ psi
    return circuit, psi
