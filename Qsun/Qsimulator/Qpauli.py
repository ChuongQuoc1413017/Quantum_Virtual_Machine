# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

Pauli operators as bit vectors (symplectic representation), shared by the stabilizer and Clifford+T simulators
    a Pauli row (x, z, k) on n qubits is the operator  i^k prod_j X_j^{x_j} Z_j^{z_j}
    product:      (a, b, k1)(c, d, k2) = (a ^ c, b ^ d, k1 + k2 + 2 |b & c|)       (Z^b X^c = (-1)^{b.c} X^c Z^b)
    Clifford gate U on k qubits: U P U^dagger is again a Pauli; the images of the 4^k Paulis of the gate's qubits
    are tabulated once from the gate matrix (clifford_table), then every row is updated by a table lookup
    non-Clifford gate: its matrix is expanded in Paulis, M = sum_P alpha_P P (pauli_decomposition)

Reference: D. Gottesman, arXiv:quant-ph/9807006 (1998); S. Aaronson and D. Gottesman, Phys. Rev. A 70, 052328 (2004)
"""
import numpy as np

_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Z = np.diag([1, -1]).astype(complex)
_I = np.eye(2, dtype=complex)

def pauli_matrix(x, z):
    """matrix of X^x Z^z on k qubits (x, z: bit sequences, first qubit = most significant)"""
    M = np.ones((1, 1), dtype=complex)
    for a, b in zip(x, z):
        M = np.kron(M, (_X if a else _I) @ (_Z if b else _I))
    return M

def multiply(x1, z1, k1, x2, z2, k2):
    """row-wise product of Pauli rows (arrays of shape (..., n)); returns (x, z, k mod 4)"""
    sign = np.sum(z1 & x2, axis=-1)
    return x1 ^ x2, z1 ^ z2, (k1 + k2 + 2*sign) % 4

def parse_pauli(string):
    """'XZIY' -> (x, z, k) with Y = i X Z"""
    string = string.upper()
    if any(c not in 'IXYZ' for c in string):
        raise ValueError("a Pauli string uses I, X, Y, Z")
    x = np.array([c in 'XY' for c in string])
    z = np.array([c in 'ZY' for c in string])
    return x, z, string.count('Y') % 4

def _patterns(k):
    """all 4^k (x, z) bit patterns on k qubits, index = int(x bits + z bits)"""
    index = np.arange(4**k)
    bits = ((index[:, None] >> np.arange(2*k - 1, -1, -1)) & 1).astype(bool)
    return bits[:, :k], bits[:, k:]

def pauli_decomposition(M, tol=1e-12):
    """M = sum alpha_P X^x Z^z: returns (x, z, alpha) of the non-zero terms"""
    M = np.asarray(M, dtype=complex)
    k = int(np.log2(len(M)))
    xs, zs = _patterns(k)
    alpha = np.array([np.trace(pauli_matrix(x, z).conj().T @ M)/2**k for x, z in zip(xs, zs)])
    keep = np.abs(alpha) > tol
    return xs[keep], zs[keep], alpha[keep]

def diagonal_decomposition(d, tol=1e-12):
    """Pauli (Z-string) decomposition of a diagonal matrix with entries d by a Walsh-Hadamard transform"""
    a = np.asarray(d, dtype=complex).copy()
    k = int(np.log2(len(a)))
    h = 1
    while h < len(a):
        a = a.reshape(-1, 2, h)
        a = np.stack([a[:, 0] + a[:, 1], a[:, 0] - a[:, 1]], axis=1).reshape(-1)
        h *= 2
    a /= len(a)
    index = np.nonzero(np.abs(a) > tol)[0]
    zs = ((index[:, None] >> np.arange(k - 1, -1, -1)) & 1).astype(bool)
    return np.zeros_like(zs), zs, a[index]

def clifford_table(M, tol=1e-9):
    """images U P U^dagger of the 4^k Paulis P = X^x Z^z of a k-qubit gate, or None if U is not Clifford
    returns (x_out, z_out, k_out), indexed like _patterns(k)"""
    M = np.asarray(M, dtype=complex)
    k = int(np.log2(len(M)))
    images = []
    for j in range(k):
        for x, z in (((np.arange(k) == j), np.zeros(k, bool)), (np.zeros(k, bool), (np.arange(k) == j))):
            ix, iz, alpha = pauli_decomposition(M @ pauli_matrix(x, z) @ M.conj().T, tol)
            if len(alpha) != 1 or abs(abs(alpha[0]) - 1) > tol:
                return None
            phase = int(round(np.angle(alpha[0])/(np.pi/2))) % 4
            if abs(alpha[0] - 1j**phase) > 1e-6:
                return None
            images.append((ix[0], iz[0], phase))
    xs, zs = _patterns(k)
    out_x = np.zeros((len(xs), k), bool)
    out_z = np.zeros((len(xs), k), bool)
    out_k = np.zeros(len(xs), np.int64)
    for j in range(k):
        for g, active in ((images[2*j], xs[:, j]), (images[2*j + 1], zs[:, j])):
            gx, gz, gk = g
            nx, nz, nk = multiply(out_x, out_z, out_k, np.broadcast_to(gx, out_x.shape), np.broadcast_to(gz, out_z.shape), gk)
            out_x[active], out_z[active], out_k[active] = nx[active], nz[active], nk[active]
    return out_x, out_z, out_k

def conjugate(x, z, k, qubits, table):
    """apply U P U^dagger to every row (in place on x, z; returns the new k), U given by its clifford_table on qubits"""
    qubits = list(qubits)
    m = len(qubits)
    weights = 1 << np.arange(2*m - 1, -1, -1)
    index = (np.concatenate([x[:, qubits], z[:, qubits]], axis=1).astype(np.int64) @ weights) if m else np.zeros(len(x), int)
    tx, tz, tk = table
    x[:, qubits] = tx[index]
    z[:, qubits] = tz[index]
    return (k + tk[index]) % 4
