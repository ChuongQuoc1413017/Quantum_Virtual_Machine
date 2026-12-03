# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Quantum Reservoir Computing (QRC)
    a fixed (untrained) random quantum system processes the input, only a linear readout is trained
    reservoir: U = exp(-i H tau),  H = sum_{i<j} J_ij X_i X_j + h sum_i Z_i,  J_ij ~ U(-1, 1)
    features : <Z_i> and <Z_i Z_j>  (n + n(n-1)/2 observables)
    readout  : ridge regression  w = (F^T F + alpha I)^-1 F^T y
    - static data (quantum extreme learning machine): encode x with RY(pi x_i), apply U, read the features
    - time series: input s_k replaces the state of qubit 0 (reset), then U evolves the reservoir:
          rho -> U (|psi(s_k)><psi(s_k)| x Tr_0[rho]) U^dagger,   |psi(s)> = RY(pi s)|0>
      the reset makes the reservoir state mixed, so this mode evolves the n-qubit density matrix exactly
      over the whole sequence (fading memory comes from the reset, no truncation)

References: K. Fujii and K. Nakajima, Phys. Rev. Applied 8, 024030 (2017);
            L. Innocenti et al., Commun. Phys. 6, 118 (2023) (quantum extreme learning machines)
"""
import numpy as np
from Qsun.Qwave import basis_bits
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import RY, Unitary

class QuantumReservoir:
    def __init__(self, n_qubits=5, tau=1.0, h=0.5, depth=1, alpha=1e-6, seed=None):
        """
        Parameters:
        -----------
        n_qubits : reservoir size
        tau : evolution time of U = exp(-i H tau) per input
        h : transverse field
        depth : number of applications of U per input (static data)
        alpha : ridge regularization of the readout
        inputs are used as angles pi*x: scale them to about [0, 1] first
        """
        self.n_qubits = n_qubits
        self.depth = depth
        self.alpha = alpha
        rng = np.random.default_rng(seed)
        spins = 1 - 2*basis_bits(n_qubits).astype(float)
        N = 2**n_qubits
        H = np.diag(h*spins.sum(axis=1)).astype(complex)
        index = np.arange(N)
        for i in range(n_qubits):
            for j in range(i+1, n_qubits):
                # X_i X_j flips bits i and j: permutation matrix
                flipped = index ^ ((1 << (n_qubits-1-i)) | (1 << (n_qubits-1-j)))
                H[flipped, index] += rng.uniform(-1, 1)
        H = (H + H.conj().T)/2
        energies, V = np.linalg.eigh(H)
        self.unitary = (V*np.exp(-1j*tau*energies)) @ V.conj().T
        self._spins = spins

    def _features(self, probs):
        S = self._spins
        z = probs @ S
        zz = S.T @ (probs[:, None]*S)
        iu = np.triu_indices(self.n_qubits, 1)
        return np.concatenate([z, zz[iu]])

    def transform(self, X):
        """features of static samples X (n_samples, n_features), feature i encoded on qubit i % n_qubits"""
        features = []
        for x in np.asarray(X, dtype=float):
            circuit = Qubit(self.n_qubits)
            for i, xi in enumerate(x):
                RY(circuit, i % self.n_qubits, np.pi*xi)
            for d in range(self.depth):
                Unitary(circuit, range(self.n_qubits), self.unitary)
            features.append(self._features(circuit.probabilities()))
        return np.array(features)

    def transform_sequence(self, s):
        """features at every time step of the input sequence s"""
        s = np.asarray(s, dtype=float)
        N = 2**self.n_qubits
        U = self.unitary
        rho = np.zeros((N, N), dtype=complex)
        rho[0, 0] = 1                                            # start in |0...0>
        features = []
        for u in s:
            rest = np.trace(rho.reshape(2, N//2, 2, N//2), axis1=0, axis2=2)    # Tr_0[rho]
            psi = np.array([np.cos(np.pi*u/2), np.sin(np.pi*u/2)])               # RY(pi u)|0>
            rho = U @ np.kron(np.outer(psi, psi), rest) @ U.conj().T
            features.append(self._features(np.real(np.diag(rho))))
        return np.array(features)

    def _ridge(self, F, y):
        F = np.column_stack([F, np.ones(len(F))])
        return np.linalg.solve(F.T @ F + self.alpha*np.eye(F.shape[1]), F.T @ np.asarray(y, dtype=float))

    def fit(self, X, y, sequence=False, washout=0):
        """train the linear readout; sequence=True: X is a 1D input sequence, y the target sequence"""
        F = self.transform_sequence(X) if sequence else self.transform(X)
        self.weights_ = self._ridge(F[washout:], np.asarray(y)[washout:])
        return self

    def predict(self, X, sequence=False):
        F = self.transform_sequence(X) if sequence else self.transform(X)
        return np.column_stack([F, np.ones(len(F))]) @ self.weights_

    def score(self, X, y, sequence=False, washout=0):
        """R^2"""
        y = np.asarray(y, dtype=float)[washout:]
        p = self.predict(X, sequence)[washout:]
        return float(1 - np.sum((y - p)**2)/np.sum((y - y.mean())**2))
