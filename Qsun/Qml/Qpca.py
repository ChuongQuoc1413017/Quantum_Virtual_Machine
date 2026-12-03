# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Quantum Principal Component Analysis (qPCA)
    rho = C / tr(C), C = covariance of the (centered) data; d = 2^m features (zero-padded)
    |psi> = sum_k sqrt(lambda_k) |u_k>|u_k*>  (purification of rho: system register + copy register)
    phase estimation of U = exp(2 pi i tau rho) on the system register:
        outcome y appears with probability ~ lambda_k at y ~ tau lambda_k 2^t,
        and leaves the system register in the principal component |u_k>
    -> eigenvalues lambda_k = y / (tau 2^t), components from the post-measurement state

References: S. Lloyd, M. Mohseni, P. Rebentrost, Nat. Phys. 10, 631 (2014)
"""
import numpy as np
from Qsun.Qmeas import register_probabilities
from Qsun.Qalgorithms.Qphase_estimation import QPE

def density_matrix(X):
    """rho = X_c^T X_c / tr(X_c^T X_c), features zero-padded to a power of 2"""
    X = np.asarray(X, dtype=float)
    Xc = X - X.mean(axis=0)
    d = 2**int(np.ceil(np.log2(max(X.shape[1], 2))))
    Xp = np.zeros((len(X), d))
    Xp[:, :X.shape[1]] = Xc
    C = Xp.T @ Xp
    return C/np.trace(C), float(np.trace(C))

class QPCA:
    def __init__(self, n_components=2, n_count=8, tau=0.5, min_weight=0.02):
        """
        Parameters:
        -----------
        n_components : number of principal components
        n_count : counting qubits (eigenvalue resolution 1/(tau 2^n_count))
        tau : evolution time, eigenphases tau*lambda in [0, tau] (tau < 1 avoids aliasing of lambda = 1 to 0)
        min_weight : smallest peak probability kept (a peak's probability is about its eigenvalue, the
                     explained variance ratio): weaker peaks are treated as noise, so fewer components may be
                     returned; eigenvalues closer than about 6/(tau 2^n_count) may not be resolved
        """
        self.n_components = n_components
        self.n_count = n_count
        self.tau = tau
        self.min_weight = min_weight

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        rho, trace = density_matrix(X)
        d = len(rho)
        lam, V = np.linalg.eigh(rho)
        lam = np.clip(lam, 0, None)
        sqrt_rho = (V*np.sqrt(lam)) @ V.conj().T
        purification = sqrt_rho.reshape(-1)                 # sum_ij sqrt(rho)_ij |i>|j>
        U = (V*np.exp(2j*np.pi*self.tau*lam)) @ V.conj().T  # exp(2 pi i tau rho)
        circuit = QPE(np.kron(U, np.eye(d)), purification, self.n_count)
        self.probabilities_ = register_probabilities(circuit, range(self.n_count))
        # peaks of the counting register (y = 0 holds the zero eigenvalues of the padding / rank deficiency)
        probs = self.probabilities_.copy()
        probs[0] = 0
        M = 2**self.n_count
        amplitude = circuit.amplitude.reshape(M, d, d)
        # Updated on Thursday Dec 03, 2026: an eigenvalue between two grid points splits its probability over
        # both outcomes, so peaks are ranked by the probability summed over an outcome and its neighbours
        # (a peak's total probability is about its eigenvalue); the peak and its tails are then cleared, and
        # the components are returned sorted by eigenvalue
        peaks = []
        for k in range(self.n_components):
            smooth = probs + np.roll(probs, 1) + np.roll(probs, -1)
            y = int(np.argmax(smooth))
            if smooth[y] < self.min_weight:
                break
            window = [w for w in range(y - 1, y + 2) if 0 < w < M]
            weights = self.probabilities_[window]
            estimate = float(np.sum(weights*np.array(window))/np.sum(weights)/(self.tau*M))
            # post-measurement system state: rho_sys = sum_y A_y A_y^dagger over the peak
            rho_sys = sum(amplitude[w] @ amplitude[w].conj().T for w in window)
            vec = np.linalg.eigh(rho_sys)[1][:, -1].real
            vec = vec[:X.shape[1]]
            vec = vec/np.linalg.norm(vec)
            peaks.append((estimate, vec*np.sign(vec[np.argmax(np.abs(vec))])))
            probs[[w for w in range(y - 5, y + 6) if 0 <= w < M]] = 0          # the peak and its tails
        peaks.sort(key=lambda peak: -peak[0])
        eigenvalues = [peak[0] for peak in peaks]
        components = [peak[1] for peak in peaks]
        self.eigenvalues_ = np.array(eigenvalues)                      # = explained variance ratio
        self.explained_variance_ratio_ = self.eigenvalues_
        self.explained_variance_ = self.eigenvalues_*trace/(len(X) - 1)
        self.components_ = np.array(components)
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.mean_) @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)
