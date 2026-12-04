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
        # (a peak's total probability is about its eigenvalue); the components are returned sorted by eigenvalue
        # Updated on Friday Dec 04, 2026: components were silently dropped when eigenvalues were close
        # (6 of 30 random datasets at n_count = 8). (1) A peak's tail is now cleared only while the probability
        # keeps falling (the QPE distribution of one eigenphase decreases monotonically away from its peak),
        # instead of a fixed +-5 outcomes that also erased a neighbouring peak. (2) Eigenvalues closer than the
        # resolution share one peak: the post-measurement state of the peak, sum_y A_y A_y^dagger
        # = sum_k lambda_k P_k(peak) |u_k><u_k|, is diagonal in the principal components, so every eigenvector of
        # it with weight >= min_weight is a component, and its eigenvalue is the mean outcome weighted by
        # <u_k| A_y A_y^dagger |u_k>
        rho_y = np.einsum('yij,ykj->yik', amplitude, amplitude.conj())       # A_y A_y^dagger for every y
        peaks = []
        while True:                                      # every peak, the largest n_components are kept
            smooth = probs + np.roll(probs, 1) + np.roll(probs, -1)
            smooth[0] = 0
            y = int(np.argmax(smooth))
            if smooth[y] < self.min_weight:
                break
            window = np.array([w for w in range(y - 1, y + 2) if 0 < w < M])
            weight, vectors = np.linalg.eigh(rho_y[window].sum(axis=0))
            for k in np.argsort(weight)[::-1]:
                if weight[k] < self.min_weight:
                    break
                u = vectors[:, k]
                profile = np.einsum('i,yij,j->y', u.conj(), rho_y[window], u).real
                estimate = float(profile @ window/profile.sum()/(self.tau*M))
                vec = u.real if np.linalg.norm(u.real) >= np.linalg.norm(u.imag) else u.imag
                vec = vec[:X.shape[1]]
                if np.linalg.norm(vec) < 1e-12 or any(abs(vec @ p[1])/np.linalg.norm(vec) > 0.9 for p in peaks):
                    continue                                    # padding direction, or tail of a found peak
                vec = vec/np.linalg.norm(vec)
                peaks.append((estimate, vec*np.sign(vec[np.argmax(np.abs(vec))])))
            # clear the peak and its monotone tails
            left, right = int(window.min()), int(window.max())
            while left > 1 and probs[left - 1] <= probs[left]:
                left -= 1
            while right < M - 1 and probs[right + 1] <= probs[right]:
                right += 1
            probs[left:right + 1] = 0
        peaks.sort(key=lambda peak: -peak[0])
        peaks = peaks[:self.n_components]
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
