# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Quantum kernel methods
    fidelity kernel  K(x, x') = |<phi(x)|phi(x')>|^2,  |phi(x)> = feature-map circuit (e.g. Qencodes.ZZFeatureMap_encode)
    all states are simulated once, then K = |S1 S2^dagger|^2 (one matrix product, no loop over pairs)
    - quantum_kernel_matrix, kernel_target_alignment, center_kernel
    - QuantumKernelRidge: kernel ridge regression with a quantum kernel

References: V. Havlicek et al., Nature 567, 209 (2019); M. Schuld and N. Killoran, Phys. Rev. Lett. 122, 040504 (2019);
            T. Hubregtsen et al., Phys. Rev. A 106, 042431 (2022) (kernel-target alignment)
"""
import numpy as np
from Qsun.Qencodes import ZZFeatureMap_encode

def feature_states(X, feature_map=ZZFeatureMap_encode):
    """matrix of the feature states, one row |phi(x)> per sample"""
    return np.array([np.asarray(feature_map(np.asarray(x)).amplitude, dtype=complex) for x in X])

def quantum_kernel_matrix(X1, X2=None, feature_map=ZZFeatureMap_encode):
    """fidelity quantum kernel K_ij = |<phi(x1_i)|phi(x2_j)>|^2"""
    S1 = feature_states(X1, feature_map)
    S2 = S1 if X2 is None else feature_states(X2, feature_map)
    return np.abs(S1.conj() @ S2.T)**2

def center_kernel(K):
    """K_c = (I - 1/n) K (I - 1/n)"""
    n = len(K)
    C = np.eye(n) - np.ones((n, n))/n
    return C @ K @ C

def kernel_target_alignment(K, y):
    """A(K, yy^T) = <K, yy^T>_F / (||K||_F ||yy^T||_F) in [-1, 1], labels y in {-1, +1}"""
    y = np.asarray(y, dtype=float)
    Y = np.outer(y, y)
    return float(np.sum(K*Y)/(np.linalg.norm(K)*np.linalg.norm(Y)))

class QuantumKernelRidge:
    def __init__(self, feature_map=ZZFeatureMap_encode, alpha=1e-3):
        """kernel ridge regression: f(x) = sum_i w_i K(x, x_i), w = (K + alpha I)^-1 y"""
        self.feature_map = feature_map
        self.alpha = alpha

    def fit(self, X, y):
        self.X_ = np.asarray(X)
        self.states_ = feature_states(self.X_, self.feature_map)
        K = np.abs(self.states_.conj() @ self.states_.T)**2
        self.weights_ = np.linalg.solve(K + self.alpha*np.eye(len(K)), np.asarray(y, dtype=float))
        return self

    def predict(self, X):
        S = feature_states(X, self.feature_map)
        return (np.abs(S.conj() @ self.states_.T)**2) @ self.weights_

    def score(self, X, y):
        """coefficient of determination R^2"""
        y = np.asarray(y, dtype=float)
        residual = np.sum((y - self.predict(X))**2)
        return float(1 - residual/np.sum((y - y.mean())**2))
