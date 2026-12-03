# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Quantum Support Vector Machine (QSVM) with a quantum kernel
    method = 'svm'   : C-SVM dual solved by SMO (sequential minimal optimization, LIBSVM working-set selection)
                       max sum a_i - 1/2 sum a_i a_j y_i y_j K_ij,  0 <= a_i <= C,  sum a_i y_i = 0
    method = 'lssvm' : least-squares SVM, the linear system [[0, 1^T], [1, K + I/gamma]] [b, a] = [0, y]
                       solved by the HHL algorithm in the original QSVM proposal (solved exactly here)
    decision function f(x) = sum_i a_i y_i K(x_i, x) + b  ('svm'),  sum_i a_i K(x_i, x) + b  ('lssvm')

References: P. Rebentrost, M. Mohseni, S. Lloyd, Phys. Rev. Lett. 113, 130503 (2014);
            V. Havlicek et al., Nature 567, 209 (2019);
            R.-E. Fan, P.-H. Chen, C.-J. Lin, J. Mach. Learn. Res. 6, 1889 (2005) (SMO working-set selection)
"""
import numpy as np
from Qsun.Qencodes import ZZFeatureMap_encode
from Qsun.Qml.Qkernel_methods import feature_states

def smo(K, y, C=1.0, tol=1e-6, max_iterations=100000):
    """solve the C-SVM dual, return (alpha, b)"""
    n = len(y)
    y = np.asarray(y, dtype=float)
    alpha = np.zeros(n)
    G = -np.ones(n)                                 # gradient of 1/2 a^T Q a - e^T a,  Q_ij = y_i y_j K_ij
    Qd = np.diag(K)
    for it in range(max_iterations):
        up = ((alpha < C) & (y > 0)) | ((alpha > 0) & (y < 0))
        low = ((alpha < C) & (y < 0)) | ((alpha > 0) & (y > 0))
        score = -y*G
        if not up.any() or not low.any():
            break
        i = np.flatnonzero(up)[np.argmax(score[up])]
        j = np.flatnonzero(low)[np.argmin(score[low])]
        if score[i] - score[j] < tol:
            break
        Qij = y[i]*y[j]*K[i, j]
        a_i, a_j = alpha[i], alpha[j]
        if y[i] != y[j]:
            quad = max(Qd[i] + Qd[j] + 2*Qij, 1e-12)
            delta = (-G[i] - G[j])/quad
            diff = alpha[i] - alpha[j]
            alpha[i] += delta
            alpha[j] += delta
            if diff > 0:
                if alpha[j] < 0:
                    alpha[j], alpha[i] = 0, diff
            elif alpha[i] < 0:
                alpha[i], alpha[j] = 0, -diff
            if diff > 0:
                if alpha[i] > C:
                    alpha[i], alpha[j] = C, C - diff
            elif alpha[j] > C:
                alpha[j], alpha[i] = C, C + diff
        else:
            quad = max(Qd[i] + Qd[j] - 2*Qij, 1e-12)
            delta = (G[i] - G[j])/quad
            total = alpha[i] + alpha[j]
            alpha[i] -= delta
            alpha[j] += delta
            if total > C:
                if alpha[i] > C:
                    alpha[i], alpha[j] = C, total - C
            elif alpha[j] < 0:
                alpha[j], alpha[i] = 0, total
            if total > C:
                if alpha[j] > C:
                    alpha[j], alpha[i] = C, total - C
            elif alpha[i] < 0:
                alpha[i], alpha[j] = 0, total
        G += y*(y[i]*K[:, i]*(alpha[i] - a_i) + y[j]*K[:, j]*(alpha[j] - a_j))
    # bias from the free support vectors (0 < alpha < C), as in LIBSVM
    free = (alpha > 1e-9) & (alpha < C - 1e-9)
    if free.any():
        rho = np.mean(y[free]*G[free])
    else:
        # no free support vector: middle of the feasible interval of rho
        yG = y*G
        upper = ((alpha >= C - 1e-9) & (y < 0)) | ((alpha <= 1e-9) & (y > 0))
        lower = ((alpha >= C - 1e-9) & (y > 0)) | ((alpha <= 1e-9) & (y < 0))
        ub = np.min(yG[upper]) if upper.any() else np.inf
        lb = np.max(yG[lower]) if lower.any() else -np.inf
        rho = (ub + lb)/2 if np.isfinite(ub + lb) else (ub if np.isfinite(ub) else lb)
    return alpha, -rho

class QSVC:
    def __init__(self, feature_map=ZZFeatureMap_encode, C=1.0, method='svm', gamma=10.0):
        """
        Parameters:
        -----------
        feature_map : function sample -> Wavefunction (Qsun.Qencodes)
        C : float, soft-margin penalty ('svm')
        method : 'svm' (SMO) or 'lssvm' (least-squares SVM, as in Rebentrost et al.)
        gamma : float, regularization of the least-squares SVM
        """
        self.feature_map = feature_map
        self.C = C
        self.method = method
        self.gamma = gamma

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("QSVC is a binary classifier")
        t = np.where(y == self.classes_[1], 1.0, -1.0)
        self.states_ = feature_states(X, self.feature_map)
        K = np.abs(self.states_.conj() @ self.states_.T)**2
        if self.method == 'lssvm':
            n = len(t)
            A = np.zeros((n + 1, n + 1))
            A[0, 1:] = 1
            A[1:, 0] = 1
            A[1:, 1:] = K + np.eye(n)/self.gamma
            solution = np.linalg.solve(A, np.concatenate([[0.0], t]))
            self.bias_, self.coef_ = solution[0], solution[1:]
        else:
            alpha, self.bias_ = smo(K, t, self.C)
            self.coef_ = alpha*t
            self.support_ = np.flatnonzero(alpha > 1e-9)
        return self

    def decision_function(self, X):
        S = feature_states(X, self.feature_map)
        return (np.abs(S.conj() @ self.states_.T)**2) @ self.coef_ + self.bias_

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, self.classes_[1], self.classes_[0])

    def score(self, X, y):
        """accuracy"""
        return float(np.mean(self.predict(X) == np.asarray(y)))
