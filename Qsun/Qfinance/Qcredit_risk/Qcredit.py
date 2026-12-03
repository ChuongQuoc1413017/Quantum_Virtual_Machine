# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Credit risk analysis of a loan portfolio with quantum amplitude estimation
    Gaussian conditional independence model: a systemic factor Z ~ N(0, 1) (n_z qubits) drives the defaults;
    given Z = z, asset k defaults independently with probability
        p_k(z) = Phi( (Phi^-1(p_k) - sqrt(rho_k) z) / sqrt(1 - rho_k) )
    loss L = sum_k lgd_k X_k  (X_k = 1 if asset k defaults, one qubit per asset)
    state: sum_{z, x} sqrt(P(z) prod_k p_k(z)^x_k (1 - p_k(z))^(1 - x_k)) |z>|x>  on n_z + K qubits
    -> expected loss, VaR and CVaR with Qrisk.RiskAnalysis (amplitude estimation)

References: D. J. Egger, R. Garcia Gutierrez, J. Cahue Mestre, S. Woerner, IEEE Trans. Comput. 70, 2136 (2021);
            O. A. Vasicek, Risk 15, 160 (2002)
"""
import numpy as np
from statistics import NormalDist
from Qsun.Qwave import basis_bits
from Qsun.Qfinance.Qdistributions import normal_distribution
from Qsun.Qfinance.Qrisk.Qvar import RiskAnalysis

class CreditRiskAnalysis(RiskAnalysis):
    def __init__(self, default_probabilities, sensitivities, loss_given_default, n_z=3, z_max=3.0):
        """
        default_probabilities : unconditional default probability p_k of each asset
        sensitivities         : correlation rho_k of each asset with the systemic factor (0 <= rho < 1)
        loss_given_default    : loss lgd_k if asset k defaults
        n_z, z_max            : qubits and range [-z_max, z_max] of the systemic factor
        """
        N = NormalDist()
        p0 = np.asarray(default_probabilities, dtype=float)
        rho = np.asarray(sensitivities, dtype=float)
        self.lgd = np.asarray(loss_given_default, dtype=float)
        self.K = len(p0)
        self.n_z = n_z
        z, pz = normal_distribution(n_z, 0.0, 1.0, (-z_max, z_max))
        thresholds = np.array([N.inv_cdf(p) for p in p0])
        p_cond = np.array([[N.cdf((thresholds[k] - np.sqrt(rho[k])*zz)/np.sqrt(1 - rho[k])) for k in range(self.K)] for zz in z])
        defaults = basis_bits(self.K).astype(float)                            # (2^K, K)
        p_x_given_z = np.prod(np.where(defaults[None, :, :] == 1, p_cond[:, None, :], 1 - p_cond[:, None, :]), axis=2)
        joint = pz[:, None]*p_x_given_z                                       # (2^n_z, 2^K): register |z>|x>
        losses = np.tile(defaults @ self.lgd, (2**n_z, 1))
        super().__init__(losses.reshape(-1), joint.reshape(-1))
        self.z_grid = z
        self.qubits = n_z + self.K

    def default_probability(self, k):
        """marginal default probability of asset k in the discretized model"""
        bits = basis_bits(self.K)[:, k].astype(bool)
        return float(self.probabilities.reshape(2**self.n_z, 2**self.K)[:, bits].sum())
