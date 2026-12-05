# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Risk analysis with quantum amplitude estimation: expected loss, Value at Risk (VaR), Conditional VaR (CVaR)
    loss L takes the value values[x] on basis state |x> with probability p(x)
    - expected loss       : E[L]                       (QAE of the rescaled loss)
    - CDF                 : P(L <= l)                   (QAE of the indicator 1[L <= l], a comparator circuit)
    - VaR_alpha           : smallest l with P(L <= l) >= alpha, found by bisection over the loss levels,
                            one amplitude estimation per bisection step (O(log 2^n) steps)
    - CVaR_alpha          : E[L | L >= VaR_alpha] = VaR + E[(L - VaR)^+] / P(L >= VaR)   (two estimations)
    - portfolio_loss_distribution : normal loss of a portfolio  L = -V w^T R,  R ~ N(mu, Sigma)

Reference: S. Woerner and D. J. Egger, npj Quantum Inf. 5, 15 (2019)
"""
import numpy as np
from Qsun.Qfinance.Qdistributions import normal_distribution
from Qsun.Qfinance.Qestimation import quantum_expectation

def portfolio_loss_distribution(weights, mu, sigma, value=1.0, horizon=1.0, n_qubits=5):
    """(loss grid, probabilities) of L = -value * w^T R over the horizon, R ~ N(mu h, Sigma h)"""
    w = np.asarray(weights, dtype=float)
    mean = -value*float(w @ np.asarray(mu))*horizon
    std = value*float(np.sqrt(w @ np.asarray(sigma) @ w*horizon))
    return normal_distribution(n_qubits, mean, std)

class RiskAnalysis:
    def __init__(self, values, probabilities):
        """values: loss of every basis state; probabilities: their probabilities (any bounded discrete loss)"""
        self.values = np.asarray(values, dtype=float).reshape(-1)
        self.probabilities = np.asarray(probabilities, dtype=float).reshape(-1)
        self.probabilities = self.probabilities/self.probabilities.sum()
        self.levels = np.unique(self.values)

    # exact (classical) values on the same discrete distribution
    def expected_loss(self):
        return float(self.probabilities @ self.values)

    def cdf(self, level):
        return float(self.probabilities[self.values <= level].sum())

    def var(self, alpha=0.95):
        cumulative = np.array([self.cdf(l) for l in self.levels])
        return float(self.levels[np.argmax(cumulative >= alpha - 1e-12)])

    def cvar(self, alpha=0.95):
        v = self.var(alpha)
        tail = self.values >= v
        return float(self.probabilities[tail] @ self.values[tail]/self.probabilities[tail].sum())

    # quantum estimates (amplitude estimation)
    def expected_loss_quantum(self, n_count=7, method='qpe', **iae):
        """method 'qpe' (n_count counting qubits) or 'iae' (iterative; epsilon, alpha, shots, confidence, seed)"""
        r = quantum_expectation(self.probabilities, self.values, n_count, method=method, **iae)
        return {'estimate': r['estimate'], 'exact': r['exact'], 'oracle_calls': r['oracle_calls'],
                'error_bound': r['error_bound']}

    def cdf_quantum(self, level, n_count=7):
        r = quantum_expectation(self.probabilities, (self.values <= level).astype(float), n_count)
        return r['estimate']

    def var_quantum(self, alpha=0.95, n_count=7):
        """bisection over the sorted loss levels; return dict with VaR, the number of amplitude estimations
        and of oracle calls"""
        low, high = 0, len(self.levels) - 1
        steps = 0
        while low < high:
            mid = (low + high)//2
            steps += 1
            if self.cdf_quantum(self.levels[mid], n_count) >= alpha:
                high = mid
            else:
                low = mid + 1
        return {'var': float(self.levels[low]), 'exact': self.var(alpha), 'estimations': steps,
                'oracle_calls': steps*(2**n_count - 1)}

    def cvar_quantum(self, alpha=0.95, n_count=7):
        var = self.var_quantum(alpha, n_count)['var']
        # Updated on Friday Dec 04, 2026: CVaR = VaR + E[(L - VaR)^+] / P(L >= VaR)  (Rockafellar-Uryasev).
        # Only the excess over VaR is estimated, so its error is a fraction of the tail width instead of the whole
        # loss range, and the estimate can no longer fall below VaR
        tail = (self.values >= var).astype(float)
        p_tail = quantum_expectation(self.probabilities, tail, n_count)['estimate']
        excess = quantum_expectation(self.probabilities, np.maximum(self.values - var, 0.0), n_count)['estimate']
        cvar = var + max(excess, 0.0)/p_tail if p_tail > 0 else var
        return {'cvar': float(min(cvar, self.values.max())), 'exact': self.cvar(alpha), 'var': var}
