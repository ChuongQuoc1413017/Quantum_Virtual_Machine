# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Basket option on two correlated assets: payoff max(w1 S1 + w2 S2 - K, 0), priced with amplitude estimation
    the two prices are loaded on two registers of n qubits (joint, correlated log-normal distribution);
    on hardware the sum w1 S1 + w2 S2 is computed with a quantum adder before the payoff rotation

Reference: N. Stamatopoulos et al., Quantum 4, 291 (2020)
"""
import numpy as np
from Qsun.Qfinance.Qdistributions import bivariate_lognormal
from Qsun.Qfinance.Qestimation import quantum_expectation, classical_expectation

class BasketOption:
    def __init__(self, S0, K, r, sigma, T, correlation=0.0, weights=(1.0, 1.0), n_qubits=3, n_std=3):
        """S0, sigma: pairs (asset 1, asset 2); correlation of the log-returns; 2 * n_qubits price qubits"""
        self.K, self.r, self.T = K, r, T
        self.grid_1, self.grid_2, joint = bivariate_lognormal(n_qubits, S0, r, sigma, T, correlation, n_std)
        self.probabilities = joint.reshape(-1)
        basket = weights[0]*self.grid_1[:, None] + weights[1]*self.grid_2[None, :]
        self.payoffs = np.maximum(basket - K, 0.0).reshape(-1)
        self.discount = float(np.exp(-r*T))
        self.n_qubits = 2*n_qubits

    def exact_price(self):
        return self.discount*float(self.probabilities @ self.payoffs)

    def quantum_price(self, n_count=7, method='qpe', **iae):
        """method 'qpe' (n_count counting qubits) or 'iae' (iterative; epsilon, alpha, shots, confidence, seed)"""
        result = quantum_expectation(self.probabilities, self.payoffs, n_count, method=method, **iae)
        return {'price': self.discount*result['estimate'], 'exact_discrete': self.exact_price(),
                'error_bound': self.discount*result['error_bound'], 'oracle_calls': result['oracle_calls'],
                'qubits': self.n_qubits + 1 + (n_count if method == 'qpe' else 0)}

    def classical_price(self, n_samples, seed=None):
        result = classical_expectation(self.probabilities, self.payoffs, n_samples, seed)
        return {'price': self.discount*result['estimate'], 'stderr': self.discount*result['stderr'], 'samples': n_samples}
