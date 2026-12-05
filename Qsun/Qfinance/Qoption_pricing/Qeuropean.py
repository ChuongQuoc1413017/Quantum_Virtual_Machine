# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

European option pricing with quantum amplitude estimation
    price = exp(-rT) E[payoff(S_T)],  S_T log-normal (Black-Scholes model), discretized on n qubits
    call: max(S - K, 0)   put: max(K - S, 0)   digital (cash-or-nothing): 1[S > K]
    The payoff is rescaled to [0, 1] and loaded with a controlled rotation on an objective qubit:
        |x>|0> -> |x>(sqrt(1 - f(x))|0> + sqrt(f(x))|1>),   P(objective = 1) = E[f]  -> amplitude estimation
    Compared with: the exact price on the same grid, the Black-Scholes formula, classical Monte Carlo

References: P. Rebentrost, B. Gupt, T. R. Bromley, Phys. Rev. A 98, 022321 (2018);
            N. Stamatopoulos et al., Quantum 4, 291 (2020); F. Black and M. Scholes, J. Polit. Econ. 81, 637 (1973)
"""
import numpy as np
from statistics import NormalDist
from Qsun.Qfinance.Qdistributions import lognormal_distribution
from Qsun.Qfinance.Qestimation import quantum_expectation, classical_expectation, estimate_objective
from Qsun.Qfinance.Qstate_preparation import european_call_circuit

def payoff(prices, strike, kind='call'):
    prices = np.asarray(prices, dtype=float)
    if kind == 'call':
        return np.maximum(prices - strike, 0.0)
    if kind == 'put':
        return np.maximum(strike - prices, 0.0)
    if kind == 'digital':
        return (prices > strike).astype(float)
    raise ValueError("kind must be 'call', 'put' or 'digital'")

def black_scholes(S0, K, r, sigma, T, kind='call'):
    """closed-form Black-Scholes price"""
    N = NormalDist().cdf
    d1 = (np.log(S0/K) + (r + sigma**2/2)*T)/(sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    if kind == 'call':
        return float(S0*N(d1) - K*np.exp(-r*T)*N(d2))
    if kind == 'put':
        return float(K*np.exp(-r*T)*N(-d2) - S0*N(-d1))
    if kind == 'digital':
        return float(np.exp(-r*T)*N(d2))
    raise ValueError("kind must be 'call', 'put' or 'digital'")

class EuropeanOption:
    def __init__(self, S0, K, r, sigma, T, kind='call', n_qubits=5, n_std=3):
        """
        Parameters:
        -----------
        S0 : spot price, K : strike, r : risk-free rate, sigma : volatility, T : maturity (years)
        kind : 'call', 'put' or 'digital'
        n_qubits : qubits of the price register (2^n grid points)
        n_std : the price grid covers the mean +- n_std standard deviations of S_T
        """
        self.S0, self.K, self.r, self.sigma, self.T, self.kind = S0, K, r, sigma, T, kind
        self.n_qubits = n_qubits
        self.prices, self.probabilities = lognormal_distribution(n_qubits, S0, r, sigma, T, n_std=n_std)
        self.payoffs = payoff(self.prices, K, kind)
        self.discount = float(np.exp(-r*T))

    def exact_price(self):
        """price on the discretized distribution (the value the quantum algorithm estimates)"""
        return self.discount*float(self.probabilities @ self.payoffs)

    def black_scholes_price(self):
        return black_scholes(self.S0, self.K, self.r, self.sigma, self.T, self.kind)

    def quantum_price(self, n_count=7, method='qpe', **iae):
        """price from amplitude estimation
        method='qpe': n_count counting qubits (n_qubits + 1 + n_count qubits in total)
        method='iae': iterative amplitude estimation (n_qubits + 1 qubits); iae: epsilon, alpha, shots, confidence, seed"""
        result = quantum_expectation(self.probabilities, self.payoffs, n_count, method=method, **iae)
        out = {'price': self.discount*result['estimate'], 'exact_discrete': self.exact_price(),
               'black_scholes': self.black_scholes_price(), 'error_bound': self.discount*result['error_bound'],
               'oracle_calls': result['oracle_calls'],
               'qubits': self.n_qubits + 1 + (n_count if method == 'qpe' else 0)}
        if method == 'iae':
            low, high = result['confidence_interval']
            out['confidence_interval'] = (self.discount*low, self.discount*high)
            out['shots'] = result['shots']
            out['max_depth'] = result['max_depth']
        return out

    def circuit(self, c=0.1):
        """gate-level operator A of a call (Qstate_preparation.european_call_circuit): distribution loading,
        comparator and linear payoff rotation on n_qubits + 2 qubits; return (circuit, decode)"""
        if self.kind != 'call':
            raise ValueError("the gate-level circuit is built for calls")
        return european_call_circuit(self.prices, self.probabilities, self.K, c)

    def quantum_price_circuit(self, c=0.1, method='iae', **estimation):
        """call price from amplitude estimation on the gate-level circuit (linear payoff rotation with scale c:
        approximation error O(c^2) on top of the estimation error); estimation: n_count or IAE parameters"""
        circuit, decode = self.circuit(c)
        result = estimate_objective(circuit, circuit.qubit_num - 1, method=method, **estimation)
        out = {'price': self.discount*decode(result['estimate']), 'circuit_value': self.discount*decode(result['exact']),
               'exact_discrete': self.exact_price(), 'black_scholes': self.black_scholes_price(),
               'oracle_calls': result['oracle_calls'], 'qubits': circuit.qubit_num + (estimation.get('n_count', 7) if method == 'qpe' else 0),
               'gates': len(circuit.visual)}
        if method == 'iae':
            low, high = result['confidence_interval']
            out['confidence_interval'] = (self.discount*decode(low), self.discount*decode(high))
        return out

    def classical_price(self, n_samples, seed=None):
        """Monte Carlo price with n_samples samples of the same discretized distribution"""
        result = classical_expectation(self.probabilities, self.payoffs, n_samples, seed)
        return {'price': self.discount*result['estimate'], 'stderr': self.discount*result['stderr'], 'samples': n_samples}
