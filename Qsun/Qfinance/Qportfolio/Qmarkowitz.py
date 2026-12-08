# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Portfolio optimization (Markowitz mean-variance with a budget), solved with quantum optimization
    choose x in {0,1}^n (asset i held or not) with exactly B assets:
        minimize  q x^T Sigma x - mu^T x          (q = risk aversion; mu = expected returns, Sigma = covariance)
    QUBO with a penalty for the budget:  + lambda (sum_i x_i - B)^2
    solvers: exact enumeration (reference), QAOA (penalty QUBO), QWOA (quantum walk on the feasible portfolios only,
             no penalty), CVaR-VQE (hardware-efficient ansatz, minimizes the mean of the best alpha-fraction of
             outcomes instead of the expectation: smoother landscape for diagonal costs), Grover Adaptive Search

References: H. Markowitz, J. Finance 7, 77 (1952); P. Kl. Barkoutsos et al., Quantum 4, 256 (2020);
            S. Brandhofer et al., Quantum Inf. Process. 22, 25 (2023); S. Marsh and J. B. Wang, Phys. Rev. Research 2, 023302 (2020)
"""
import numpy as np
from Qsun.Qwave import basis_bits, basis_states
from Qsun.Qoptimization.Qqubo import qubo_diagonal, qubo_to_ising, grover_adaptive_search
from Qsun.Qoptimization.Qqaoa import QAOA
from Qsun.Qoptimization.Qwalk_optimization import QWOA
from Qsun.Qoptimization.Qvqe import hardware_efficient_ansatz, ansatz_num_params
from Qsun.Qoptimization.Qoptimizers import adam, finite_difference_gradient

def random_market(n_assets, seed=None):
    """synthetic expected returns mu (about 5-15 %) and a positive definite covariance matrix"""
    rng = np.random.default_rng(seed)
    mu = rng.uniform(0.05, 0.15, n_assets)
    factors = rng.normal(scale=0.15, size=(n_assets, 2))
    sigma = factors @ factors.T + np.diag(rng.uniform(0.01, 0.04, n_assets))
    return mu, sigma

def returns_from_prices(prices, periods_per_year=252):
    """annualized mean returns and covariance from a price history (rows = time, columns = assets)"""
    prices = np.asarray(prices, dtype=float)
    r = prices[1:]/prices[:-1] - 1
    return r.mean(axis=0)*periods_per_year, np.cov(r, rowvar=False)*periods_per_year

def markowitz_qubo(mu, sigma, risk_factor, budget, penalty=None):
    """QUBO matrix Q and offset of  q x^T Sigma x - mu^T x + lambda (sum x - B)^2"""
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    n = len(mu)
    if penalty is None:
        penalty = 2*(np.sum(np.abs(mu)) + risk_factor*np.sum(np.abs(sigma)))   # larger than any objective change
    Q = risk_factor*sigma + penalty*np.ones((n, n))
    Q[np.diag_indices(n)] += -mu - 2*penalty*budget
    return Q, float(penalty*budget**2)

class PortfolioOptimizer:
    def __init__(self, mu, sigma, risk_factor=0.5, budget=2, penalty=None):
        self.mu = np.asarray(mu, dtype=float)
        self.sigma = np.asarray(sigma, dtype=float)
        self.n = len(self.mu)
        self.risk_factor = risk_factor
        self.budget = budget
        self.penalty = penalty
        self.Q, self.offset = markowitz_qubo(self.mu, self.sigma, risk_factor, budget, penalty)
        bits = basis_bits(self.n).astype(float)
        self.objective = risk_factor*np.einsum('ki,ij,kj->k', bits, self.sigma, bits) - bits @ self.mu
        self.feasible = np.flatnonzero(bits.sum(axis=1) == budget)
        self.optimum = int(self.feasible[np.argmin(self.objective[self.feasible])])

    def evaluate(self, selection):
        """return, risk (variance) and objective of a selection (bitstring or index)"""
        index = int(selection, 2) if isinstance(selection, str) else int(selection)
        x = basis_bits(self.n)[index].astype(float)
        return {'selection': basis_states(self.n, [index])[0], 'assets': [int(i) for i in np.flatnonzero(x)],
                'expected_return': float(self.mu @ x), 'risk': float(x @ self.sigma @ x),
                'objective': float(self.objective[index]), 'feasible': bool(x.sum() == self.budget),
                'optimal': index == self.optimum}

    def _report(self, probabilities, extra):
        probabilities = np.asarray(probabilities)
        best_feasible = int(self.feasible[np.argmax(probabilities[self.feasible])])
        out = self.evaluate(best_feasible)
        out.update({'p_optimal': float(probabilities[self.optimum]),
                    'p_feasible': float(probabilities[self.feasible].sum())})
        out.update(extra)
        return out

    def solve_exact(self):
        """enumeration of the C(n, B) feasible portfolios (classical reference)"""
        out = self.evaluate(self.optimum)
        out['method'] = 'exact'
        return out

    def solve_qaoa(self, p=2, iterations=100, seed=0):
        """QAOA on the penalty QUBO"""
        qa = QAOA(qubo_diagonal(self.Q, self.offset), p=p, iterations=iterations, seed=seed).run()
        return self._report(qa.probabilities_, {'method': f'QAOA p={p}', 'model': qa})

    def solve_qwoa(self, p=2, iterations=100, seed=0):
        """QWOA: quantum walk restricted to the portfolios with exactly B assets (no penalty term)"""
        qw = QWOA(self.objective, p=p, graph='complete', feasible=self.feasible, iterations=iterations, seed=seed).run()
        return self._report(qw.probabilities_, {'method': f'QWOA p={p}', 'model': qw})

    def solve_vqe(self, n_layers=2, alpha=0.2, iterations=100, n_restarts=3, seed=0):
        """CVaR-VQE with a real (RY) hardware-efficient ansatz on the penalty QUBO
        alpha = 1 is the usual VQE (expectation value); small alpha focuses on the best outcomes"""
        costs = qubo_diagonal(self.Q, self.offset)
        order = np.argsort(costs)
        sorted_costs = costs[order]
        def cvar(theta):
            probs = hardware_efficient_ansatz(theta, self.n, n_layers).probabilities()[order]
            cumulative = np.cumsum(probs)
            weights = np.clip(np.minimum(cumulative, alpha) - np.concatenate([[0], np.minimum(cumulative, alpha)[:-1]]), 0, None)
            return float(weights @ sorted_costs/alpha)
        rng = np.random.default_rng(seed)
        best = None
        for restart in range(n_restarts):
            theta0 = rng.uniform(0, np.pi, ansatz_num_params(self.n, n_layers))
            theta, history = adam(cvar, theta0, finite_difference_gradient, lr=0.1, iterations=iterations)
            if best is None or cvar(theta) < best[1]:
                best = (theta, cvar(theta), history)
        probabilities = hardware_efficient_ansatz(best[0], self.n, n_layers).probabilities()
        return self._report(probabilities, {'method': f'CVaR-VQE alpha={alpha}, {n_layers} layers', 'cvar': best[1],
                                            'theta': best[0], 'history': best[2]})

    def solve_gas(self, seed=0):
        """Grover Adaptive Search on the penalty QUBO"""
        r = grover_adaptive_search(self.Q, self.offset, seed=seed)
        out = self.evaluate(r['bitstring'])
        out.update({'method': 'Grover Adaptive Search', 'oracle_calls': r['oracle_calls']})
        return out

    def efficient_frontier(self, risk_factors, method='exact', **kwargs):
        """(risk, return) of the optimal portfolio for several risk factors q
        Updated on Wednesday Dec 09, 2026: the penalty given to the optimizer was dropped (the default one was used)"""
        points = []
        for q in risk_factors:
            solver = PortfolioOptimizer(self.mu, self.sigma, q, self.budget, self.penalty)
            result = getattr(solver, 'solve_' + method)(**kwargs)
            points.append((q, result['risk'], result['expected_return'], result['selection']))
        return points
