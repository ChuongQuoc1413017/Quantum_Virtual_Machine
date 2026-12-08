# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Quantum Approximate Optimization Algorithm (QAOA) for diagonal costs C(x) (QUBO, Max-Cut, Ising)
    |gamma, beta> = prod_k exp(-i beta_k B) exp(-i gamma_k C) |+>^n,   B = sum X_i (transverse-field mixer)
    minimize <C> over (gamma, beta), then sample good bitstrings

The cost layer exp(-i gamma C) is applied as one diagonal phase (Qgates.Diagonal), which equals the
RZ / CNOT-RZ-CNOT gate decomposition; C is rescaled to [-1, 1] internally (gamma is in rescaled units).

Reference: E. Farhi, J. Goldstone, S. Gutmann, arXiv:1411.4028 (2014);
           L. Zhou et al., Phys. Rev. X 10, 021067 (2020) (linear-ramp initialization)
"""
import numpy as np
from Qsun.Qwave import basis_states
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import H, RX, Diagonal
from Qsun.Qoptimization.Qhamiltonian import diagonal
from Qsun.Qoptimization.Qoptimizers import finite_difference_gradient, adam

def cost_vector(cost):
    """cost given as a diagonal Hamiltonian [(c, 'ZZI'), ...] or as a vector of 2**n energies"""
    if isinstance(cost, list) and len(cost) and isinstance(cost[0], tuple):
        return diagonal(cost)
    cost = np.asarray(cost, dtype=float)
    if cost.ndim != 1:
        # Updated on Tuesday Dec 08, 2026: a QUBO matrix was silently read as a short cost vector
        raise ValueError("cost must be a vector of 2**n energies: for a QUBO matrix Q use Qqubo.qubo_diagonal(Q)")
    return cost

class QAOA:
    def __init__(self, cost, p=1, iterations=100, lr=0.05, n_restarts=3, seed=None):
        """
        Parameters:
        -----------
        cost : vector of C(x) for all 2**n bitstrings (e.g. Qqubo.qubo_diagonal(Q)) or a diagonal Hamiltonian
        p : int, number of QAOA layers
        iterations, lr : Adam optimizer settings
        n_restarts : the first start is a linear ramp, the others are random
        """
        self.cost = cost_vector(cost)
        if len(self.cost) < 2 or len(self.cost) & (len(self.cost) - 1):
            raise ValueError("cost must have 2**n entries (one per bitstring)")
        self.qubit_num = len(self.cost).bit_length() - 1
        self._rescale()
        self.p = p
        self.iterations = iterations
        self.lr = lr
        self.n_restarts = n_restarts
        self.rng = np.random.default_rng(seed)

    def _rescale(self):
        """cost rescaled to [-1, 1] over the valid (finite-cost) solutions, 0 for infeasible ones"""
        valid = np.isfinite(self.cost)
        if not valid.any():
            raise ValueError("cost has no finite entry")
        center = self.cost[valid].mean()
        spread = max(np.max(np.abs(self.cost[valid] - center)), 1e-12)
        self.scaled = np.where(valid, (np.where(valid, self.cost, center) - center)/spread, 0.0)

    def _initial_circuit(self):
        circuit = Qubit(self.qubit_num)
        for q in range(self.qubit_num):
            H(circuit, q)
        return circuit

    def _mix(self, circuit, beta):
        for q in range(self.qubit_num):
            RX(circuit, q, 2*beta)                 # exp(-i beta X)

    def circuit(self, params):
        """params = [gamma_1..gamma_p, beta_1..beta_p]"""
        circuit = self._initial_circuit()
        for k in range(self.p):
            Diagonal(circuit, np.exp(-1j*params[k]*self.scaled))
            self._mix(circuit, params[self.p + k])
        return circuit

    def expectation(self, params):
        """<C> (in the original units of the cost, over the valid solutions: infinite cost = infeasible)"""
        probs = self.circuit(params).probabilities()
        valid = np.isfinite(self.cost)
        return float(probs[valid] @ self.cost[valid])

    def _initial_params(self, restart):
        if restart == 0:
            # linear ramp (discretized annealing): gamma grows, beta decreases
            t = (np.arange(self.p) + 0.5)/self.p
            return np.concatenate([0.8*np.pi*t, 0.4*np.pi*(1 - t)])
        return np.concatenate([self.rng.uniform(0, np.pi, self.p), self.rng.uniform(0, np.pi/2, self.p)])

    def run(self):
        """optimize, return self (results in self.params_, self.expectation_, self.probabilities_, ...)"""
        best = None
        for restart in range(self.n_restarts):
            params, history = adam(self.expectation, self._initial_params(restart), finite_difference_gradient,
                                   lr=self.lr, iterations=self.iterations)
            value = self.expectation(params)
            if best is None or value < best[1]:
                best = (params, value, history)
        self.params_, self.expectation_, self.history_ = best
        self.probabilities_ = self.circuit(self.params_).probabilities()
        index = int(np.argmax(self.probabilities_))
        self.best_bitstring_ = basis_states(self.qubit_num, [index])[0]
        self.best_cost_ = float(self.cost[index])
        valid = np.isfinite(self.cost)
        best, worst = np.min(self.cost[valid]), np.max(self.cost[valid])
        optimal = valid & np.isclose(self.cost, best)
        self.success_probability_ = float(np.sum(self.probabilities_[optimal]))
        # approximation ratio for a minimization: 1 = optimum, 0 = worst bitstring
        self.approximation_ratio_ = float((worst - self.expectation_)/(worst - best)) if worst - best > 1e-12 else 1.0
        return self

    def sample(self, n_samples=1000):
        """measure the optimized circuit: (bitstrings, counts)"""
        inds = np.random.choice(len(self.probabilities_), n_samples, p=self.probabilities_/self.probabilities_.sum())
        inds, counts = np.unique(inds, return_counts=True)
        order = np.argsort(-counts)
        return basis_states(self.qubit_num, inds[order]), counts[order]
