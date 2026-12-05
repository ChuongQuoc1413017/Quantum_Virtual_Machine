# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

Iterative Quantum Amplitude Estimation (IQAE), without phase estimation
    A|0> = sqrt(1-a)|bad> + sqrt(a)|good>,  a = sin^2(theta), theta in [0, pi/2]
    after k Grover iterations Q = -A S_0 A^+ S_good:  P(good) = sin^2((2k+1) theta) = (1 - cos(K theta))/2, K = 4k + 2
    every round
        1. choose the largest K (K = 4k + 2, at least twice the previous one) such that K [theta_l, theta_u] stays in
           one half-plane [0, pi] or [pi, 2 pi] (mod 2 pi): then cos(K theta) determines K theta without ambiguity
        2. run Q^k A|0> N_shots times and count the good outcomes (rounds with the same k are pooled)
        3. confidence interval of P(good) (Chernoff-Hoeffding, or Clopper-Pearson), mapped back to theta
    until the interval on a is narrower than 2 epsilon. The total number of Grover calls is O(1/epsilon log(1/alpha))
    (no counting register, no controlled powers of Q, no QFT: only Q^k with a growing k, shallower circuits)
    vs O(1/epsilon^2) samples for classical Monte Carlo.

Here the Grover operator is applied to a Qsun wavefunction: S_good with a Diagonal gate and A S_0 A^+ = I - 2|psi><psi|
(the reflection about A|0>, whatever the circuit that prepares it) with a Unitary gate.

References: D. Grinko, J. Gacon, C. Zoufal, S. Woerner, npj Quantum Inf. 7, 52 (2021);
            Y. Suzuki et al., Quantum Inf. Process. 19, 75 (2020) (amplitude estimation without phase estimation)
"""
import math
import numpy as np
from Qsun.Qwave import Wavefunction
from Qsun.Qgates import Diagonal, Unitary
from Qsun.Qmeas import register_probabilities

def _incomplete_beta(x, a, b):
    """regularized incomplete beta function I_x(a, b) (continued fraction, Numerical Recipes 6.4)"""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    if x > (a + 1)/(a + b + 2):
        return 1 - _incomplete_beta(1 - x, b, a)
    tiny = 1e-300
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a*math.log(x) + b*math.log1p(-x))
    c, d = 1.0, 1 - (a + b)*x/(a + 1)
    d = 1/(d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 500):
        for aa in (m*(b - m)*x/((a + 2*m - 1)*(a + 2*m)), -(a + m)*(a + b + m)*x/((a + 2*m)*(a + 2*m + 1))):
            d = 1 + aa*d
            d = 1/(d if abs(d) > tiny else tiny)
            c = 1 + aa/c
            c = c if abs(c) > tiny else tiny
            h *= d*c
        if abs(d*c - 1) < 1e-15:
            break
    return front*h/a

def _beta_ppf(q, a, b):
    """quantile of the Beta(a, b) distribution (bisection on the CDF)"""
    low, high = 0.0, 1.0
    for _ in range(80):
        mid = (low + high)/2
        if _incomplete_beta(mid, a, b) < q:
            low = mid
        else:
            high = mid
    return (low + high)/2

def _confidence_interval(ones, shots, alpha, method):
    """confidence interval of a success probability from `ones` successes out of `shots`"""
    p = ones/shots
    if method == 'chernoff':
        half = math.sqrt(math.log(2/alpha)/(2*shots))
        return max(0.0, p - half), min(1.0, p + half)
    if method == 'beta':                                  # Clopper-Pearson
        low = 0.0 if ones == 0 else _beta_ppf(alpha/2, ones, shots - ones + 1)
        high = 1.0 if ones == shots else _beta_ppf(1 - alpha/2, ones + 1, shots - ones)
        return low, high
    raise ValueError("confidence must be 'chernoff' or 'beta'")

def _next_k(k, theta_l, theta_u, up, ratio=2):
    """largest K = 4k' + 2 >= ratio (4k + 2) keeping K [theta_l, theta_u] in one half-plane; (k', up')"""
    K_i = 4*k + 2
    K_max = int(math.floor(math.pi/(theta_u - theta_l)))
    K = K_max - (K_max - 2) % 4
    while K >= ratio*K_i:
        low = (K*theta_l) % (2*math.pi)
        high = (K*theta_u) % (2*math.pi)
        if low <= high:                                      # no wrap-around inside the interval
            if high <= math.pi:
                return (K - 2)//4, True
            if low >= math.pi:
                return (K - 2)//4, False
        K -= 4
    return k, up

class _GroverRunner:
    """applies Q^k A|0> on a Qsun wavefunction and returns P(good)"""
    def __init__(self, state, good):
        self.state = np.asarray(state, dtype=complex)
        self.state = self.state/np.linalg.norm(self.state)
        n = int(np.log2(len(self.state)))
        if 2**n != len(self.state):
            raise ValueError("the state must have 2^n amplitudes")
        self.n = n
        self.S_good = np.ones(len(self.state))
        self.S_good[np.asarray(good)] = -1
        self.reflection = np.eye(len(self.state)) - 2*np.outer(self.state, self.state.conj())   # A S_0 A^+
        self.good = np.asarray(good)
        self.cache = {0: self.state.copy()}

    def probability(self, k):
        start = max(j for j in self.cache if j <= k)
        circuit = Wavefunction(None, self.cache[start].copy())
        for _ in range(k - start):
            Diagonal(circuit, self.S_good)
            Unitary(circuit, range(self.n), -self.reflection)
        self.cache[k] = np.asarray(circuit.amplitude).copy()
        return float(np.sum(np.abs(self.cache[k][self.good])**2))

def iterative_amplitude_estimation(state, good, epsilon=0.01, alpha=0.05, shots=100, confidence='beta',
                                   seed=None, max_rounds=100):
    """estimate a = sum_{x in good} |state[x]|^2 to +-epsilon with confidence 1 - alpha (IQAE)
    state: amplitudes of A|0>, good: indices of the good basis states, shots: measurements per round
    confidence: 'beta' (Clopper-Pearson, fewer queries) or 'chernoff' (Chernoff-Hoeffding, as in the paper's proof)
    return dict: estimate, confidence_interval, oracle_calls (applications of Q, summed over all shots),
                 shots (all circuit runs), rounds (list of (k, shots, good counts)), max_depth (largest k), exact"""
    rng = np.random.default_rng(seed)
    runner = _GroverRunner(state, good)
    exact = runner.probability(0)
    T = max(int(math.ceil(math.log2(math.pi/(8*epsilon)))), 1)
    level = alpha/T                                       # union bound over at most T distinct k
    theta_l, theta_u = 0.0, math.pi/2
    k, up = 0, True
    rounds, ones_k, shots_k = [], 0, 0
    oracle_calls = total_shots = 0
    while math.sin(theta_u)**2 - math.sin(theta_l)**2 > 2*epsilon and len(rounds) < max_rounds:
        k_new, up = _next_k(k, theta_l, theta_u, up)
        if k_new != k:
            ones_k, shots_k = 0, 0
        k = k_new
        K = 4*k + 2
        p = runner.probability(k)
        ones = int(rng.binomial(shots, min(max(p, 0.0), 1.0)))
        ones_k += ones
        shots_k += shots
        oracle_calls += shots*k
        total_shots += shots
        rounds.append((k, shots, ones))
        p_low, p_high = _confidence_interval(ones_k, shots_k, level, confidence)
        # P(good) = (1 - cos(K theta))/2  ->  K theta (mod 2 pi) in [arccos(1 - 2 p_low), arccos(1 - 2 p_high)]
        angle_low = math.acos(1 - 2*p_low)
        angle_high = math.acos(1 - 2*p_high)
        if not up:
            angle_low, angle_high = 2*math.pi - angle_high, 2*math.pi - angle_low
        base = 2*math.pi*math.floor(K*theta_l/(2*math.pi))
        new_l = (base + angle_low)/K
        new_u = (base + angle_high)/K
        if new_l <= theta_u and new_u >= theta_l:          # intersect (it is empty only if an interval failed)
            theta_l, theta_u = max(theta_l, new_l), min(theta_u, new_u)
        else:
            theta_l, theta_u = new_l, new_u
    a_low, a_high = math.sin(theta_l)**2, math.sin(theta_u)**2
    return {'estimate': (a_low + a_high)/2, 'confidence_interval': (a_low, a_high), 'exact': exact,
            'oracle_calls': oracle_calls, 'shots': total_shots, 'rounds': rounds,
            'max_depth': max(r[0] for r in rounds) if rounds else 0}
