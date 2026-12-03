# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

QUBO (Quadratic Unconstrained Binary Optimization):  minimize  C(x) = x^T Q x + offset,  x in {0,1}^n
    - problem builders: Max-Cut, number partitioning
    - mapping to an Ising Hamiltonian (x_i = (1 - Z_i)/2)
    - Grover Adaptive Search (GAS): Grover search for states with C(x) < threshold, threshold decreases
    - Quantum annealing (Trotterized adiabatic evolution from -sum X_i to C)

References: A. Lucas, Front. Phys. 2, 5 (2014);
            C. Durr and P. Hoyer, arXiv:quant-ph/9607014 (1996); A. Gilliam, S. Woerner, C. Gonciulea, Quantum 5, 428 (2021);
            E. Farhi et al., arXiv:quant-ph/0001106 (2000); T. Kadowaki and H. Nishimori, Phys. Rev. E 58, 5355 (1998)
"""
import numpy as np
from Qsun.Qwave import basis_bits, basis_states
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import H, RX, Diagonal
from Qsun.Qalgorithms.Qgrover import phase_oracle, diffusion
from Qsun.Qoptimization.Qhamiltonian import ising_hamiltonian

def qubo_cost(Q, x, offset=0.0):
    """C(x) for one bitstring x (string '0101' or array of 0/1)"""
    if isinstance(x, str):
        x = [int(b) for b in x]
    x = np.asarray(x, dtype=float)
    return float(x @ np.asarray(Q) @ x + offset)

def qubo_diagonal(Q, offset=0.0):
    """C(x) for all 2**n bitstrings (vectorized), index x = binary number with qubit 0 as most significant bit"""
    Q = np.asarray(Q, dtype=float)
    bits = basis_bits(len(Q)).astype(float)
    return np.einsum('ki,ij,kj->k', bits, Q, bits) + offset

def brute_force(Q, offset=0.0):
    """exact minimum by enumeration (classical reference): (best bitstrings, minimum cost)"""
    cost = qubo_diagonal(Q, offset)
    best = np.nonzero(np.isclose(cost, cost.min()))[0]
    return basis_states(len(Q), best), float(cost.min())

def qubo_to_ising(Q, offset=0.0):
    """x_i = (1 - z_i)/2  ->  C = sum h_i z_i + sum_{i<j} J_ij z_i z_j + constant, returned as a Hamiltonian"""
    Q = np.asarray(Q, dtype=float)
    S = (Q + Q.T)/2
    n = len(S)
    J = np.zeros((n, n))
    for i in range(n):
        for j in range(i+1, n):
            J[i, j] = S[i, j]/2
    h = -np.sum(S, axis=1)/2
    constant = offset + np.sum(S)/4 + np.trace(S)/4
    return ising_hamiltonian(h, J, constant)

def maxcut_qubo(qubit_num, edges):
    """Max-Cut on a graph: edges = [(i, j), ...] or [(i, j, weight), ...]
    minimize -cut(x) = sum_{(i,j)} w_ij (2 x_i x_j - x_i - x_j)"""
    Q = np.zeros((qubit_num, qubit_num))
    for e in edges:
        i, j = e[0], e[1]
        w = e[2] if len(e) > 2 else 1.0
        Q[i, j] += w
        Q[j, i] += w
        Q[i, i] -= w
        Q[j, j] -= w
    return Q

def cut_value(edges, x):
    """number (or total weight) of cut edges for bitstring x"""
    if isinstance(x, str):
        x = [int(b) for b in x]
    return float(sum((e[2] if len(e) > 2 else 1.0) for e in edges if x[e[0]] != x[e[1]]))

def number_partitioning_qubo(numbers):
    """split numbers into two sets with equal sums: minimize (sum_i a_i (2 x_i - 1))^2 = x^T Q x + offset"""
    a = np.asarray(numbers, dtype=float)
    total = np.sum(a)
    Q = 4*np.outer(a, a)
    Q[np.diag_indices_from(Q)] -= 4*total*a
    return Q, float(total**2)

def grover_adaptive_search(Q, offset=0.0, max_iterations=None, patience=None, lam=6/5, seed=None):
    """Grover Adaptive Search for min C(x)
    patience: stop after this many iterations without improvement
              (default: enough failures for the number of rotations to reach sqrt(2**n))
    max_iterations: optional cap on the number of rounds (default None: stop by patience only;
                    every improvement restarts the rotation schedule, so large n needs many rounds)
    return dict: bitstring, cost, history of thresholds, number of oracle calls"""
    rng = np.random.default_rng(seed)
    n = len(Q)
    if patience is None:
        patience = int(np.ceil(np.log(np.sqrt(2**n))/np.log(lam))) + 5
    cost = qubo_diagonal(Q, offset)
    x = int(rng.integers(2**n))
    threshold = cost[x]
    history = [float(threshold)]
    m, calls, fails = 1.0, 0, 0
    it = 0
    while max_iterations is None or it < max_iterations:
        it += 1
        marked = np.nonzero(cost < threshold)[0]
        rotations = int(rng.integers(0, int(np.ceil(m)))) if m > 1 else 0
        circuit = Qubit(n)
        for q in range(n):
            H(circuit, q)
        for r in range(rotations):
            if len(marked):
                phase_oracle(circuit, marked)
            diffusion(circuit)
        calls += rotations
        probs = circuit.probabilities()
        y = int(rng.choice(2**n, p=probs/probs.sum()))
        if cost[y] < threshold:
            x, threshold, m, fails = y, cost[y], 1.0, 0
        else:
            m = min(lam*m, np.sqrt(2**n))
            fails += 1
        history.append(float(threshold))
        if fails >= patience:
            break
    return {'bitstring': basis_states(n, [x])[0], 'cost': float(threshold), 'history': history, 'oracle_calls': calls}

def quantum_annealing(Q, offset=0.0, total_time=10.0, steps=100):
    """Trotterized adiabatic evolution H(s) = -(1-s) sum X_i + s C,  s = t/T from 0 to 1
    starts in the ground state |+>^n of -sum X_i; C is rescaled to [-1, 1] for a problem-independent time scale
    return (wavefunction, most probable bitstring, probability of an optimal bitstring)"""
    n = len(Q)
    cost = qubo_diagonal(Q, offset)
    scaled = (cost - cost.mean())/max(np.max(np.abs(cost - cost.mean())), 1e-12)
    dt = total_time/steps
    circuit = Qubit(n)
    for q in range(n):
        H(circuit, q)
    for k in range(steps):
        s = (k + 0.5)/steps
        Diagonal(circuit, np.exp(-1j*s*dt*scaled))
        for q in range(n):
            RX(circuit, q, -2*(1 - s)*dt)          # exp(+i(1-s)dt X) = RX(-2(1-s)dt)
    probs = circuit.probabilities()
    optimal = np.isclose(cost, cost.min())
    best = basis_states(n, [int(np.argmax(probs))])[0]
    return circuit, best, float(np.sum(probs[optimal]))
