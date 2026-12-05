# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

Tests of iterative amplitude estimation and of the state-preparation circuits of Qsun.Qfinance
"""
import numpy as np
import pytest
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import H
from Qsun.Qalgorithms.Qmonte_carlo import monte_carlo_state
from Qsun.Qfinance import (iterative_amplitude_estimation, quantum_expectation, estimate_objective, lognormal_distribution,
                           uniformly_controlled_ry, distribution_circuit, load_distribution, payoff_rotation,
                           comparator, european_call_circuit, objective_probability, good_states)
from Qsun.Qfinance.Qiterative_estimation import _incomplete_beta, _beta_ppf
from Qsun.Qfinance.Qoption_pricing import EuropeanOption

def test_incomplete_beta():
    assert abs(_incomplete_beta(0.4, 2, 3) - 0.5248) < 1e-12
    assert abs(_beta_ppf(0.3, 1, 1) - 0.3) < 1e-12

def test_iae_coverage_and_precision():
    rng = np.random.default_rng(0)
    misses = 0
    for trial in range(60):
        state = monte_carlo_state(rng.random(8), rng.random(8))
        r = iterative_amplitude_estimation(state, np.arange(1, 16, 2), epsilon=0.005, alpha=0.05, seed=trial)
        low, high = r['confidence_interval']
        assert high - low <= 0.01 + 1e-12
        misses += not low <= r['exact'] <= high
    assert misses <= 6                                     # alpha = 5 %

@pytest.mark.parametrize('a', [0.0, 1e-4, 0.5, 1.0])
def test_iae_edge_amplitudes(a):
    r = iterative_amplitude_estimation([np.sqrt(1 - a), np.sqrt(a)], [1], epsilon=0.01, seed=1, confidence='chernoff')
    assert abs(r['estimate'] - a) <= 0.01 + 1e-12

def test_quantum_expectation_iae():
    prices, probs = lognormal_distribution(4, 100, 0.05, 0.2, 1)
    r = quantum_expectation(probs, prices, method='iae', epsilon=0.002, seed=3)
    low, high = r['confidence_interval']
    assert low - 1e-9 <= r['exact'] <= high + 1e-9 and r['shots'] > 0

def test_uniformly_controlled_ry():
    rng = np.random.default_rng(1)
    for k in range(4):
        angles = rng.uniform(-3, 3, 2**k)
        circuit = Qubit(k + 1)
        for q in range(k):
            H(circuit, q)
        before = circuit.amplitude.copy()
        uniformly_controlled_ry(circuit, range(k), k, angles)
        M = np.zeros((2**(k + 1),)*2)
        for j, t in enumerate(angles):
            M[2*j:2*j + 2, 2*j:2*j + 2] = [[np.cos(t/2), -np.sin(t/2)], [np.sin(t/2), np.cos(t/2)]]
        assert np.allclose(circuit.amplitude, M @ before)

def test_distribution_loading_and_payoff():
    rng = np.random.default_rng(2)
    p = rng.random(16)
    p[3] = 0                                               # zero probabilities are allowed
    circuit = distribution_circuit(p)
    assert np.allclose(circuit.amplitude, np.sqrt(p/p.sum()))
    assert len(circuit.visual) == 15 + 14                  # 2^n - 1 RY and 2^n - 2 CNOT
    f = rng.random(16)
    circuit = Qubit(5)
    load_distribution(circuit, range(4), p)
    payoff_rotation(circuit, range(4), 4, f)
    assert abs(objective_probability(circuit, 4) - p @ f/p.sum()) < 1e-12

def test_comparator_and_good_states():
    circuit = Qubit(4)
    for q in range(3):
        H(circuit, q)
    comparator(circuit, range(3), 3, 5)
    probs = np.abs(circuit.amplitude)**2
    assert np.allclose(probs.reshape(8, 2)[:, 1], np.where(np.arange(8) >= 5, 1/8, 0))
    assert list(good_states(3, 2)) == [1, 3, 5, 7] and list(good_states(3, 0)) == [4, 5, 6, 7]

def test_european_call_circuit():
    prices, probs = lognormal_distribution(5, 100, 0.05, 0.2, 1)
    exact = probs @ np.maximum(prices - 105, 0)
    errors = []
    for c in (0.2, 0.1, 0.05):
        circuit, decode = european_call_circuit(prices, probs, 105, c)
        errors.append(abs(decode(objective_probability(circuit, circuit.qubit_num - 1)) - exact))
    assert errors[0] > errors[1] > errors[2] and errors[2] < 0.02     # bias O(c^2)
    result = estimate_objective(circuit, circuit.qubit_num - 1, epsilon=0.002, seed=0)
    assert result['confidence_interval'][0] <= result['exact'] <= result['confidence_interval'][1]

def test_option_prices_with_iae():
    option = EuropeanOption(100, 105, 0.05, 0.2, 1, n_qubits=5)
    r = option.quantum_price(method='iae', epsilon=0.002, seed=1)
    assert r['confidence_interval'][0] <= option.exact_price() <= r['confidence_interval'][1]
    assert r['qubits'] == 6
    r = option.quantum_price_circuit(c=0.1, epsilon=0.0005, seed=2)
    assert abs(r['circuit_value'] - option.exact_price()) < 0.05 and r['gates'] > 0
