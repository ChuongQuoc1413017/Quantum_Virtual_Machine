# -*- coding: utf-8 -*-
"""
Created on Friday Dec 04, 2026

Regression tests of the bugs fixed on Friday Dec 04, 2026
"""
import numpy as np
import pytest
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import H, X, T, RY, CNOT, CCNOT, OR, SWAP
from Qsun.Qmeas import pauli_string_expectation
from Qsun import Qdata, Qencodes

def test_or_gate_is_logged_drawn_counted_and_replayed():
    from Qsun.Qnoise import density_matrix
    from Qsun.Qanalysis import circuit_resources
    circuit = Qubit(3)
    H(circuit, 0)
    RY(circuit, 1, 0.9)
    OR(circuit, 0, 1, 2)
    assert circuit.visual[-1] == [0, 1, 2, 'OR']
    assert 'OR' in circuit.circuit_text() and 'OR' in circuit.circuit_text(style='ascii')
    resources = circuit_resources(circuit)
    assert resources['gates'] == 3 and resources['gate_counts']['OR'] == 1
    assert not resources['is_clifford'] and resources['t_count_exact_part'] == 7
    psi = np.asarray(circuit.amplitude)
    assert np.allclose(density_matrix(circuit).rho, np.outer(psi, psi.conj()))

def test_or_gate_gets_noise():
    from Qsun.Qnoise import NoiseModel, bit_flip, density_matrix
    model = NoiseModel(seed=0).add_all_qubit_error(bit_flip(1.0), ['OR'])
    circuit = Qubit(3, noise=model)
    OR(circuit, 0, 1, 2)                                        # |000> unchanged, then X on the 3 qubits
    assert abs(circuit.probabilities()[7] - 1) < 1e-12
    assert abs(density_matrix(circuit, model).probabilities()[7] - 1) < 1e-12

def test_depth_only_counts_qubits_a_gate_acts_on():
    from Qsun.Qanalysis import circuit_resources
    circuit = Qubit(4)
    CNOT(circuit, 0, 3)                                         # crosses wires 1 and 2 in a drawing only
    X(circuit, 1)
    CNOT(circuit, 1, 2)
    resources = circuit_resources(circuit)
    assert resources['depth'] == 2 and resources['two_qubit_depth'] == 1
    assert circuit.circuit_text(measure=False).splitlines()[0].count('●') == 1   # the drawing still works

def test_grover_with_repeated_marked_items():
    from Qsun.Qalgorithms import grover, grover_search
    states, counts, success = grover_search(4, [3, '0011', 3], 200)
    assert 0.9 < success <= 1 + 1e-12
    assert np.allclose(grover(4, [3, 3]).amplitude, grover(4, [3]).amplitude)

def test_entanglement_entropy_accepts_a_tuple_of_qubits():
    circuit = Qubit(3)
    H(circuit, 0)
    CNOT(circuit, 0, 2)
    entropy = Qdata.EntanglementEntropy(circuit)
    assert abs(entropy.entanglement_entropy((0, 1)) - 1) < 1e-9          # qubits 0, 1 | qubit 2
    assert abs(entropy.entanglement_entropy([0, 2])) < 1e-9
    assert abs(entropy.entanglement_entropy(([0], [1, 2])) - 1) < 1e-9
    assert abs(entropy.entanglement_entropy((range(1), range(1, 3))) - 1) < 1e-9

def test_amplitude_encode():
    assert np.allclose(Qencodes.amplitude_encode([3, 4]).amplitude, [0.6, 0.8])
    state = Qencodes.amplitude_encode(np.array([1j, 1, 1, 1, 0]))
    assert state.qubit_num == 3 and abs(np.linalg.norm(state.amplitude) - 1) < 1e-12
    with pytest.raises(ValueError):
        Qencodes.amplitude_encode(np.zeros(4))

def test_encodings_on_one_qubit():
    for name in ['YZ_CX_encode', 'HighDim_encode', 'HZY_CZ_encode', 'Chebyshev_encode', 'ParamZFeatureMap_encode',
                 'SeparableRXEncoding_encode', 'HardwareEfficientEmbeddingRx_encode', 'ZFeatureMap_encode',
                 'ZZFeatureMap_encode']:
        for sample in ([0.3], [0.3, 0.7], [0.3, 0.7, 1.1]):
            state = getattr(Qencodes, name)(sample)
            assert abs(np.linalg.norm(state.amplitude) - 1) < 1e-9, name
    with pytest.raises(ValueError):
        Qencodes.entangle(Qubit(2), 'ring')

def test_cvar_estimate_is_not_below_var():
    from Qsun.Qfinance.Qrisk import RiskAnalysis, portfolio_loss_distribution
    mu, sigma = [0.1137, 0.077], [[0.0451, -0.008], [-0.008, 0.0694]]
    for n_qubits, alpha in [(4, 0.95), (5, 0.99)]:              # the old estimate was below VaR for both
        risk = RiskAnalysis(*portfolio_loss_distribution([0.5, 0.5], mu, sigma, n_qubits=n_qubits))
        result = risk.cvar_quantum(alpha, n_count=7)
        assert result['var'] <= result['cvar'] <= risk.values.max()
        assert abs(result['cvar'] - result['exact']) < 0.1*abs(result['exact'])

def test_qaoa_constant_cost():
    from Qsun.Qoptimization import QAOA
    assert QAOA(np.ones(4), p=1, iterations=3, seed=0).run().approximation_ratio_ == 1.0

def test_kraus_trajectories_match_the_density_matrix():
    """the Kraus operator is sampled from the reduced density matrix of the channel's qubits"""
    from Qsun.Qnoise import (NoiseModel, amplitude_damping, phase_damping, thermal_relaxation, depolarizing,
                             unitary_error, compose, density_matrix, run_trajectories, apply_channel)
    def gates(c):
        H(c, 0); CNOT(c, 0, 1); RY(c, 2, 0.7); CCNOT(c, 0, 1, 2); SWAP(c, 0, 2); T(c, 1); OR(c, 2, 0, 1)
    model = NoiseModel(seed=0)
    model.add_all_qubit_error(amplitude_damping(0.1), ['single'])
    model.add_all_qubit_error(compose(depolarizing(0.05, 2), unitary_error(np.eye(4))), ['two'])     # 2-qubit Kraus
    model.add_qubit_error(phase_damping(0.2), ['all'], [2])
    model.add_all_qubit_error(thermal_relaxation(50, 70, 1), ['CCX', 'OR'])
    ideal = Qubit(3)
    gates(ideal)
    exact = density_matrix(ideal, model)
    assert abs(np.trace(exact.rho) - 1) < 1e-9
    result = run_trajectories(gates, 3, model, 4000, lambda c: pauli_string_expectation(c, 'ZZI'), density=True)
    assert np.abs(result['density'] - exact.rho).max() < 0.03
    assert abs(result['mean'] - exact.expectation('ZZI')) < 5*result['stderr'] + 1e-3
    # a jump keeps the state normalized and decays |1> to |0> with probability gamma
    decays = 0
    rng = np.random.default_rng(5)
    for trial in range(2000):
        circuit = Qubit(2)
        X(circuit, 1)
        decays += apply_channel(circuit, amplitude_damping(0.3), [1], rng)
        assert abs(np.linalg.norm(circuit.amplitude) - 1) < 1e-12
    assert abs(decays/2000 - 0.3) < 0.04
