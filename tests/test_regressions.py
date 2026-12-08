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

def test_bivariate_lognormal_has_exact_marginals():
    from Qsun.Qfinance import bivariate_lognormal, lognormal_distribution
    _, p1 = lognormal_distribution(3, 100, 0.05, 0.2, 1)
    _, p2 = lognormal_distribution(3, 90, 0.05, 0.3, 1)
    for rho in (0.0, 0.9, -0.7, 1.0, -1.0):
        g1, g2, P = bivariate_lognormal(3, (100, 90), 0.05, (0.2, 0.3), 1, rho)
        assert not np.isnan(P).any() and abs(P.sum() - 1) < 1e-12
        assert np.abs(P.sum(axis=1) - p1).max() < 1e-6 and np.abs(P.sum(axis=0) - p2).max() < 1e-6

def test_qpca_keeps_close_components():
    from Qsun.Qml import QPCA
    for seed in (7, 10, 11, 21, 27):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(40, 4))*rng.uniform(0.5, 2, 4)
        lam, V = np.linalg.eigh(np.cov(X.T))
        lam, V = lam[::-1]/lam.sum(), V[:, ::-1]
        model = QPCA(n_components=3, n_count=8).fit(X)
        assert len(model.eigenvalues_) == 3
        assert np.abs(model.eigenvalues_ - lam[:3]).max() < 0.03
        assert min(abs(model.components_[k] @ V[:, k]) for k in range(3)) > 0.95

def test_qnn_uses_every_feature_and_refits():
    from Qsun.Qml import QNN
    X = np.random.default_rng(0).uniform(0, 3, (8, 3))
    y = (X[:, 2] > 1.5).astype(int)
    model = QNN(n_qubits=2, epochs=1, seed=0).fit(X, y)
    X2 = X.copy()
    X2[:, 2] = 0
    assert not np.allclose(model.decision_function(X), model.decision_function(X2))
    model = QNN(epochs=1, seed=0).fit(X[:, :2], y)
    assert model.fit(X, y).n_qubits == 3

def test_grover_iterations_maximize_success():
    from Qsun.Qalgorithms import optimal_iterations, grover
    from Qsun.Qanalysis import query_complexity
    assert optimal_iterations(4, 9) == 0 and query_complexity('grover', N=16, marked=9)['quantum'] == 0
    assert abs(grover(4, list(range(9))).probabilities()[:9].sum() - 0.5625) < 1e-9
    assert optimal_iterations(10, 1) == 25

def test_connected_correlator_u4():
    circuit = Qubit(4)
    for q in range(4):
        RY(circuit, q, 0.7)
    assert abs(Qdata.ConnectedCorrelator(circuit).u4(0, 1, 2, 3)) < 1e-12

def test_hadamard_test_gives_the_overlap():
    from Qsun.Qwave import Wavefunction
    from Qsun.Qkernels import hadamard_test
    rng = np.random.default_rng(1)
    a, b = (rng.normal(size=4) + 1j*rng.normal(size=4) for _ in range(2))
    a, b = a/np.linalg.norm(a), b/np.linalg.norm(b)
    overlap = np.vdot(a, b)
    assert abs(hadamard_test(Wavefunction(None, a.copy()), Wavefunction(None, b.copy())) - overlap.real) < 1e-12
    assert abs(hadamard_test(Wavefunction(None, a.copy()), Wavefunction(None, b.copy()), imaginary=True)
               - overlap.imag) < 1e-12

"""
Updated on Wednesday Dec 09, 2026: regression tests of the bugs fixed on Wednesday Dec 09, 2026
"""
def test_prepare_features_applies_a_given_map_to_test_data():
    from Qsun.Qdata.Quantum import prepare_features, encode_dataset
    rng = np.random.default_rng(0)
    train = rng.normal(size=(50, 4))*[1, 2, 3, 4] + 5
    test = rng.normal(size=(10, 4))
    features, transform = prepare_features(train, 2)
    mean, std, axes = transform
    expected = ((test - mean)/std) @ axes
    assert np.allclose(prepare_features(test, 2, transform)[0], expected)          # the map returned by fit
    assert np.allclose(prepare_features(test, 2, mean, (std, axes))[0], expected)  # mean, (std, axes)
    assert np.allclose(prepare_features(train, 2, transform)[0], features)
    small, transform = prepare_features(train[:, :1], 3)                           # padding: no axes
    assert np.allclose(prepare_features(test[:, :1], 3, transform)[0],
                       np.hstack([(test[:, :1] - transform[0])/transform[1], np.zeros((10, 2))]))
    with pytest.raises(ValueError):
        prepare_features(test[:, :3], 2, prepare_features(train, 2)[1])            # wrong number of features
    assert encode_dataset(train, n_qubits=2).shape == (50, 4)

def test_quantum_walk_with_repeated_feasible_states_is_unitary():
    from Qsun.Qwave import Wavefunction
    from Qsun.Qoptimization import ctqw_complete, QWOA
    psi = np.array([0.1, 0.7, 0.2, 0.5 + 0.3j])
    psi = psi/np.linalg.norm(psi)
    a, b = Wavefunction(None, psi.copy()), Wavefunction(None, psi.copy())
    ctqw_complete(a, 0.7, [0, 0, 3])
    ctqw_complete(b, 0.7, [0, 3])
    assert np.allclose(a.amplitude, b.amplitude) and abs(np.linalg.norm(a.amplitude) - 1) < 1e-12
    walk = QWOA(np.array([3.0, 1.0, 2.0, 0.0]), p=1, feasible=['00', '00', '11'], iterations=1, n_restarts=1, seed=0)
    assert list(walk.feasible) == [0, 3]
    assert abs(walk.circuit([0.5, 0.7]).probabilities().sum() - 1) < 1e-12

def test_efficient_frontier_keeps_the_penalty():
    from Qsun.Qfinance.Qportfolio import PortfolioOptimizer, random_market
    mu, sigma = random_market(3, seed=1)
    optimizer = PortfolioOptimizer(mu, sigma, 0.5, 1, penalty=7.0)
    assert optimizer.penalty == 7.0
    seen = []
    original = PortfolioOptimizer.solve_exact
    def spy(self):
        seen.append(self.penalty)
        return original(self)
    PortfolioOptimizer.solve_exact = spy
    try:
        optimizer.efficient_frontier([0.1, 0.9])
    finally:
        PortfolioOptimizer.solve_exact = original
    assert seen == [7.0, 7.0]

def test_constant_qubo_gives_a_valid_hamiltonian():
    from Qsun.Qoptimization import qubo_to_ising, ising_hamiltonian, QAOA
    from Qsun.Qoptimization.Qhamiltonian import diagonal, hamiltonian_matrix, num_qubits
    for hamiltonian, constant in [(qubo_to_ising(np.zeros((2, 2))), 0.0), (qubo_to_ising(np.zeros((3, 3)), 1.5), 1.5),
                                  (ising_hamiltonian(np.zeros(2), np.zeros((2, 2))), 0.0)]:
        assert num_qubits(hamiltonian) == len(np.atleast_1d(diagonal(hamiltonian))).bit_length() - 1
        assert np.allclose(diagonal(hamiltonian), constant)
        assert np.allclose(hamiltonian_matrix(hamiltonian), constant*np.eye(2**num_qubits(hamiltonian)))
    assert QAOA(qubo_to_ising(np.zeros((2, 2))), iterations=1, n_restarts=1).qubit_num == 2

def test_zz_feature_map_rejects_unknown_entanglement():
    from Qsun.Qencodes import ZZFeatureMap_encode
    with pytest.raises(ValueError):
        ZZFeatureMap_encode([0.1, 0.2, 0.3], entanglement='Linear')
    assert len(ZZFeatureMap_encode([0.1, 0.2, 0.3]).visual) == 2*(6 + 2*3)
