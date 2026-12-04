# -*- coding: utf-8 -*-
"""
Created on Friday Dec 04, 2026

Sub-packages: each algorithm against a known answer (small instances, a few seconds in total)
"""
import numpy as np
import pytest
from Qsun.Qcircuit import Qubit, Walk_Qubit
from Qsun.Qwave import Wavefunction
from Qsun.Qgates import H, X, T, RY, CNOT, CCNOT, SWAP
from Qsun.Qmeas import measure_all, pauli_string_expectation
from Qsun import Qkernels, qcit_gate_walk

def _ghz(n):
    circuit = Qubit(n)
    H(circuit, 0)
    for q in range(n - 1):
        CNOT(circuit, q, q + 1)
    return circuit

# ---------------------------------------------------------------- Qalgorithms
def test_qft_is_the_discrete_fourier_transform(backend):
    from Qsun.Qalgorithms import QFT, IQFT
    rng = np.random.default_rng(0)
    psi = rng.normal(size=32) + 1j*rng.normal(size=32)
    psi /= np.linalg.norm(psi)
    circuit = Wavefunction(None, psi.copy())
    QFT(circuit)
    assert np.allclose(circuit.amplitude, np.fft.ifft(psi)*np.sqrt(32))
    IQFT(circuit)
    assert np.allclose(circuit.amplitude, psi)
    QFT(circuit, [3, 0, 2], swap=False)
    IQFT(circuit, [3, 0, 2], swap=False)
    assert np.allclose(circuit.amplitude, psi)

def test_grover_and_oracles(backend):
    from Qsun.Qalgorithms import grover_search, deutsch_jozsa, bernstein_vazirani
    states, counts, success = grover_search(6, ['101010'], 100)
    assert success > 0.99 and states[np.argmax(counts)] == '101010'
    assert grover_search(4, [1, 6, 11, 12], 10)[2] > 0.99      # a quarter marked: one iteration, exact
    with pytest.raises(ValueError):
        grover_search(3, [], 10)
    assert deutsch_jozsa(4, lambda x: 1)[0] == 'constant'
    assert deutsch_jozsa(4, lambda x: x & 1)[0] == 'balanced'
    assert bernstein_vazirani('10110')[0] == '10110'

def test_phase_estimation_and_shor(backend):
    from Qsun.Qalgorithms import estimate_phase, shor, order_finding
    assert estimate_phase(np.diag([1, np.exp(1j*np.pi/4)]), [0, 1], 4)[0] == 0.125
    assert abs(estimate_phase(np.diag([1, np.exp(2j*np.pi*0.3)]), [0, 1], 7, n_samples=300)[0] - 0.3) < 0.01
    assert order_finding(7, 15, n_samples=20) == 4
    assert shor(15, seed=0) == (3, 5) and shor(21, seed=1) == (3, 7)
    assert shor(9) == (3, 3) and shor(22) == (2, 11)
    with pytest.raises(TypeError):
        shor(13)

def test_amplitude_estimation():
    from Qsun.Qalgorithms import amplitude_estimation, monte_carlo_expectation
    assert abs(amplitude_estimation(np.sqrt([0.75, 0.25]), [1], 7)[0] - 0.25) < 0.02
    assert abs(monte_carlo_expectation([0.25]*4, [0.1, 0.2, 0.3, 0.4], 7)[0] - 0.25) < 0.02
    assert monte_carlo_expectation([0.5, 0.5], [0, 0], 4)[0] == 0.0
    assert monte_carlo_expectation([0.5, 0.5], [1, 1], 4)[0] == 1.0

# ---------------------------------------------------------------- Qoptimization
def test_hamiltonians_and_vqe(backend):
    from Qsun.Qoptimization import (transverse_field_ising, heisenberg, ground_state, hamiltonian_matrix, expectation,
                                    VQE, parameter_shift_gradient, finite_difference_gradient)
    hamiltonian = transverse_field_ising(3, 1.0, 0.7)
    exact, state = ground_state(hamiltonian)
    assert abs(expectation(Wavefunction(None, state.copy()), hamiltonian) - exact) < 1e-9
    circuit = _ghz(3)
    RY(circuit, 1, 0.3)
    psi = np.asarray(circuit.amplitude)
    for h in (hamiltonian, heisenberg(3, periodic=True)):
        assert abs(expectation(circuit, h) - np.vdot(psi, hamiltonian_matrix(h) @ psi).real) < 1e-9
    vqe = VQE(hamiltonian, n_layers=2, iterations=120, seed=0)
    theta = np.linspace(0.1, 0.9, vqe.n_params)
    assert np.allclose(parameter_shift_gradient(vqe.energy, theta), finite_difference_gradient(vqe.energy, theta), atol=1e-6)
    assert abs(vqe.run().energy_ - exact) < 0.01

def test_qubo_and_optimizers(backend):
    from Qsun.Qoptimization import (maxcut_qubo, qubo_diagonal, qubo_to_ising, diagonal, brute_force, cut_value, qubo_cost,
                                    number_partitioning_qubo, QAOA, QWOA, grover_adaptive_search, quantum_annealing)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]
    Q = maxcut_qubo(4, edges)
    best, cost = brute_force(Q)
    assert set(best) == {'0101', '1010'} and cost == -4 and cut_value(edges, '0101') == 4 and qubo_cost(Q, '0101') == -4
    random = np.random.default_rng(0).normal(size=(4, 4))
    assert np.allclose(diagonal(qubo_to_ising(random, 1.5)), qubo_diagonal(random, 1.5))
    assert brute_force(*number_partitioning_qubo([3, 1, 1, 2, 2, 1]))[1] == 0
    qaoa = QAOA(qubo_diagonal(Q), p=2, iterations=60, seed=0).run()
    assert qaoa.best_bitstring_ in best and qaoa.approximation_ratio_ > 0.8
    assert qaoa.sample(100)[1].sum() == 100
    for graph in ('complete', 'hypercube', 'cycle'):
        assert QWOA(qubo_diagonal(Q), p=2, graph=graph, iterations=40, seed=0).run().success_probability_ > 0.25
    walk = QWOA(qubo_diagonal(Q), p=1, feasible=['0011', '0101', '0110'], iterations=30, seed=0).run()
    assert walk.best_bitstring_ == '0101'
    assert abs(walk.probabilities_[[3, 5, 6]].sum() - 1) < 1e-9          # the walk never leaves the feasible set
    assert grover_adaptive_search(Q, seed=0)['cost'] == -4
    assert quantum_annealing(Q, total_time=20, steps=200)[1] in best

# ---------------------------------------------------------------- Qml
def test_machine_learning():
    from Qsun.Qml import QSVC, QNN, QPCA, QuantumReservoir, QuantumKernelRidge, quantum_kernel_matrix
    rng = np.random.default_rng(0)
    X = rng.uniform(0, np.pi, (24, 2))
    y = (X[:, 0] > X[:, 1]).astype(int)
    K = quantum_kernel_matrix(X)
    assert np.allclose(K, K.T) and np.allclose(np.diag(K), 1) and np.linalg.eigvalsh(K).min() > -1e-9
    assert QSVC().fit(X, y).score(X, y) > 0.7
    assert QSVC(method='lssvm').fit(X, y).score(X, y) > 0.85
    assert QuantumKernelRidge().fit(X, np.sin(X[:, 0])).score(X, np.sin(X[:, 0])) > 0.8
    assert QNN(n_layers=2, epochs=15, seed=0).fit(X, y).score(X, y) > 0.75
    data = rng.normal(size=(60, 4)) @ np.diag([3, 1.5, 0.5, 0.1])
    pca = QPCA(2).fit(data)
    exact = np.linalg.eigvalsh(np.cov(data.T))[::-1]
    assert np.allclose(pca.explained_variance_ratio_, exact[:2]/exact.sum(), atol=0.01)
    s = rng.uniform(0, 1, 80)
    reservoir = QuantumReservoir(4, seed=0).fit(s, np.roll(s, 1), sequence=True, washout=10)
    assert reservoir.score(s, np.roll(s, 1), sequence=True, washout=10) > 0.5

def test_kernels_and_walk(backend):
    one = Qubit(1)
    X(one, 0)
    assert abs(Qkernels.swap_test(one, Qubit(1))) < 1e-6
    assert abs(Qkernels.swap_test(_ghz(2), _ghz(2)) - 1) < 1e-6
    assert abs(Qkernels.hadamard_test(_ghz(2), _ghz(2)) - 1) < 1e-9
    for dim in (1, 2):
        walk = Walk_Qubit(3, dim)
        qcit_gate_walk.quantum_walk_hadamard(walk, dim, 3)
        assert abs(walk.probabilities().sum() - 1) < 1e-9
        assert measure_all(walk, 50)[1].sum() == 50

# ---------------------------------------------------------------- Qnoise
def test_noise_channels_and_mitigation():
    from Qsun.Qnoise import (NoiseModel, depolarizing, amplitude_damping, pauli_channel, coherent_rotation, thermal_relaxation,
                             density_matrix, zero_noise_extrapolation, apply_readout_error, mitigate_readout, measure_noisy)
    ideal = Qubit(3)
    H(ideal, 0); CNOT(ideal, 0, 1); RY(ideal, 2, 0.7); CCNOT(ideal, 0, 1, 2); SWAP(ideal, 0, 2); T(ideal, 1)
    psi = np.asarray(ideal.amplitude)
    clean = density_matrix(ideal)
    assert np.allclose(clean.rho, np.outer(psi, psi.conj())) and abs(clean.purity() - 1) < 1e-9
    assert abs(clean.fidelity(ideal) - 1) < 1e-9 and abs(clean.expectation('ZZI') - pauli_string_expectation(ideal, 'ZZI')) < 1e-9
    model = NoiseModel(seed=0).add_all_qubit_error(depolarizing(0.02), ['all'])
    noisy = density_matrix(ideal, model)
    assert abs(np.trace(noisy.rho) - 1) < 1e-9 and noisy.purity() < 1 and noisy.entropy() > 0
    zne = zero_noise_extrapolation(lambda m: density_matrix(ideal, m).expectation('ZZI'), model)
    truth = pauli_string_expectation(ideal, 'ZZI')
    assert abs(zne['mitigated'] - truth) < 0.2*abs(zne['unmitigated'] - truth)
    readout = NoiseModel().add_readout_error(0.05, 0.1).add_readout_error(0.2, qubits=[1])
    measured = apply_readout_error(ideal.probabilities(), readout)
    assert abs(measured.sum() - 1) < 1e-12 and np.allclose(mitigate_readout(measured, readout), ideal.probabilities())
    assert measure_noisy(ideal, 100, readout, seed=0)[1].sum() == 100
    for channel in (amplitude_damping(0.2), pauli_channel(0.01, 0.02, 0.03), coherent_rotation('X', 0.1), depolarizing(0.1, 2),
                    thermal_relaxation(50, 100, 1)):
        total = sum(K.conj().T @ K for K in channel.kraus)
        assert np.allclose(total, np.eye(len(total)))
    assert abs(amplitude_damping(0.2).scaled(2).params['gamma'] - 0.4) < 1e-12

# ---------------------------------------------------------------- Qanalysis
def test_analysis():
    from Qsun.Qanalysis import (schmidt_rank, entanglement_entropy, negativity, meyer_wallach, concurrence, l1_coherence,
                                stabilizer_renyi_entropy, is_stabilizer_state, circuit_resources, simulation_cost,
                                query_complexity, fit_scaling)
    ghz = _ghz(3)
    assert schmidt_rank(ghz, [0]) == 2 and abs(entanglement_entropy(ghz, [0]) - 1) < 1e-9
    assert abs(negativity(ghz, [0]) - 0.5) < 1e-9 and abs(meyer_wallach(ghz) - 1) < 1e-9
    assert abs(concurrence(_ghz(2)) - 1) < 1e-9 and abs(concurrence(ghz, 0, 1)) < 1e-9
    assert abs(l1_coherence(ghz) - 1) < 1e-9
    assert is_stabilizer_state(ghz) and stabilizer_renyi_entropy(ghz) < 1e-9
    resources = circuit_resources(ghz)
    assert resources['is_clifford'] and resources['depth'] == 3 and resources['connectivity'] == [(0, 1), (1, 2)]
    assert simulation_cost(ghz)['cheapest_method'] == 'stabilizer'
    T(ghz, 0)
    assert not is_stabilizer_state(ghz) and circuit_resources(ghz)['t_count_estimate'] == 1
    assert query_complexity('grover', n=10)['quantum'] == 25
    assert fit_scaling([2, 3, 4, 5], [4, 8, 16, 32])['best'] == 'exponential'

# ---------------------------------------------------------------- Qfinance
def test_finance():
    from Qsun.Qfinance.Qoption_pricing import EuropeanOption, BasketOption, black_scholes
    from Qsun.Qfinance.Qportfolio import PortfolioOptimizer, random_market
    from Qsun.Qfinance.Qrisk import RiskAnalysis, portfolio_loss_distribution
    from Qsun.Qfinance.Qcredit_risk import CreditRiskAnalysis
    call, put = black_scholes(100, 105, 0.03, 0.2, 1.0), black_scholes(100, 105, 0.03, 0.2, 1.0, 'put')
    assert abs(call - put - (100 - 105*np.exp(-0.03))) < 1e-9                    # put-call parity
    option = EuropeanOption(100, 105, 0.03, 0.2, 1.0, n_qubits=5)
    assert abs(option.exact_price() - call) < 0.05*call
    price = option.quantum_price(7)
    assert abs(price['price'] - price['exact_discrete']) <= price['error_bound']
    basket = BasketOption((100, 90), 190, 0.03, (0.2, 0.3), 1.0, 0.5, n_qubits=2).quantum_price(7)
    assert abs(basket['price'] - basket['exact_discrete']) <= basket['error_bound']
    mu, sigma = random_market(4, 0)
    portfolio = PortfolioOptimizer(mu, sigma, 0.5, 2)
    exact = portfolio.solve_exact()
    assert exact['feasible'] and exact['optimal']
    assert portfolio.solve_qwoa(iterations=40)['selection'] == exact['selection']
    assert portfolio.solve_gas()['selection'] == exact['selection']
    risk = RiskAnalysis(*portfolio_loss_distribution([0.5, 0.5], mu[:2], sigma[:2, :2], n_qubits=4))
    assert risk.var_quantum(0.95, 7)['var'] == risk.var(0.95) and risk.cvar(0.95) >= risk.var(0.95)
    assert abs(risk.expected_loss_quantum(7)['estimate'] - risk.expected_loss()) < 0.01
    credit = CreditRiskAnalysis([0.1, 0.2], [0.2, 0.3], [1, 2], n_z=2)
    assert abs(credit.default_probability(0) - 0.1) < 0.02 and credit.var_quantum(0.95, 6)['var'] == credit.var(0.95)
