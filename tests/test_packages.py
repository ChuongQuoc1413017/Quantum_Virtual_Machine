# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 08, 2026

Qalgorithms, Qoptimization, Qml, Qnoise, Qanalysis, Qfinance, kernels, encodings, data tools and visualization:
known answers and internal consistency
"""
import numpy as np
import pytest
from Qsun.Qcircuit import Qubit, Walk_Qubit
from Qsun import Qgates as G

"""
Qalgorithms
"""
def test_textbook_algorithms():
    from Qsun.Qalgorithms import (shor, deutsch_jozsa, bernstein_vazirani, estimate_phase, grover_search,
                                  monte_carlo_expectation, order_finding)
    assert sorted(shor(15, seed=1)) == [3, 5] and sorted(shor(21, seed=2)) == [3, 7]
    assert deutsch_jozsa(3, lambda x: 0)[0] == 'constant' and deutsch_jozsa(3, lambda x: x & 1)[0] == 'balanced'
    assert bernstein_vazirani('1011')[0] == '1011'
    assert estimate_phase(np.diag([1, np.exp(2j*np.pi*5/16)]), np.array([0, 1]), 4)[0] == pytest.approx(5/16)
    assert grover_search(5, [7], 200)[2] > 0.99
    estimate = monte_carlo_expectation(np.ones(8)/8, np.linspace(0, 1, 8), 7)[0]
    assert estimate == pytest.approx(0.5, abs=0.02)

def test_qft_inverse():
    from Qsun.Qalgorithms import QFT, IQFT
    w = Qubit(4); G.X(w, 1); G.H(w, 3)
    before = np.array(w.amplitude)
    QFT(w); IQFT(w)
    assert np.allclose(w.amplitude, before)

"""
Qoptimization
"""
def test_hamiltonians_and_vqe():
    from Qsun.Qoptimization import transverse_field_ising, heisenberg, ground_state, hamiltonian_matrix, expectation, VQE
    H = transverse_field_ising(3, 1.0, 1.0)
    E0, psi0 = ground_state(H)
    assert np.allclose(hamiltonian_matrix(H), hamiltonian_matrix(H).conj().T)
    vqe = VQE(H, n_layers=2, rotation='RYRZ', iterations=150, seed=0).run()
    assert E0 - 1e-9 <= vqe.energy_ <= E0 + 0.1
    assert expectation(vqe.state_, H) == pytest.approx(vqe.energy_)
    assert ground_state(heisenberg(2))[0] == pytest.approx(-3)

def test_qubo_qaoa_qwoa_gas_annealing():
    from Qsun.Qoptimization import (maxcut_qubo, qubo_diagonal, brute_force, cut_value, QAOA, QWOA,
                                    grover_adaptive_search, quantum_annealing, qubo_to_ising, diagonal)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    Q = maxcut_qubo(4, edges)
    bitstrings, minimum = brute_force(Q)
    assert cut_value(edges, bitstrings[0]) == 4 and minimum == -4
    cost = qubo_diagonal(Q)
    assert np.allclose(diagonal(qubo_to_ising(Q)), cost)
    qaoa = QAOA(cost, p=2, iterations=60, seed=0).run()
    assert qaoa.best_cost_ == pytest.approx(cost.min()) and qaoa.approximation_ratio_ > 0.7
    qwoa = QWOA(cost, p=2, iterations=60, seed=0).run()
    assert qwoa.best_cost_ == pytest.approx(cost.min())
    gas = grover_adaptive_search(Q, seed=0)
    assert gas['cost'] == pytest.approx(cost.min())
    _, bitstring, p_opt = quantum_annealing(Q, total_time=20, steps=200)
    assert cut_value(edges, bitstring) == 4 and p_opt > 0.5
    with pytest.raises(ValueError):
        QAOA(Q)                                   # a QUBO matrix instead of the cost vector

"""
Qml
"""
def _circle(n=40, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n, 2))
    y = np.where(np.sum(X**2, axis=1) < 0.5, 1, -1)
    return (X + 1)*np.pi/2, y

def test_kernels_and_qsvc():
    from Qsun.Qml import quantum_kernel_matrix, QSVC, QuantumKernelRidge, kernel_target_alignment
    X, y = _circle()
    K = quantum_kernel_matrix(X)
    assert np.allclose(K, K.T) and np.allclose(np.diag(K), 1) and np.min(np.linalg.eigvalsh(K)) > -1e-9
    assert -1 <= kernel_target_alignment(K, y) <= 1
    assert QSVC().fit(X, y).score(X, y) > 0.8
    target = K[:, :3] @ np.array([1.0, -0.5, 0.25])          # a function the kernel can represent exactly
    reg = QuantumKernelRidge(alpha=1e-8).fit(X, target)
    assert reg.score(X, target) > 0.999

def test_qnn_qpca_reservoir():
    from Qsun.Qml import QNN, QPCA, QuantumReservoir
    X, y = _circle(30)
    assert QNN(n_layers=2, epochs=15, seed=0).fit(X, y).score(X, y) > 0.6
    rng = np.random.default_rng(1)
    data = rng.normal(size=(200, 4)) @ np.diag([3, 1, 0.3, 0.1])
    pca = QPCA(n_components=1, n_count=8).fit(data)
    top = np.linalg.eigh(np.cov(data.T))[1][:, -1]
    assert abs(np.dot(pca.components_[0], top)) > 0.95
    s = (1 + np.sin(np.linspace(0, 12*np.pi, 300)))/2         # inputs are angles pi*u: keep u in [0, 1]
    res = QuantumReservoir(n_qubits=4, seed=0)
    res.fit(s[:-1], s[1:], sequence=True, washout=20)
    assert res.score(s[:-1], s[1:], sequence=True, washout=20) > 0.9

"""
Qnoise
"""
def test_channels_are_trace_preserving_and_simulators_agree():
    from Qsun.Qnoise import (depolarizing, amplitude_damping, phase_damping, thermal_relaxation, pauli_channel,
                             coherent_rotation, compose, NoiseModel, density_matrix, run_trajectories)
    from Qsun.Qmeas import pauli_string_expectation
    for ch in [depolarizing(0.1), depolarizing(0.1, 2), amplitude_damping(0.3), phase_damping(0.2),
               thermal_relaxation(50, 40, 5), pauli_channel(0.1, 0.05, 0.02), coherent_rotation('X', 0.2),
               compose(amplitude_damping(0.1), phase_damping(0.1))]:
        d = 2**ch.n_qubits
        assert np.allclose(sum(K.conj().T @ K for K in ch.kraus), np.eye(d))
    model = NoiseModel(seed=0).add_all_qubit_error(depolarizing(0.05), ['all']).add_all_qubit_error(amplitude_damping(0.05), ['CX'])
    c = Qubit(2); G.H(c, 0); G.CNOT(c, 0, 1)
    exact = density_matrix(c, model).expectation('ZZ')
    traj = run_trajectories(lambda w: (G.H(w, 0), G.CNOT(w, 0, 1)), 2, model, 3000,
                            observable=lambda w: pauli_string_expectation(w, 'ZZ'))
    assert traj['mean'] == pytest.approx(exact, abs=4*traj['stderr'] + 1e-3)

def test_readout_and_mitigation():
    from Qsun.Qnoise import NoiseModel, depolarizing, apply_readout_error, mitigate_readout, zero_noise_extrapolation, density_matrix
    model = NoiseModel().add_readout_error(0.05, 0.1)
    p = np.array([0.5, 0, 0, 0.5])
    noisy = apply_readout_error(p, model)
    assert noisy.sum() == pytest.approx(1) and not np.allclose(noisy, p)
    assert np.allclose(mitigate_readout(noisy, model), p, atol=1e-9)
    c = Qubit(2); G.H(c, 0); G.CNOT(c, 0, 1)
    model = NoiseModel().add_all_qubit_error(depolarizing(0.02), ['all'])
    out = zero_noise_extrapolation(lambda m: density_matrix(c, m).expectation('ZZ'), model, scales=(1, 2, 3))
    assert abs(out['mitigated'] - 1) < abs(out['unmitigated'] - 1)

"""
Qanalysis
"""
def test_analysis_tools():
    from Qsun.Qanalysis import (entanglement_entropy, negativity, meyer_wallach, concurrence, schmidt_rank,
                                stabilizer_renyi_entropy, is_stabilizer_state, l1_coherence, circuit_resources,
                                simulation_cost, query_complexity, fit_scaling)
    bell = Qubit(2); G.H(bell, 0); G.CNOT(bell, 0, 1)
    assert entanglement_entropy(bell, [0]) == pytest.approx(1)
    assert negativity(bell, [0]) == pytest.approx(0.5) and concurrence(bell) == pytest.approx(1)
    assert meyer_wallach(bell) == pytest.approx(1) and schmidt_rank(bell, [0]) == 2
    assert is_stabilizer_state(bell) and stabilizer_renyi_entropy(bell) == pytest.approx(0, abs=1e-9)
    t = Qubit(1); G.H(t, 0); G.T(t, 0)
    assert not is_stabilizer_state(t) and stabilizer_renyi_entropy(t) > 0
    assert l1_coherence(t) == pytest.approx(1)
    r = circuit_resources(bell)
    assert isinstance(r, dict)
    assert isinstance(simulation_cost(bell), dict)
    assert isinstance(query_complexity('grover', n=10), dict)
    fit = fit_scaling([4, 8, 16, 32], [16, 64, 256, 1024])
    assert isinstance(fit, dict)

"""
Qfinance
"""
def test_finance():
    from Qsun.Qfinance.Qoption_pricing import EuropeanOption, BasketOption, black_scholes
    from Qsun.Qfinance.Qportfolio import PortfolioOptimizer, random_market
    from Qsun.Qfinance.Qrisk import RiskAnalysis, portfolio_loss_distribution
    from Qsun.Qfinance.Qcredit_risk import CreditRiskAnalysis
    option = EuropeanOption(100, 105, 0.05, 0.25, 0.5, 'call', n_qubits=6, n_std=4)
    assert option.exact_price() == pytest.approx(black_scholes(100, 105, 0.05, 0.25, 0.5), rel=0.05)
    q = option.quantum_price(n_count=8)
    assert abs(q['price'] - q['exact_discrete']) <= q['error_bound'] + 1e-9
    basket = BasketOption((100, 90), 190, 0.05, (0.2, 0.3), 1.0, correlation=0.3, n_qubits=2)
    assert basket.quantum_price(7)['price'] == pytest.approx(basket.exact_price(), rel=0.2)
    mu, sigma = random_market(4, seed=0)
    opt = PortfolioOptimizer(mu, sigma, 0.5, 2)
    exact = opt.solve_exact()
    assert isinstance(exact, dict)
    values, probs = portfolio_loss_distribution([0.5, 0.5], [0.01, 0.02], np.diag([0.01, 0.02]), n_qubits=4)
    risk = RiskAnalysis(values, probs)
    assert risk.var(0.95) >= risk.expected_loss() and risk.cvar(0.95) >= risk.var(0.95)
    credit = CreditRiskAnalysis([0.1, 0.05], [0.1, 0.2], [1, 2], n_z=2)
    assert credit.expected_loss() == pytest.approx(0.1*1 + 0.05*2, rel=0.1)

"""
encodings, kernels, data tools, visualization, quantum walks
"""
def test_encodings_kernels_data_visual():
    from Qsun.Qencodes import amplitude_encode, qubit_encode, dense_encode
    from Qsun.Qkernels import state_product, swap_test, hadamard_test
    from Qsun.Qdata import PauliZExpectation, EntanglementEntropy
    x = np.array([0.3, 0.4, 0.5, 0.7])
    a = amplitude_encode(x)
    assert np.allclose(np.abs(np.asarray(a.amplitude))**2, x**2/np.sum(x**2))
    b, c = qubit_encode(x), qubit_encode(x[::-1])
    overlap = abs(np.vdot(b.amplitude, c.amplitude))**2
    assert state_product(b, c) == pytest.approx(np.sqrt(overlap))          # |<b|c>|
    assert swap_test(b, c) == pytest.approx(np.sqrt(overlap), abs=1e-6)    # sqrt(2 P(0) - 1) = |<b|c>|
    assert hadamard_test(b, c) == pytest.approx(np.vdot(b.amplitude, c.amplitude).real)   # Re<b|c>
    assert dense_encode(x).qubit_num >= 1
    bell = Qubit(2); G.H(bell, 0); G.CNOT(bell, 0, 1)
    assert PauliZExpectation(bell).two_body(0, 1) == pytest.approx(1)
    assert EntanglementEntropy(bell).entanglement_entropy([0]) == pytest.approx(1)
    text = bell.circuit_text(style='ascii')
    assert 'H' in text
    import matplotlib
    matplotlib.use('Agg')
    assert bell.draw() is not None

def test_quantum_walk():
    from Qsun.qcit_gate_walk import quantum_walk_hadamard
    w = Walk_Qubit(5, 1)
    quantum_walk_hadamard(w, 1, 5)
    assert np.sum(np.abs(w.amplitude)**2) == pytest.approx(1)
