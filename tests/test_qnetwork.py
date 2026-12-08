# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 08, 2026

Qsun.Qnetwork: networks, pair states, protocols (against closed forms), routing, QEC, sampling, models
"""
import numpy as np
import pytest
from Qsun.Qnetwork import *
from Qsun.Qnetwork.Qqec import pauli_bits, bits_to_pauli
from Qsun.Qmeas import pauli_string_expectation
from Qsun.Qanalysis import entanglement_entropy

def test_network_construction_and_paths():
    net = QuantumNetwork('test')
    net.add_edge('A', 'B', fidelity=0.99, length=10).add_edge('B', 'C', fidelity=0.99, length=10)
    net.add_edge('A', 'C', fidelity=0.8, length=5)
    assert net.number_of_nodes() == 3 and net.number_of_edges() == 3
    assert net.shortest_path('A', 'C', 'hops') == ['A', 'C']
    assert net.shortest_path('A', 'C', 'length') == ['A', 'C']
    assert net.shortest_path('A', 'C', 'fidelity') == ['A', 'B', 'C']          # two good links beat one bad link
    assert net.success_probability('A', 'B') == pytest.approx(10**(-0.2))
    assert len(net.all_simple_paths('A', 'C')) == 2
    assert np.allclose(net.adjacency_matrix(), np.ones((3, 3)) - np.eye(3))
    with pytest.raises(ValueError):
        net.add_edge('A', 'A')
    net.remove_node('B')
    assert net.shortest_path('A', 'C', 'fidelity') == ['A', 'C']

@pytest.mark.parametrize('make', [lambda: chain_network(5), lambda: ring_network(6), lambda: star_network(4),
                                  lambda: grid_network(3, 4), lambda: random_network(15, 0.2, seed=1),
                                  lambda: waxman_network(20, seed=2)])
def test_topologies_are_connected(make):
    assert make().is_connected()

def test_networkx_round_trip():
    nx = pytest.importorskip('networkx')
    net = QuantumNetwork.from_networkx(nx.petersen_graph(), fidelity=0.95)
    assert net.number_of_nodes() == 10 and net.number_of_edges() == 15
    G = net.to_networkx()
    assert G.number_of_edges() == 15 and G.edges[0, 1]['fidelity'] == 0.95

def test_pair_states():
    for name in ['phi+', 'phi-', 'psi+', 'psi-']:
        rho = bell_state(name)
        assert concurrence(rho) == pytest.approx(1) and is_entangled(rho)
    assert pair_fidelity(werner_state(0.8)) == pytest.approx(0.8)
    assert not is_entangled(werner_state(0.5)) and is_entangled(werner_state(0.51))
    c = [0.7, 0.1, 0.15, 0.05]
    assert np.allclose(bell_coefficients(bell_diagonal_state(c)), c)

def test_teleportation():
    psi = np.array([0.6, 0.8j])
    for seed in range(4):
        circuit, (m0, m1) = teleportation_circuit(psi, seed=seed)
        bob = np.asarray(circuit.amplitude).reshape(2, 2, 2)[m0, m1]
        assert abs(np.vdot(psi, bob))**2 == pytest.approx(1)
    for F in [0.5, 0.8, 1.0]:
        mean = np.mean([teleport(s, werner_state(F))['fidelity'] for s in ([1, 0], [1, 1], [1, 1j])])
        assert mean == pytest.approx((2*F + 1)/3)
        assert average_teleportation_fidelity(werner_state(F)) == pytest.approx((2*F + 1)/3)

def test_teleportation_channel_is_pauli_channel_of_the_pair():
    pair = bell_diagonal_state([0.7, 0.1, 0.15, 0.05])
    ch = teleportation_channel(pair)
    assert teleport([1, 0], pair)['fidelity'] == pytest.approx(ch['p_i'] + ch['p_z'])
    assert teleport([1, 1], pair)['fidelity'] == pytest.approx(ch['p_i'] + ch['p_x'])
    assert teleport([1, 1j], pair)['fidelity'] == pytest.approx(ch['p_i'] + ch['p_y'])

def test_swapping_multiplies_werner_parameters():
    r = entanglement_swapping(werner_state(0.9), werner_state(0.8))
    assert r['fidelity'] == pytest.approx(werner_fidelity(werner_parameter(0.9)*werner_parameter(0.8)))
    assert sum(r['probabilities'].values()) == pytest.approx(1)
    assert entanglement_swapping(bell_state(), bell_state(), gate_fidelity=0.9)['fidelity'] == pytest.approx(werner_fidelity(0.9))
    assert entanglement_swapping(bell_state(), bell_state(), measurement_fidelity=0.9)['fidelity'] == pytest.approx(0.81)

@pytest.mark.parametrize('F', [0.6, 0.75, 0.9])
def test_purification_circuits_match_closed_forms(F):
    r = purify(werner_state(F), werner_state(F), 'bbpssw')
    f, p = purify_werner(F)
    assert r['fidelity'] == pytest.approx(f) and r['success_probability'] == pytest.approx(p)
    c1, c2 = [0.7, 0.1, 0.15, 0.05], [F, (1 - F)/2, (1 - F)/4, (1 - F)/4]
    r = purify(bell_diagonal_state(c1), bell_diagonal_state(c2), 'dejmps')
    new, p = purify_bell_diagonal(c1, c2)
    assert np.allclose(bell_coefficients(r['pair']), new) and r['success_probability'] == pytest.approx(p)
    Fs, cost = purification_rounds(F, 3)
    assert np.all(np.diff(Fs) > 0) and np.all(np.diff(cost) > 0)

def test_decoherence():
    assert pair_fidelity(decohere(bell_state(), 1.0, 1.0)) == pytest.approx(werner_fidelity(np.exp(-2)))
    assert np.allclose(decohere(bell_state(), 1.0, np.inf), bell_state())
    assert pair_fidelity(decohere(bell_state(), 1.0, 1.0, 'dephasing')) == pytest.approx((1 + np.exp(-2))/2)

def test_routing_and_repeater_chain():
    net = chain_network(4, fidelity=0.95, length=20, gate_fidelity=0.99)
    r = route(net, 0, 3)
    assert r['path'] == [0, 1, 2, 3] and r['hops'] == 3 and r['length'] == pytest.approx(60)
    w = werner_parameter(0.95)**3*0.99**2
    assert r['fidelity'] == pytest.approx(werner_fidelity(w))
    chain = RepeaterChain.from_path(net, r['path'])
    assert chain.ideal_fidelity() == pytest.approx(r['fidelity'])
    sim = chain.simulate(20000, seed=0)
    assert sim['mean_time'] == pytest.approx(chain.expected_time(), rel=0.05)
    assert sim['mean_fidelity'] == pytest.approx(chain.ideal_fidelity())                # no decoherence
    slow = RepeaterChain.uniform(100, 4, coherence_time=0.01)
    assert slow.n_links == 4
    no_cut, cut = slow.simulate(2000, seed=0), slow.simulate(2000, cutoff=0.0005, seed=0)
    assert cut['mean_fidelity'] > no_cut['mean_fidelity'] and cut['mean_time'] > no_cut['mean_time']
    assert slow.nested_purification(2)['fidelity'] > slow.ideal_fidelity()
    assert distribute_entanglement(net, 0, 3, 200, seed=0)['path'] == [0, 1, 2, 3]
    assert best_fidelity_matrix(net)[0, 3] == pytest.approx(r['fidelity'])

CODES = [shor_code(), steane_code(), five_qubit_code()]

@pytest.mark.parametrize('code', CODES)
def test_codes_correct_every_single_qubit_error(code):
    zero, one = code.logical_states()
    assert abs(np.vdot(zero, one)) < 1e-12
    for q in range(code.n):
        for p in 'XYZ':
            e = 'I'*q + p + 'I'*(code.n - q - 1)
            ex, ez = pauli_bits(e)
            cx, cz = pauli_bits(code.decode(code.syndrome(e)))
            assert not code.is_logical_error(bits_to_pauli(ex ^ cx, ez ^ cz))
    assert code.logical_error_rate(0.01, 0.01, 0.01, 20000, seed=0)['logical_error_rate'] < 0.03          # below 3% unencoded
    w = code.encode(0.6, 0.8)
    for s in code.stabilizers:
        assert pauli_string_expectation(w, s) == pytest.approx(1)

def test_repetition_and_erasures():
    bit = repetition_code(3, 'bit')
    assert bit.logical_error_rate(0.1, n_shots=40000, seed=0)['logical_error_rate'] == pytest.approx(3*0.01*0.9 + 0.001, abs=0.005)
    steane = steane_code()
    aware = steane.logical_error_rate(0, 0, 0, 20000, erasure=0.1, seed=1)['logical_error_rate']
    blind = steane.logical_error_rate(0, 0, 0, 20000, erasure=0.1, erasure_aware=False, seed=1)['logical_error_rate']
    assert aware < blind/3
    one = steane.logical_error_rate(0.002, 0.002, 0.002, 20000, measurement_error=0.02, rounds=1, seed=2)['logical_error_rate']
    five = steane.logical_error_rate(0.002, 0.002, 0.002, 20000, measurement_error=0.02, rounds=5, seed=2)['logical_error_rate']
    assert five < one

def test_state_vector_qec():
    from Qsun.Qnoise import bit_flip
    code = repetition_code(3, 'bit')
    perfect = code.logical_fidelity([bit_flip(1.0), None, None], n_trajectories=10, seed=0)
    assert perfect['fidelity'] == pytest.approx(1)
    assert code.logical_fidelity([bit_flip(1.0), None, None], n_trajectories=5, correct=False, seed=0)['fidelity'] < 1

def test_network_qec():
    net = chain_network(3, fidelity=0.99, length=1, attenuation=0.0)
    r = transmit_logical(net, 0, 2, 'steane', 20000, seed=0)
    assert r['encoded_error'] < r['unencoded_error']
    d = DistributedQEC(net, 'five', [0, 0, 1, 1, 2], source=0)
    p, loss = d.qubit_error_probabilities()
    assert p[0] == 0 and p[4] > p[2] > 0
    assert d.logical_error_rate(n_shots=5000, seed=0)['logical_error_rate'] < 0.05

def test_sampling():
    net = waxman_network(40, seed=3)
    for name, sampler in SAMPLERS.items():
        nodes = sampler(net, 10, seed=1)
        assert len(set(nodes)) == 10
    terminals = [0, 5, 9]
    pairs = [(0, 5), (0, 9), (5, 9)]
    nodes = route_sampling(net, 12, terminals, seed=0)
    assert route_preservation(net, net.subnetwork(nodes), pairs)['error'] == pytest.approx(0, abs=1e-12)
    random_nodes = list(dict.fromkeys(terminals + random_node(net, 12, seed=4)))[:12]
    assert route_preservation(net, net.subnetwork(random_nodes, 'contracted'), pairs)['error'] == pytest.approx(0, abs=1e-12)
    chosen = functional_sampling(net, 8, route_objective(pairs, mode='induced'), start=terminals, mode='induced', seed=0)
    assert len(chosen) == 8 and set(terminals) <= set(chosen)
    sub = sample_network(net, 'snowball', 10, seed=0)
    out = compare_networks(net, sub, pairs)
    assert 0 <= out['degree_distance'] <= 1 and out['nodes'] == (40, 10)
    with pytest.raises(ValueError):
        sample_network(net, 'unknown', 5)

def test_graph_states_and_models():
    g = grid_network(2, 3)
    state = graph_state(g)
    assert all(pauli_string_expectation(state, K) == pytest.approx(1) for K in graph_state_stabilizers(g))
    for cut in [[0], [0, 1], [0, 4], [0, 1, 2]]:
        assert graph_state_entropy(g, cut) == pytest.approx(entanglement_entropy(state, cut))
    probs, _ = continuous_walk(chain_network(5), 1.0, 2)
    assert probs.sum() == pytest.approx(1) and probs[1] == pytest.approx(probs[3])
    H = network_hamiltonian(chain_network(3), 'heisenberg', J=1.0, h=0.5)
    assert len(H) == 2*3 + 3

def test_route_to_itself():
    net = chain_network(3)
    assert route(net, 1, 1) == {'path': [1], 'fidelity': 1.0, 'hops': 0, 'length': 0.0, 'expected_time': 0.0}
    assert transmit_logical(net, 1, 1, 'five', 100, seed=0)['encoded_error'] == 0.0

"""
regressions of the bug report of Dec 08, 2026 (fixed on Dec 09, 2026)
"""
def test_contracted_keeps_hidden_route_better_than_direct_link():          # N1
    net = random_network(10, .3, seed=28, gate_fidelity=.95)
    keep = [7, 6, 9, 2, 1]
    pairs = [(a, b) for i, a in enumerate(keep) for b in keep[i + 1:]]
    assert route_preservation(net, net.subnetwork(keep, 'contracted'), pairs)['error'] < 1e-12

def test_expected_time_long_chain():                                      # N2
    chain = RepeaterChain.uniform(600, 2, coherence_time=1.0)
    p, tau = chain.p[0], chain.tau[0]
    closed_form = (2/p - 1/(2*p - p*p))*tau
    assert chain.expected_time() == pytest.approx(closed_form, rel=1e-9)

def test_samplers_budget_and_walk():                                       # S1, S2, S3, S8
    assert len(random_walk(chain_network(8), 8, seed=216)) == 8
    for sampler in SAMPLERS.values():
        assert sampler(chain_network(10), 0, seed=0) == []
        assert sampler(QuantumNetwork(), 0, seed=0) == []
    assert functional_sampling(chain_network(10), 0, spectral_objective(), seed=0) == []
    nodes = functional_sampling(chain_network(10), 4, spectral_objective(), start=[0, 0, 1], seed=0)
    assert len(nodes) == 4 and len(set(nodes)) == 4
    with pytest.raises(ValueError):
        functional_sampling(chain_network(10), 2, spectral_objective(), start=[0, 1, 2, 3], seed=0)
    disconnected = sum(not chain_network(40).subnetwork(random_walk(chain_network(40), 15, seed=s)).is_connected()
                       for s in range(100))
    assert disconnected < 50

def test_route_objective_follows_network_changes():                      # S4
    C = chain_network(3)
    objective = route_objective([(0, 2)])
    assert objective(C, C) == 0
    C.edge(0, 1)['fidelity'] = 0.5
    assert objective(C, C) == 0

def test_random_edge_picks_either_end():                                   # S5
    share = np.mean([random_edge(star_network(4), 1, seed=s)[0] == 0 for s in range(2000)])
    assert 0.4 < share < 0.6

def test_normalized_laplacian_isolated_node():                            # S6
    from Qsun.Qnetwork.Qmetrics import normalized_laplacian_spectrum
    net = chain_network(3)
    net.add_node(3)
    assert np.allclose(normalized_laplacian_spectrum(net), [0, 0, 1, 2])

def test_route_preservation_same_node():
    net = chain_network(3)
    assert route_preservation(net, net, [(1, 1)])['error'] == 0
