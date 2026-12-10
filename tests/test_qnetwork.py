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

"""
imperfect nodes: correlated faults, node-erasure distance (added on Wednesday Dec 09, 2026)
"""
import itertools
from Qsun.Qnetwork.Qqec import commutes

def _erasure_brute_force(code, E):
    """uncorrectable iff some Pauli on E commutes with every stabilizer and acts as a nontrivial logical"""
    for paulis in itertools.product('IXYZ', repeat=len(E)):
        s = ['I']*code.n
        for q, c in zip(E, paulis):
            s[q] = c
        s = ''.join(s)
        if all(commutes(s, g) for g in code.stabilizers) and not (commutes(s, code.logical_x) and commutes(s, code.logical_z)):
            return False
    return True

@pytest.mark.parametrize('code', [steane_code(), five_qubit_code(), repetition_code(3, 'bit')])
def test_erasure_correctable_matches_brute_force(code):
    for size in range(0, min(code.n, 4) + 1):
        for E in itertools.combinations(range(code.n), size):
            assert code.erasure_correctable(E) == _erasure_brute_force(code, E)

def test_erasure_counts_and_distance():
    for code, fatal in [(steane_code(), 7), (five_qubit_code(), 10), (shor_code(), 30)]:
        assert all(code.erasure_correctable(E) for k in range(code.distance) for E in itertools.combinations(range(code.n), k))
        assert sum(not code.erasure_correctable(E) for E in itertools.combinations(range(code.n), code.distance)) == fatal
        assert not code.erasure_correctable(range(code.n))

def test_single_path_has_network_distance_one():                          # P2
    net = grid_network(4, 4)
    path = net.shortest_path(5, 15, 'fidelity')
    exposed = exposure([15]*7, [path]*7, reliable=[5, 15])
    assert set(exposed) == set(path[1:-1]) and all(len(q) == 7 for q in exposed.values())
    assert node_erasure_distance('steane', exposed)['distance'] == 1

def test_network_distance_bounds_and_spread():                            # P1
    code = steane_code()
    rng = np.random.default_rng(0)
    for _ in range(40):
        placement = list(rng.integers(0, 5, 7))
        r = node_erasure_distance(code, exposure(placement))
        low, high = r['bounds']
        assert low <= r['distance'] <= high
    assert node_erasure_distance(code, exposure(list(range(7))))['distance'] == 3      # one qubit per node
    assert node_erasure_distance(code, exposure([0]*7, reliable=[0]))['distance'] == np.inf

def test_node_disjoint_routes():
    net = grid_network(4, 4)
    routes = node_disjoint_routes(net, 5, [0, 3, 12, 15, 0])
    inner = [set(r[1:-1]) for r in routes[:4]]
    assert all(not (a & b) for a, b in itertools.combinations(inner, 2))
    assert routes[4] == routes[0] and all(r[0] == 5 for r in routes)

def test_node_failure_rate_exact_and_scaling():                           # P3
    code = steane_code()
    exposed = exposure([0, 0, 1, 1, 2, 2, 3])
    d_node = node_erasure_distance(code, exposed)['distance']
    exact = node_failure_rate(code, exposed, 0.2)
    mc = node_failure_rate(code, exposed, 0.2, n_shots=100000, seed=1)
    assert exact['exact'] and abs(mc['failure_rate'] - exact['failure_rate']) < 5*mc['stderr']
    fatal_sets = sum(not code.erasure_correctable(set().union(*(exposed[v] for v in S)))
                     for S in itertools.combinations(exposed, d_node))
    q = 1e-4
    assert node_failure_rate(code, exposed, q)['failure_rate']/q**d_node == pytest.approx(fatal_sets, rel=1e-2)
    assert node_failure_rate(code, exposed, {0: 0, 1: 0, 2: 0, 3: 1.0})['failure_rate'] == 0

def test_heralded_losses_are_cheaper():
    net = chain_network(3, fidelity=0.999, length=20, attenuation=0.2)
    d = DistributedQEC(net, 'steane', [0, 1, 2, 1, 2, 1, 2], source=0)
    blind = d.logical_error_rate(n_shots=20000, seed=0)['logical_error_rate']
    known = d.logical_error_rate(n_shots=20000, heralded=True, seed=0)['logical_error_rate']
    assert known < blind

"""
M2: node failures with Pauli noise, placement search (added on Wednesday Dec 09, 2026)
"""
@pytest.mark.parametrize('code', [steane_code(), five_qubit_code(), shor_code()])
def test_correctable_erasures_always_decoded(code):
    patterns = [m for m in itertools.product((False, True), repeat=code.n)
                if any(m) and code.erasure_correctable([q for q in range(code.n) if m[q]])]
    erased = np.array(patterns*20)
    r = code.logical_error_rate(0, 0, 0, len(erased), erased=erased, seed=0)
    assert r['logical_error_rate'] == 0

def test_correlated_monte_carlo_limits():
    code = steane_code()
    spread = exposure(list(range(7)))
    pauli_only = correlated_logical_error_rate(code, spread, 0.0, 0.01, 200000, seed=0)
    reference = code.logical_error_rate(0.0025, 0.0025, 0.0025, 200000, seed=1)
    assert pauli_only['erasure_rate'] == 0
    assert abs(pauli_only['logical_error_rate'] - reference['logical_error_rate']) < 4*np.hypot(pauli_only['stderr'], reference['stderr'])
    grouped = exposure([0, 0, 1, 1, 2, 2, 3])
    mc = correlated_logical_error_rate(code, grouped, 0.1, 0.0, 100000, seed=2)['logical_error_rate']
    assert mc <= node_failure_rate(code, grouped, 0.1)['failure_rate']        # a correctable erasure never fails

def test_fatal_sets_and_leading_rate():
    code = steane_code()
    r = node_erasure_distance(code, exposure(list(range(7))), count=True)
    assert r['n_fatal'] == 7 and sorted(map(sorted, r['fatal_sets'])) == sorted(map(list, [(0, 1, 2), (0, 3, 4), (0, 5, 6),
                                                                              (1, 3, 5), (1, 4, 6), (2, 3, 6), (2, 4, 5)]))
    assert leading_failure_rate(r['fatal_sets'], 0.01) == pytest.approx(7e-6)
    q = {v: 0.01 for v in range(7)}
    q[0] = 0.0
    assert leading_failure_rate(r['fatal_sets'], q) == pytest.approx(4e-6)

def test_optimize_placement_on_grid():
    net = grid_network(4, 4)                                   # every node stores 2 qubits
    code = steane_code()
    nearest = nearest_placement(net, code, 5)
    assert all(nearest.count(v) <= 2 for v in nearest)
    assert node_erasure_distance(code, placement_exposure(net, 5, nearest)[0])['distance'] == 2
    best = optimize_placement(net, code, 5, q=0.01, objective='nodes', n_restarts=3, n_steps=200, seed=0)
    assert best['d_node'] == 3 and best['n_fatal'] == 7 and len(set(best['placement'])) == 7
    assert best['leading'] == pytest.approx(7e-6)
    direct = optimize_placement(net, code, 5, q=0.01, mode='direct', objective='nodes', n_restarts=2, n_steps=100, seed=0)
    assert direct['d_node'] <= 2                               # degree 4 encoding node: Fano argument of M1

def test_erasure_failure_probability():
    code = steane_code()
    assert code.erasure_failure_probability((), {0: 'X'}) == 0                  # one error is corrected
    assert code.erasure_failure_probability((0, 1)) == 0                        # two erasures are corrected
    assert code.erasure_failure_probability((0, 1, 2)) > 0.5                    # a whole Fano line is lost
    assert code.erasure_failure_probability((0,), {2: 'X'}) > 0                 # erasure + error can fail (2e + s = d)

def test_estimate_matches_monte_carlo():
    code = steane_code()
    for placement in ([0, 0, 1, 1, 2, 2, 3], list(range(7))):
        ex = exposure(placement)
        for q, p in [(0.01, 0.001), (0.001, 0.01)]:
            e = estimated_logical_error_rate(code, ex, q, p)
            m = correlated_logical_error_rate(code, ex, q, p, 300000, seed=4)
            assert abs(e - m['logical_error_rate']) < 0.25*e + 4*m['stderr']

def test_joint_objective_beats_start():
    net = waxman_network(20, fidelity_per_km=0.0003, seed=1)
    code = steane_code()
    q = {v: 0.02 for v in net.node_list()}
    source = max(net.node_list(), key=net.degree)
    start = nearest_placement(net, code, source)
    best = optimize_placement(net, code, source, q=q, initial=start, n_restarts=1, n_steps=150, seed=0)
    start_estimate = estimated_logical_error_rate(code, placement_exposure(net, source, start)[0], q,
                                                  qubit_pauli_noise(net, source, start))
    assert best['estimate'] <= start_estimate
    with pytest.raises(ValueError):
        optimize_placement(net, code, source, objective='fastest')

"""
M3: waiting time, rebuilds, memory decay, direct sending (added on Wednesday Dec 09, 2026)
"""
def test_per_shot_noise_and_losses():
    code = steane_code()
    ex = exposure(list(range(7)))
    a = correlated_logical_error_rate(code, ex, 0.0, np.full((50000, 7), 0.02), 50000, seed=0)
    b = correlated_logical_error_rate(code, ex, 0.0, 0.02, 50000, seed=0)
    assert a['logical_error_rate'] == b['logical_error_rate']
    lossy = correlated_logical_error_rate(code, ex, 0.0, 0.0, 100000, loss=0.1, seed=0)
    reference = code.logical_error_rate(0, 0, 0, 100000, erasure=0.1, seed=5)
    assert abs(lossy['logical_error_rate'] - reference['logical_error_rate']) < 4*np.hypot(lossy['stderr'], reference['stderr'])

def test_delivery_noise_limits():
    net = grid_network(3, 3, fidelity=0.99, length=2)              # infinite coherence time
    placement = [0, 2, 6, 8, 1, 3, 5]
    d = delivery_noise(net, 4, placement, n_runs=2000, seed=0)
    assert np.allclose(d['p'], d['p'][0]) and np.allclose(d['p'][0], qubit_pauli_noise(net, 4, placement), atol=1e-12)
    assert d['rebuilds'] == 1.0 and d['mean_time'] > 0
    slow = grid_network(3, 3, fidelity=0.99, length=2, coherence_time=1e-3)
    assert delivery_noise(slow, 4, placement, n_runs=2000, seed=0)['p'].mean() > d['p'].mean()
    flaky = delivery_noise(net, 4, placement, q=0.3, n_runs=4000, seed=0)
    assert flaky['mean_time'] > d['mean_time'] and flaky['rebuilds'] > 1.1
    direct = delivery_noise(net, 4, placement, mode='direct', n_runs=10)
    assert np.all(direct['loss'] > 0) and direct['mean_time'] == 0

def test_estimate_with_losses():
    code = steane_code()
    ex = exposure(list(range(7)))
    e = estimated_logical_error_rate(code, ex, 0.001, 0.001, loss=0.02)
    m = correlated_logical_error_rate(code, ex, 0.001, 0.001, 300000, loss=0.02, seed=6)
    assert abs(e - m['logical_error_rate']) < 0.3*e + 4*m['stderr']
    assert estimated_logical_error_rate(code, ex, 0.001, 0.001, loss=0.02) > estimated_logical_error_rate(code, ex, 0.001, 0.001)

def test_short_memories_keep_qubits_close():                             # H2
    code = steane_code()
    spread = []
    for T in (np.inf, 1e-3):
        net = grid_network(4, 4, fidelity=0.999, length=2, coherence_time=T)
        best = optimize_placement(net, code, 5, q=0.02, waiting=True, n_samples=300, n_restarts=3, n_steps=250, seed=0)
        spread.append(best['d_node'])
    assert spread[0] == 3 and spread[1] == 2

"""
M4: circuit-level syndrome extraction across the nodes (added on Wednesday Dec 09, 2026)
"""
@pytest.mark.parametrize('scheme', ['bare', 'ghz'])
def test_noiseless_extraction_gives_exact_syndromes(scheme):
    from Qsun.Qnetwork.Qqec import _extract, _extract_ghz
    extract = _extract_ghz if scheme == 'ghz' else _extract
    rng = np.random.default_rng(0)
    for code in (steane_code(), five_qubit_code(), shor_code()):
        net = grid_network(3, 3)
        plan = extraction_plan(code, net, list(range(code.n)), scheme=scheme)
        for _ in range(100):
            e = ''.join(rng.choice(list('IXYZ'), code.n))
            x, z = pauli_bits(e)
            X, Z = x[None].copy(), z[None].copy()
            s = extract(code, net, plan, X, Z, rng, False, False, False)[0]
            assert tuple(s) == code.syndrome(e) and (X[0] == x).all() and (Z[0] == z).all()

def test_extraction_plan_counts():
    code = steane_code()
    net = grid_network(4, 4)
    spread = extraction_plan(code, net, [0, 2, 7, 8, 10, 13, 15], scheme='ghz')
    assert spread['n_remote'] == 18 and spread['n_local'] == 24                 # 3 of 4 cat qubits remote
    close = extraction_plan(code, net, [1, 1, 4, 4, 6, 6, 9])
    assert close['n_remote'] < 18
    for stab, a in zip(code.stabilizers, close['ancilla_nodes']):
        support = [close['placement'][j] for j, c in enumerate(stab) if c != 'I']
        assert support.count(a) == max(support.count(v) for v in support)
    with pytest.raises(ValueError):
        extraction_plan(code, net, list(range(7)), scheme='flag')

def test_noiseless_circuit_equals_code_capacity():
    code = steane_code()
    net = grid_network(4, 4, fidelity=1.0)
    a = circuit_logical_error_rate(code, net, list(range(7)), p=0.03, n_shots=200000, seed=0)
    b = code.logical_error_rate(0.0075, 0.0075, 0.0075, 200000, seed=1)
    assert abs(a['logical_error_rate'] - b['logical_error_rate']) < 4*np.hypot(a['stderr'], b['stderr'])

def test_ghz_extraction_is_fault_tolerant():
    code = steane_code()
    spread = [0, 2, 7, 8, 10, 13, 15]
    rates = {}
    for scheme in ('ghz', 'bare'):
        r = [circuit_logical_error_rate(code, grid_network(4, 4, fidelity=1.0, length=2, gate_fidelity=1 - e), spread, n_shots=100000,
                                        rounds=6, scheme=scheme, seed=1)['logical_error_rate'] for e in (3e-3, 1e-3)]
        rates[scheme] = r[0]/r[1]
    assert rates['ghz'] > 6 > rates['bare']                  # quadratic vs about linear in the gate error
    readout = grid_network(4, 4, fidelity=1.0, measurement_fidelity=0.99)    # readout errors only
    assert circuit_logical_error_rate(code, readout, spread, n_shots=20000, seed=0)['logical_error_rate'] == 0
    with pytest.raises(ValueError):
        circuit_logical_error_rate(code, readout, spread, n_shots=10, rule='first')

"""
codes with k > 1: StabilizerGroup, bivariate bicycle codes, chain-loss layouts (added on Wednesday Dec 09, 2026)
"""
def _bb72():
    return bivariate_bicycle_code(6, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)], distance=6)

def test_stabilizer_group_matches_stabilizer_code():
    steane = steane_code()
    Sx = np.array([pauli_bits(g)[0] for g in steane.stabilizers])
    Sz = np.array([pauli_bits(g)[1] for g in steane.stabilizers])
    group = StabilizerGroup('steane', np.vstack([Sx, Sx]), np.vstack([Sz, Sz]), 3)     # redundant rows
    assert group.k == 1
    assert all(group.erasure_correctable(E) == steane.erasure_correctable(E)
               for size in range(8) for E in itertools.combinations(range(7), size))
    with pytest.raises(ValueError):
        css_code('bad', [[1, 1]], [[1, 0]])                               # X1X2 and Z1 anticommute

def test_bivariate_bicycle_72_12_6():
    bb = _bb72()
    assert (bb.n, bb.k) == (72, 12)
    rng = np.random.default_rng(0)
    assert all(bb.erasure_correctable(rng.choice(72, 5, replace=False)) for _ in range(500))     # d = 6
    assert not bb.erasure_correctable(range(36)) and not bb.erasure_correctable(range(72))

def test_chain_loss_layouts():
    bb = _bb72()
    index = lambda u, v, w: 36*u + 6*v + w
    coble = {(r, s, w): tuple(index(r, v, w) for v in (range(3) if s == 0 else range(3, 6)))
             for r in (0, 1) for s in (0, 1) for w in range(6)}                              # 3 qubits per chain
    r = node_erasure_distance(bb, coble, count=True)
    assert r['distance'] == 3 and r['n_fatal'] == 24 and r['bounds'] == (2, 6)
    tham = {w: tuple(index(u, v, w) for u in (0, 1) for v in range(6)) for w in range(6)}      # 12 per module
    assert node_erasure_distance(bb, tham)['distance'] == 2

"""
Qtomography: partial-access tomography of network graph states (Dec 10, 2026)
"""
from Qsun.Qnetwork import Qtomography as Qt
from Qsun.Qverify import reduced_state, pauli_expectation
from Qsun.Qverify.Qstatistics import rotated_probabilities

def _edges(net):
    return {frozenset(e) for e in net.edge_list()}

def _graph(n, edges):
    net = QuantumNetwork('g')
    for v in range(n):
        net.add_node(v)
    for u, v in edges:
        net.add_edge(u, v)
    return net

def test_region_view_matches_reduced_state():
    net = random_network(8, 0.4, seed=3)
    R = net.node_list()[:4]
    index = {v: i for i, v in enumerate(net.node_list())}
    rho = reduced_state(graph_state(net), [index[v] for v in R])
    stab = Qt.region_stabilizers(net, R)
    for P in map(''.join, itertools.product('IXYZ', repeat=4)):
        if P != 'IIII':
            assert pauli_expectation(rho, P) == pytest.approx(stab.get(P, 0), abs=1e-9)
    assert len(stab) + 1 == 2**(4 - graph_state_entropy(net, R))                 # |S_R| = 2^(|R| - cut-rank)

def test_fiber_size_counts_labelled_graphs():
    net = _graph(5, [(0, 1), (0, 3), (1, 4), (2, 3), (3, 4)])
    R = [0, 1, 2]
    pairs = list(itertools.combinations(range(5), 2))
    same = sum(Qt.same_region_view(net, _graph(5, [p for i, p in enumerate(pairs) if code >> i & 1]), R)
               for code in range(2**len(pairs)))
    assert same == pytest.approx(2**Qt.fiber_size(net, R)[0])

def test_hidden_links():
    assert Qt.hidden_links(_graph(4, [(0, 3), (1, 2)]), [0, 1]) == [(0, 1)]          # rho_R = I/4 with or without 0-1
    k22 = _graph(6, [(4, 0), (4, 1), (5, 2), (5, 3), (0, 1)])
    assert sorted(Qt.hidden_links(k22, [0, 1, 2, 3])) == [(0, 2), (0, 3), (1, 2), (1, 3)]
    twin = _graph(6, k22.edge_list() + [(0, 2), (0, 3), (1, 2), (1, 3)])
    assert Qt.same_region_view(k22, twin, [0, 1, 2, 3])

def test_k_view_twin_against_brute_force():
    pairs = list(itertools.combinations(range(5), 2))
    graphs = [_graph(5, [p for i, p in enumerate(pairs) if code >> i & 1]) for code in range(2**len(pairs))]
    rng = np.random.default_rng(0)
    for k in (2, 3):
        regions = list(itertools.combinations(range(5), k))
        views = [tuple(tuple(sorted(Qt.region_stabilizers(g, list(R)).items())) for R in regions) for g in graphs]
        count = {}
        for v in views:
            count[v] = count.get(v, 0) + 1
        for i in rng.choice(len(graphs), 40, replace=False):
            twin, status = Qt.k_view_twin(graphs[i], k)
            assert (status == 'unique') == (count[views[i]] == 1)
            if twin is not None:
                assert all(Qt.same_region_view(graphs[i], twin, list(R)) for R in regions)

def test_two_thirds_bound():
    F, Fp = Qt.two_hub_network(2, 2, 3), Qt.two_hub_network(2, 2, 3, link=True)     # 9 nodes: floor(2n/3) = 6
    twin, status = Qt.k_view_twin(F, 5)
    assert status == 'twin' and _edges(twin) == _edges(Fp)
    assert Qt.k_view_twin(F, 6)[1] == 'unique' and Qt.identification_bound(F) == 6
    for seed in range(5):
        net = random_network(8, 0.4, seed=seed)
        k = Qt.identification_bound(net)
        assert k <= 2*8//3 and Qt.k_view_twin(net, k)[1] == 'unique'

def test_sampler_matches_qsun_probabilities():
    net = random_network(7, 0.45, seed=1)
    R = net.node_list()[:3]
    index = {v: i for i, v in enumerate(net.node_list())}
    rho = reduced_state(graph_state(net), [index[v] for v in R])
    for letter, probs in (('X', (1, 0, 0)), ('Y', (0, 1, 0))):
        bases, bits = Qt.sample_region(net, R, 40000, probs=probs, seed=2)
        freq = np.bincount(bits @ np.array([4, 2, 1]), minlength=8)/len(bits)
        assert 0.5*np.abs(freq - rotated_probabilities(rho, letter*3)).sum() < 0.02

def test_learn_region_and_identify_network():
    net = random_network(9, 0.35, seed=4)
    R = net.node_list()[:4]
    m, N = Qt.copies_needed(4, 0.05)
    learned = Qt.learn_region(*Qt.sample_region(net, R, N, seed=5), m)
    assert {P: round(v) for P, v in learned.items()} == Qt.region_stabilizers(net, R)
    found, params = Qt.identify_network(ring_network(8), seed=1)
    assert found is not None and _edges(found) == _edges(ring_network(8)) and params['copies'] < 1000

def test_noisy_links():
    net = ring_network(4)
    rng = np.random.default_rng(3)
    for u, v in net.edge_list():
        net.add_edge(u, v, fidelity=float(rng.uniform(0.8, 0.99)))
    nodes = net.node_list()
    psi = np.asarray(graph_state(net).amplitude)
    signs = np.array([[(-1)**(i >> (3 - q) & 1) for i in range(16)] for q in range(4)])
    links = [(nodes.index(u), nodes.index(v), net.werner(u, v)) for u, v in net.edge_list()]
    rho = np.zeros((16, 16), dtype=complex)
    for pattern in itertools.product(range(4), repeat=len(links)):          # exact mixture over the Z errors
        p, phase = 1.0, np.ones(16)
        for (u, v, w), e in zip(links, pattern):
            p *= (1 + 3*w)/4 if e == 0 else (1 - w)/4
            phase = phase*(signs[u] if e in (1, 3) else 1)*(signs[v] if e in (2, 3) else 1)
        rho += p*np.outer(phase*psi, (phase*psi).conj())
    R = nodes[:3]
    rhoR = reduced_state(rho, [0, 1, 2])
    for P in map(''.join, itertools.product('IXYZ', repeat=3)):
        if P != 'III':
            assert pauli_expectation(rhoR, P) == pytest.approx(Qt.noisy_expectation(net, P, R), abs=1e-9)
    noisy_ring = ring_network(6, fidelity=0.95)
    found, params = Qt.identify_network(noisy_ring, noise=True, seed=2)
    assert found is not None and _edges(found) == _edges(noisy_ring) and params['threshold'] < 1

def test_link_tomography():
    generators = lambda net: [[v] for v in net.node_list()]
    assert Qt.link_identifiable(ring_network(7), sets=generators(ring_network(7))) == (7, 7)      # odd cycle
    assert Qt.link_identifiable(ring_network(8), sets=generators(ring_network(8))) == (7, 8)      # even cycle
    assert Qt.link_identifiable(ring_network(8), k=4) == (8, 8)
    assert Qt.link_identifiable(star_network(5), k=2) == (5, 5)                                   # pendant links
    net = ring_network(6)
    rng = np.random.default_rng(4)
    for u, v in net.edge_list():
        net.add_edge(u, v, fidelity=float(rng.uniform(0.85, 0.99)))
    estimates = Qt.estimate_links(net, 200000, seed=5)
    assert max(abs(w - net.werner(*e)) for e, w in estimates.items()) < 0.06

"""
M5: measurement-aware placement (added on Thursday Dec 10, 2026)
"""
def test_extraction_fault_rate():
    code = steane_code()
    spread = [0, 2, 7, 8, 10, 13, 15]
    clean = extraction_plan(code, grid_network(4, 4, length=2), spread, scheme='ghz')
    assert clean['fault_rate'] == pytest.approx(clean['pair_error'])                # perfect gates and readout
    e = 1e-3
    noisy = extraction_plan(code, grid_network(4, 4, length=2, gate_fidelity=1 - e, measurement_fidelity=1 - e), spread,
                            scheme='ghz')
    assert noisy['fault_rate'] == pytest.approx(noisy['pair_error'] + 2*e*noisy['n_local'])

def test_estimate_extraction_term():
    code = steane_code()
    ex = exposure(list(range(7)))
    base = estimated_logical_error_rate(code, ex, 0.01, 0.002)
    terms = {'fault_rate': 0.05, 'A': 0.5, 'B': 0.4, 'C': 0.3}
    single = 7*0.01                                                                # every single node failure is correctable
    expected = base + 0.05*(0.5*0.05 + 0.4*single + 0.3*7*0.002)
    assert estimated_logical_error_rate(code, ex, 0.01, 0.002, extraction=terms) == pytest.approx(expected)

def test_measurement_aware_placement():
    code = steane_code()
    constants = calibrate_extraction(code)
    assert constants['A'] > 0 and constants['median_error'] < 0.2
    assert calibrate_extraction(code) is constants                                 # cached
    e = 1e-3
    net = grid_network(4, 4, length=2, fidelity=1 - 0.75*e, gate_fidelity=1 - e, measurement_fidelity=1 - e,
                       coherence_time=1.0)
    aware = optimize_placement(net, code, 5, q=0.02, extraction=constants, n_restarts=3, n_steps=250, seed=0)
    blind = optimize_placement(net, code, 5, q=0.02, n_restarts=3, n_steps=250, seed=0)
    assert aware['d_node'] == 2 and blind['d_node'] == 3                           # noisy circuits: keep qubits close
    mc = lambda placement: block_error_rate(code, net, 5, placement, q=0.02, n_shots=60000, rounds=6,
                                            seed=1)['logical_error_rate']
    assert mc(aware['placement']) < mc(blind['placement'])
