# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 08, 2026

Qsun.Qverify: exact and statistical verification of states, circuits, channels and algorithms
"""
import numpy as np
import pytest
from Qsun.Qcircuit import Qubit
from Qsun import Qgates as G
from Qsun.Qverify import *
from Qsun.Qnoise import depolarizing, amplitude_damping, coherent_rotation, NoiseModel, density_matrix

GHZ = np.zeros(8); GHZ[[0, 7]] = 2**-0.5
STABILIZERS = ['XXX', 'ZZI', 'IZZ']

def ghz_circuit():
    c = Qubit(3); G.H(c, 0); G.CNOT(c, 0, 1); G.CNOT(c, 1, 2)
    return c

def test_fidelity_and_distances():
    rho = depolarized_state(GHZ, 0.2)
    assert fidelity(rho, GHZ) == pytest.approx(0.8 + 0.2/8)
    assert fidelity(GHZ, rho) == pytest.approx(0.8 + 0.2/8)
    sigma = depolarized_state(GHZ, 0.5)
    F, T = fidelity(rho, sigma), trace_distance(rho, sigma)
    assert 1 - np.sqrt(F) <= T + 1e-12 and T <= np.sqrt(1 - F) + 1e-12            # Fuchs-van de Graaf
    assert purity(np.eye(4)/4) == pytest.approx(0.25)
    assert np.allclose(reduced_state(GHZ, [0]), np.eye(2)/2)

def test_exact_state_verification():
    c = ghz_circuit()
    assert verify_state(c, GHZ) and verify_stabilizers(c, STABILIZERS)
    assert not verify_stabilizers(c, ['-XXX'])
    assert ghz_witness(c).estimate == pytest.approx(-0.5)
    noisy = density_matrix(c, NoiseModel().add_all_qubit_error(depolarizing(0.03), ['all']))
    assert not verify_state(noisy, GHZ, tolerance=0.01) and ghz_witness(noisy)
    minus = GHZ.copy(); minus[7] *= -1
    assert local_distance(GHZ, minus, 2) == pytest.approx(0, abs=1e-12)
    assert local_distance(GHZ, minus, 3) == pytest.approx(1)
    assert verify_reduced(c, np.eye(2)/2, [1])

def test_circuit_equivalence_levels():
    swap = lambda w: G.SWAP(w, 0, 1)
    cnots = lambda w: (G.CNOT(w, 0, 1), G.CNOT(w, 1, 0), G.CNOT(w, 0, 1))
    cz, identity = (lambda w: G.CPhase(w, 0, 1, np.pi)), (lambda w: None)
    assert circuit_equivalence(swap, cnots, 2)
    assert circuit_equivalence(swap, cnots, 2, 'random', seed=0)
    assert circuit_equivalence(cz, identity, 2, 'basis')                  # basis inputs miss relative phases
    assert not circuit_equivalence(cz, identity, 2, 'random', seed=0)
    assert not circuit_equivalence(cz, identity, 2, 'unitary')
    c = Qubit(2); G.H(c, 0); G.CNOT(c, 0, 1)
    U = circuit_unitary(c)
    assert circuit_equivalence(c, U * np.exp(0.7j))                       # global phase ignored
    assert process_fidelity(U, U) == pytest.approx(1) and average_gate_fidelity(U, U) == pytest.approx(1)

def test_replay_of_black_box_gates():
    from Qsun.Qalgorithms import grover
    c = grover(3, [5], 2)
    w = Qubit(3)
    replay(c.visual, w)
    assert np.allclose(w.amplitude, c.amplitude)

def test_hoare_and_assertions():
    bell = lambda w: (G.H(w, 0), G.CNOT(w, 0, 1))
    phi = np.array([1, 0, 0, 1])/np.sqrt(2)
    assert hoare_triple(np.array([1, 0, 0, 0]), bell, phi)
    assert not hoare_triple([np.array([1, 0, 0, 0]), np.array([0, 1, 0, 0])], bell, phi)
    c = Qubit(2); bell(c)
    assert assert_state(c, [0], 'entangled') and assert_state(c, [0], 'superposition')
    assert not assert_state(c, [0], 'product') and not assert_state(c, [0], 'classical')
    assert assert_state(Qubit(2), [1], 'classical')

def test_pauli_measurements():
    c = ghz_circuit()
    assert np.all(measure_pauli(c, 'XXX', 50, rng=0) == 1)
    assert np.all(measure_pauli(c, 'ZZI', 50, rng=0) == 1)
    outcomes = measure_pauli(depolarized_state(GHZ, 0.4), 'XXX', 20000, rng=1)
    assert outcomes.mean() == pytest.approx(0.6, abs=0.03)
    assert pauli_product('XY', 'YX') == (1, 'ZZ')                      # (XY)(YX) = (iZ)(-iZ) = ZZ
    assert stabilizer_group_element(STABILIZERS, [1, 1, 0]) == (-1, 'YYX')  # XXX . ZZI = -YYX
    sign, p = stabilizer_group_element(STABILIZERS, [1, 1, 0])
    assert pauli_expectation(GHZ, p)*sign == pytest.approx(1)

def test_bounds():
    assert hoeffding_samples(0.1, 0.05, 1.0) == int(np.ceil(np.log(40)/0.02))
    lo, hi = wilson_interval(50, 100, 0.95)
    assert lo < 0.5 < hi
    assert samples_to_distinguish(0.1, 0.01) == int(np.ceil(2*np.log(100)/0.01))
    assert stabilizer_test_samples(0.05, 0.05, 3) > 0

@pytest.mark.parametrize('p', [0.0, 0.2])
def test_fidelity_estimators(p):
    rho = depolarized_state(GHZ, p)
    F = fidelity(rho, GHZ)
    dfe = direct_fidelity_estimation(rho, GHZ, 0.05, 0.05, seed=0)
    assert abs(dfe['fidelity'] - F) < 0.1
    dfe_s = direct_fidelity_estimation(rho, GHZ, 0.05, 0.05, stabilizers=STABILIZERS, seed=0)
    assert abs(dfe_s['fidelity'] - F) < 0.1
    shadow = classical_shadow(rho, 4000, seed=0)
    assert abs(shadow_fidelity(shadow, GHZ) - F) < 0.1
    assert shadow_expectation(shadow, 'ZZI') == pytest.approx(1 - p, abs=0.15)
    st = stabilizer_test(rho, STABILIZERS, n_tests=2000, seed=0)
    assert abs(st.estimate - F) < 0.06
    assert bool(st) == (p == 0.0)

def test_fidelity_test_decisions():
    good, bad = depolarized_state(GHZ, 0.0), depolarized_state(GHZ, 0.4)
    for method in ['dfe', 'shadow']:
        assert fidelity_test(good, GHZ, 0.85, method, stabilizers=STABILIZERS, seed=1)
        assert not fidelity_test(bad, GHZ, 0.85, method, stabilizers=STABILIZERS, seed=1)
    assert fidelity_test(good, GHZ, method='stabilizer', stabilizers=STABILIZERS, seed=1)
    assert not fidelity_test(bad, GHZ, method='stabilizer', stabilizers=STABILIZERS, seed=1)

def test_distribution_test_and_xeb():
    p = np.array([0.5, 0.25, 0.125, 0.125])
    rng = np.random.default_rng(0)
    states, counts = np.unique(rng.choice(4, 5000, p=p), return_counts=True)
    assert distribution_test(states, counts, p, 0.01)
    assert not distribution_test(states, counts, np.ones(4)/4, 0.01)
    assert linear_xeb(states, counts, p) == pytest.approx(4*np.sum(p**2) - 1, abs=0.05)

def test_channels():
    I2 = np.eye(2)
    assert channel_process_fidelity(depolarizing(0.1), I2) == pytest.approx(1 - 0.75*0.1)
    assert channel_average_gate_fidelity(depolarizing(0.1), I2) == pytest.approx(1 - 0.5*0.1)
    assert diamond_distance(depolarizing(0.1), I2)['value'] == pytest.approx(0.15)
    assert diamond_distance(np.diag([1, 1j]), I2)['value'] == pytest.approx(np.sqrt(2))
    assert diamond_distance(np.diag([1, -1]), I2)['value'] == pytest.approx(2)
    theta = 0.1                                                     # coherent error: 2 sin(theta/2)
    assert diamond_distance(coherent_rotation('Z', theta), I2)['value'] == pytest.approx(2*np.sin(theta/2))
    d = diamond_distance(amplitude_damping(0.1), I2)
    assert not d['exact'] and d['lower'] <= d['upper']
    J = choi_matrix(depolarizing(0.2))
    assert np.trace(J) == pytest.approx(1) and np.min(np.linalg.eigvalsh(J)) > -1e-12
    labels, chi = chi_matrix(depolarizing(0.2))
    assert np.allclose(np.real(np.diag(chi)), [0.85, 0.05, 0.05, 0.05])
    assert verify_channel(depolarizing(0.001), I2, 0.01)

def test_noisy_circuit_channel():
    c = Qubit(2); G.H(c, 0); G.CNOT(c, 0, 1)
    U = circuit_unitary(c)
    assert channel_process_fidelity(circuit_choi(c), U) == pytest.approx(1)
    J = circuit_choi(c, NoiseModel().add_all_qubit_error(depolarizing(0.05), ['all']))
    d = diamond_distance(J, U)
    assert d['exact'] and 0 < d['value'] < 0.5
    k = kraus_operators(J)
    assert np.allclose(sum(K.conj().T @ K for K in k), np.eye(4))

def test_algorithms():
    assert verify_qft(3) and verify_qft(5)
    assert verify_grover(5, [3, 17], seed=0)
    r = verify_grover(5, [3], iterations=1, seed=0)
    assert r and r['theory'] == pytest.approx(np.sin(3*np.arcsin(np.sqrt(1/32)))**2)
    assert verify_phase_estimation(5/16, 4) and verify_phase_estimation(0.3, 5)
    assert verify_teleportation(5, seed=0)
    assert verify_vqe([(1.0, 'Z')], -1.0) and not verify_vqe([(1.0, 'Z')], -1.5)

def test_benchmark_and_report():
    rows = benchmark_methods(GHZ, [0.0, 0.4], threshold=0.85, methods=('dfe', 'stabilizer'), trials=2,
                             stabilizers=STABILIZERS, seed=0)
    assert len(rows) == 4 and all(0 <= r['accept_rate'] <= 1 for r in rows)
    text = report({'qft': verify_qft(2), 'state': verify_state(ghz_circuit(), GHZ)})
    assert 'qft' in text and 'accept' in text
    r = verify_qft(2)
    assert r.to_dict()['accepted'] and 'versions' in r.details

def test_cross_check_with_qiskit():
    pytest.importorskip('qiskit')
    c = ghz_circuit(); G.RZ(c, 2, 0.3); G.T(c, 0)
    assert cross_check(c)['agree']

def test_edge_cases_fixed_on_dec_08():
    """Wilson bounds at 0 and n successes, clear errors for invalid inputs"""
    assert wilson_interval(100, 100, 0.99)[1] == 1.0 and wilson_interval(0, 100, 0.99)[0] == 0.0
    assert verify_grover(2, [0, 1, 2, 3], shots=100, seed=0)                 # theory = 1 exactly
    for bad in (lambda: hoeffding_samples(0, 0.05), lambda: samples_to_distinguish(0.1, 1.5),
                lambda: distribution_test([], [], np.ones(4)/4), lambda: wilson_interval(0, 0),
                lambda: trace_distance(np.array([1, 0]), np.array([1, 0, 0, 0])),
                lambda: fidelity(np.array([1, 0]), np.eye(4)/4),
                lambda: circuit_equivalence(np.eye(2), np.eye(4)), lambda: diamond_distance(np.eye(2), np.eye(4))):
        with pytest.raises(ValueError):
            bad()

"""
regressions of the bug report of Dec 08, 2026 (fixed on Dec 09, 2026)
"""
def test_equivalence_rejects_non_unitary():                               # V2
    for bad in (2*np.eye(2), np.array([[1, 0], [1, 1]])):
        assert not circuit_equivalence(np.eye(2), bad, 1, 'basis')
        assert not circuit_equivalence(np.eye(2), bad, 1, 'random', seed=0)

def test_ghz_witness_separable_states():                                   # V3
    zero, one = np.zeros(8), np.zeros(8)
    zero[0], one[7] = 1, 1
    assert not ghz_witness(zero)
    assert not ghz_witness((np.outer(zero, zero) + np.outer(one, one))/2)
    with pytest.raises(ValueError):
        ghz_witness(np.array([1, 0]))

def test_grover_repeated_marked_items():                                   # V4
    assert verify_grover(3, [1, 1], seed=0)

def test_cross_check_prepared_initial_state():                            # V5
    pytest.importorskip('qiskit')
    c = Qubit(2)
    c.amplitude = np.array([0, 1, 0, 0], dtype=complex)
    G.H(c, 0)
    assert cross_check(c)['agree']

def test_stabilizer_test_needs_all_generators():                          # V6
    zero, one = np.zeros(8), np.zeros(8)
    zero[0], one[7] = 1, 1
    for generators in (['ZZI', 'IZZ'], ['ZZI', 'ZZI', 'IZZ']):
        with pytest.raises(ValueError):
            stabilizer_test(zero, generators, seed=0)
    with pytest.raises(ValueError):
        stabilizer_test(GHZ, STABILIZERS, n_tests=0)
    assert stabilizer_test_samples(1.0, 0.05, 1) == 1                    # nu epsilon = 1: log(0) before

def test_measure_pauli_checks_the_string():                               # V7
    for pauli in ('XX', 'xII'):
        with pytest.raises(ValueError):
            measure_pauli(Qubit(3), pauli, 10, 0)

def test_invalid_states_and_inputs():                                     # V8 and minor checks
    for bad in (2*np.diag([1, 0]), np.array([[1, 1], [0, 0]])):
        with pytest.raises(ValueError):
            verify_state(bad, np.array([1, 0]))
    w = Qubit(2)
    w.amplitude = np.array([4, 0, 0, 0], dtype=complex)                  # not normalized
    assert fidelity(w, w) == pytest.approx(1)
    with pytest.raises(ValueError):
        verify_state(np.array([1, 0]), np.array([0, 1]), tolerance=2)
    with pytest.raises(ValueError):
        direct_fidelity_estimation(GHZ, GHZ, epsilon=0.05, delta=0.6)
    with pytest.raises(ValueError):
        distribution_test(['0'], [5], [1.0])
    assert hoare_triple([1, 0, 0, 0], lambda w: (G.H(w, 0), G.CNOT(w, 0, 1)), np.array([1, 0, 0, 1])/np.sqrt(2))

def test_shadow_interval_coverage():                                       # V1
    rng = np.random.default_rng(3)
    t, o = random_state(2, rng), random_state(2, rng)
    o = o - np.vdot(t, o)*t
    o /= np.linalg.norm(o)
    rho = 0.6*np.outer(t, t.conj()) + 0.4*np.outer(o, o.conj())
    F = fidelity(rho, t)
    covered = [fidelity_test(rho, t, F, 'shadow', n_snapshots=1500, seed=r).interval for r in range(150)]
    assert np.mean([lo <= F <= hi for lo, hi in covered]) > 0.9
