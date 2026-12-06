# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

Tests of Qsun.Qsimulator (lazy circuits, stabilizer, Clifford+T, MPS, sparse, state vector, automatic choice)
"""
import numpy as np
import pytest
from Qsun import Qgates as G
from Qsun.Qcircuit import Qubit
from Qsun.Qmeas import pauli_string_expectation
from Qsun.Qanalysis import simulation_cost
from Qsun.Qsimulator import (Circuit, CliffordTSimulator, MPSSimulator, SparseSimulator, StateVectorSimulator,
                             simulate, METHODS)

def _random_pair(n, gates, rng, names):
    """the same random circuit as a real Qsun circuit and as a lazy Circuit"""
    wf, lazy = Qubit(n), Circuit(n)
    for _ in range(gates):
        g = rng.choice(names)
        q = [int(v) for v in rng.choice(n, 3, replace=False)]
        angle = float(rng.uniform(0, 2*np.pi))
        for c in (wf, lazy):
            {'H': lambda: G.H(c, q[0]), 'S': lambda: G.S(c, q[0]), 'X': lambda: G.X(c, q[0]),
             'Y': lambda: G.Y(c, q[0]), 'Z': lambda: G.Z(c, q[0]), 'XS': lambda: G.Xsquare(c, q[0]),
             'CX': lambda: G.CNOT(c, q[0], q[1]), 'SWAP': lambda: G.SWAP(c, q[0], q[1]),
             'ISWAP': lambda: G.ISWAP(c, q[0], q[1]), 'CZ': lambda: G.CPhase(c, q[0], q[1], np.pi),
             'T': lambda: G.T(c, q[0]), 'RY': lambda: G.RY(c, q[0], angle), 'CCX': lambda: G.CCNOT(c, *q),
             'CRZ': lambda: G.CRZ(c, q[0], q[1], angle), 'CSWAP': lambda: G.CSWAP(c, *q),
             'OR': lambda: G.OR(c, *q), 'SISWAP': lambda: G.SISWAP(c, q[0], q[1])}[g]()
    return wf, lazy

CLIFFORD = ['H', 'S', 'X', 'Y', 'Z', 'XS', 'CX', 'SWAP', 'ISWAP', 'CZ']
GENERAL = CLIFFORD + ['T', 'RY', 'CCX', 'CRZ', 'CSWAP', 'OR', 'SISWAP']

def test_lazy_circuit_records_like_a_real_circuit():
    wf, lazy = _random_pair(4, 30, np.random.default_rng(0), GENERAL)
    assert len(wf.visual) == len(lazy.visual)
    for a, b in zip(wf.visual, lazy.visual):
        assert [x for x in a if not isinstance(x, (dict, np.ndarray))] == [x for x in b if not isinstance(x, (dict, np.ndarray))]
    big = Circuit(1000)
    G.H(big, 0)
    big.CNOT(0, 999).T(5)
    assert len(big) == 3 and big.qubit_num == 1000
    with pytest.raises(AttributeError):
        big.amplitude
    with pytest.raises(TypeError):
        G.CNOT(big, 3, 3)

@pytest.mark.parametrize('method, names', [('stabilizer', CLIFFORD), ('clifford_t', GENERAL), ('mps', GENERAL),
                                           ('sparse', GENERAL), ('state_vector', GENERAL)])
def test_every_simulator_matches_the_state_vector(method, names):
    rng = np.random.default_rng(1)
    for trial in range(6):
        n = int(rng.integers(3, 6))
        wf, lazy = _random_pair(n, 30, rng, names)
        sim = simulate(lazy, method)
        psi = np.asarray(wf.amplitude)
        assert abs(abs(np.vdot(sim.statevector(), psi)) - 1) < 1e-10
        for _ in range(3):
            P = ''.join(rng.choice(list('IXYZ'), n))
            assert abs(sim.expectation(P) - pauli_string_expectation(wf, P).real) < 1e-10
        b = ''.join(rng.choice(list('01'), n))
        assert abs(sim.probability(b) - abs(psi[int(b, 2)])**2) < 1e-10

def test_sampling_follows_the_born_rule():
    wf, lazy = _random_pair(4, 25, np.random.default_rng(2), GENERAL)
    p = np.abs(np.asarray(wf.amplitude))**2
    for method in ('clifford_t', 'mps', 'sparse'):
        states, counts = simulate(lazy, method).sample(40000, seed=0)
        empirical = np.zeros(16)
        empirical[[int(s, 2) for s in states]] = counts/40000
        assert 0.5*np.abs(empirical - p).sum() < 0.02

def test_large_circuits():
    n = 300
    ghz = Circuit(n)
    G.H(ghz, 0)
    for q in range(n - 1):
        G.CNOT(ghz, q, q + 1)
    stab = simulate(ghz, 'stabilizer')
    states, counts = stab.sample(200, seed=1)
    assert set(states) <= {'0'*n, '1'*n} and stab.expectation('X'*n) == pytest.approx(1)
    assert simulate(ghz, 'mps').expectation('Z'*n) == pytest.approx(1)
    G.T(ghz, 0)
    ct = simulate(ghz, 'clifford_t')
    assert ct.terms == 2 and ct.expectation('X'*n) == pytest.approx(np.cos(np.pi/4))
    adder = Circuit(50)
    for q in range(3):
        G.H(adder, q)
    for q in range(3, 48):
        G.CCNOT(adder, q - 3, q - 2, q)
    sparse = simulate(adder, 'sparse')
    assert sparse.terms == 8 and abs(sparse.norm() - 1) < 1e-12

def test_mps_truncation_and_entropy():
    c = Circuit(12)
    for layer in range(6):
        for q in range(12):
            G.RY(c, q, 0.9 + 0.1*q)
        for q in range(layer % 2, 11, 2):
            G.CNOT(c, q, q + 1)
    exact = simulate(c, 'mps')
    truncated = simulate(c, 'mps', max_bond=4)
    assert max(truncated.bond_dimensions()) <= 4 and truncated.truncation_error > 0
    fidelity = abs(np.vdot(exact.statevector(), truncated.statevector()))**2
    assert fidelity > 1 - 2*truncated.truncation_error - 1e-6
    ghz = Circuit(6)
    G.H(ghz, 0)
    for q in range(5):
        G.CNOT(ghz, q, q + 1)
    assert simulate(ghz, 'mps').entanglement_entropy(3) == pytest.approx(1)

def test_automatic_choice():
    n = 300
    ghz = Circuit(n)
    G.H(ghz, 0)
    for q in range(n - 1):
        G.CNOT(ghz, q, q + 1)
    assert simulate(ghz).chosen_method in ('stabilizer', 'mps')
    G.T(ghz, 0)
    assert simulate(ghz).chosen_method in ('clifford_t', 'mps', 'sparse')
    dense = Circuit(12)
    for q in range(12):
        G.H(dense, q)
    for i in range(12):
        for j in range(i + 1, 12):
            G.CPhase(dense, i, j, 0.3)
    for q in range(12):
        G.RY(dense, q, 0.7)
    assert simulate(dense).chosen_method == 'state_vector'
    cost = simulation_cost(dense)
    assert set(METHODS) <= set(cost['methods']) and cost['methods']['stabilizer']['applicable'] is False
    assert cost['methods']['mps']['note'] == 'upper bounds from the gate log'

def test_errors():
    c = Circuit(3)
    G.T(c, 0)
    with pytest.raises(ValueError):
        simulate(c, 'stabilizer')
    with pytest.raises(ValueError):
        simulate(c, 'no-such-method')
    with pytest.raises(MemoryError):
        StateVectorSimulator(40)
