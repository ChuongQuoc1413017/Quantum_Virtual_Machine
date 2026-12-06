# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

simulate(circuit, method='auto'): run a circuit with the cheapest suitable simulator
    'auto' asks Qsun.Qanalysis.simulation_cost for the cost of every simulator (from the gate log only) and runs
    the cheapest exact one that fits in max_memory; any method can also be forced:
        'state_vector', 'stabilizer', 'clifford_t', 'mps', 'sparse'
    every result has the same interface:
        amplitude(bits), probability(bits), sample(shots, seed) -> (bitstrings, counts),
        expectation('XZIY'), statevector() (small n), plus .chosen_method and .cost (the estimates used)
"""
from Qsun.Qsimulator.Qstatevector import StateVectorSimulator
from Qsun.Qsimulator.Qstabilizer import CliffordTSimulator
from Qsun.Qsimulator.Qmps import MPSSimulator
from Qsun.Qsimulator.Qsparse import SparseSimulator

METHODS = ('state_vector', 'stabilizer', 'clifford_t', 'mps', 'sparse')

def choose_method(circuit, max_memory=8*2**30, max_bond=256, max_terms=2**20, exact=True):
    """(method, cost dict) chosen by Qanalysis.simulation_cost"""
    from Qsun.Qanalysis.Qcomplexity import simulation_cost
    cost = simulation_cost(circuit, max_memory=max_memory, max_bond=max_bond, max_terms=max_terms)
    return (cost['cheapest_method'] if exact else cost['cheapest_any_method']), cost

def make_simulator(method, n, max_bond=256, cutoff=1e-12, max_terms=2**20):
    if method == 'state_vector':
        return StateVectorSimulator(n)
    if method == 'stabilizer':
        return CliffordTSimulator(n, clifford_only=True)
    if method == 'clifford_t':
        return CliffordTSimulator(n, max_terms=max_terms)
    if method == 'mps':
        return MPSSimulator(n, max_bond=max_bond, cutoff=cutoff)
    if method == 'sparse':
        return SparseSimulator(n, max_terms=max_terms)
    raise ValueError(f"method must be 'auto' or one of {METHODS}")

def simulate(circuit, method='auto', max_memory=8*2**30, max_bond=256, cutoff=1e-12, max_terms=2**20, exact=True):
    """run the gate log of a circuit (a lazy Qsimulator.Circuit, or any Qsun circuit, assumed to start in |0...0>)
    method='auto': the cheapest method according to Qanalysis.simulation_cost (exact=False also allows a truncated
    MPS); returns the simulator, with .chosen_method and .cost"""
    n = circuit.qubit_num
    cost = None
    if method == 'auto':
        method, cost = choose_method(circuit, max_memory, max_bond, max_terms, exact)
    simulator = make_simulator(method, n, max_bond, cutoff, max_terms)
    simulator.run(circuit.visual)
    simulator.cost = cost
    simulator.chosen_method = method
    return simulator
