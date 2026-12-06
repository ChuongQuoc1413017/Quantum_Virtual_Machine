# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

Qsun.Qsimulator: classical simulators beyond the state vector, and an automatic choice between them
    Qcircuit     : Circuit, a lazy circuit (gate log only, any number of qubits); the usual Qsun gates record on it
    Qstabilizer  : StabilizerState, CliffordTSimulator (clifford_only=True: Gottesman-Knill stabilizer simulator;
                   otherwise Clifford+T / Clifford + small non-Clifford gates as a sum of Paulis on a stabilizer state)
    Qmps         : MPSSimulator, matrix product states for low-entanglement circuits (truncation by max_bond, cutoff)
    Qsparse      : SparseSimulator, only the non-zero amplitudes (reversible arithmetic, oracles, few superpositions)
    Qstatevector : StateVectorSimulator, the Qsun core behind the same interface
    Qcost        : estimate_costs, cost of every simulator from the gate log (used by Qanalysis.simulation_cost)
    Qauto        : simulate(circuit, method='auto'), choose_method
    Qpauli       : Pauli algebra (symplectic rows, Clifford tables, Pauli decompositions)
"""
from Qsun.Qsimulator.Qcircuit import Circuit
from Qsun.Qsimulator.Qstabilizer import StabilizerState, CliffordTSimulator, is_clifford_entry
from Qsun.Qsimulator.Qmps import MPSSimulator
from Qsun.Qsimulator.Qsparse import SparseSimulator
from Qsun.Qsimulator.Qstatevector import StateVectorSimulator
from Qsun.Qsimulator.Qcost import estimate_costs
from Qsun.Qsimulator.Qauto import simulate, choose_method, make_simulator, METHODS
