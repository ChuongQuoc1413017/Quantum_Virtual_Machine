# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Grover's search algorithm
    find the marked items among N = 2**n with about (pi/4)*sqrt(N/M) oracle calls (M marked items)
One Grover iteration = phase oracle (|x> -> -|x> if x is marked) + diffusion (2|s><s| - I)

Reference: L. K. Grover, Proc. 28th ACM STOC, 212 (1996), arXiv:quant-ph/9605043
"""
import numpy as np
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import H, _amplitude, _record, _LOG_DATA_LIMIT
from Qsun.Qmeas import measure_all

def _to_index(items, qubit_num):
    """marked items given as integers or bitstrings -> integer indices (sorted, each item once)
    Updated on Friday Dec 04, 2026: repeated items are counted once (they gave a success probability > 1
    and a wrong number of iterations)"""
    index = sorted(set(int(x, 2) if isinstance(x, str) else int(x) for x in items))
    for i in index:
        if i < 0 or i >= 2**qubit_num:
            raise TypeError("Marked item is out of range")
    return np.array(index, dtype=np.int64)

def phase_oracle(wavefunction, marked):
    """Oracle: flip the sign of the marked basis states"""
    amplitude = _amplitude(wavefunction)
    index = _to_index(marked, wavefunction.qubit_num)
    amplitude[index] *= -1
    meta = {'marked': index} if wavefunction.qubit_num <= _LOG_DATA_LIMIT else {}
    _record(wavefunction, list(range(wavefunction.qubit_num)) + ['Oracle', meta])

def diffusion(wavefunction):
    """Grover diffusion 2|s><s| - I = H^n (2|0><0| - I) H^n, i.e. inversion about the mean"""
    amplitude = _amplitude(wavefunction)
    mean = np.mean(amplitude)
    amplitude *= -1
    amplitude += 2*mean
    _record(wavefunction, list(range(wavefunction.qubit_num)) + ['Diffusion'])

def optimal_iterations(qubit_num, n_marked):
    """number of Grover iterations which maximizes the success probability"""
    if n_marked < 1:
        raise ValueError("Grover search needs at least one marked item")
    return int(np.floor(np.pi/4*np.sqrt(2**qubit_num/n_marked)))

def grover(qubit_num, marked, iterations=None):
    """Run Grover's algorithm and return the wavefunction"""
    marked = _to_index(marked, qubit_num)
    if iterations is None:
        iterations = optimal_iterations(qubit_num, len(marked))
    circuit = Qubit(qubit_num)
    for q in range(qubit_num):
        H(circuit, q)
    for i in range(iterations):
        phase_oracle(circuit, marked)
        diffusion(circuit)
    return circuit

def grover_search(qubit_num, marked, n_samples=1000, iterations=None):
    """Run Grover's algorithm, measure n_samples times and return (bitstrings, counts, success probability)"""
    circuit = grover(qubit_num, marked, iterations)
    success = float(np.sum(circuit.probabilities()[_to_index(marked, qubit_num)]))
    states, counts = measure_all(circuit, n_samples)
    return states, counts, success
