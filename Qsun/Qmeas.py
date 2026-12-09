# -*- coding: utf-8 -*-
"""
Created on Thu Jun 17 17:08:42 2021

@author: ASUS
"""
import numpy as np
import math
from Qsun.Qwave import basis_states
from Qsun.Qgates import _amplitude, _check, _split, _slice
from Qsun.Qbackend import to_numpy, array_module, is_jax, is_tracer

def _scalar(value):
    """a Python float, or a JAX scalar with the 'jax' backend (so jax.grad / jax.jit can trace expectations)"""
    return value if is_jax(value) else float(value)

"""
Updated on Thursday Dec 03, 2026: vectorized with NumPy (no loop over the 2**n basis states)
"""
def measure_all(wavefunction, n_samples):
    """Make a measurement on quibits"""
    probs = np.asarray(to_numpy(wavefunction.probabilities()), dtype=np.float64)
    inds = np.random.choice(len(wavefunction.amplitude), n_samples, p=probs/np.sum(probs))
    inds, counts = np.unique(inds, return_counts=True)
    if getattr(wavefunction, '_state', None) is not None:
        # custom basis states (e.g. quantum walk)
        return np.unique(np.array(wavefunction.state[np.repeat(inds, counts)]), return_counts=True)
    return basis_states(wavefunction.qubit_num, inds), counts

def _prob_0(wavefunction, n):
    """probability of |0> of qubit n"""
    amplitude = _amplitude(wavefunction)
    qubit_num = wavefunction.qubit_num
    _check(qubit_num, n)
    view, axis = _split(amplitude, qubit_num, [n])
    a_0 = _slice(view, axis, {n: 0})
    xp = array_module(a_0)
    return float(xp.vdot(a_0, a_0).real), view, axis

def measure_one(wavefunction, n):
    """return a probability of |0> and |1> of qubit n"""
    amplitude = _amplitude(wavefunction)
    if is_tracer(amplitude):
        # Updated on Wednesday Dec 09, 2026: inside jax.grad / jax.jit the probability stays a JAX value
        _check(wavefunction.qubit_num, n)
        view, axis = _split(amplitude, wavefunction.qubit_num, [n])
        a_0 = _slice(view, axis, {n: 0})
        prob_0 = array_module(a_0).vdot(a_0, a_0).real
        return array_module(a_0).stack([prob_0, 1 - prob_0])
    prob_0 = round(_prob_0(wavefunction, n)[0], 10)
    return np.array([prob_0, 1 - prob_0])

def collapse_one(wavefunction, n):
    """Measurement operator which make the Nth qubit collapse into |0> or |1>
    Updated on Friday Dec 04, 2026: return the measured value (0 or 1)"""
    """regular error: https://stackoverflow.com/questions/48017053/numpy-random-choice-function-gives-weird-results"""
    prob_0, view, axis = _prob_0(wavefunction, n)
    prob_0 = min(max(prob_0, 0.0), 1.0)          # rounding can give 1 + 1e-12
    result_measure = np.random.choice(['0', '1'], 1, p = [prob_0, 1 - prob_0])[0]
    if is_jax(view):
        from Qsun import Qjax
        value = int(result_measure)
        wavefunction.amplitude = Qjax.collapse(wavefunction.amplitude, wavefunction.qubit_num, n, value,
                                               prob_0 if value == 0 else 1 - prob_0)
        return value
    if result_measure == '0':
        _slice(view, axis, {n: 1})[...] = 0
        wavefunction.amplitude /= math.sqrt(prob_0)
    elif result_measure == '1':
        _slice(view, axis, {n: 0})[...] = 0
        wavefunction.amplitude /= math.sqrt(1 - prob_0)
    return int(result_measure)

"""
Updated on Tuesday Oct 14, 2025
"""
def pauli_expectation(wavefunction, qubit_idx, pauli_type):
    """
    Measure expectation value of Pauli operator on a specific qubit
    pauli_type: 'X', 'Y', or 'Z'
    """
    amplitude = _amplitude(wavefunction)
    qubit_num = wavefunction.qubit_num

    if qubit_idx >= qubit_num or qubit_idx < 0:
        raise TypeError("Index is out of range")

    expectation = 0.0
    xp = array_module(amplitude)
    view, axis = _split(amplitude, qubit_num, [qubit_idx])
    a_0 = _slice(view, axis, {qubit_idx: 0})
    a_1 = _slice(view, axis, {qubit_idx: 1})

    if pauli_type == 'X':
        # <X> = 2 Re sum conj(a_0) a_1, where a_1 is a_0 with flipped bit at qubit_idx
        expectation = 2 * xp.vdot(a_0, a_1).real

    elif pauli_type == 'Y':
        # <Y> = 2 Re sum -i conj(a_0) a_1 = 2 Im sum conj(a_0) a_1
        expectation = 2 * xp.vdot(a_0, a_1).imag

    elif pauli_type == 'Z':
        # <Z> = P(|0>) - P(|1>)
        expectation = xp.vdot(a_0, a_0).real - xp.vdot(a_1, a_1).real

    else:
        raise TypeError("pauli_type must be 'X', 'Y' or 'Z'")

    return _scalar(expectation)

""" 
Updated on Thursday Dec 03, 2026
"""
def register_probabilities(wavefunction, qubits):
    """probabilities of the 2**k outcomes of measuring only the given qubits (qubits[0] is the most significant bit)"""
    qubit_num = wavefunction.qubit_num
    qubits = list(qubits)
    _check(qubit_num, *qubits)
    if len(set(qubits)) != len(qubits):
        raise TypeError("The qubits of a register must be distinct")
    probs = wavefunction.probabilities().reshape([2]*qubit_num)
    others = tuple(q for q in range(qubit_num) if q not in qubits)
    marginal = probs.sum(axis=others) if others else probs
    order = sorted(qubits)
    marginal = marginal.transpose([order.index(q) for q in qubits])
    if is_tracer(marginal):                       # Updated on Wednesday Dec 09, 2026: traced (jax.grad / jax.jit)
        return marginal.reshape(-1)
    return to_numpy(marginal.reshape(-1))

def measure_register(wavefunction, qubits, n_samples):
    """measure only the given qubits n_samples times, return (bitstrings, counts)"""
    probs = np.asarray(register_probabilities(wavefunction, qubits), dtype=np.float64)
    inds = np.random.choice(len(probs), n_samples, p=probs/np.sum(probs))
    inds, counts = np.unique(inds, return_counts=True)
    return basis_states(len(list(qubits)), inds), counts

def pauli_string_expectation(wavefunction, pauli_string):
    """<psi|P|psi> for a Pauli string such as 'XZIY' (one character per qubit, qubit 0 first)"""
    amplitude = _amplitude(wavefunction)
    qubit_num = wavefunction.qubit_num
    if len(pauli_string) != qubit_num:
        raise TypeError("The Pauli string must have one character per qubit")
    xp = array_module(amplitude)
    psi = amplitude.reshape([2]*qubit_num)
    flip = tuple(q for q, p in enumerate(pauli_string) if p in 'XY')
    phi = (xp.flip(psi, axis=flip) if flip else psi).copy()     # X and Y flip the bit
    for q, p in enumerate(pauli_string):
        if p == 'I' or p == 'X':
            continue
        shape = [1]*qubit_num
        shape[q] = 2
        if p == 'Z':
            phi *= xp.asarray([1, -1]).reshape(shape)
        elif p == 'Y':
            phi *= xp.asarray([-1j, 1j]).reshape(shape)              # Y = [[0, -i], [i, 0]]
        else:
            raise TypeError("Pauli string must only contain I, X, Y, Z")
    return _scalar(xp.vdot(psi, phi).real)
