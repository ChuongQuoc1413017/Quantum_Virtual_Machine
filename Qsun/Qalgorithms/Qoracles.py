# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Oracle algorithms (one oracle call is enough):
    - Deutsch-Jozsa: is f: {0,1}^n -> {0,1} constant or balanced?
    - Bernstein-Vazirani: find the secret string s of f(x) = s.x (mod 2)
Both use the phase oracle |x> -> (-1)^f(x)|x> (phase kickback from an ancilla in |->)

References: D. Deutsch and R. Jozsa, Proc. R. Soc. Lond. A 439, 553 (1992);
            E. Bernstein and U. Vazirani, SIAM J. Comput. 26, 1411 (1997)
"""
import numpy as np
from Qsun.Qwave import basis_states
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import H, _amplitude, _record, _LOG_DATA_LIMIT
from Qsun.Qbackend import is_jax

def function_oracle(wavefunction, f):
    """Phase oracle |x> -> (-1)^f(x)|x>, f takes an integer x and returns 0 or 1"""
    amplitude = _amplitude(wavefunction)
    values = np.fromiter((f(x) for x in range(len(amplitude))), dtype=np.int64, count=len(amplitude))
    if np.any((values != 0) & (values != 1)):
        raise TypeError("f must return 0 or 1")
    if is_jax(amplitude):                      # JAX arrays are immutable: store the new array
        wavefunction.amplitude = amplitude.at[np.flatnonzero(values == 1)].multiply(-1)
    else:
        amplitude[values == 1] *= -1
    meta = {'marked': np.flatnonzero(values == 1)} if wavefunction.qubit_num <= _LOG_DATA_LIMIT else {}
    _record(wavefunction, list(range(wavefunction.qubit_num)) + ['Oracle', meta])

def deutsch_jozsa(qubit_num, f):
    """return ('constant' or 'balanced', wavefunction)"""
    circuit = Qubit(qubit_num)
    for q in range(qubit_num):
        H(circuit, q)
    function_oracle(circuit, f)
    for q in range(qubit_num):
        H(circuit, q)
    # f constant <=> the state returns to |0...0> with probability 1
    prob_zero = abs(circuit.amplitude[0])**2
    return ('constant' if prob_zero > 0.5 else 'balanced'), circuit

def bernstein_vazirani(secret):
    """secret: bitstring such as '1011', return (found secret, wavefunction)"""
    qubit_num = len(secret)
    s = int(secret, 2)
    circuit = Qubit(qubit_num)
    for q in range(qubit_num):
        H(circuit, q)
    function_oracle(circuit, lambda x: bin(x & s).count('1') % 2)
    for q in range(qubit_num):
        H(circuit, q)
    # the state is exactly |s>
    return basis_states(qubit_num, [int(np.argmax(circuit.probabilities()))])[0], circuit
