# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

State-vector simulator: the Qsun core (in-place NumPy / Numba / CuPy kernels, see Qsun.Qbackend) behind the same
interface as the other simulators; memory 16 * 2^n bytes, any gate, exact
"""
import numpy as np
from Qsun import Qgates
from Qsun.Qwave import Wavefunction
from Qsun.Qmeas import pauli_string_expectation, measure_all
from Qsun.Qbackend import to_numpy
from Qsun.Qsimulator.Qgates_log import entry_name_qubits, entry_matrix

_REPLAY = {'H': Qgates.H, 'X': Qgates.X, 'Y': Qgates.Y, 'Z': Qgates.Z, 'S': Qgates.S, 'T': Qgates.T, 'XS': Qgates.Xsquare,
           'RX': Qgates.RX, 'RY': Qgates.RY, 'RZ': Qgates.RZ, 'P': Qgates.Phase, 'CRX': Qgates.CRX, 'CRY': Qgates.CRY,
           'CRZ': Qgates.CRZ, 'CP': Qgates.CPhase, 'CX': Qgates.CNOT, 'CCX': Qgates.CCNOT, 'OR': Qgates.OR,
           'SWAP': Qgates.SWAP, 'ISWAP': Qgates.ISWAP, 'SISWAP': Qgates.SISWAP}

class StateVectorSimulator:
    method = 'state_vector'

    def __init__(self, n, max_qubits=30):
        if n > max_qubits:
            raise MemoryError(f"a state vector of {n} qubits needs {16*2**n/2**30:.3g} GB (max_qubits = {max_qubits})")
        self.n = n
        amplitude = np.zeros(2**n, complex)
        amplitude[0] = 1
        self.wavefunction = Wavefunction(None, amplitude)

    def run(self, log):
        for entry in log:
            self.apply(entry)
        return self

    def apply(self, entry):
        name, qubits = entry_name_qubits(entry)
        wf = self.wavefunction
        if name in _REPLAY:
            angles = [x for x in entry[len(qubits) + 1:] if isinstance(x, (int, float, complex, np.number))]
            _REPLAY[name](wf, *qubits, *[float(np.real(a)) for a in angles[:1]])
            return
        if name == 'CSWAP':                                   # log order: target_1, target_2, control
            Qgates.CSWAP(wf, qubits[2], qubits[0], qubits[1])
            return
        qubits, M = entry_matrix(entry)
        if isinstance(M, tuple):
            d = np.ones(2**self.n, complex)
            index = np.arange(2**self.n)
            sub = np.zeros_like(index)
            for q in qubits:
                sub = (sub << 1) | ((index >> (self.n - 1 - q)) & 1)
            Qgates.Diagonal(wf, np.asarray(M[1])[sub])
        else:
            Qgates.Unitary(wf, qubits, M)

    def statevector(self, max_qubits=None):
        return to_numpy(self.wavefunction.amplitude).copy()

    def amplitude(self, bits):
        psi = to_numpy(self.wavefunction.amplitude)
        single = isinstance(bits, str) or np.ndim(bits) == 1
        if isinstance(bits, str):
            bits = [c == '1' for c in bits]
        rows = np.atleast_2d(np.asarray(bits, dtype=np.int64))
        out = psi[rows @ (1 << np.arange(self.n - 1, -1, -1))]
        return out[0] if single else out

    def probability(self, bits):
        return np.abs(self.amplitude(bits))**2

    def sample(self, shots, seed=None):
        if seed is not None:
            np.random.seed(seed)
        states, counts = measure_all(self.wavefunction, shots)
        return list(states), np.asarray(counts)

    def expectation(self, pauli):
        return float(np.real(pauli_string_expectation(self.wavefunction, pauli)))
