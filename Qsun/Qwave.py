# -*- coding: utf-8 -*-
"""
Created on Thu Apr 29 21:24:01 2021

@author: ASUS
"""
import numpy as np

def basis_states(qubit_num, index=None):
    """return bitstrings '00..0', ..., '11..1' (or only those at the given indices)"""
    if index is None:
        index = np.arange(2**qubit_num, dtype=np.int64)
    index = np.asarray(index, dtype=np.int64)
    if qubit_num == 0:
        return np.full(len(index), '', dtype='<U1')
    shifts = np.arange(qubit_num-1, -1, -1, dtype=np.int64)
    bits = ((index[:, None] >> shifts) & 1).astype(np.uint8) + ord('0')
    return np.ascontiguousarray(bits).view('S'+str(qubit_num)).ravel().astype('U'+str(qubit_num))

def basis_bits(qubit_num):
    """return a (2**qubit_num, qubit_num) array of bits, row x = binary digits of x (qubit 0 first)
    Updated on Thursday Dec 03, 2026"""
    index = np.arange(2**qubit_num, dtype=np.int64)
    shifts = np.arange(qubit_num-1, -1, -1, dtype=np.int64)
    return ((index[:, None] >> shifts) & 1).astype(np.int8)

class Wavefunction(object):
    """a wavefunction representing a quantum state"""

    def __init__(self, states, amplitude_vector):
        """states = None means the computational basis |0...0>, ..., |1...1>,
        it is only built when someone asks for it (saves memory for many qubits)"""
        self._state = states
        self._pending = {}             # fused single-qubit gates not applied yet {qubit: 2x2 matrix}
        self._amp = amplitude_vector
        self.visual = []
        self.noise = None              # a Qsun.Qnoise.NoiseModel: errors after every gate (trajectories)

    @property
    def amplitude(self):
        """the 2^n amplitudes (pending fused gates are applied first, see Qsun.Qbackend)"""
        if self._pending:
            from Qsun.Qgates import _flush
            _flush(self)
        return self._amp

    @amplitude.setter
    def amplitude(self, amplitude_vector):
        self._pending = {}
        self._amp = amplitude_vector

    """
    Updated on Thursday Dec 03, 2026
    """
    @property
    def qubit_num(self):
        """number of qubits of the wavefunction"""
        return len(self._amp).bit_length() - 1

    @property
    def state(self):
        """basis states as bitstrings, created lazily from the amplitude size"""
        if self._state is None or len(self._state) != len(self._amp):
            self._state = basis_states(self.qubit_num)
        return self._state

    @state.setter
    def state(self, states):
        self._state = states

    def copy(self):
        """an independent copy of the wavefunction (amplitudes, gate log, basis states; same noise model)
        Updated on Friday Dec 04, 2026"""
        from Qsun.Qbackend import array_module
        amplitude = self.amplitude                     # applies the pending fused gates first
        new = Wavefunction(None if self._state is None else self._state.copy(), array_module(amplitude).array(amplitude))
        new.visual = [list(entry) for entry in self.visual]
        new.noise = self.noise
        return new

    def probabilities(self):
        """returns a dictionary of associated probabilities."""
        from Qsun.Qbackend import array_module
        amplitude = self.amplitude
        return array_module(amplitude).abs(amplitude) ** 2

    def print_state(self):
        """represent a quantum state in bra-ket notations"""
        states = self.state
        string = str(self.amplitude[0]) + '|' + states[0] + '>'
        for i in range(1, len(states)):
            string += ' + ' + str(self.amplitude[i]) + '|' + states[i] + '>'
        return string
    
    def visual_circuit(self, compact=True, style='unicode', measure=True, max_width=100):
        """Visualization of a circuit (text)
        Updated on Thursday Dec 03, 2026:
            compact   : put gates acting on different qubits in the same column
            style     : 'unicode' (box-drawing characters) or 'ascii'
            measure   : draw the final measurement M on every qubit
            max_width : wrap long circuits into blocks of at most max_width characters (None: no wrap)"""
        from Qsun.Qvisual import text_circuit
        print(text_circuit(self.visual, self.qubit_num, compact, style, measure, max_width))

    def circuit_text(self, compact=True, style='unicode', measure=True, max_width=100):
        """the text drawing of visual_circuit as a string"""
        from Qsun.Qvisual import text_circuit
        return text_circuit(self.visual, self.qubit_num, compact, style, measure, max_width)

    def draw(self, compact=True, measure=True, scale=1.0, title=None):
        """matplotlib drawing of the circuit (needs matplotlib), return the figure"""
        from Qsun.Qvisual import draw_circuit
        return draw_circuit(self.visual, self.qubit_num, compact, measure, scale, title)

    def to_qasm(self, version=2, measure=False):
        """OpenQASM 2 or 3 text of the circuit (Qsun.Qqasm.to_qasm)
        Updated on Tuesday Dec 08, 2026"""
        from Qsun.Qqasm import to_qasm
        return to_qasm(self, version, measure)
