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
        self.amplitude = amplitude_vector
        self.visual = []

    """
    Updated on Thursday Dec 03, 2026
    """
    @property
    def qubit_num(self):
        """number of qubits of the wavefunction"""
        return len(self.amplitude).bit_length() - 1

    @property
    def state(self):
        """basis states as bitstrings, created lazily from the amplitude size"""
        if self._state is None or len(self._state) != len(self.amplitude):
            self._state = basis_states(self.qubit_num)
        return self._state

    @state.setter
    def state(self, states):
        self._state = states

    def probabilities(self):
        """returns a dictionary of associated probabilities."""
        return np.abs(self.amplitude) ** 2

    def print_state(self):
        """represent a quantum state in bra-ket notations"""
        states = self.state
        string = str(self.amplitude[0]) + '|' + states[0] + '>'
        for i in range(1, len(states)):
            string += ' + ' + str(self.amplitude[i]) + '|' + states[i] + '>'
        return string
    
    def visual_circuit(self):
        """Visualization of a ciruict"""
        n = self.qubit_num
        a = self.visual
        b = [[]]*(2*n)
        for i in range(2*n):
            b[i] = [0]*len(a)

        for i in range(n):
            for j in range(len(a)):
                if i in a[j]:    
                    if ('RX' in a[j]) or ('RY' in a[j]) or ('RZ' in a[j]):
                        b[2*i][j] = 1.5
                    elif ('CRX' in a[j]) or ('CRY' in a[j]) or ('CRZ' in a[j]):
                        b[2*i][j] = 2.5
                    elif ('CX' in a[j]) or ('SWAP' in a[j]):
                        b[2*i][j] = 3
                    elif ('CP' in a[j]):
                        b[2*i][j] = 3.5
                    elif ('CCX' in a[j]):
                        b[2*i][j] = 4
                    elif ('CSWAP' in a[j]):
                        b[2*i][j] = 5
                    else:
                        b[2*i][j] = 1

        for j in range(len(a)):
            # vertical line between the qubits of every multi-qubit gate (Updated on Thursday Dec 03, 2026)
            qubits = [x for x in a[j] if not isinstance(x, str)]
            if len(qubits) > 1:
                for i in range(2*min(qubits)+1, 2*max(qubits), 2):
                    b[i][j] = 2

        string_out = [[]]*(2*n)
        for i in range(2*n):
            string_out[i] = []

        for i in range(n):
            out = ''
            if i < 10:
                out += '|Q_'+str(i)+'> : '
            else:
                out += '|Q_'+str(i)+'>: '
            space = ' '*len(out)
            string_out[2*i].append(out)
            string_out[2*i+1].append(space)

            out = ''
            space = ''
            for j in range(len(a)):

                if b[2*i][j] == 0:
                    out += '---'

                if b[2*i][j] == 1:
                    out += (a[j][-1][:2] + '--')[:3]

                if b[2*i][j] == 1.5:
                    out += a[j][-2] + '-'

                if b[2*i][j] == 2.5:
                    if i == a[j][0]:
                        out += 'o--'
                    elif i == a[j][1]:
                        out += a[j][-2][1:] + '-'

                if b[2*i][j] == 3:
                    if i == a[j][0]:
                        out += 'o--'
                    elif i == a[j][1]:
                        out += 'x--'

                if b[2*i][j] == 3.5:
                    if i == a[j][0]:
                        out += 'o--'
                    elif i == a[j][1]:
                        out += a[j][-2][1] + '--'

                if b[2*i][j] == 4:
                    if i == a[j][0] or i == a[j][1]:
                        out += 'o--'
                    elif i == a[j][2]:
                        out += 'x--'

                if b[2*i][j] == 5:
                    if i == a[j][0] or i == a[j][1]:
                        out += 'x--'
                    elif i == a[j][2]:
                        out += 'o--'


                if b[2*i+1][j] == 2:
                    space += '|  '
                if b[2*i+1][j] == 0:
                    space += '   '

            string_out[2*i].append(out+'-M')
            string_out[2*i+1].append(space+'  ')

        for i in string_out:
            print(i[0]+i[1])