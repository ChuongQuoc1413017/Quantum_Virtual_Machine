# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 20, 2025 (moved from Qsun/Qdata.py on Saturday Dec 05, 2026)

n-body correlations of a quantum state in the computational basis
    - PauliZExpectation  : <Z_i>, <Z_i Z_j>, <Z_i Z_j Z_k>, <Z_i Z_j Z_k Z_l>
    - ConnectedCorrelator : connected correlators (joint cumulants) u2, u3, u4 of the Z_i
      (u_k = 0 when the k qubits are uncorrelated; the order of the largest non-zero u_k is the interaction order
       of the state, the quantum analogue of the classical interaction order in Qdata.Classical)
"""
import numpy as np


class PauliZExpectation:
    def __init__(self, wavefunction):
        self.wavefunction = wavefunction
        self.amplitudes = wavefunction.amplitude  
        self.probs = wavefunction.probabilities()  
        self.n_qubits = wavefunction.qubit_num

    def _parity_expectation(self, positions):
        """
        <Z_i Z_j ...> = P(even number of '1' at positions) - P(odd number)
        Updated on Thursday Dec 03, 2026: vectorized, no loop over the basis states
        """
        probs = self.probs.reshape([2]*self.n_qubits)
        others = tuple(q for q in range(self.n_qubits) if q not in positions)
        marginal = probs.sum(axis=others) if others else probs
        parity = np.indices(marginal.shape).sum(axis=0) % 2
        return float(np.sum(marginal*(1 - 2*parity)))
        
    def _bit_at_position(self, bitstring, position):
        """
        Extract bit at position from bitstring
        bitstring: '0101'
        position: 1 -> returns '1'
        """
        return bitstring[position]

    def _count_ones(self, bitstring, positions):
        """
        Count number of '1' bits at given positions
        bitstring: '1101'
        positions: [0, 1, 2] -> returns 2
        """
        count = 0
        for pos in positions:
            if bitstring[pos] == '1':
                count += 1
        return count

    def _parity(self, count):
        """
        Check if count is even (return +1) or odd (return -1)
        """
        if count % 2 == 0:
            return +1
        else:
            return -1

    def _validate_indices(self, *indices):
        """
        Check if qubit indices are valid
        - 0 <= index < n_qubits
        - No duplicates
        """
        # Check duplicates
        if len(indices) != len(set(indices)):
            raise ValueError(f"Duplicate indices found: {indices}")
        
        # Check range
        for idx in indices:
            if idx < 0 or idx >= self.n_qubits:
                raise ValueError(f"Index {idx} out of range [0, {self.n_qubits-1}]")

    def one_body(self, i):
        self._validate_indices(i)
        return self._parity_expectation([i])

    def two_body(self, i, j):
        self._validate_indices(i, j)
        return self._parity_expectation([i, j])

    def three_body(self, i, j, k):
        self._validate_indices(i, j, k)
        return self._parity_expectation([i, j, k])

    def four_body(self, i, j, k, l):
        self._validate_indices(i, j, k, l)
        return self._parity_expectation([i, j, k, l])
    

class ConnectedCorrelator:
    def __init__(self, wavefunction):
        self.wavefunction = wavefunction
        self.exp_val = PauliZExpectation(wavefunction)

    def u2(self, i, j):
        two_body = self.exp_val.two_body(i, j)  # ⟨ZiZj⟩
        one_body_i = self.exp_val.one_body(i)   # ⟨Zi⟩
        one_body_j = self.exp_val.one_body(j)   # ⟨Zj⟩
        
        return two_body - one_body_i * one_body_j
    
    def u3(self, i, j, k):
        three_body = self.exp_val.three_body(i, j, k)
    
        two_ij = self.exp_val.two_body(i, j)
        two_ik = self.exp_val.two_body(i, k)
        two_jk = self.exp_val.two_body(j, k)
        
        one_i = self.exp_val.one_body(i)
        one_j = self.exp_val.one_body(j)
        one_k = self.exp_val.one_body(k)
        
        result = three_body \
                - two_ij * one_k \
                - two_ik * one_j \
                - two_jk * one_i \
                + 2 * one_i * one_j * one_k
        
        return result
    
    def u4(self, i, j, k, l):
        four_body = self.exp_val.four_body(i, j, k, l)
        
        term_31_1 = self.u3(i, j, k) * self.exp_val.one_body(l)
        term_31_2 = self.u3(i, j, l) * self.exp_val.one_body(k)
        term_31_3 = self.u3(i, k, l) * self.exp_val.one_body(j)
        term_31_4 = self.u3(j, k, l) * self.exp_val.one_body(i)
        
        term_22_1 = self.u2(i, j) * self.u2(k, l)
        term_22_2 = self.u2(i, k) * self.u2(j, l)
        term_22_3 = self.u2(i, l) * self.u2(j, k)
        
        one_i = self.exp_val.one_body(i)
        one_j = self.exp_val.one_body(j)
        one_k = self.exp_val.one_body(k)
        one_l = self.exp_val.one_body(l)
        
        term_211_1 = self.u2(i, j) * one_k * one_l
        term_211_2 = self.u2(i, k) * one_j * one_l
        term_211_3 = self.u2(i, l) * one_j * one_k
        term_211_4 = self.u2(j, k) * one_i * one_l
        term_211_5 = self.u2(j, l) * one_i * one_k
        term_211_6 = self.u2(k, l) * one_i * one_j
        
        # Updated on Friday Dec 04, 2026: the moment-cumulant expansion of <ZZZZ> ends with + <Zi><Zj><Zk><Zl>
        # (u2, u3 are already connected), so it is subtracted once: a product state now gives u4 = 0
        term_comp = one_i * one_j * one_k * one_l
        
        result = four_body \
                - (term_31_1 + term_31_2 + term_31_3 + term_31_4) \
                - (term_22_1 + term_22_2 + term_22_3) \
                - (term_211_1 + term_211_2 + term_211_3 + 
                    term_211_4 + term_211_5 + term_211_6) \
                - term_comp
        
        return result
