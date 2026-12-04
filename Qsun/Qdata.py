# -*- coding: utf-8 -*-
"""
Created on Thu Jun 29 11:30:23 2021

@author: ASUS
"""
import numpy as np
import math

def intrinsic_dim_from_cov(dataset):
    '''Return the estimated Intrinsic Dimension using the spectrum of the covariance matrix'''
    cov = np.cov(dataset, rowvar=False)
    eigvals = np.linalg.eigvalsh(cov)[::-1]
    return ((eigvals.sum())**2) / ((eigvals**2).sum())

def sepctral_complex_kernel(kernel, lambda_K = 0.1):
    '''Return the Spectral complexity of the Kernel matrix'''
    return np.trace(kernel @ np.linalg.inv(kernel + lambda_K * np.identity(kernel.shape[0])))

def kolmogorov_complex(dataset):
    '''Return the estimated Kolmogorov complexity of the dataset'''
    import zlib, gzip, lzma, bz2
    
    def serialize_array(X):
        '''Return the raw data bytes of the dataset'''
        # Simple deterministic serialization: shape + dtype + raw bytes
        header = f"{X.shape}|{str(X.dtype)}|".encode('utf-8')
        body = X.tobytes(order='C')
        return header + body

    def compressed_size_bytes(data_bytes, alg='gzip'):
        '''Compress the data (bytes)'''
        # data_bytes: bytes
        if alg == 'zlib':
            out = zlib.compress(data_bytes)
        elif alg == 'gzip':
            out = gzip.compress(data_bytes)
        elif alg == 'lzma':
            out = lzma.compress(data_bytes)
        elif alg == 'bz2':
            out = bz2.compress(data_bytes)
        else:
            raise ValueError("Unknown alg")
        return len(out)
    
    b = serialize_array(dataset)
    sizes = {}
    algs=('zlib', 'gzip', 'lzma', 'bz2')
    for a in algs:
        sizes[a] = compressed_size_bytes(b, alg=a)
    sizes['original_bytes'] = len(b)
    sizes['best_bytes'] = min(sizes[a]/len(b) for a in algs)
    return sizes

"""
Updated on Saturday Dec 20th, 2025
"""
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
    
"""
Updated on Sunday Dec 21th, 2025
"""
class EntanglementEntropy:
    
    def __init__(self, wavefunction):
        self.wavefunction = wavefunction
        self.n_qubits = wavefunction.qubit_num
    
    def reduced_density_matrix(self, keep_qubits):
        amplitudes = np.asarray(self.wavefunction.amplitude)
        
        if not all(0 <= q < self.n_qubits for q in keep_qubits):
            raise ValueError(f"keep_qubits must be in range [0, {self.n_qubits - 1}]")
        
        # Updated on Thursday Dec 03, 2026: rho_A = psi psi^dagger with psi reshaped as (kept, traced out)
        dim_reduced = 2 ** len(keep_qubits)
        psi = amplitudes.reshape([2]*self.n_qubits)
        psi = np.moveaxis(psi, list(keep_qubits), list(range(len(keep_qubits)))).reshape(dim_reduced, -1)
        reduced_rho = psi @ np.conj(psi).T
        
        return reduced_rho
    
    def von_neumann_entropy(self, keep_qubits=None, base=2):
        if keep_qubits is None:
            rho = np.outer(self.wavefunction.amplitude, np.conj(self.wavefunction.amplitude))
        else:
            rho = self.reduced_density_matrix(keep_qubits)
        
        eigenvalues = np.linalg.eigvalsh(rho)
        eigenvalues = eigenvalues[eigenvalues > 1e-12]
        
        if base == 2:
            entropy = -np.sum(eigenvalues * np.log2(eigenvalues))
        elif base == np.e:
            entropy = -np.sum(eigenvalues * np.log(eigenvalues))
        else:
            entropy = -np.sum(eigenvalues * np.log(eigenvalues) / np.log(base))
        
        return entropy
    
    def entanglement_entropy(self, bipartition, base=2):
        # Updated on Friday Dec 04, 2026: a tuple of two qubit indices such as (0, 1) is subsystem A, not the pair (A, B)
        if isinstance(bipartition, tuple) and len(bipartition) == 2 and all(np.ndim(part) == 1 for part in bipartition):
            qubits_A, qubits_B = bipartition
            qubits_A = list(qubits_A)
        else:
            qubits_A = list(bipartition)
            qubits_B = [i for i in range(self.n_qubits) if i not in qubits_A]
        
        if len(qubits_A) + len(qubits_B) != self.n_qubits:
            raise ValueError("Bipartition must cover all qubits exactly once")
        if set(qubits_A) & set(qubits_B):
            raise ValueError("qubits_A and qubits_B must be disjoint")
        
        return self.von_neumann_entropy(keep_qubits=qubits_A, base=base)