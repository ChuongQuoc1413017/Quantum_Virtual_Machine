# -*- coding: utf-8 -*-
"""
Created on Thu Jun 17 17:10:08 2021

@author: ASUS
"""
from Qsun.Qwave import Wavefunction
from Qsun.Qmeas import measure_one
from Qsun.Qgates import H, CSWAP, CNOT
from Qsun.Qmeas import pauli_expectation
import itertools
import numpy as np
import math

def state_product(wavefunction_1, wavefunction_2):
    """Return a quantum kernel of two quantum states"""
    amplitude_1 = wavefunction_1.amplitude
    amplitude_2 = wavefunction_2.amplitude
    return (np.absolute(np.vdot(amplitude_1, amplitude_2)))

def swap_test(wavefunction_1, wavefunction_2):
    """Return a quantum kernel of two quantum states using the Swap Test"""
    amplitude_1 = wavefunction_1.amplitude
    amplitude_2 = wavefunction_2.amplitude
    qubit_num_1 = wavefunction_1.qubit_num
    qubit_num_2 = wavefunction_2.qubit_num
    if qubit_num_1 != qubit_num_2:
        raise TypeError('The number of qubits in both states must be equal')
    # |0> x |psi_1> x |psi_2>: the first half of the vector is the tensor product
    amplitude_vector = np.zeros(2**(qubit_num_1 + qubit_num_2+1), dtype = complex)
    amplitude_vector[:2**(qubit_num_1 + qubit_num_2)] = np.kron(amplitude_1, amplitude_2)
    test =  Wavefunction(None, amplitude_vector)
    H(test, 0)
    for i in range(qubit_num_1):
        CSWAP(test, 0, i+1, i+qubit_num_1+1)
    H(test, 0)
    result = measure_one(test, 0)
    return np.sqrt(max(2*result[0]-1, 0.0))          # max: rounding can give 2 P(0) - 1 = -1e-16 for orthogonal states


""" 
Updated on Tuesday Oct 14, 2025
"""
class ProjectedQuantumKernel:
    def __init__(self, 
                circuit_fn,
                n_qubits=4, 
                n_layers=3,
                params= None, 
                gamma=1.0, 
                random_state=42):
        """
        Parameters:
        -----------
        q_circuit_fn : function, optional
            Custom quantum circuit function. 
        n_qubits : int
            Number of qubits
        n_layers : int
            Number of layers in the circuit
        gamma : float, default=1.0
            Gamma multiplier for RBF kernel
        random_state : int, default=42
            Random seed for reproducibility
        """
        self.circuit = circuit_fn
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.params = np.array(params) if params is not None else None
        self.gamma = gamma
        self.random_state = random_state
    
    def set_params(self, params):
        """
        Parameters:
        -----------
        params : array-like
            Circuit parameters
        
        Returns:
        --------
        self : ProjectedQuantumKernel
        """
        self.params = np.array(params)
        return self
    
    def compute_quantum_features(self, X):
        """
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Input data
        
        Returns:
        --------
        features : ndarray, shape (n_samples, n_qubits * 3)
            Quantum features (expectation values)
        """
        """if self.params is None:
            raise ValueError("Parameters are not initialized!.")"""
        
        exp_vals_list = []
        
        for x in X:
            exp_vals = self.circuit(x, self.params)
            exp_vals_list.append(np.array(exp_vals))
        
        features = np.array(exp_vals_list)
        return features
    
    def kernel_matrix(self, X1, X2=None):
        """
        Parameters:
        -----------
        X1 : array-like, shape (n_samples_1, n_features)
            First dataset
        X2 : array-like, shape (n_samples_2, n_features), optional
            Second dataset. If None, uses X1.
        
        Returns:
        --------
        K : ndarray, shape (n_samples_1, n_samples_2)
            Kernel matrix
        """
        if X2 is None:
            X2 = X1
        
        features_1 = self.compute_quantum_features(X1)
        features_2 = self.compute_quantum_features(X2)
        
        features_1 = features_1.reshape(len(X1), 3, self.n_qubits)
        features_2 = features_2.reshape(len(X2), 3, self.n_qubits)
        
        n1, n2 = len(X1), len(X2)
        K = np.zeros((n1, n2))
        
        for i in range(n1):
            for j in range(n2):
                diff_squared = np.sum((features_1[i] - features_2[j])**2)
                K[i, j] = np.exp(-self.gamma * diff_squared)
        
        return K
    
    def __call__(self, X1, X2):
        """
        Parameters:
        -----------
        X1 : array-like
            First dataset
        X2 : array-like
            Second dataset
        
        Returns:
        --------
        K : ndarray
            Kernel matrix
        """
        return self.kernel_matrix(X1, X2)

""" 
Updated on Saturday Dec 6, 2025
"""
def hadamard_test(wavefunction_1, wavefunction_2, imaginary=False):
    """Re<psi_1|psi_2> (Im<psi_1|psi_2> with imaginary=True) with the Hadamard test
    ancilla |+>, controlled state preparation (|0>|psi_1> + |1>|psi_2>)/sqrt(2) on one n-qubit register,
    S^dagger on the ancilla for the imaginary part, H on the ancilla, then <Z_ancilla> = Re (Im) <psi_1|psi_2>

    Updated on Friday Dec 04, 2026: the former CNOT sequence on 2n + 1 qubits implemented neither a Hadamard
    test nor a swap test and returned neither |<psi_1|psi_2>|^2 nor Re<psi_1|psi_2> (use swap_test for the
    fidelity |<psi_1|psi_2>|)"""
    amplitude_1 = wavefunction_1.amplitude
    amplitude_2 = wavefunction_2.amplitude
    if wavefunction_1.qubit_num != wavefunction_2.qubit_num:
        raise TypeError('The number of qubits in both states must be equal')
    # controlled state preparation: ancilla = qubit 0 (most significant), |0> -> psi_1, |1> -> psi_2
    amplitude_vector = np.concatenate([amplitude_1, amplitude_2]).astype(complex)/np.sqrt(2)
    if imaginary:
        amplitude_vector[len(amplitude_1):] *= -1j          # S^dagger on the ancilla
    test = Wavefunction(None, amplitude_vector)
    H(test, 0)
    return pauli_expectation(test, 0, 'Z')
