# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Variational Quantum Eigensolver (VQE)
    E(theta) = <psi(theta)|H|psi(theta)> >= E_0, minimized with a classical optimizer
    ansatz: hardware-efficient layers of RY (and RZ) rotations + CNOT entanglers

Reference: A. Peruzzo et al., Nat. Commun. 5, 4213 (2014); A. Kandala et al., Nature 549, 242 (2017)
"""
import numpy as np
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import RY, RZ, CNOT
from Qsun.Qoptimization.Qhamiltonian import expectation, num_qubits
from Qsun.Qoptimization.Qoptimizers import parameter_shift_gradient, adam, spsa

def ansatz_num_params(qubit_num, n_layers, rotation='RY'):
    if rotation not in ('RY', 'RYRZ'):
        raise ValueError("rotation must be 'RY' or 'RYRZ'")
    return qubit_num*(n_layers + 1)*len(rotation)//2

def hardware_efficient_ansatz(theta, qubit_num, n_layers, rotation='RY', entanglement='linear'):
    """rotation layer, then n_layers x (CNOT entangler + rotation layer)
    rotation: 'RY' (real amplitudes) or 'RYRZ'; entanglement: 'linear', 'circular' or 'full'"""
    if rotation not in ('RY', 'RYRZ'):
        raise ValueError("rotation must be 'RY' or 'RYRZ'")
    if entanglement not in ('linear', 'circular', 'full'):
        raise ValueError("entanglement must be 'linear', 'circular' or 'full'")
    circuit = Qubit(qubit_num)
    k = 0
    for layer in range(n_layers + 1):
        if layer > 0:
            if entanglement == 'full':
                pairs = [(i, j) for i in range(qubit_num) for j in range(i+1, qubit_num)]
            else:
                pairs = [(i, i+1) for i in range(qubit_num - 1)]
                if entanglement == 'circular' and qubit_num > 2:
                    pairs.append((qubit_num - 1, 0))
            for i, j in pairs:
                CNOT(circuit, i, j)
        for q in range(qubit_num):
            RY(circuit, q, theta[k])
            k += 1
            if rotation == 'RYRZ':
                RZ(circuit, q, theta[k])
                k += 1
    return circuit

class VQE:
    def __init__(self, hamiltonian, n_layers=2, rotation='RY', entanglement='linear',
                 optimizer='adam', lr=0.05, iterations=200, seed=None):
        """
        Parameters:
        -----------
        hamiltonian : list of (coefficient, pauli string)
        n_layers : int, number of entangling layers of the hardware-efficient ansatz
        rotation : 'RY' or 'RYRZ'
        entanglement : 'linear', 'circular' or 'full'
        optimizer : 'adam' (parameter-shift gradient) or 'spsa'
        """
        self.hamiltonian = hamiltonian
        self.qubit_num = num_qubits(hamiltonian)
        self.n_layers = n_layers
        self.rotation = rotation
        self.entanglement = entanglement
        self.optimizer = optimizer
        self.lr = lr
        self.iterations = iterations
        self.rng = np.random.default_rng(seed)
        self.n_params = ansatz_num_params(self.qubit_num, n_layers, rotation)

    def circuit(self, theta):
        return hardware_efficient_ansatz(theta, self.qubit_num, self.n_layers, self.rotation, self.entanglement)

    def energy(self, theta):
        return expectation(self.circuit(theta), self.hamiltonian)

    def run(self, theta=None):
        """minimize the energy, return self (results in self.energy_, self.theta_, self.history_)"""
        if theta is None:
            theta = self.rng.uniform(-0.1, 0.1, self.n_params)
        if self.optimizer == 'spsa':
            self.theta_, self.history_ = spsa(self.energy, theta, iterations=self.iterations,
                                              seed=int(self.rng.integers(1 << 31)))
        else:
            self.theta_, self.history_ = adam(self.energy, theta, parameter_shift_gradient,
                                              lr=self.lr, iterations=self.iterations)
        self.energy_ = self.energy(self.theta_)
        self.state_ = self.circuit(self.theta_)
        return self
