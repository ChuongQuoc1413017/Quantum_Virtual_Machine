# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Quantum Fourier Transform (QFT) and its inverse
    QFT|x> = 1/sqrt(2**m) sum_y exp(2*pi*i*x*y/2**m) |y>
qubits[0] is the most significant bit of the register (same convention as Qsun).

Reference: M. A. Nielsen and I. L. Chuang, Quantum Computation and Quantum Information, Section 5.1
"""
import numpy as np
from Qsun.Qgates import H, CPhase, SWAP

def QFT(wavefunction, qubits=None, swap=True):
    """Quantum Fourier Transform on the register qubits (default: all qubits)"""
    if qubits is None:
        qubits = list(range(wavefunction.qubit_num))
    qubits = list(qubits)
    m = len(qubits)
    for j in range(m):
        H(wavefunction, qubits[j])
        for k in range(j+1, m):
            CPhase(wavefunction, qubits[k], qubits[j], np.pi/2**(k-j))
    if swap:
        for j in range(m//2):
            SWAP(wavefunction, qubits[j], qubits[m-1-j])

def IQFT(wavefunction, qubits=None, swap=True):
    """Inverse Quantum Fourier Transform on the register qubits (default: all qubits)"""
    if qubits is None:
        qubits = list(range(wavefunction.qubit_num))
    qubits = list(qubits)
    m = len(qubits)
    if swap:
        for j in range(m//2):
            SWAP(wavefunction, qubits[j], qubits[m-1-j])
    for j in reversed(range(m)):
        for k in reversed(range(j+1, m)):
            CPhase(wavefunction, qubits[k], qubits[j], -np.pi/2**(k-j))
        H(wavefunction, qubits[j])
