# -*- coding: utf-8 -*-
"""
Qsun: an open-source Quantum Virtual Machine using NumPy

Updated on Thursday Dec 03, 2026: Qsun 2.0
    - vectorized, in-place gates (much faster, about 28 qubits on a 16 GB laptop)
    - general Unitary / CUnitary / Permutation gates, register measurement
    - new sub-package Qsun.Qalgorithms (QFT, QPE, Grover, Shor, Deutsch-Jozsa, Bernstein-Vazirani, Quantum Monte Carlo)
    - new sub-package Qsun.Qoptimization (VQE, QAOA, QUBO, Grover Adaptive Search, quantum annealing, QWOA)
    - new sub-package Qsun.Qml (quantum kernels, QSVM, QNN, QPCA, quantum reservoir computing)
    - new sub-package Qsun.Qnoise (noise channels, noise models, trajectory / density-matrix simulation, mitigation)
    - new sub-package Qsun.Qanalysis (resource theory and complexity theory analysis of algorithms)
    - new sub-package Qsun.Qfinance (option pricing, portfolio optimization, market risk, credit risk)
"""
__version__ = '2.0.0'
