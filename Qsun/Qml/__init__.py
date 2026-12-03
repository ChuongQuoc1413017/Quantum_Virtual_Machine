# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Qsun.Qml: quantum machine learning algorithms built on Qsun
    Qkernel_methods : quantum (fidelity) kernel, kernel-target alignment, quantum kernel ridge regression
    Qsvm            : QSVC, quantum support vector classifier (SMO or least-squares SVM)
    Qnn             : QNN, variational quantum neural network (classification / regression, parameter shift)
    Qpca            : QPCA, quantum principal component analysis (phase estimation on the density matrix)
    Qreservoir      : QuantumReservoir, quantum reservoir computing / extreme learning machine
"""
from Qsun.Qml.Qkernel_methods import (feature_states, quantum_kernel_matrix, center_kernel,
                                      kernel_target_alignment, QuantumKernelRidge)
from Qsun.Qml.Qsvm import QSVC, smo
from Qsun.Qml.Qnn import QNN
from Qsun.Qml.Qpca import QPCA, density_matrix
from Qsun.Qml.Qreservoir import QuantumReservoir
