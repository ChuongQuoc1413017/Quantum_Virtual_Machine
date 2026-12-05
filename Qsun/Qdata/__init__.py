# -*- coding: utf-8 -*-
"""
Created on Thu Jun 29 11:30:23 2021 (module Qsun/Qdata.py); sub-package since Saturday Dec 05, 2026

Qsun.Qdata: data complexity metrics
    Classical : metrics of a classical dataset X (geometry, information, algorithmic, topology, profile v(D))
    Quantum   : metrics of quantum states and ensembles, and of classical data embedded into states (q(D, phi))

Every name of the former module Qsun/Qdata.py is still importable from Qsun.Qdata:
    intrinsic_dim_from_cov, sepctral_complex_kernel, kolmogorov_complex             (now in Qdata.Classical)
    PauliZExpectation, ConnectedCorrelator, EntanglementEntropy                     (now in Qdata.Quantum)

Reference: C. Pere, Does data complexity predict quantum advantage? A framework, a pre-specified test, and an
           attribution of the measured edge, arXiv:2509.16410 (2025)
"""
from Qsun.Qdata import Classical, Quantum
from Qsun.Qdata.Classical import intrinsic_dim_from_cov, sepctral_complex_kernel, kolmogorov_complex
from Qsun.Qdata.Quantum import PauliZExpectation, ConnectedCorrelator, EntanglementEntropy
