# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

Qsun.Qdata.Quantum: complexity metrics of quantum data (one state, an ensemble of states, or classical data
embedded into states)
    Qcorrelators  : PauliZExpectation, ConnectedCorrelator (n-body <Z...Z> and connected correlators)
    Qentanglement : entanglement_entropy, quantum_mutual_information, total_correlation, reduced_density_matrix,
                    EntanglementEntropy
    Qresources    : stabilizer_magic, collective_spin_qfi, mps_bond_dimension, mps_bond_entropy
    Qensemble     : fidelity_kernel, kernel_effective_rank, ensemble_entanglement, ensemble_total_correlation,
                    ensemble_magic, ensemble_qfi, ensemble_bond_dimension, fubini_study_persistence,
                    ensemble_expressibility, quantum_complexity_profile
    Qembedding    : encode, encode_dataset, prepare_features, lightcone_width, interaction_vector, ENCODINGS
    circuit-level : expressibility, entangling_capability, gradient_variance, barren_plateau_scan (from Qanalysis:
                    expressibility of a parameterized circuit and barren-plateau sensitivity Var(dC/dtheta))

Reference: C. Pere, Does data complexity predict quantum advantage? arXiv:2509.16410 (2025)
"""
from Qsun.Qdata.Quantum.Qcorrelators import PauliZExpectation, ConnectedCorrelator
from Qsun.Qdata.Quantum.Qentanglement import (state_vector, reduced_density_matrix, entanglement_entropy,
                                              quantum_mutual_information, total_correlation, EntanglementEntropy)
from Qsun.Qdata.Quantum.Qresources import stabilizer_magic, collective_spin_qfi, mps_bond_dimension, mps_bond_entropy
from Qsun.Qdata.Quantum.Qensemble import (ensemble_states, fidelity_kernel, kernel_effective_rank, ensemble_entanglement,
                                          ensemble_total_correlation, ensemble_magic, ensemble_qfi,
                                          ensemble_bond_dimension, fubini_study_distances, fubini_study_persistence,
                                          ensemble_expressibility, quantum_complexity_profile)
from Qsun.Qdata.Quantum.Qembedding import (ENCODINGS, encode, encode_dataset, prepare_features, lightcone_width,
                                           interaction_vector)
from Qsun.Qanalysis.Qexpressibility import expressibility, entangling_capability, gradient_variance, barren_plateau_scan
