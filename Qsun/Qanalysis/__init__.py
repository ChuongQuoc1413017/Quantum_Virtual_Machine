# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Qsun.Qanalysis: analysis of quantum algorithms with quantum resource theory and quantum complexity theory
    Qentanglement   : Schmidt rank, entanglement entropy (Renyi), negativity, Meyer-Wallach, concurrence, profile
    Qresources      : coherence (l1, relative entropy), participation ratio, magic (Pauli spectrum,
                      stabilizer Renyi entropy, stabilizer-state test)
    Qcircuit_cost   : gate counts, depth, Clifford / non-Clifford, T-count estimate, connectivity
    Qcomplexity     : classical simulation cost, query complexity, complexity profiles, scaling fits, complexity classes
    Qexpressibility : expressibility, entangling capability, gradient variance, barren-plateau scan
    Qlie_algebra    : dynamical Lie algebras of parameterized circuits (Lie closure, center, simple ideals,
                      controllability, g-purity, Lie-algebraic variance / barren plateaus, ansatz generators, scans)
                      (Updated on Thursday Dec 10, 2026)
"""
from Qsun.Qanalysis.Qentanglement import (schmidt_coefficients, schmidt_rank, reduced_density_matrix, entanglement_entropy,
                                          negativity, log_negativity, meyer_wallach, concurrence, entanglement_profile)
from Qsun.Qanalysis.Qresources import (l1_coherence, relative_entropy_coherence, participation_ratio, pauli_spectrum,
                                       stabilizer_renyi_entropy, is_stabilizer_state)
from Qsun.Qanalysis.Qcircuit_cost import circuit_resources
from Qsun.Qanalysis.Qcomplexity import (simulation_cost, query_complexity, complexity_profile, fit_scaling,
                                        COMPLEXITY_CLASSES)
from Qsun.Qanalysis.Qexpressibility import (expressibility, entangling_capability, gradient_variance,
                                            barren_plateau_scan)
from Qsun.Qanalysis.Qlie_algebra import (lie_bracket, lie_closure, dla_dimension, DynamicalLieAlgebra,
                                        lie_algebraic_variance, simple_lie_algebra_names, ansatz_generators,
                                        dla_circuit, dla_scan)
