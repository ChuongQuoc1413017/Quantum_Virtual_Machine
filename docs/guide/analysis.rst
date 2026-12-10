.. _algorithm-analysis-qsunqanalysis:

Algorithm analysis (``Qsun.Qanalysis``)
=======================================

Quantum algorithms are powered by **resources** (entanglement, coherence and magic, i.e. non-stabilizerness), and their value is measured by **complexity**: how much they cost compared with the best classical method. This sub-package measures both.

+---------------------+------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| Module              | Main functions                                                                                                                                       | Content                                                                                                                                                                                                                                                                                        |
+=====================+======================================================================================================================================================+================================================================================================================================================================================================================================================================================================+
| ``Qentanglement``   | ``entanglement_entropy``, ``schmidt_rank``, ``negativity``, ``log_negativity``, ``meyer_wallach``, ``concurrence``, ``entanglement_profile``         | Entanglement of a state across cuts, between pairs, and globally                                                                                                                                                                                                                               |
+---------------------+------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| ``Qresources``      | ``l1_coherence``, ``relative_entropy_coherence``, ``participation_ratio``, ``pauli_spectrum``, ``stabilizer_renyi_entropy``, ``is_stabilizer_state`` | Coherence and magic. Magic (non-stabilizerness) is the resource Clifford circuits lack                                                                                                                                                                                                         |
+---------------------+------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| ``Qcircuit_cost``   | ``circuit_resources``                                                                                                                                | Gate counts, depth, 2-qubit depth, parameters, Clifford vs non-Clifford gates, T-count estimate, connectivity                                                                                                                                                                                  |
+---------------------+------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| ``Qcomplexity``     | ``simulation_cost``, ``query_complexity``, ``complexity_profile``, ``fit_scaling``, ``COMPLEXITY_CLASSES``                                           | Classical-simulation cost of every ``Qsimulator`` method (state vector, stabilizer, Clifford+T, MPS, sparse) estimated from the gate log, plus the theoretical stabilizer-rank cost, quantum vs classical queries, speed-up type and caveats for 16 algorithms, polynomial vs exponential fits |
+---------------------+------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| ``Qexpressibility`` | ``expressibility``, ``entangling_capability``, ``gradient_variance``, ``barren_plateau_scan``                                                        | Diagnostics of variational circuits                                                                                                                                                                                                                                                            |
+---------------------+------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| ``Qlie_algebra``    | ``DynamicalLieAlgebra``, ``lie_closure``, ``lie_algebraic_variance``, ``dla_scan``                                                                   | Dynamical Lie algebras of parameterized circuits: Lie closure, controllability, center and simple ideals, g-purity, Lie-algebraic variance (barren plateaus)                                                                                                                                   |
+---------------------+------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+

.. code:: python

   from Qsun.Qanalysis import (entanglement_entropy, meyer_wallach, stabilizer_renyi_entropy, circuit_resources,
                               simulation_cost, query_complexity, complexity_profile, barren_plateau_scan)
   from Qsun.Qcircuit import Qubit
   from Qsun.Qgates import H, CNOT, T

   ghz = Qubit(4)
   H(ghz, 0)
   for q in range(1, 4):
       CNOT(ghz, 0, q)
   print(entanglement_entropy(ghz, [0, 1]), meyer_wallach(ghz))   # 1.0 1.0
   print(stabilizer_renyi_entropy(ghz))                            # 0.0: GHZ is a stabilizer state
   print(simulation_cost(ghz)['cheapest_method'])                  # 'stabilizer' (Gottesman-Knill)

   magic = Qubit(1); H(magic, 0); T(magic, 0)
   print(stabilizer_renyi_entropy(magic))                          # log2(4/3) = 0.415

   print(circuit_resources(ghz)['t_count_estimate'])              # 0
   print(query_complexity('grover', n=20))                         # 804 quantum vs ~524288 classical queries
   print(complexity_profile('shor')['speedup'])
   print(barren_plateau_scan([2, 4, 6], cost='global', n_samples=100)['variance'])   # shrinks with n

Dynamical Lie algebras (``Qlie_algebra``)
-----------------------------------------

A circuit :math:`U(\theta) = \prod_k e^{-i\theta_k H_k}` can only reach the Lie group of its **dynamical Lie algebra** (DLA) :math:`\mathfrak g = \langle iH_1, \dots, iH_m \rangle_{\mathrm{Lie}}`, the span of the generators and all their nested commutators. The DLA decides:

- **controllability**: :math:`\mathfrak g = \mathfrak{su}(2^n)`, dimension :math:`4^n - 1`;
- **barren plateaus**: for deep circuits, :math:`\mathrm{Var}[\ell] = \sum_j P_{\mathfrak g_j}(\rho) P_{\mathfrak g_j}(O) / \dim \mathfrak g_j` over the simple ideals :math:`\mathfrak g_j` (Ragone et al. 2024), exact when :math:`O` or :math:`\rho` lies in :math:`i\mathfrak g`;
- **classical simulability**: a DLA of polynomial dimension allows Lie-algebraic simulation.

Generators are Hamiltonians in the Qsun format ``[(coefficient, 'pauli string'), ...]`` or Pauli strings. Brackets use exact Pauli algebra on bit masks. When every generator is a single Pauli string, the DLA basis stays made of Pauli strings, for any number of qubits. The simple ideals come from the adjoint representation. Each ideal is named from its dimension and rank: su, so, sp, or an exceptional algebra.

.. code:: python

   import numpy as np
   from Qsun.Qanalysis import (DynamicalLieAlgebra, ansatz_generators, lie_algebraic_variance, dla_circuit,
                               dla_scan)
   from Qsun.Qmeas import pauli_string_expectation

   tfim = ansatz_generators('tfim', 4)                 # Z_i Z_i+1 and X_i, one parameter each
   dla = DynamicalLieAlgebra(tfim)
   print(dla.dimension, dla.summary()['structure'])   # 28 so(8): free fermions, dim n(2n-1)
   print(DynamicalLieAlgebra(ansatz_generators('hea', 3)).is_controllable())   # True: su(8)
   print(DynamicalLieAlgebra(ansatz_generators('xy', 4)).summary()['structure'])  # su(4) + u(1)

   gens = ansatz_generators('tfim', 3)
   prediction = lie_algebraic_variance(np.eye(8)[0], 'ZZI', gens)               # 2/15, exact
   samples = [pauli_string_expectation(dla_circuit(np.random.uniform(0, 2*np.pi, 30*len(gens)), gens), 'ZZI')
              for _ in range(1000)]
   print(prediction['variance'], np.var(samples))     # about 0.133 both

   print(dla_scan('tfim', [2, 3, 4, 5, 6])['growth'])  # 'polynomial': no barren plateau from the DLA
   print(dla_scan('hea', [1, 2, 3, 4])['growth'])      # 'exponential': su(2^n)
