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
