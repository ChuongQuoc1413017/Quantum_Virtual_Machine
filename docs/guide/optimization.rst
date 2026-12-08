.. _quantum-optimization-qsunqoptimization:

Quantum optimization (``Qsun.Qoptimization``)
=============================================

+------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------+
| Module                 | Main functions / classes                                                                                                                                | Content                                                                                                        |
+========================+=========================================================================================================================================================+================================================================================================================+
| ``Qhamiltonian``       | ``expectation``, ``ground_state``, ``diagonal``, ``transverse_field_ising``, ``heisenberg``, ``ising_hamiltonian``                                      | Hamiltonians as lists of Pauli terms ``[(coefficient, 'XZI'), ...]``                                           |
+------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------+
| ``Qoptimizers``        | ``parameter_shift_gradient``, ``finite_difference_gradient``, ``adam``, ``gradient_descent``, ``spsa``                                                  | Gradients and classical optimizers                                                                             |
+------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------+
| ``Qvqe``               | ``VQE``, ``hardware_efficient_ansatz``                                                                                                                  | Variational Quantum Eigensolver                                                                                |
+------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------+
| ``Qqubo``              | ``qubo_diagonal``, ``qubo_to_ising``, ``maxcut_qubo``, ``number_partitioning_qubo``, ``brute_force``, ``grover_adaptive_search``, ``quantum_annealing`` | QUBO problems and QUBO-based algorithms                                                                        |
+------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------+
| ``Qqaoa``              | ``QAOA``                                                                                                                                                | Quantum Approximate Optimization Algorithm                                                                     |
+------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------+
| ``Qwalk_optimization`` | ``QWOA``, ``ctqw_complete``, ``ctqw_hypercube``, ``ctqw_cycle``                                                                                         | Quantum Walk Optimization Algorithm, also for constrained problems (walk restricted to the feasible solutions) |
+------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------+

.. code:: python

   from Qsun.Qoptimization import (VQE, transverse_field_ising, ground_state, QAOA, QWOA, maxcut_qubo,
                                   qubo_diagonal, brute_force, grover_adaptive_search, quantum_annealing)

   # VQE: ground state of a 4-qubit transverse-field Ising chain
   hamiltonian = transverse_field_ising(4, J=1.0, h=1.0)
   vqe = VQE(hamiltonian, n_layers=3, iterations=150, seed=0).run()
   print(vqe.energy_, ground_state(hamiltonian)[0])            # -4.744 vs exact -4.759

   # Max-Cut on a 5-node graph as a QUBO
   edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (3, 4), (4, 1)]
   Q = maxcut_qubo(5, edges)
   print(brute_force(Q))                             # optimal cuts and cost -6
   qaoa = QAOA(qubo_diagonal(Q), p=3, iterations=80, seed=0).run()
   print(qaoa.best_bitstring_, qaoa.approximation_ratio_, qaoa.success_probability_)
   qwoa = QWOA(qubo_diagonal(Q), p=3, graph='complete', iterations=80, seed=0).run()
   print(grover_adaptive_search(Q, seed=0)['bitstring'])
   print(quantum_annealing(Q, total_time=50, steps=200)[1:])   # (best bitstring, probability of an optimum)
