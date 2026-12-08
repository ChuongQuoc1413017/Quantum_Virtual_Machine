.. _quantum-verification-qsunqverify:

Quantum verification (``Qsun.Qverify``)
=======================================

A simulator says which state a circuit produces. Verification asks whether a state, circuit, channel or algorithm **does what its specification says**. It also asks how confident we can be from a **finite number of measurements**. Every test returns a ``VerificationResult``, which holds:

- the verdict;
- the estimate;
- a confidence interval and the confidence :math:`1-\delta`;
- the number of samples;
- the data needed to reproduce it (seed, versions).

+-----------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------+
| Module                | Main functions                                                                                                                                                                                                    | Guarantee                                            |
+=======================+===================================================================================================================================================================================================================+======================================================+
| ``Qstate_verify``     | ``fidelity``, ``trace_distance``, ``verify_state``, ``verify_stabilizers``, ``ghz_witness``, ``local_distance``                                                                                                   | Exact (within the simulator)                         |
+-----------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------+
| ``Qcircuit_verify``   | ``circuit_unitary``, ``circuit_equivalence`` (``'unitary'``, ``'basis'``, ``'random'``), ``process_fidelity``, ``hoare_triple``, ``assert_state``                                                                 | Exact, or probabilistic with random inputs           |
+-----------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------+
| ``Qstatistics``       | ``measure_pauli``, ``direct_fidelity_estimation``, ``stabilizer_test``, ``classical_shadow``, ``shadow_expectation``, ``fidelity_test``, ``distribution_test``, ``hoeffding_samples``, ``samples_to_distinguish`` | Confidence :math:`1-\delta` from finite shots        |
+-----------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------+
| ``Qchannel_verify``   | ``choi_matrix``, ``chi_matrix``, ``process_fidelity``, ``average_gate_fidelity``, ``diamond_distance``, ``circuit_choi``, ``verify_channel``                                                                      | Exact, or rigorous bounds                            |
+-----------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------+
| ``Qalgorithm_verify`` | ``verify_qft``, ``verify_grover``, ``verify_phase_estimation``, ``verify_teleportation``, ``verify_vqe``, ``linear_xeb``                                                                                          | Specification of each algorithm                      |
+-----------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------+
| ``Qbenchmark``        | ``benchmark_methods``, ``cross_check`` (Qiskit through OpenQASM), ``report``                                                                                                                                      | Accuracy, cost, false acceptance and false rejection |
+-----------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------+

.. code:: python

   import numpy as np
   from Qsun.Qcircuit import Qubit
   from Qsun.Qgates import H, CNOT, CPhase
   from Qsun.Qverify import (verify_state, circuit_equivalence, depolarized_state, direct_fidelity_estimation,
                             stabilizer_test, fidelity_test, diamond_distance, verify_grover)
   from Qsun.Qnoise import coherent_rotation, depolarizing

   ghz = np.zeros(8); ghz[[0, 7]] = 2**-0.5
   c = Qubit(3); H(c, 0); CNOT(c, 0, 1); CNOT(c, 1, 2)
   print(verify_state(c, ghz))                                       # exact

   cz, identity = (lambda w: CPhase(w, 0, 1, np.pi)), (lambda w: None)
   print(circuit_equivalence(cz, identity, 2, method='basis'))       # ACCEPTED: basis inputs miss relative phases
   print(circuit_equivalence(cz, identity, 2, method='random', seed=0))   # REJECTED

   device = depolarized_state(ghz, 0.1)                              # a 'device' with fidelity 0.9125
   print(direct_fidelity_estimation(device, ghz, epsilon=0.05, delta=0.05, seed=0)['fidelity'])
   print(stabilizer_test(device, ['XXX', 'ZZI', 'IZZ'], epsilon=0.05, delta=0.05, seed=0))
   print(fidelity_test(device, ghz, threshold=0.85, method='shadow', seed=0))

   print(diamond_distance(coherent_rotation('Z', 0.1), np.eye(2))['value'])   # 0.0999: coherent errors add up
   print(diamond_distance(depolarizing(0.0025), np.eye(2))['value'])          # 0.0037 for the same average fidelity
   print(verify_grover(6, [5, 40], shots=4000, seed=0))

Notes:

- **Exact vs statistical.** An exact verdict holds within the simulator's model. A statistical verdict holds with probability at least :math:`1-\delta` for independent, identically prepared copies. Neither proves that a real device is correct.
- **Basis inputs prove nothing.** Agreement on computational-basis inputs does not show two circuits are equal: relative phases are invisible there. Use ``'unitary'`` or ``'random'``.
- **Use an independent reference.** Agreement of Qsun with itself proves nothing. ``cross_check`` runs the same circuit in Qiskit through OpenQASM.

Further reading: Eisert et al., Nat. Rev. Phys. 2, 382 (2020); Kliesch and Roth, PRX Quantum 2, 010201 (2021); Flammia and Liu, PRL 106, 230501 (2011); Pallister, Linden, Montanaro, PRL 120, 170502 (2018); Huang, Kueng, Preskill, Nat. Phys. 16, 1050 (2020); Watrous, *The Theory of Quantum Information* (2018).
