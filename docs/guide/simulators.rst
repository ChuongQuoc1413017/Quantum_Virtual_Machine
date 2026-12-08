.. _simulators-qsunqsimulator:

Simulators (``Qsun.Qsimulator``)
================================

A state vector needs 16·2ⁿ bytes, so it stops at about 30 qubits. Many circuits have structure that a different simulator can exploit. ``Qsimulator`` provides five simulators behind the same interface, and ``simulate`` picks the cheapest one for each circuit.

+------------------+-----------------------------------------------+-----------------------------------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------------------------------------------+
| Method           | Class                                         | Best for                                                                                      | Cost                                                                                                                                                |
+==================+===============================================+===============================================================================================+=====================================================================================================================================================+
| ``state_vector`` | ``StateVectorSimulator``                      | any circuit up to about 30 qubits                                                             | 16·2ⁿ bytes, ~2ⁿ operations per gate                                                                                                                |
+------------------+-----------------------------------------------+-----------------------------------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------------------------------------------+
| ``stabilizer``   | ``CliffordTSimulator(n, clifford_only=True)`` | Clifford circuits (H, S, CNOT, CZ, SWAP, iSWAP, Paulis, rotations by multiples of π/2), any n | O(n) per gate (Gottesman–Knill)                                                                                                                     |
+------------------+-----------------------------------------------+-----------------------------------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------------------------------------------+
| ``clifford_t``   | ``CliffordTSimulator``                        | Clifford circuits with a few T gates or other small non-Clifford gates, any n                 | the state is Σ c_b Q_b \|S⟩: Pauli operators on one stabilizer state; each T doubles the number of terms (≤ 2ᵗ), and Clifford gates never add terms |
+------------------+-----------------------------------------------+-----------------------------------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------------------------------------------+
| ``mps``          | ``MPSSimulator``                              | low-entanglement circuits (shallow, 1D, product-like), hundreds of qubits                     | O(n χ²) memory and O(χ³) per gate for bond dimension χ; truncation with ``max_bond`` and ``cutoff``                                                 |
+------------------+-----------------------------------------------+-----------------------------------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------------------------------------------+
| ``sparse``       | ``SparseSimulator``                           | nearly classical circuits (reversible arithmetic, oracles, few Hadamards), up to 62 qubits    | O(number of non-zero amplitudes) per gate                                                                                                           |
+------------------+-----------------------------------------------+-----------------------------------------------------------------------------------------------+-----------------------------------------------------------------------------------------------------------------------------------------------------+

.. code:: python

   from Qsun.Qgates import H, CNOT, T
   from Qsun.Qsimulator import Circuit, simulate

   c = Circuit(300)                     # lazy: only the gate list is stored
   H(c, 0)                              # the usual Qsun gates record on it
   for q in range(299):
       CNOT(c, q, q + 1)
   T(c, 0)

   result = simulate(c)                 # method='auto': cheapest exact simulator from Qanalysis.simulation_cost
   print(result.chosen_method)          # 'mps': bond dimension 2 (clifford_t, with 2 stabilizer terms, is close)
   print(result.expectation('X'*300))   # 0.7071... = cos(pi/4)
   print(result.sample(5, seed=0))      # (['000...0', '111...1'], counts)
   print({m: v['operations'] for m, v in result.cost['methods'].items() if v.get('applicable')})

   mps = simulate(c, 'mps', max_bond=64) # force a method; every result has amplitude, probability, sample,
   print(mps.bond_dimensions()[:5])      # expectation, statevector (small n) and its own diagnostics

Notes:

- **Choosing a method.** ``Qanalysis.simulation_cost(circuit)`` now estimates the memory and number of operations of every simulator from the gate log alone, before anything is simulated. It works on a lazy ``Circuit`` or on a circuit already run. It uses:

  - whether each gate is Clifford, from its matrix;
  - the number of Pauli terms of each non-Clifford gate;
  - an operator-Schmidt-rank bound on the MPS bond dimension across every cut;
  - the growth of the number of non-zero amplitudes.

  ``cheapest_method`` is the cheapest exact method that fits in ``max_memory``. ``cheapest_any_method`` also allows a truncated MPS. These are upper bounds: interference can make the real cost lower.

- **Lazy circuits.** A gate called on a ``Circuit`` is written to its log in the same format as on a real circuit, so drawings, ``circuit_resources`` and ``Qnoise`` work on it. ``Circuit.from_wavefunction(circuit)`` copies the log of a circuit that was already built. Functions that read amplitudes directly (for example Grover's ``phase_oracle``) need a real state vector.

- **Global phase.** The stabilizer and Clifford+T simulators are exact up to a global phase. Clifford+T sampling enumerates the support of the state, so it is limited when the support is huge; amplitudes and Pauli expectations work for any n.

- **Cost of the recording hook.** Gates on ordinary circuits are about 0.25 µs slower per call (about 6% on 4 qubits), because each one checks whether its circuit is lazy.
