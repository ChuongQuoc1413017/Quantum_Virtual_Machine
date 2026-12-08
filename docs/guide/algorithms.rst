.. _quantum-algorithms-qsunqalgorithms:

Quantum algorithms (``Qsun.Qalgorithms``)
=========================================

+------------------------+--------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------------+
| Module                 | Functions                                                                                        | Algorithm                                                                                                            |
+========================+==================================================================================================+======================================================================================================================+
| ``Qfourier``           | ``QFT``, ``IQFT``                                                                                | Quantum Fourier Transform on all qubits or on a sub-register                                                         |
+------------------------+--------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------------+
| ``Qphase_estimation``  | ``QPE``, ``estimate_phase``                                                                      | Quantum Phase Estimation of any unitary matrix                                                                       |
+------------------------+--------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------------+
| ``Qgrover``            | ``grover``, ``grover_search``, ``phase_oracle``, ``diffusion``, ``optimal_iterations``           | Grover search with one or many marked items                                                                          |
+------------------------+--------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------------+
| ``Qoracles``           | ``deutsch_jozsa``, ``bernstein_vazirani``, ``function_oracle``                                   | One-query oracle algorithms                                                                                          |
+------------------------+--------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------------+
| ``Qshor``              | ``shor``, ``order_finding``, ``order_finding_circuit``, ``modular_multiplication``               | Shor factoring (quantum order finding + continued fractions)                                                         |
+------------------------+--------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------------+
| ``Qmonte_carlo``       | ``amplitude_estimation``, ``monte_carlo_expectation``                                            | Quantum Monte Carlo: E[f] with amplitude estimation, a quadratic speed-up over classical sampling                    |
+------------------------+--------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------------+
| ``Qhhl``               | ``hhl``, ``hhl_circuit``                                                                         | HHL linear-system solver: phase estimation of e^{iAt}, eigenvalue-controlled rotation, uncomputation, post-selection |
+------------------------+--------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------------+
| ``Qsignal_processing`` | ``qsp_phases``, ``qsp_polynomial``, ``qsp_circuit``, ``qsp_unitary``, ``chebyshev_coefficients`` | Quantum Signal Processing: phases for a target polynomial, its response, and the one-qubit circuit                   |
+------------------------+--------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------------+
| ``Qsvt``               | ``block_encoding``, ``qsvt_transform``, ``qsvt_circuit``, ``qsvt_linear_solver``                 | Quantum Singular Value Transformation of a block-encoded matrix, and a QSVT linear solver                            |
+------------------------+--------------------------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------------+

.. code:: python

   from Qsun.Qalgorithms import QFT, estimate_phase, grover_search, deutsch_jozsa, bernstein_vazirani, shor

   # QFT on qubits 0..3 of a 5-qubit circuit
   circuit = Qubit(5)
   QFT(circuit, [0, 1, 2, 3])

   # Phase estimation: U = diag(1, e^{2 pi i 5/16}), eigenstate |1>, 4 counting qubits
   phase, probs = estimate_phase(np.diag([1, np.exp(2j*np.pi*5/16)]), [0, 1], n_count=4)
   print(phase)                                     # 0.3125

   # Grover: find '10110011' among 2**8 items
   states, counts, success = grover_search(8, ['10110011'])
   print(states[np.argmax(counts)], success)        # 10110011 0.9999...

   # Deutsch-Jozsa and Bernstein-Vazirani
   print(deutsch_jozsa(6, lambda x: bin(x).count('1') % 2)[0])   # balanced
   print(bernstein_vazirani('1011001')[0])                      # 1011001

   # Shor: factor 21 (15 qubits: 10 counting + 5 work)
   print(shor(21, seed=1))                          # (3, 7)

   # Quantum Monte Carlo: E[f(x)] for x ~ discretized Gaussian on 16 points, f in [0, 1]
   from Qsun.Qalgorithms import monte_carlo_expectation
   x = np.linspace(-3, 3, 16)
   estimate, probs, _ = monte_carlo_expectation(np.exp(-x**2/2), (x + 3)/6, n_count=8)
   print(estimate)                                  # ~0.5 (exact 0.5)

   # HHL: A x = b with eigenvalues 1 and 2 (exact on a 4-qubit clock), 6 qubits in total
   from Qsun.Qalgorithms import hhl, qsp_phases, qsp_polynomial, qsvt_transform, qsvt_linear_solver
   result = hhl([[1.5, 0.5], [0.5, 1.5]], [1, 0], n_clock=4)
   print(result['x'].real, result['fidelity'])     # [ 0.75 -0.25] 1.0

   # QSP: phases whose response has real part 0.8 cos(3x) (degree 20)
   phases, error = qsp_phases(lambda x: 0.8*np.cos(3*x), 20)
   print(qsp_polynomial(phases, 0.5).real)          # [0.0566...] = 0.8 cos(1.5)

   # QSVT: cos(3 H/||H||) of a Hermitian matrix with 20 queries to its block encoding, and a QSVT linear solver
   H_matrix = np.array([[1.0, 0.3], [0.3, -0.5]])
   print(qsvt_transform(H_matrix, lambda x: 0.8*np.cos(3*x), 20).real)
   print(qsvt_linear_solver([[1.5, 0.5], [0.5, 1.5]], [1, 0])['x'].real)   # ~[ 0.75 -0.25]

Conventions:

- ``QFT|x> = 2^{-m/2} Σ_y e^{2πixy/2^m}|y>``, which equals ``sqrt(2**m) * np.fft.ifft``.
- In ``QPE`` and Shor, the counting register is qubits ``0..n_count-1``, and the target/work register is the last qubits.
- Shor's quantum part needs ``3·⌈log2 N⌉`` qubits. For example, order finding for N = 143 uses 24 qubits and takes about 4 s.
- HHL uses qubit 0 as the rotation ancilla, then the clock register, then the system. A non-Hermitian A is replaced by its Hermitian dilation ``[[0, A], [A†, 0]]``. By default, t maps the largest \|eigenvalue\| to a quarter of the clock range.
- QSP uses the W convention ``W(x) = exp(i arccos(x) X)``, so ``qsp_phases(f, d)`` returns d + 1 phases with Re⟨0|U_Φ(x)|0⟩ = f(x). f needs the parity of d and \|f\| < 1. ``w_to_reflection`` converts the phases to the reflection convention used by QSVT.
- In QSVT, the block-encoding ancilla is the most significant qubit. ``qsvt_circuit(..., real_part=True)`` adds one more qubit in front of it, which averages the sequences for Φ and −Φ to keep the real part f.
