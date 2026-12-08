.. _noise-qsunqnoise:

Noise (``Qsun.Qnoise``)
=======================

+------------------+--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------+
| Module           | Main functions / classes                                                                                                                                                                   | Content                                                                                                                      |
+==================+============================================================================================================================================================================================+==============================================================================================================================+
| ``Qchannels``    | ``bit_flip``, ``phase_flip``, ``pauli_channel``, ``depolarizing``, ``amplitude_damping``, ``phase_damping``, ``thermal_relaxation``, ``coherent_rotation``, ``unitary_error``, ``compose`` | Quantum channels as Kraus operators (checked to be trace preserving)                                                         |
+------------------+--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------+
| ``Qnoise_model`` | ``NoiseModel``                                                                                                                                                                             | Errors after chosen gates (``'all'``, ``'single'``, ``'two'`` or gate names), on all or selected qubits, plus readout errors |
+------------------+--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------+
| ``Qtrajectory``  | ``run_trajectories``, ``Qubit(n, noise=model)``                                                                                                                                            | Monte Carlo wavefunction simulation: memory 2^n, scales to many qubits                                                       |
+------------------+--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------+
| ``Qdensity``     | ``density_matrix``, ``DensityMatrix``                                                                                                                                                      | Exact noisy density matrix of any Qsun circuit (replay of its gate log), up to about 12 qubits                               |
+------------------+--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------+
| ``Qreadout``     | ``apply_readout_error``, ``measure_noisy``, ``mitigate_readout``                                                                                                                           | Measurement errors and their correction                                                                                      |
+------------------+--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------+
| ``Qmitigation``  | ``zero_noise_extrapolation``, ``extrapolate``                                                                                                                                              | Zero-noise extrapolation                                                                                                     |
+------------------+--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------------------------------------------+

.. code:: python

   from Qsun.Qmeas import pauli_string_expectation
   from Qsun.Qnoise import (NoiseModel, depolarizing, thermal_relaxation, density_matrix, run_trajectories,
                            measure_noisy, mitigate_readout, counts_to_probabilities, zero_noise_extrapolation)

   model = NoiseModel(seed=0)
   model.add_all_qubit_error(depolarizing(0.01), ['single'])              # after every 1-qubit gate
   model.add_all_qubit_error(depolarizing(0.05, 2), ['CX'])                # 2-qubit error after every CNOT
   model.add_all_qubit_error(thermal_relaxation(T1=50, T2=30, time=0.5), ['all'])
   model.add_readout_error(p01=0.02, p10=0.05)

   bell = Qubit(2); H(bell, 0); CNOT(bell, 0, 1)                          # ideal circuit
   rho = density_matrix(bell, model)                                       # exact noisy density matrix
   print(rho.fidelity(bell), rho.expectation('ZZ'), rho.purity())

   noisy = Qubit(2, noise=model); H(noisy, 0); CNOT(noisy, 0, 1)          # one noisy trajectory
   result = run_trajectories(lambda c: (H(c, 0), CNOT(c, 0, 1)), 2, model, n_trajectories=1000,
                             observable=lambda c: pauli_string_expectation(c, 'ZZ'))
   print(result['mean'], '+-', result['stderr'])                           # agrees with rho.expectation('ZZ')

   bits, counts = measure_noisy(bell, 10000, model, seed=1)                # shots with readout errors
   print(mitigate_readout(counts_to_probabilities(bits, counts, 2), model))   # close to [0.5, 0, 0, 0.5]
   zne = zero_noise_extrapolation(lambda m: density_matrix(bell, m).expectation('ZZ'), model, scales=(1, 2, 3))
   print(zne['unmitigated'], '->', zne['mitigated'])                       # mitigated value close to the ideal 1
