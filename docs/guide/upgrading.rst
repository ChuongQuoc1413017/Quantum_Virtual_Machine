.. _upgrading-from-qsun-1x:

Upgrading from Qsun 1.x
=======================

Your 1.x code runs unchanged. Keep these points in mind:

- Gates now modify ``wavefunction.amplitude`` **in place**. To keep a snapshot of a state, copy it first, for example ``saved = circuit.amplitude.copy()`` or ``copy.deepcopy(circuit)``.
- ``wavefunction.state`` (the list of bitstrings) is built only when it is used. Use the new ``wavefunction.qubit_num`` to get the number of qubits instead of ``len(wavefunction.state[0])``.
- Real-valued amplitudes, for example from ``qubit_encode`` or ``unit_encode``, are converted to complex automatically at the first gate.
- Qubit 0 is still the **most significant bit**: in ``|q0 q1 ... qn-1>``, qubit 0 is the left-most character.
