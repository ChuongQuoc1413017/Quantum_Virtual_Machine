.. _openqasm-import-and-export-qsunqqasm:

OpenQASM import and export (``Qsun.Qqasm``)
===========================================

Qsun reads and writes **OpenQASM 2.0** (``qelib1.inc``) and **OpenQASM 3** (``stdgates.inc``). Use it to:

- exchange circuits with Qiskit, Cirq, Braket and hardware providers;
- check Qsun against another simulator.

.. code:: python

   import numpy as np
   from Qsun.Qcircuit import Qubit
   from Qsun.Qgates import H, CNOT, RZ
   from Qsun.Qqasm import to_qasm, from_qasm, save_qasm, load_qasm

   c = Qubit(2); H(c, 0); CNOT(c, 0, 1); RZ(c, 1, np.pi/4)
   print(to_qasm(c))                       # OpenQASM 2.0 (version=3 for OpenQASM 3, measure=True adds measurements)
   print(c.to_qasm(version=3))             # the same as a Wavefunction method
   save_qasm(c, 'bell.qasm')

   program = '''OPENQASM 3.0;
   include "stdgates.inc";
   gate bell a, b { h a; cx a, b; }
   qubit[3] q;
   bit[3] c;
   bell q[0], q[1];
   cry(pi/3) q[1], q[2];
   c = measure q;'''
   circuit = from_qasm(program)            # a Qsun Wavefunction: measure, draw, analyze, verify ...
   print(circuit.probabilities())
   print(circuit.qasm['measurements'])     # [(0, ('c', 0)), (1, ('c', 1)), (2, ('c', 2))]

   from Qsun.Qnoise import NoiseModel, depolarizing, density_matrix
   model = NoiseModel().add_all_qubit_error(depolarizing(0.01), ['all'])
   noisy = from_qasm(program, noise=model)  # one noisy trajectory
   rho = density_matrix(circuit, model)     # or the exact noisy density matrix of the imported circuit

   from Qsun.Qsimulator import simulate
   big = from_qasm(program, lazy=True)      # a lazy Qsimulator.Circuit: no 2^n amplitudes, for large programs
   print(simulate(big).chosen_method)       # stabilizer, MPS, sparse ... whichever is cheapest

**Export:**

- ``H X Y Z S T Xsquare RX RY RZ Phase CNOT CCNOT CRX CRY CRZ CPhase SWAP CSWAP`` become standard gates.
- ``ISWAP`` and ``SISWAP`` become gate definitions (``qsun_iswap``, ``qsun_siswap``).
- A one-qubit ``Unitary`` becomes ``u3``, and a singly-controlled one becomes ``cu3`` (QASM 2) or ``cu`` (QASM 3), with the exact phase.
- Other black-box gates (``Permutation``, ``Diagonal``, multi-qubit ``Unitary``, Grover oracles) have no QASM form and raise an error.

**Import:**

- **Gates:** the ``qelib1.inc`` gates (with Qiskit's extensions such as ``rccx``, ``c3x``, ``csx``, ``cu``) and the ``stdgates.inc`` gates.
- **Definitions:** user ``gate`` definitions are expanded.
- **Registers:** several registers, broadcasting over whole registers, ``barrier``.
- **Measurements:** ``measure`` is recorded. A mid-circuit measurement collapses the state when the qubit is used again. ``reset`` is supported.
- **Parameters:** expressions with ``pi`` and ``sin``/``cos``/``tan``/``exp``/``ln``/``sqrt``, evaluated safely without ``eval``.
- **Not supported:** classical control (``if``, ``while``, ...) and ``opaque`` gates.

**Qubit order:** ``q[0]`` is Qsun's qubit 0, the most significant bit. Qiskit's state vectors use the opposite order, so call ``Statevector(...).reverse_qargs()`` to compare them. ``Qsun.Qverify.cross_check(circuit)`` does this for you.

The test suite imports random Qiskit circuits through both QASM versions and checks the state vectors against Qiskit.
