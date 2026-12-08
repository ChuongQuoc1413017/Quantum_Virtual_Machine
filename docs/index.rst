Qsun |release|: a quantum virtual machine using NumPy
=====================================================

**Qsun** is an open-source quantum virtual machine written in Python. It simulates a quantum computer through its
wavefunction (state vector) and provides native tools for:

- variational algorithms and quantum machine learning;
- textbook quantum algorithms;
- noise and error mitigation;
- simulators beyond the state vector (stabilizer, Clifford+T, MPS, sparse);
- data complexity;
- quantum networks;
- verification of quantum states, circuits, channels and algorithms.

Its only required dependency is NumPy. Numba (compiled, multithreaded kernels) and CuPy (NVIDIA GPU) are optional.

.. code-block:: python

   from Qsun.Qcircuit import Qubit
   from Qsun.Qgates import H, CNOT
   from Qsun.Qmeas import measure_all

   circuit = Qubit(2)
   H(circuit, 0)
   CNOT(circuit, 0, 1)
   print(circuit.probabilities())        # [0.5 0.  0.  0.5]
   print(measure_all(circuit, 1000))     # (array(['00', '11']), counts)
   circuit.visual_circuit()
   print(circuit.to_qasm())              # OpenQASM 2.0

+------------------------------+-------------------------------------------------------------------------------+
| Sub-package                  | Content                                                                       |
+==============================+===============================================================================+
| :doc:`guide/circuits`        | Gates, measurements, drawings, backends (NumPy, Numba, CuPy)                  |
+------------------------------+-------------------------------------------------------------------------------+
| :doc:`guide/qasm`            | OpenQASM 2 and 3 import and export                                            |
+------------------------------+-------------------------------------------------------------------------------+
| :doc:`guide/algorithms`      | QFT, QPE, Grover, Shor, DJ, BV, Quantum Monte Carlo, HHL, QSP, QSVT           |
+------------------------------+-------------------------------------------------------------------------------+
| :doc:`guide/optimization`    | VQE, QAOA, QUBO, Grover Adaptive Search, annealing, QWOA                      |
+------------------------------+-------------------------------------------------------------------------------+
| :doc:`guide/ml`              | Quantum kernels, QSVC, QNN, QPCA, quantum reservoir computing                 |
+------------------------------+-------------------------------------------------------------------------------+
| :doc:`guide/noise`           | Kraus channels, noise models, trajectories, density matrices, mitigation      |
+------------------------------+-------------------------------------------------------------------------------+
| :doc:`guide/analysis`        | Entanglement, coherence, magic, circuit cost, complexity, barren plateaus     |
+------------------------------+-------------------------------------------------------------------------------+
| :doc:`guide/finance`         | Option pricing, portfolio optimization, market and credit risk                |
+------------------------------+-------------------------------------------------------------------------------+
| :doc:`guide/data`            | Data complexity of classical datasets and quantum states                      |
+------------------------------+-------------------------------------------------------------------------------+
| :doc:`guide/simulators`      | Lazy circuits; stabilizer, Clifford+T, MPS, sparse simulators; auto choice    |
+------------------------------+-------------------------------------------------------------------------------+
| :doc:`guide/network`         | Quantum networks, repeaters, network QEC, network sampling                    |
+------------------------------+-------------------------------------------------------------------------------+
| :doc:`guide/verify`          | Exact and statistical verification, channels, algorithms, benchmarking        |
+------------------------------+-------------------------------------------------------------------------------+

.. toctree::
   :maxdepth: 1
   :caption: Getting started

   guide/install
   guide/circuits
   guide/upgrading
   guide/examples

.. toctree::
   :maxdepth: 1
   :caption: User guide

   guide/qasm
   guide/algorithms
   guide/optimization
   guide/ml
   guide/noise
   guide/analysis
   guide/finance
   guide/data
   guide/simulators
   guide/network
   guide/verify

.. toctree::
   :maxdepth: 1
   :caption: Reference

   api
   guide/performance
   guide/testing
   guide/changelog
   guide/citation

Source code: https://github.com/ChuongQuoc1413017/Quantum_Virtual_Machine
