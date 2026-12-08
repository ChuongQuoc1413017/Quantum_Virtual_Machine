Circuits, gates and measurements
================================

New to Qsun? Open the tutorial notebook ```examples/Tutorial_Qsun.ipynb`` <examples/Tutorial_Qsun.ipynb>`__.

.. code:: python

   import numpy as np
   from Qsun.Qcircuit import Qubit
   from Qsun.Qgates import H, CNOT, RY
   from Qsun.Qmeas import measure_all, pauli_expectation

   # Bell state (|00> + |11>)/sqrt(2)
   circuit = Qubit(2)
   H(circuit, 0)
   CNOT(circuit, 0, 1)

   print(circuit.print_state())             # amplitudes in bra-ket notation
   print(circuit.probabilities())           # [0.5, 0, 0, 0.5]
   print(measure_all(circuit, 1000))        # (array(['00', '11']), counts)
   print(pauli_expectation(circuit, 0, 'Z'))
   circuit.visual_circuit()                 # draw the circuit

Circuit visualization
---------------------

.. code:: python

   from Qsun.Qgates import RZ, CPhase, SWAP

   circuit = Qubit(3)
   H(circuit, 0)
   CNOT(circuit, 0, 1)
   RY(circuit, 2, np.pi/2)
   CPhase(circuit, 1, 2, np.pi/4)
   SWAP(circuit, 0, 2)

   circuit.visual_circuit()                 # text drawing (unicode)
   circuit.visual_circuit(style='ascii', compact=False)
   text = circuit.circuit_text()            # the same drawing as a string
   fig = circuit.draw(title='my circuit')   # matplotlib figure (needs matplotlib)
   fig.savefig('circuit.png', dpi=200)

::

   |Q_0> : ─────H─────●──────────×──M
                      │          │
   |Q_1> : ───────────⊕────●─────┼──M
                           │     │
   |Q_2> : ──RY(π/2)─────P(π/4)──×──M

Options:

- ``compact``: put gates on different qubits in the same column.
- ``style``: ``'unicode'`` or ``'ascii'``.
- ``measure``: draw the final ``M`` on every qubit.
- ``max_width``: wrap long circuits (``None`` turns wrapping off).

Large circuits
--------------

.. code:: python

   circuit = Qubit(26)                      # 2**26 amplitudes, about 1 GB
   for q in range(26):
       H(circuit, q)
       RY(circuit, q, 0.3)
   for q in range(25):
       CNOT(circuit, q, q + 1)
   print(pauli_expectation(circuit, 0, 'Z'))

   circuit = Qubit(28, dtype=np.complex64)  # single precision: half the memory

Backends: compiled kernels, threads and GPU
-------------------------------------------

The gate API is the same for every backend. Choose the backend once, before you create circuits:

.. code:: python

   from Qsun.Qbackend import set_backend, get_backend, to_numpy

   set_backend('numba')                       # compiled kernels on all CPU cores + gate fusion
   set_backend('numba', threads=4)            # limit the number of threads
   set_backend('numpy', threads=8)            # NumPy, with large registers split over a thread pool
   set_backend('cupy')                        # state vector on an NVIDIA GPU (CuPy arrays)
   set_backend('numpy')                       # back to the default
   print(get_backend())                       # {'name': 'numpy', 'threads': 1, 'fusion': False}

+-----------------------+------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| Backend               | Needs                                          | What it does                                                                                                                                                                                                                                                      |
+=======================+================================================+===================================================================================================================================================================================================================================================================+
| ``'numpy'`` (default) | NumPy                                          | In-place NumPy kernels. With ``threads > 1``, large registers are split into blocks processed by a thread pool.                                                                                                                                                   |
+-----------------------+------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| ``'numba'``           | ``pip install numba``                          | Compiled kernels: multithreaded (``numba.prange``) from 2¹⁴ amplitudes, serial below. Gates with controls only visit the amplitudes where the controls are set (2ⁿ⁻ᶜ work instead of 2ⁿ). The first run compiles the kernels; they are cached on disk after that. |
+-----------------------+------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| ``'cupy'``            | an NVIDIA GPU and ``pip install cupy-cuda12x`` | The amplitudes stay on the GPU. ``Qgates``, ``Qmeas`` and ``Qwave`` work on them, and samples are returned as NumPy arrays.                                                                                                                                       |
+-----------------------+------------------------------------------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+

- **Gate fusion** (``fusion=True``, the default for ``'numba'`` and ``'cupy'``): consecutive single-qubit gates on the same qubit are multiplied into one 2×2 matrix. That matrix is applied when the state is next needed, for example when you read ``circuit.amplitude``, measure, or apply a controlled or multi-qubit gate. This means fewer passes over the state vector. Fusion is used from 12 qubits on, because on smaller registers the bookkeeping costs more than it saves.
- **Other sub-packages** (``Qalgorithms``, ``Qml``, ...) expect NumPy arrays. Use ``to_numpy(circuit.amplitude)`` with the CuPy backend, or switch back with ``set_backend('numpy')``.
- The CuPy backend has been checked with a CPU stand-in for CuPy. It has not been run on a real NVIDIA GPU, because the benchmark machine has none.

General gates
-------------

.. code:: python

   from Qsun.Qgates import Unitary, CUnitary

   circuit = Qubit(4)
   U = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])   # any 4x4 unitary
   Unitary(circuit, [1, 3], U)              # on qubits 1 and 3 (qubit 1 = most significant)
   CUnitary(circuit, 0, [2, 3], U)          # controlled by qubit 0
