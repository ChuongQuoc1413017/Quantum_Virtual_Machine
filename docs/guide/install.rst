Installation
============

.. code:: bash

   git clone https://github.com/ChuongQuoc1413017/Quantum_Virtual_Machine.git

.. code:: bash

   pip install numpy

Optional, for the faster backends and automatic differentiation (see `Backends <#backends-compiled-kernels-threads-gpu-and-jax>`__):

.. code:: bash

   pip install numba

.. code:: bash

   pip install cupy-cuda12x

.. code:: bash

   pip install jax

The second one needs an NVIDIA GPU with CUDA 12. The third one gives the JAX backend (``jax[cuda12]`` runs it on a GPU). Then run your scripts from the repository folder, or add that folder to your ``PYTHONPATH``. To check the version:

.. code:: python

   import Qsun
   print(Qsun.__version__)     # 2.0.0

Tests
-----

The test suite compares every gate with an independent dense-matrix reference on every backend (NumPy, NumPy with threads, gate fusion, Numba, JAX), and checks each sub-package against known answers. It needs ``pip install pytest`` and takes a few seconds:

.. code:: bash

   python -m pytest tests

Optional packages used by some features (none is needed for the simulator itself):

+-----------------------------+------------------------------------------------------------------------+
| Package                     | Used by                                                                |
+=============================+========================================================================+
| ``numba``, ``cupy-cuda12x`` | the compiled and GPU backends                                          |
+-----------------------------+------------------------------------------------------------------------+
| ``jax``                     | the JAX backend (``jax.grad``, ``jax.jit``, ``jax.vmap`` over circuits)|
+-----------------------------+------------------------------------------------------------------------+
| ``matplotlib``              | ``draw()``, network drawings, notebooks                                |
+-----------------------------+------------------------------------------------------------------------+
| ``networkx``                | ``QuantumNetwork.from_networkx`` / ``to_networkx``                     |
+-----------------------------+------------------------------------------------------------------------+
| ``ripser``                  | faster persistent homology in ``Qdata``                                |
+-----------------------------+------------------------------------------------------------------------+
| ``qiskit``                  | ``Qsun.Qverify.cross_check`` and the comparison notebook               |
+-----------------------------+------------------------------------------------------------------------+
| ``pytest``                  | the unit tests (``python -m pytest tests``)                            |
+-----------------------------+------------------------------------------------------------------------+
| ``sphinx``, ``furo``        | building this website (``sphinx-build -b html docs docs/_build/html``) |
+-----------------------------+------------------------------------------------------------------------+
