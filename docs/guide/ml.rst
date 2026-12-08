.. _quantum-machine-learning-qsunqml:

Quantum machine learning (``Qsun.Qml``)
=======================================

+---------------------+--------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------------------------------------------+
| Module              | Main functions / classes                                                       | Content                                                                                                                                            |
+=====================+================================================================================+====================================================================================================================================================+
| ``Qkernel_methods`` | ``quantum_kernel_matrix``, ``kernel_target_alignment``, ``QuantumKernelRidge`` | Fidelity quantum kernel K(x, x') = \|⟨φ(x)|φ(x')⟩\|², computed with one matrix product                                                             |
+---------------------+--------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------------------------------------------+
| ``Qsvm``            | ``QSVC``                                                                       | Quantum support vector classifier: C-SVM (SMO solver) or least-squares SVM                                                                         |
+---------------------+--------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------------------------------------------+
| ``Qnn``             | ``QNN``                                                                        | Variational quantum neural network (classification or regression, data re-uploading, parameter-shift training, all samples simulated as one batch) |
+---------------------+--------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------------------------------------------+
| ``Qpca``            | ``QPCA``                                                                       | Quantum PCA: phase estimation of e^{2πiτρ} on the purified data density matrix                                                                     |
+---------------------+--------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------------------------------------------+
| ``Qreservoir``      | ``QuantumReservoir``                                                           | Quantum reservoir computing (time series, exact input reset) and quantum extreme learning machine (static data)                                    |
+---------------------+--------------------------------------------------------------------------------+----------------------------------------------------------------------------------------------------------------------------------------------------+

All models use a scikit-learn-like interface: ``fit``, ``predict``, ``score``, and ``transform`` where it applies. Features used as rotation angles should be scaled to about [0, π] (QNN) or [0, 1] (reservoir).

.. code:: python

   from Qsun.Qml import QSVC, QNN, QPCA, QuantumReservoir, quantum_kernel_matrix
   from Qsun.Qencodes import ZZFeatureMap_encode

   rng = np.random.default_rng(0)
   X = rng.uniform(-1, 1, (80, 2)); y = (np.sum(X**2, axis=1) < 0.5).astype(int)   # circle dataset

   feature_map = lambda x: ZZFeatureMap_encode(np.pi/2*(x + 1), n_layers=1)
   K = quantum_kernel_matrix(X, feature_map=feature_map)             # 80 x 80 kernel matrix
   svc = QSVC(feature_map, C=10).fit(X, y)
   qnn = QNN(n_layers=3, epochs=30, seed=0).fit(np.pi/2*(X + 1), y)
   print(svc.score(X, y), qnn.score(np.pi/2*(X + 1), y))

   data = rng.multivariate_normal(np.zeros(4), np.diag([3, 2, 0.6, 0.2]), 500)
   qpca = QPCA(n_components=2, n_count=9).fit(data)
   print(qpca.explained_variance_ratio_, qpca.components_)

   s = rng.uniform(0, 1, 500)                                        # memory task: recall the previous input
   reservoir = QuantumReservoir(n_qubits=6, seed=0).fit(s[:400], np.roll(s, 1)[:400], sequence=True, washout=20)
   print(reservoir.score(s[400:], np.roll(s, 1)[400:], sequence=True, washout=20))
