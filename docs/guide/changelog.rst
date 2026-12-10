Changelog
=========

- **2.0.0 (Dec 2026)**

  - Vectorized, in-place NumPy kernels for all gates and measurements, and for ``Qdata`` and ``Qkernels``.
  - New ``Qsun.Qbackend`` with ``set_backend('numpy' | 'numba' | 'cupy' | 'jax', threads, fusion)``:

    - optional compiled Numba kernels (``Qsun/Qcompiled.py``), multithreaded for large registers, with control-aware loops;
    - gate fusion of single-qubit gates;
    - multithreading for the NumPy backend;
    - GPU state vectors with CuPy through the same API;
    - a JAX backend (``set_backend('jax')``, ``Qsun/Qjax.py``): pure gate kernels, traced gate angles and matrices, ``jax.jit`` / ``jax.grad`` / ``jax.vmap`` over circuits built with the usual gate API, measurement probabilities and data encodings.

  - The basis bitstrings are built only when needed. Added ``Qubit(n, dtype=...)`` and ``wavefunction.qubit_num``.
  - New gates ``Unitary``, ``CUnitary`` and ``Permutation``. New measurements ``register_probabilities`` and ``measure_register``.
  - New sub-package ``Qsun.Qalgorithms``: QFT, QPE, Grover, Shor, Deutsch–Jozsa, Bernstein–Vazirani and Quantum Monte Carlo (amplitude estimation).
  - New sub-package ``Qsun.Qoptimization``: Hamiltonian tools, optimizers (parameter shift, Adam, SPSA), VQE, QAOA, QUBO tools, Grover Adaptive Search, quantum annealing and QWOA.
  - New sub-package ``Qsun.Qml``: quantum kernel methods, QSVC, QNN, QPCA and quantum reservoir computing.
  - New gate ``Diagonal`` and new measurement ``pauli_string_expectation``.
  - New sub-package ``Qsun.Qnoise``:

    - Kraus channels, ``NoiseModel`` with readout errors, and ``Qubit(n, noise=model)``.
    - Simulation by quantum trajectories or exact density matrices.
    - Readout mitigation and zero-noise extrapolation.

  - Gates log their matrix data, so any circuit can be replayed on a density matrix.
  - New sub-package ``Qsun.Qfinance``, with one sub-package per application:

    - ``Qoption_pricing``: European and basket options.
    - ``Qportfolio``: Markowitz with QAOA, QWOA, CVaR-VQE and GAS.
    - ``Qrisk``: VaR and CVaR.
    - ``Qcredit_risk``.

  - New sub-package ``Qsun.Qanalysis``: entanglement, coherence and magic measures, circuit resource counting (T-count, depth), classical-simulation cost, query complexity, complexity profiles, scaling fits, expressibility and barren-plateau analysis.
  - New circuit drawings (``Qsun/Qvisual.py``): compact text with angles and wrapping, ASCII mode, and a matplotlib figure (``draw()``). Gates record their angles, and ``S`` and ``T`` now appear as a single gate.
  - New example notebooks in ``examples/``: a getting-started tutorial, VQE, quantum algorithms, quantum optimization, quantum machine learning, algorithm analysis, quantum finance, and a comparison with Qsun 1.0, Qiskit, PennyLane, Cirq and Qulacs.
  - Dec 10, 2026: new module ``Qsun.Qanalysis.Qlie_algebra`` (dynamical Lie algebras of parameterized circuits):

    - ``lie_bracket``, ``lie_closure`` and ``DynamicalLieAlgebra``: exact Pauli algebra on bit masks, closure by nested commutators with the generators, Pauli-string bases for any number of qubits.
    - Structure: dimension, controllability (su(2^n)), center, simple ideals with their rank and name (su, so, sp, exceptional), g-purity.
    - ``lie_algebraic_variance``: variance of deep circuits from the DLA (Ragone et al. 2024), with a flag when it is exact. ``dla_circuit`` builds the circuit, to check the prediction by sampling.
    - ``ansatz_generators`` (TFIM, XY, Heisenberg, hardware-efficient, QAOA, multi-angle QAOA) and ``dla_scan`` (polynomial or exponential growth).
    - 6 regression tests against dense matrices, known DLAs (so(2n), u(n), su(2^n), SU(2) symmetry) and sampled variances.

  - Dec 10, 2026: new module ``Qsun.Qnetwork.Qtomography`` (partial-access tomography of network graph states):

    - Region views: ``region_stabilizers``, ``same_region_view``, ``fiber_size`` and ``hidden_links`` describe exactly what an observer holding some nodes sees, with GF(2) linear algebra (no state vector).
    - k-views: ``k_view_twin`` finds a different network with the same k-node reduced states (exact). ``identification_bound`` is a proved bound, at most floor(2n/3), and ``two_hub_network`` builds networks that need floor(2n/3)-node regions.
    - Finite copies: ``sample_region`` (exact stabilizer sampler, optional noisy links from the networks' Werner parameters), ``learn_region``, ``copies_needed``, ``identification_copies`` and ``identify_network`` (graph-aware bases: O(Δ² log n) copies per observer without noise).
    - Link tomography: ``link_design_matrix``, ``link_identifiable``, ``estimate_link`` and ``estimate_links`` (Werner parameters from graph-state marginals).
    - 9 regression tests against Qsun reduced states, exact noisy density matrices and brute force.

  - Dec 09, 2026, fixes in ``Qnetwork``, ``Qqasm`` and ``Qverify``:

    - ``subnetwork(mode='contracted')`` keeps a hidden route that is better than a direct link, so best-route fidelities equal the original network's.
    - ``RepeaterChain.expected_time`` sums until convergence. It stopped after 10⁶ slots, so 600 km with 2 links gave 2634 s instead of 5625 s.
    - ``random_walk`` no longer crashes when it takes every node, and it jumps to a new start only when it is stuck.
    - ``snowball`` and ``functional_sampling`` return exactly ``n_nodes`` nodes. ``functional_sampling`` removes repeated start nodes and rejects a start longer than the budget. Every sampler accepts ``n_nodes = 0``, also on an empty network.
    - ``route_objective`` recomputes the original fidelities when the network changes.
    - ``random_edge`` picks either end of the last link.
    - The normalized Laplacian gives eigenvalue 0 to isolated nodes.
    - ``shortest_path`` breaks ties the same way in every run, whatever the hash seed.
    - OpenQASM:

      - Parameters named ``lambda`` (or any Python keyword) are read correctly.
      - Built-in gates check their number of parameters and qubits.
      - A register declared twice is an error.

    - The classical-shadow test with ``bound='empirical'`` centres its interval on the mean. Coverage was 91% instead of 95%.
    - ``circuit_equivalence`` rejects non-unitary implementations.
    - ``ghz_witness`` no longer certifies separable states with fidelity exactly 1/2.
    - ``verify_grover`` counts repeated marked items once.
    - ``cross_check`` replays the gate log from \|0...0⟩.
    - ``stabilizer_test`` requires n independent generators.
    - ``measure_pauli`` checks the Pauli string.
    - Density matrices must be Hermitian with trace 1.
    - Tolerances, ε and δ are checked.

  - Dec 08, 2026:

    - New sub-package ``Qsun.Qnetwork``:

      - Quantum networks: nodes, links and topologies, with a NetworkX bridge.
      - Protocols: teleportation, swapping, BBPSSW and DEJMPS purification, memory decoherence.
      - Routing and repeater chains, with cutoffs and nested purification.
      - Network QEC: stabilizer codes, lookup decoder, Pauli-frame and state-vector simulation, erasures, noisy syndromes, distributed qubits.
      - Network sampling: classical and quantum-aware samplers, induced and contracted sub-networks.
      - Graph states, quantum walks and preservation metrics.

    - New sub-package ``Qsun.Qverify``:

      - Exact state, circuit and channel verification.
      - Hoare triples and runtime assertions.
      - Statistical verification: direct fidelity estimation, stabilizer testing, classical shadows, hypothesis and distribution tests.
      - Diamond distance (exact for unitaries and Pauli channels).
      - Algorithm specifications, cross-entropy benchmarking.
      - Benchmarking of verifiers and cross-check with Qiskit.

    - New module ``Qsun.Qqasm``: OpenQASM 2 and 3 import and export (``to_qasm``, ``from_qasm``, ``Wavefunction.to_qasm``, ``Circuit.to_qasm``). ``from_qasm(..., lazy=True)`` gives a ``Qsimulator.Circuit`` for large programs, and ``noise=`` attaches a ``NoiseModel``.
    - More tests, the ``QSUN_TEST_BACKEND`` switch, and this documentation website (``docs/``, Sphinx, published with GitHub Actions). GitHub Actions also runs the tests.
    - ``QAOA`` now explains the error when it receives a QUBO matrix instead of a cost vector.
    - New example notebooks: quantum networks and quantum verification.

  - Dec 04, 2026, fixes and improvements:

    - The ``OR`` gate is now written to the gate log. Before, it was missing from circuit drawings, resource counts, noise models and density-matrix replays.
    - ``circuit_resources`` reports the real circuit depth. Before, a gate also blocked the wires it only crosses in a drawing, so the depth of circuits with long-range gates was too large.
    - Grover search counts repeated marked items once (they gave a success probability above 1 and a wrong number of iterations).
    - ``cvar_quantum`` estimates CVaR as VaR + E[(L − VaR)⁺] / P(L ≥ VaR). It is more accurate and can no longer fall below VaR.
    - ``amplitude_encode`` accepts lists and complex samples and rejects the zero vector. ``Chebyshev_encode`` works with one feature. ``entangle`` rejects unknown patterns.
    - ``EntanglementEntropy.entanglement_entropy((0, 1))`` treats a tuple of qubit indices as the subsystem. ``register_probabilities`` rejects repeated qubits. ``QAOA`` reports an approximation ratio of 1 for a constant cost.
    - Noisy trajectories are 3–6× faster for Kraus channels (amplitude and phase damping, thermal relaxation): the operator is sampled from the reduced density matrix of the affected qubits, and only that operator is applied.
    - ``collapse_one`` returns the measured value (0 or 1). New ``wavefunction.copy()``.
    - ``bivariate_lognormal`` (used by basket options) computes each cell as the mass of a bivariate-normal rectangle. Both marginals are now exact for any correlation, and a correlation of ±1 no longer gives NaN.
    - ``QPCA`` no longer drops components whose eigenvalues are close. A peak's tail is cleared only while it keeps falling. Components that share an unresolved peak are separated through the post-measurement state.
    - ``QNN`` encodes every feature: feature i goes on qubit i % n_qubits, with alternating RY / RZ rotations beyond n_qubits. A refit on data with a different number of features re-derives ``n_qubits``.
    - ``optimal_iterations`` and ``query_complexity('grover')`` choose the number of iterations that maximizes sin²((2k+1)θ). The floor formula was wrong when many items are marked (N = 16, M = 9: 0.316 instead of 0.5625).
    - ``ConnectedCorrelator.u4`` subtracts ⟨Zi⟩⟨Zj⟩⟨Zk⟩⟨Zl⟩ once (it added 3×), so a product state gives 0.
    - ``hadamard_test`` returns Re⟨ψ₁|ψ₂⟩ (Im with ``imaginary=True``). Before, its CNOT circuit returned neither the overlap nor its square.
    - New test suite in ``tests/``.

  - Dec 05, 2026: new algorithms in ``Qsun.Qalgorithms``:

    - ``Qhhl``: HHL linear-system solver.
    - ``Qsignal_processing``: Quantum Signal Processing (phase finding by Newton's method on symmetric phases).
    - ``Qsvt``: block encodings, the QSVT sequence as gates or as a matrix, polynomial transformations of singular values or eigenvalues, and a QSVT linear solver.
    - ``complexity_profile`` now has entries for ``hhl``, ``qsp`` and ``qsvt``.

  - Dec 05, 2026: new sub-package ``Qsun.Qsimulator``. It adds lazy circuits and stabilizer, Clifford+T, MPS, sparse and state-vector simulators behind one interface. ``simulate(circuit)`` chooses the cheapest, and ``Qanalysis.simulation_cost`` now estimates every method from the gate log.
  - Dec 05, 2026: ``Qsun/Qdata.py`` became the sub-package ``Qsun.Qdata``, with ``Classical`` and ``Quantum`` data complexity metrics (arXiv:2509.16410). The old names still import from ``Qsun.Qdata``.
  - Dec 05, 2026: new modules in ``Qsun.Qfinance``:

    - ``Qiterative_estimation``: iterative amplitude estimation (Grinko et al. 2021). It is available as ``method='iae'`` in ``quantum_expectation``, ``EuropeanOption``, ``BasketOption`` and ``RiskAnalysis.expected_loss_quantum``, and through ``estimate_objective``.
    - ``Qstate_preparation``: state-preparation circuits (Grover–Rudolph loading with uniformly controlled RY, exact and linear payoff rotations, comparator, and a gate-level European call with ``EuropeanOption.quantum_price_circuit``).

- **1.x (2021 – Jan 2026)**

  - Jan 2026: new data encodings (``YZ_CX``, ``HighDim``, ``HZY_CZ``, ``Chebyshev``, ``ZFeatureMap``, ``ZZFeatureMap``, ...).
  - Dec 2025: ``ISWAP``, ``SISWAP``, Hadamard test, many-body correlators and entanglement entropy.
  - Oct 2025: controlled rotations ``CRX``, ``CRY``, ``CRZ``, Pauli expectations and the projected quantum kernel.
  - 2021: first release (state-vector simulator, gates, measurements, encodings, quantum kernels, quantum walks).
