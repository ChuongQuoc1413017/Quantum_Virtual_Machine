# Qsun 2.0: Quantum Virtual Machine using NumPy

**Qsun** is an open-source quantum virtual machine written in Python. It simulates a quantum computer through its wavefunction (state vector) and provides native tools for variational quantum algorithms, quantum machine learning and textbook quantum algorithms.

**Version**: 2.0.0  **DOI**: https://doi.org/10.1088/2632-2153/ac5997

## What's new in Qsun 2.0
- **Up to ~100× faster.** Every gate is a vectorized NumPy operation applied **in place**. Gates no longer loop over the 2ⁿ basis states in Python.
- **Faster backends, same API.** `set_backend('numba')` runs compiled Numba kernels on all CPU cores and fuses consecutive single-qubit gates. It is about 5× faster than the NumPy backend at 22–26 qubits and on par with Qiskit Aer. `set_backend('cupy')` keeps the state vector on an NVIDIA GPU. Your circuit code does not change.
- **More qubits.** The list of 2ⁿ basis bitstrings is no longer stored, so the only big object is the state vector. Qsun 2.0 simulates about **28 qubits** on a 16 GB laptop (29 with `complex64`). Qsun 1.x ran out of memory at about 25 qubits.
- **Three new sub-packages:**
  - `Qsun.Qalgorithms`: QFT, QPE, Grover, Shor, Deutsch–Jozsa, Bernstein–Vazirani, Quantum Monte Carlo, HHL, QSP and QSVT
  - `Qsun.Qoptimization`: VQE, QAOA, QUBO tools, Grover Adaptive Search, quantum annealing and the Quantum Walk Optimization Algorithm
  - `Qsun.Qml`: quantum kernels, QSVM, QNN, Quantum PCA and quantum reservoir computing
  - `Qsun.Qnoise`: noise models (Kraus channels, T1/T2 relaxation, readout errors), noisy simulation with quantum trajectories or exact density matrices, and error mitigation
  - `Qsun.Qfinance`: quantum finance applications, each in its own sub-package:
    - option pricing
    - portfolio optimization
    - market risk (VaR, CVaR)
    - credit risk
  - `Qsun.Qanalysis`: algorithm analysis with quantum resource theory (entanglement, coherence, magic) and quantum complexity theory (T-count, classical simulation cost, query complexity, scaling, barren plateaus)
- **General gates.** `Unitary` and `CUnitary` apply any matrix to any set of qubits. `Permutation` applies classical reversible functions, and `Diagonal` applies a phase to every basis state.
- **New measurements.** `register_probabilities` and `measure_register` measure only some of the qubits, and `pauli_string_expectation` gives ⟨P⟩ for any Pauli string such as `'XZIY'`.
- **Better circuit drawings.** `visual_circuit()` packs gates into columns, shows angles (as multiples of π where possible), uses proper control, target and swap symbols, and wraps long circuits. The new `draw()` makes a matplotlib figure.
- **Faster analysis tools.** `Qdata` (n-body correlators, reduced density matrices) and `Qkernels` (swap and Hadamard tests) are vectorized too.
- **Simulators for large circuits (`Qsun.Qsimulator`).** Lazy circuits record gates without a state vector, so they can have hundreds of qubits. They run on a stabilizer (Clifford), Clifford+T, matrix-product-state, sparse or state-vector simulator. `simulate(circuit)` picks the cheapest one using `Qanalysis.simulation_cost`.
- **Data complexity (`Qsun.Qdata`).** It is now a sub-package with two parts. `Qdata.Classical` measures classical datasets: entropy, intrinsic dimension, mutual information, compressibility, description length, kernel rank and topology. `Qdata.Quantum` measures quantum states and ensembles, and classical data embedded into states: entanglement, multi-information, magic, quantum Fisher information, kernel rank, Fubini–Study topology and expressibility. Both follow C. Pere, arXiv:2509.16410.
- **Same results.** All 1.x functions keep their names and arguments and return the same results (up to about 1e-15).

## Features
- **Only one dependency:** NumPy. Numba (compiled, multithreaded kernels) and CuPy (NVIDIA GPU) are optional.
- **Gates:** `H, X, Y, Z, S, T, Xsquare, RX, RY, RZ, Phase, CNOT, CCNOT, OR, CRX, CRY, CRZ, CPhase, SWAP, CSWAP, ISWAP, SISWAP, Unitary, CUnitary, Permutation, Diagonal`.
- **Noise (`Qsun.Qnoise`):**
  - Kraus channels: bit and phase flip, Pauli, depolarizing, amplitude and phase damping, T1/T2 thermal relaxation, coherent errors.
  - `NoiseModel` with gate and readout errors.
  - Simulation by quantum trajectories (`Qubit(n, noise=model)`) or exact density matrices.
  - Mitigation: readout-error correction and zero-noise extrapolation.
  - The original `E` and `E_all` are kept for compatibility.
- **Measurement:** `measure_all`, `measure_one`, `collapse_one`, `measure_register`, `register_probabilities`, `pauli_expectation` (⟨X⟩, ⟨Y⟩, ⟨Z⟩) and `pauli_string_expectation`.
- **Quantum machine learning:** data encodings, quantum kernels, and parameter-shift gradients built from Pauli expectations.
- **Many-body analysis:** Pauli-Z correlators, connected correlators and entanglement entropy.
- **Quantum algorithms:** QFT, QPE, Grover, Shor, Deutsch–Jozsa, Bernstein–Vazirani and Quantum Monte Carlo.
- **Quantum optimization:** VQE, QAOA, QUBO problems, Grover Adaptive Search, quantum annealing and QWOA.
- **Quantum machine learning:** QSVM, QNN, quantum kernel ridge regression, Quantum PCA and quantum reservoir computing.
- **Finance (`Qsun.Qfinance`):**
  - Option pricing (European, digital, basket) and market and credit risk (expected loss, VaR, CVaR), all with amplitude estimation (QPE-based or iterative).
  - Gate-level state-preparation circuits: distribution loading (Grover–Rudolph with RY and CNOT gates), payoff rotations and comparators.
  - Markowitz portfolio optimization with QAOA, QWOA, CVaR-VQE and Grover Adaptive Search.
- **Simulators:** state vector, stabilizer (Gottesman–Knill), Clifford+T (sum of Paulis on a stabilizer state), matrix product states with truncation, and sparse states, with an automatic choice of the cheapest.
- **Data complexity:** classical metrics and the complexity profile v(D) with rank normalization, and quantum metrics of states, ensembles and embedded data (the interaction vector q(D, φ)).
- **Algorithm analysis:**
  - Entanglement, coherence and magic (stabilizer Rényi entropy) of states.
  - Gate counts, depth and T-count of circuits.
  - Classical-simulation cost, query complexity, scaling fits, expressibility and barren-plateau scans.
- **Quantum walks:** 1D and 2D, with Hadamard and Grover coins.

## Package structure
| Module | Content |
|---|---|
| `Qsun/Qbackend.py` | **New in 2.0:** backend choice (`set_backend`): NumPy, Numba or CuPy, threads and gate fusion |
| `Qsun/Qcompiled.py` | **New in 2.0:** compiled Numba kernels used by the `'numba'` backend |
| `Qsun/Qwave.py` | `Wavefunction` class: amplitudes, probabilities, bra-ket printing |
| `Qsun/Qvisual.py` | Circuit drawing: text (`visual_circuit`, `circuit_text`) and matplotlib (`draw`) |
| `Qsun/Qcircuit.py` | `Qubit(n)` creates \|0...0⟩; `Walk_Qubit` creates the initial state for quantum walks |
| `Qsun/Qgates.py` | Quantum gates, general unitaries and noise channels |
| `Qsun/Qmeas.py` | Measurement and expectation values |
| `Qsun/Qencodes.py` | Data encodings (amplitude, qubit, dense, ZZFeatureMap, Chebyshev, ...) |
| `Qsun/Qkernels.py` | State overlap, swap test, Hadamard test, projected quantum kernel |
| `Qsun/Qsimulator/` | **New in Dec 2026:** lazy circuits and simulators beyond the state vector (stabilizer, Clifford+T, MPS, sparse), with an automatic choice |
| `Qsun/Qdata/` | **Sub-package since Dec 2026:** data complexity metrics, `Classical` (datasets) and `Quantum` (states, ensembles, embedded data; also the Pauli-Z correlators and entanglement entropy of Qsun 1.x) |
| `Qsun/qcit_gate_walk.py` | 1D/2D quantum walks with Hadamard and Grover coins |
| `Qsun/Qalgorithms/` | **New in 2.0:** well-known quantum algorithms |
| `Qsun/Qoptimization/` | **New in 2.0:** quantum optimization algorithms |
| `Qsun/Qml/` | **New in 2.0:** quantum machine learning algorithms |
| `Qsun/Qnoise/` | **New in 2.0:** noise models, noisy simulation and error mitigation |
| `Qsun/Qfinance/` | **New in 2.0:** finance applications, one sub-package each (`Qoption_pricing`, `Qportfolio`, `Qrisk`, `Qcredit_risk`) |
| `Qsun/Qanalysis/` | **New in 2.0:** resource-theory and complexity-theory analysis of algorithms |
| `examples/` | Jupyter notebooks with step-by-step examples |
| `tests/` | Test suite (`python -m pytest tests`) |

## Installation
```bash
git clone https://github.com/ChuongQuoc1413017/Quantum_Virtual_Machine.git
```
```bash
pip install numpy
```
Optional, for the faster backends (see [Backends](#backends-compiled-kernels-threads-and-gpu)):
```bash
pip install numba
```
```bash
pip install cupy-cuda12x
```
The second one needs an NVIDIA GPU with CUDA 12. Then run your scripts from the repository folder, or add that folder to your `PYTHONPATH`. To check the version:
```python
import Qsun
print(Qsun.__version__)     # 2.0.0
```

### Tests
The test suite compares every gate with an independent dense-matrix reference on every backend (NumPy, NumPy with threads, gate fusion, Numba), and checks each sub-package against known answers. It needs `pip install pytest` and takes a few seconds:
```bash
python -m pytest tests
```

## Quick start
New to Qsun? Open the tutorial notebook [`examples/Tutorial_Qsun.ipynb`](examples/Tutorial_Qsun.ipynb).

```python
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
```

### Circuit visualization
```python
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
```
```
|Q_0> : ─────H─────●──────────×──M
                   │          │
|Q_1> : ───────────⊕────●─────┼──M
                        │     │
|Q_2> : ──RY(π/2)─────P(π/4)──×──M
```
Options:
- `compact`: put gates on different qubits in the same column.
- `style`: `'unicode'` or `'ascii'`.
- `measure`: draw the final `M` on every qubit.
- `max_width`: wrap long circuits (`None` turns wrapping off).

### Large circuits
```python
circuit = Qubit(26)                      # 2**26 amplitudes, about 1 GB
for q in range(26):
    H(circuit, q)
    RY(circuit, q, 0.3)
for q in range(25):
    CNOT(circuit, q, q + 1)
print(pauli_expectation(circuit, 0, 'Z'))

circuit = Qubit(28, dtype=np.complex64)  # single precision: half the memory
```

### Backends: compiled kernels, threads and GPU
The gate API is the same for every backend. Choose the backend once, before you create circuits:
```python
from Qsun.Qbackend import set_backend, get_backend, to_numpy

set_backend('numba')                       # compiled kernels on all CPU cores + gate fusion
set_backend('numba', threads=4)            # limit the number of threads
set_backend('numpy', threads=8)            # NumPy, with large registers split over a thread pool
set_backend('cupy')                        # state vector on an NVIDIA GPU (CuPy arrays)
set_backend('jax')                         # JAX arrays: circuits work with jax.jit, jax.grad and jax.vmap
set_backend('numpy')                       # back to the default
print(get_backend())                       # {'name': 'numpy', 'threads': 1, 'fusion': False}
```
| Backend | Needs | What it does |
|---|---|---|
| `'numpy'` (default) | NumPy | In-place NumPy kernels. With `threads > 1`, large registers are split into blocks processed by a thread pool. |
| `'numba'` | `pip install numba` | Compiled kernels: multithreaded (`numba.prange`) from 2¹⁴ amplitudes, serial below. Gates with controls only visit the amplitudes where the controls are set (2ⁿ⁻ᶜ work instead of 2ⁿ). The first run compiles the kernels; they are cached on disk after that. |
| `'cupy'` | an NVIDIA GPU and `pip install cupy-cuda12x` | The amplitudes stay on the GPU. `Qgates`, `Qmeas` and `Qwave` work on them, and samples are returned as NumPy arrays. |
| `'jax'` | `pip install jax` (or `jax[cuda12]` for GPU) | Pure kernels (`Qsun/Qjax.py`): every gate returns a new array, so a function that builds a circuit with the usual gates can be differentiated, compiled and batched over its angles. Turns on JAX double precision (`jax_enable_x64`). No gate fusion (XLA fuses a jitted circuit itself). `pauli_expectation` and `pauli_string_expectation` return JAX scalars. |

- **Gate fusion** (`fusion=True`, the default for `'numba'` and `'cupy'`): consecutive single-qubit gates on the same qubit are multiplied into one 2×2 matrix. That matrix is applied when the state is next needed, for example when you read `circuit.amplitude`, measure, or apply a controlled or multi-qubit gate. This means fewer passes over the state vector. Fusion is used from 12 qubits on, because on smaller registers the bookkeeping costs more than it saves.
- **Other sub-packages** (`Qalgorithms`, `Qml`, ...) expect NumPy arrays. Use `to_numpy(circuit.amplitude)` with the CuPy backend, or switch back with `set_backend('numpy')`.
- **JAX example:**
  ```python
  import jax, jax.numpy as jnp
  set_backend('jax')
  def energy(theta):
      circuit = Qubit(2)
      RY(circuit, 0, theta[0]); CNOT(circuit, 0, 1); RX(circuit, 1, theta[1])
      return pauli_string_expectation(circuit, 'ZZ')
  value, gradient = jax.jit(jax.value_and_grad(energy))(jnp.array([0.3, 1.2]))
  ```
  With JAX, the core modules (`Qgates`, `Qmeas`, `Qwave`), Grover oracles, diffusion and the QWOA walks work. Other sub-packages still write into the amplitude array in place, and some only work on NumPy arrays.
- The CuPy backend has been checked with a CPU stand-in for CuPy. It has not been run on a real NVIDIA GPU, because the benchmark machine has none.

### General gates
```python
from Qsun.Qgates import Unitary, CUnitary

circuit = Qubit(4)
U = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])   # any 4x4 unitary
Unitary(circuit, [1, 3], U)              # on qubits 1 and 3 (qubit 1 = most significant)
CUnitary(circuit, 0, [2, 3], U)          # controlled by qubit 0
```

## Quantum algorithms (`Qsun.Qalgorithms`)
| Module | Functions | Algorithm |
|---|---|---|
| `Qfourier` | `QFT`, `IQFT` | Quantum Fourier Transform on all qubits or on a sub-register |
| `Qphase_estimation` | `QPE`, `estimate_phase` | Quantum Phase Estimation of any unitary matrix |
| `Qgrover` | `grover`, `grover_search`, `phase_oracle`, `diffusion`, `optimal_iterations` | Grover search with one or many marked items |
| `Qoracles` | `deutsch_jozsa`, `bernstein_vazirani`, `function_oracle` | One-query oracle algorithms |
| `Qshor` | `shor`, `order_finding`, `order_finding_circuit`, `modular_multiplication` | Shor factoring (quantum order finding + continued fractions) |
| `Qmonte_carlo` | `amplitude_estimation`, `monte_carlo_expectation` | Quantum Monte Carlo: E[f] with amplitude estimation, a quadratic speed-up over classical sampling |
| `Qhhl` | `hhl`, `hhl_circuit` | HHL linear-system solver: phase estimation of e^{iAt}, eigenvalue-controlled rotation, uncomputation, post-selection |
| `Qsignal_processing` | `qsp_phases`, `qsp_polynomial`, `qsp_circuit`, `qsp_unitary`, `chebyshev_coefficients` | Quantum Signal Processing: phases for a target polynomial, its response, and the one-qubit circuit |
| `Qsvt` | `block_encoding`, `qsvt_transform`, `qsvt_circuit`, `qsvt_linear_solver` | Quantum Singular Value Transformation of a block-encoded matrix, and a QSVT linear solver |

```python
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
```

Conventions:
- `QFT|x> = 2^{-m/2} Σ_y e^{2πixy/2^m}|y>`, which equals `sqrt(2**m) * np.fft.ifft`.
- In `QPE` and Shor, the counting register is qubits `0..n_count-1`, and the target/work register is the last qubits.
- Shor's quantum part needs `3·⌈log2 N⌉` qubits. For example, order finding for N = 143 uses 24 qubits and takes about 4 s.
- HHL uses qubit 0 as the rotation ancilla, then the clock register, then the system. A non-Hermitian A is replaced by its Hermitian dilation `[[0, A], [A†, 0]]`. By default, t maps the largest |eigenvalue| to a quarter of the clock range.
- QSP uses the W convention `W(x) = exp(i arccos(x) X)`, so `qsp_phases(f, d)` returns d + 1 phases with Re⟨0|U_Φ(x)|0⟩ = f(x). f needs the parity of d and |f| < 1. `w_to_reflection` converts the phases to the reflection convention used by QSVT.
- In QSVT, the block-encoding ancilla is the most significant qubit. `qsvt_circuit(..., real_part=True)` adds one more qubit in front of it, which averages the sequences for Φ and −Φ to keep the real part f.

## Quantum optimization (`Qsun.Qoptimization`)
| Module | Main functions / classes | Content |
|---|---|---|
| `Qhamiltonian` | `expectation`, `ground_state`, `diagonal`, `transverse_field_ising`, `heisenberg`, `ising_hamiltonian` | Hamiltonians as lists of Pauli terms `[(coefficient, 'XZI'), ...]` |
| `Qoptimizers` | `parameter_shift_gradient`, `finite_difference_gradient`, `adam`, `gradient_descent`, `spsa` | Gradients and classical optimizers |
| `Qvqe` | `VQE`, `hardware_efficient_ansatz` | Variational Quantum Eigensolver |
| `Qqubo` | `qubo_diagonal`, `qubo_to_ising`, `maxcut_qubo`, `number_partitioning_qubo`, `brute_force`, `grover_adaptive_search`, `quantum_annealing` | QUBO problems and QUBO-based algorithms |
| `Qqaoa` | `QAOA` | Quantum Approximate Optimization Algorithm |
| `Qwalk_optimization` | `QWOA`, `ctqw_complete`, `ctqw_hypercube`, `ctqw_cycle` | Quantum Walk Optimization Algorithm, also for constrained problems (walk restricted to the feasible solutions) |

```python
from Qsun.Qoptimization import (VQE, transverse_field_ising, ground_state, QAOA, QWOA, maxcut_qubo,
                                qubo_diagonal, brute_force, grover_adaptive_search, quantum_annealing)

# VQE: ground state of a 4-qubit transverse-field Ising chain
hamiltonian = transverse_field_ising(4, J=1.0, h=1.0)
vqe = VQE(hamiltonian, n_layers=3, iterations=150, seed=0).run()
print(vqe.energy_, ground_state(hamiltonian)[0])            # -4.744 vs exact -4.759

# Max-Cut on a 5-node graph as a QUBO
edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (3, 4), (4, 1)]
Q = maxcut_qubo(5, edges)
print(brute_force(Q))                             # optimal cuts and cost -6
qaoa = QAOA(qubo_diagonal(Q), p=3, iterations=80, seed=0).run()
print(qaoa.best_bitstring_, qaoa.approximation_ratio_, qaoa.success_probability_)
qwoa = QWOA(qubo_diagonal(Q), p=3, graph='complete', iterations=80, seed=0).run()
print(grover_adaptive_search(Q, seed=0)['bitstring'])
print(quantum_annealing(Q, total_time=50, steps=200)[1:])   # (best bitstring, probability of an optimum)
```

## Quantum machine learning (`Qsun.Qml`)
| Module | Main functions / classes | Content |
|---|---|---|
| `Qkernel_methods` | `quantum_kernel_matrix`, `kernel_target_alignment`, `QuantumKernelRidge` | Fidelity quantum kernel K(x, x') = \|⟨φ(x)\|φ(x')⟩\|², computed with one matrix product |
| `Qsvm` | `QSVC` | Quantum support vector classifier: C-SVM (SMO solver) or least-squares SVM |
| `Qnn` | `QNN` | Variational quantum neural network (classification or regression, data re-uploading, parameter-shift training, all samples simulated as one batch) |
| `Qpca` | `QPCA` | Quantum PCA: phase estimation of e^{2πiτρ} on the purified data density matrix |
| `Qreservoir` | `QuantumReservoir` | Quantum reservoir computing (time series, exact input reset) and quantum extreme learning machine (static data) |

All models use a scikit-learn-like interface: `fit`, `predict`, `score`, and `transform` where it applies. Features used as rotation angles should be scaled to about [0, π] (QNN) or [0, 1] (reservoir).

```python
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
```

## Noise (`Qsun.Qnoise`)
| Module | Main functions / classes | Content |
|---|---|---|
| `Qchannels` | `bit_flip`, `phase_flip`, `pauli_channel`, `depolarizing`, `amplitude_damping`, `phase_damping`, `thermal_relaxation`, `coherent_rotation`, `unitary_error`, `compose` | Quantum channels as Kraus operators (checked to be trace preserving) |
| `Qnoise_model` | `NoiseModel` | Errors after chosen gates (`'all'`, `'single'`, `'two'` or gate names), on all or selected qubits, plus readout errors |
| `Qtrajectory` | `run_trajectories`, `Qubit(n, noise=model)` | Monte Carlo wavefunction simulation: memory 2^n, scales to many qubits |
| `Qdensity` | `density_matrix`, `DensityMatrix` | Exact noisy density matrix of any Qsun circuit (replay of its gate log), up to about 12 qubits |
| `Qreadout` | `apply_readout_error`, `measure_noisy`, `mitigate_readout` | Measurement errors and their correction |
| `Qmitigation` | `zero_noise_extrapolation`, `extrapolate` | Zero-noise extrapolation |

```python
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
```

## Finance (`Qsun.Qfinance`)
Each application is its own sub-package. They share these modules:
- `Qdistributions`: discretized log-normal, normal and correlated distributions.
- `Qestimation`: amplitude estimation alongside a classical Monte Carlo baseline. `quantum_expectation(..., method='qpe' | 'iae')` and `estimate_objective(circuit, objective)` work on any prepared circuit.
- `Qiterative_estimation`: `iterative_amplitude_estimation`. It needs no phase estimation, so there is no counting register and no QFT. Each round runs only Q^k A|0⟩ and measures it. Rounds stop once the interval on a is narrower than 2ε, at confidence 1 − α (Clopper–Pearson or Chernoff–Hoeffding intervals).
- `Qstate_preparation`: circuits built from Qsun gates.
  - `load_distribution` / `distribution_circuit`: a Grover–Rudolph tree with Möttönen multiplexors, using 2ⁿ − 1 RY and 2ⁿ − 2 CNOT gates.
  - `payoff_rotation`: exact. `linear_rotation`: O(n) controlled RY.
  - `comparator`.
  - `european_call_circuit`: the full operator A of a call on n + 2 qubits.

| Sub-package | Main classes | Application | Quantum method |
|---|---|---|---|
| `Qfinance.Qoption_pricing` | `EuropeanOption`, `BasketOption`, `black_scholes` | European call, put and digital options, and basket options on two correlated assets | Amplitude estimation, about 1/M error vs 1/√M for Monte Carlo |
| `Qfinance.Qportfolio` | `PortfolioOptimizer`, `markowitz_qubo`, `random_market`, `returns_from_prices` | Markowitz mean-variance selection of exactly B assets, efficient frontier | QAOA (penalty), QWOA (walk on the feasible portfolios), CVaR-VQE, Grover Adaptive Search |
| `Qfinance.Qrisk` | `RiskAnalysis`, `portfolio_loss_distribution` | Expected loss, CDF, Value at Risk (bisection) and CVaR of a loss distribution | Amplitude estimation |
| `Qfinance.Qcredit_risk` | `CreditRiskAnalysis` | Loss of a loan portfolio under the Gaussian conditional-independence (Vasicek) model | Amplitude estimation |

```python
from Qsun.Qfinance.Qoption_pricing import EuropeanOption
from Qsun.Qfinance.Qportfolio import PortfolioOptimizer, random_market
from Qsun.Qfinance.Qrisk import RiskAnalysis, portfolio_loss_distribution
from Qsun.Qfinance.Qcredit_risk import CreditRiskAnalysis

option = EuropeanOption(S0=100, K=105, r=0.05, sigma=0.25, T=0.5, kind='call', n_qubits=4)
print(option.quantum_price(n_count=9))        # price, exact price on the grid, Black-Scholes, error bound, oracle calls
print(option.classical_price(n_samples=511))  # Monte Carlo with the same budget is about 10x less accurate
print(option.quantum_price(method='iae', epsilon=0.002, alpha=0.05))   # iterative AE: n_qubits + 1 qubits, a confidence interval
print(option.quantum_price_circuit(c=0.1, epsilon=0.0005))             # IAE on the gate-level circuit (distribution + comparator + rotation)

from Qsun.Qfinance import distribution_circuit, iterative_amplitude_estimation
circuit = distribution_circuit(option.probabilities)                   # RY + CNOT gates: amplitudes sqrt(p)
print(circuit.circuit_text())

mu, sigma = random_market(6, seed=4)
portfolio = PortfolioOptimizer(mu, sigma, risk_factor=0.5, budget=3)
print(portfolio.solve_exact()['selection'], portfolio.solve_qwoa(p=3)['selection'], portfolio.solve_vqe()['selection'])

losses, probabilities = portfolio_loss_distribution([0.5, 0.3, 0.2], mu[:3], sigma[:3, :3], value=1000, n_qubits=5)
risk = RiskAnalysis(losses, probabilities)
print(risk.var_quantum(alpha=0.95, n_count=9), risk.cvar(0.95))

credit = CreditRiskAnalysis(default_probabilities=[0.15, 0.25, 0.1, 0.2], sensitivities=[0.1, 0.05, 0.2, 0.15],
                            loss_given_default=[1, 2, 1.5, 1], n_z=3)
print(credit.expected_loss_quantum(n_count=8), credit.var_quantum(0.95, n_count=9))
```

Notes:
- **Distribution loading.** The pricing classes load the distribution exactly, as amplitudes. `Qstate_preparation` builds the same states from RY and CNOT gates. The exact loader needs O(2ⁿ) gates. Efficient loaders exist for log-concave densities, trained circuits (qGAN) and matrix-product states.
- **Linear payoff rotation.** `european_call_circuit` uses O(n) rotations instead of O(2ⁿ). Its bias falls like c², but an error δ in P(1) becomes an error of span·δ/c on the price. A small c therefore needs a small ε.
- **Iterative AE.** `oracle_calls` counts every Grover application over all shots. For the same precision, IAE needs about as many calls as QPE-based estimation, but its circuits are shallower and it uses no counting qubits.
- **Grid errors.** The quantum algorithms estimate the value on the discretized grid. That value approaches Black–Scholes as the grid gets finer and wider (`n_qubits`, `n_std`).
- **VaR far in the tail.** Neighbouring loss levels can have CDF values closer together than the precision of amplitude estimation, so VaR can come out one grid level away from the exact value.

## Data complexity (`Qsun.Qdata`)
`Qdata` measures how complex a dataset is, both as classical data and as quantum data. The metrics follow C. Pere, *Does data complexity predict quantum advantage?*, arXiv:2509.16410. Where the paper leaves estimator details open, the defaults follow its public code. All 1.x names still work: `Qdata.PauliZExpectation`, `ConnectedCorrelator`, `EntanglementEntropy`, `intrinsic_dim_from_cov`, `sepctral_complex_kernel` and `kolmogorov_complex`.

| Sub-package / module | Main functions | Metrics |
|---|---|---|
| `Classical.Qgeometry` | `intrinsic_dim_pca`, `intrinsic_dim_twonn`, `kernel_effective_rank`, `spectral_complexity` | PCA effective dimension (Σλ)²/Σλ², TwoNN intrinsic dimension, RBF-kernel effective rank (median heuristic), kernel effective dimension Tr(K(K+λI)⁻¹) |
| `Classical.Qinformation` | `differential_entropy`, `mutual_information`, `pairwise_mutual_information`, `total_correlation`, `higher_order_mutual_information`, `interaction_order` | Kozachenko–Leonenko entropy, KSG mutual information I₂, multi-information I_h (KSG or MINE), interaction order (highest order of a non-negligible joint central moment) |
| `Classical.Qalgorithmic` | `compression_ratio`, `kolmogorov_complex`, `mdl_autoencoder` | gzip compressibility, autoencoder minimum description length (bits per sample) |
| `Classical.Qtopology` | `persistence`, `topological_complexity`, `normalized_topological_complexity`, `betti_numbers` | Vietoris–Rips persistent homology. Two complexity measures: the paper's original C_top, and the corrected T*, which excludes H₀, normalizes by the diameter and is scale invariant |
| `Classical.Qprofile` | `complexity_profile`, `RankNormalizer`, `rank_normalize` | The complexity vector v(D) of 10 components, rank-normalized against a reference set (Eq. 6 of the paper) |
| `Quantum.Qcorrelators` | `PauliZExpectation`, `ConnectedCorrelator` | n-body ⟨Z…Z⟩ and connected correlators u₂, u₃, u₄ |
| `Quantum.Qentanglement` | `entanglement_entropy`, `quantum_mutual_information`, `total_correlation`, `EntanglementEntropy` | Entanglement entropy (nats), I(A:B), multi-information |
| `Quantum.Qresources` | `stabilizer_magic`, `collective_spin_qfi`, `mps_bond_dimension` | Stabilizer Rényi-2 magic, normalized collective-spin quantum Fisher information in [1/n, 1], MPS bond dimension |
| `Quantum.Qensemble` | `kernel_effective_rank`, `ensemble_entanglement`, `fubini_study_persistence`, `ensemble_expressibility`, `quantum_complexity_profile`, ... | Metrics of a set of states: fidelity-kernel rank, mean entanglement, magic and QFI, Fubini–Study persistent homology Σ(ℓ/(π/2))² (Eq. 8), KL divergence from Haar |
| `Quantum.Qembedding` | `encode`, `encode_dataset`, `interaction_vector`, `lightcone_width`, `ENCODINGS` | The paper's 10 encodings (angle, ZZ, amplitude, re-uploading) and the interaction vector q(D, φ) of the embedded data |

```python
import numpy as np
from Qsun.Qdata import Classical, Quantum

X = np.random.default_rng(0).normal(size=(300, 6))
print(Classical.complexity_profile(X))           # H, d_pca, d_2nn, I_2, I_h, K, M, R, T, T_star
print(Classical.intrinsic_dim_twonn(X), Classical.normalized_topological_complexity(X))

ghz = np.zeros(16); ghz[[0, 15]] = 2**-0.5
print(Quantum.entanglement_entropy(ghz), Quantum.collective_spin_qfi(ghz))    # ln 2, 1.0
print(Quantum.interaction_vector(X, 'zz-r1-full', n_qubits=4, n_states=100))  # q(D, phi)
```

Notes:
- **No new dependency.** Persistent homology uses ripser if it is installed. Otherwise it uses a NumPy column reduction, which handles about 100 points in H₁ and about 40 in H₂, so point clouds are subsampled.
- **Some estimator details are choices.** The paper's code computes R as an entropy effective rank, and its formula Tr(K(K+λI)⁻¹) is also available, as `spectral_complexity`. I_h uses KSG by default (deterministic, no training); MINE, the paper's estimator, is available with `method='mine'`. The quantum interaction vector adds two components that the paper's code leaves empty: expressibility of the embedded ensemble and Fubini–Study topology. Its locality component is the backward light-cone width of the read-out qubit.
- The paper's own finding is that these metrics do **not** predict a quantum advantage on its benchmark: the pre-registered R² was negative. Use them to describe datasets, not to predict an advantage.

## Simulators (`Qsun.Qsimulator`)
A state vector needs 16·2ⁿ bytes, so it stops at about 30 qubits. Many circuits have structure that a different simulator can exploit. `Qsimulator` provides five simulators behind the same interface, and `simulate` picks the cheapest one for each circuit.

| Method | Class | Best for | Cost |
|---|---|---|---|
| `state_vector` | `StateVectorSimulator` | any circuit up to about 30 qubits | 16·2ⁿ bytes, ~2ⁿ operations per gate |
| `stabilizer` | `CliffordTSimulator(n, clifford_only=True)` | Clifford circuits (H, S, CNOT, CZ, SWAP, iSWAP, Paulis, rotations by multiples of π/2), any n | O(n) per gate (Gottesman–Knill) |
| `clifford_t` | `CliffordTSimulator` | Clifford circuits with a few T gates or other small non-Clifford gates, any n | the state is Σ c_b Q_b \|S⟩: Pauli operators on one stabilizer state; each T doubles the number of terms (≤ 2ᵗ), and Clifford gates never add terms |
| `mps` | `MPSSimulator` | low-entanglement circuits (shallow, 1D, product-like), hundreds of qubits | O(n χ²) memory and O(χ³) per gate for bond dimension χ; truncation with `max_bond` and `cutoff` |
| `sparse` | `SparseSimulator` | nearly classical circuits (reversible arithmetic, oracles, few Hadamards), up to 62 qubits | O(number of non-zero amplitudes) per gate |

```python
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
```

Notes:
- **Choosing a method.** `Qanalysis.simulation_cost(circuit)` now estimates the memory and number of operations of every simulator from the gate log alone, before anything is simulated. It works on a lazy `Circuit` or on a circuit already run. It uses:
  - whether each gate is Clifford, from its matrix;
  - the number of Pauli terms of each non-Clifford gate;
  - an operator-Schmidt-rank bound on the MPS bond dimension across every cut;
  - the growth of the number of non-zero amplitudes.

  `cheapest_method` is the cheapest exact method that fits in `max_memory`. `cheapest_any_method` also allows a truncated MPS. These are upper bounds: interference can make the real cost lower.
- **Lazy circuits.** A gate called on a `Circuit` is written to its log in the same format as on a real circuit, so drawings, `circuit_resources` and `Qnoise` work on it. `Circuit.from_wavefunction(circuit)` copies the log of a circuit that was already built. Functions that read amplitudes directly (for example Grover's `phase_oracle`) need a real state vector.
- **Global phase.** The stabilizer and Clifford+T simulators are exact up to a global phase. Clifford+T sampling enumerates the support of the state, so it is limited when the support is huge; amplitudes and Pauli expectations work for any n.
- **Cost of the recording hook.** Gates on ordinary circuits are about 0.25 µs slower per call (about 6% on 4 qubits), because each one checks whether its circuit is lazy.

## Algorithm analysis (`Qsun.Qanalysis`)
Quantum algorithms are powered by **resources** (entanglement, coherence and magic, i.e. non-stabilizerness), and their value is measured by **complexity**: how much they cost compared with the best classical method. This sub-package measures both.

| Module | Main functions | Content |
|---|---|---|
| `Qentanglement` | `entanglement_entropy`, `schmidt_rank`, `negativity`, `log_negativity`, `meyer_wallach`, `concurrence`, `entanglement_profile` | Entanglement of a state across cuts, between pairs, and globally |
| `Qresources` | `l1_coherence`, `relative_entropy_coherence`, `participation_ratio`, `pauli_spectrum`, `stabilizer_renyi_entropy`, `is_stabilizer_state` | Coherence and magic. Magic (non-stabilizerness) is the resource Clifford circuits lack |
| `Qcircuit_cost` | `circuit_resources` | Gate counts, depth, 2-qubit depth, parameters, Clifford vs non-Clifford gates, T-count estimate, connectivity |
| `Qcomplexity` | `simulation_cost`, `query_complexity`, `complexity_profile`, `fit_scaling`, `COMPLEXITY_CLASSES` | Classical-simulation cost of every `Qsimulator` method (state vector, stabilizer, Clifford+T, MPS, sparse) estimated from the gate log, plus the theoretical stabilizer-rank cost, quantum vs classical queries, speed-up type and caveats for 16 algorithms, polynomial vs exponential fits |
| `Qexpressibility` | `expressibility`, `entangling_capability`, `gradient_variance`, `barren_plateau_scan` | Diagnostics of variational circuits |

```python
from Qsun.Qanalysis import (entanglement_entropy, meyer_wallach, stabilizer_renyi_entropy, circuit_resources,
                            simulation_cost, query_complexity, complexity_profile, barren_plateau_scan)
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import H, CNOT, T

ghz = Qubit(4)
H(ghz, 0)
for q in range(1, 4):
    CNOT(ghz, 0, q)
print(entanglement_entropy(ghz, [0, 1]), meyer_wallach(ghz))   # 1.0 1.0
print(stabilizer_renyi_entropy(ghz))                            # 0.0: GHZ is a stabilizer state
print(simulation_cost(ghz)['cheapest_method'])                  # 'stabilizer' (Gottesman-Knill)

magic = Qubit(1); H(magic, 0); T(magic, 0)
print(stabilizer_renyi_entropy(magic))                          # log2(4/3) = 0.415

print(circuit_resources(ghz)['t_count_estimate'])              # 0
print(query_complexity('grover', n=20))                         # 804 quantum vs ~524288 classical queries
print(complexity_profile('shor')['speedup'])
print(barren_plateau_scan([2, 4, 6], cost='global', n_samples=100)['variance'])   # shrinks with n
```

## Examples
| Notebook | Content |
|---|---|
| [`examples/Tutorial_Qsun.ipynb`](examples/Tutorial_Qsun.ipynb) | **Start here:** step-by-step tutorial covering circuits, gates, drawing, measurement, noise, large circuits, custom gates, data encoding, gradients, a tour of all sub-packages, and a cheat sheet |
| [`examples/VQE_Ising_Qsun.ipynb`](examples/VQE_Ising_Qsun.ipynb) | Variational Quantum Eigensolver for the transverse-field Ising model with parameter-shift gradients |
| [`examples/Quantum_Algorithms_Qsun.ipynb`](examples/Quantum_Algorithms_Qsun.ipynb) | QFT, QPE, Grover, Deutsch–Jozsa, Bernstein–Vazirani and Shor, step by step |
| [`examples/Quantum_Optimization_Qsun.ipynb`](examples/Quantum_Optimization_Qsun.ipynb) | VQE (Heisenberg chain), Max-Cut with QAOA, constrained portfolio selection with QWOA, number partitioning with Grover Adaptive Search, quantum annealing |
| [`examples/Quantum_ML_Qsun.ipynb`](examples/Quantum_ML_Qsun.ipynb) | Quantum kernels and feature-map choice, QSVC, QNN (classification and regression), Quantum PCA, quantum reservoir computing (memory capacity, NARMA2) |
| [`examples/Quantum_Analysis_Qsun.ipynb`](examples/Quantum_Analysis_Qsun.ipynb) | Resource and complexity analysis: entanglement (area vs volume law, Shor's registers), coherence and magic, T-count, classical-simulation cost, query complexity, measured scaling of Grover Adaptive Search, expressibility and barren plateaus |
| [`examples/Quantum_Finance_Qsun.ipynb`](examples/Quantum_Finance_Qsun.ipynb) | Quantum finance: loading price distributions, option pricing (quantum vs classical error, basket options), portfolio optimization and the efficient frontier, VaR and CVaR, credit risk with correlated defaults |
| [`examples/Comparison_Qsun.ipynb`](examples/Comparison_Qsun.ipynb) | Qsun 2.0 vs Qsun 1.0 (from git history) and vs Qiskit Aer, PennyLane, Cirq and Qulacs: correctness, speed, small-circuit overhead, gradients, noisy simulation, features. Needs `pip install qiskit qiskit-aer pennylane cirq qulacs` |

## Performance (Qsun 1.x vs 2.0)
Benchmark: one layer of `H`, `RY` and `RZ` on every qubit plus a CNOT chain, then ⟨Z⟩. Run on a 10-core Apple laptop with 16 GB of RAM.

| Qubits | Gates | Qsun 1.x | Qsun 2.0 |
|---:|---:|---:|---:|
| 14 | 55 | 0.35 s | 0.002 s |
| 18 | 71 | 5.7 s | 0.05 s |
| 24 | 95 | ~10 min (estimated) | 3.6 s |
| 28 | 111 | out of memory | 94 s (48 s with `complex64`) |

**Backends** (benchmark: 4 layers of `RY`, `RZ` and a CNOT chain, 10-core Apple M4; time in seconds):

| Qubits | NumPy | NumPy, 10 threads | Numba, 1 thread | Numba, 10 threads | Numba, 10 threads + fusion | Qiskit Aer 0.18 |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | 0.36 | 0.26 | 0.17 | 0.069 | **0.051** | 0.062 |
| 22 | 2.04 | 1.28 | 0.77 | 0.30 | **0.19** | 0.23 |
| 24 | 9.30 | 5.93 | 3.42 | 1.83 | **1.23** | 1.33 |
| 26 | 39.9 | 36.5 | 20.4 | 11.9 | **7.8** | 9.6 |

Small variational circuits are also faster: a 4-qubit encoding circuit takes 0.09 ms in 2.0, against 0.16 ms in 1.x. The memory needed is 16 · 2ⁿ bytes with `complex` (8 · 2ⁿ with `complex64`). For example, 28 qubits need 4 GB.

## Upgrading from Qsun 1.x
Your 1.x code runs unchanged. Keep these points in mind:
- Gates now modify `wavefunction.amplitude` **in place**. To keep a snapshot of a state, copy it first, for example `saved = circuit.amplitude.copy()` or `copy.deepcopy(circuit)`.
- `wavefunction.state` (the list of bitstrings) is built only when it is used. Use the new `wavefunction.qubit_num` to get the number of qubits instead of `len(wavefunction.state[0])`.
- Real-valued amplitudes, for example from `qubit_encode` or `unit_encode`, are converted to complex automatically at the first gate.
- Qubit 0 is still the **most significant bit**: in `|q0 q1 ... qn-1>`, qubit 0 is the left-most character.

## Changelog
- **2.0.0 (Dec 2026)**
  - Vectorized, in-place NumPy kernels for all gates and measurements, and for `Qdata` and `Qkernels`.
  - New `Qsun.Qbackend` with `set_backend('numpy' | 'numba' | 'cupy', threads, fusion)`:
    - optional compiled Numba kernels (`Qsun/Qcompiled.py`), multithreaded for large registers, with control-aware loops;
    - gate fusion of single-qubit gates;
    - multithreading for the NumPy backend;
    - GPU state vectors with CuPy through the same API.
  - JAX backend (`set_backend('jax')`, `Qsun/Qjax.py`): pure gate kernels, traced gate angles and matrices, `jax.jit` / `jax.grad` / `jax.vmap` over circuits built with the usual gate API.
  - The basis bitstrings are built only when needed. Added `Qubit(n, dtype=...)` and `wavefunction.qubit_num`.
  - New gates `Unitary`, `CUnitary` and `Permutation`. New measurements `register_probabilities` and `measure_register`.
  - New sub-package `Qsun.Qalgorithms`: QFT, QPE, Grover, Shor, Deutsch–Jozsa, Bernstein–Vazirani and Quantum Monte Carlo (amplitude estimation).
  - New sub-package `Qsun.Qoptimization`: Hamiltonian tools, optimizers (parameter shift, Adam, SPSA), VQE, QAOA, QUBO tools, Grover Adaptive Search, quantum annealing and QWOA.
  - New sub-package `Qsun.Qml`: quantum kernel methods, QSVC, QNN, QPCA and quantum reservoir computing.
  - New gate `Diagonal` and new measurement `pauli_string_expectation`.
  - New sub-package `Qsun.Qnoise`:
    - Kraus channels, `NoiseModel` with readout errors, and `Qubit(n, noise=model)`.
    - Simulation by quantum trajectories or exact density matrices.
    - Readout mitigation and zero-noise extrapolation.
  - Gates log their matrix data, so any circuit can be replayed on a density matrix.
  - New sub-package `Qsun.Qfinance`, with one sub-package per application:
    - `Qoption_pricing`: European and basket options.
    - `Qportfolio`: Markowitz with QAOA, QWOA, CVaR-VQE and GAS.
    - `Qrisk`: VaR and CVaR.
    - `Qcredit_risk`.
  - New sub-package `Qsun.Qanalysis`: entanglement, coherence and magic measures, circuit resource counting (T-count, depth), classical-simulation cost, query complexity, complexity profiles, scaling fits, expressibility and barren-plateau analysis.
  - New circuit drawings (`Qsun/Qvisual.py`): compact text with angles and wrapping, ASCII mode, and a matplotlib figure (`draw()`). Gates record their angles, and `S` and `T` now appear as a single gate.
  - New example notebooks in `examples/`: a getting-started tutorial, VQE, quantum algorithms, quantum optimization, quantum machine learning, algorithm analysis, quantum finance, and a comparison with Qsun 1.0, Qiskit, PennyLane, Cirq and Qulacs.
  - Dec 04, 2026, fixes and improvements:
    - The `OR` gate is now written to the gate log. Before, it was missing from circuit drawings, resource counts, noise models and density-matrix replays.
    - `circuit_resources` reports the real circuit depth. Before, a gate also blocked the wires it only crosses in a drawing, so the depth of circuits with long-range gates was too large.
    - Grover search counts repeated marked items once (they gave a success probability above 1 and a wrong number of iterations).
    - `cvar_quantum` estimates CVaR as VaR + E[(L − VaR)⁺] / P(L ≥ VaR). It is more accurate and can no longer fall below VaR.
    - `amplitude_encode` accepts lists and complex samples and rejects the zero vector. `Chebyshev_encode` works with one feature. `entangle` rejects unknown patterns.
    - `EntanglementEntropy.entanglement_entropy((0, 1))` treats a tuple of qubit indices as the subsystem. `register_probabilities` rejects repeated qubits. `QAOA` reports an approximation ratio of 1 for a constant cost.
    - Noisy trajectories are 3–6× faster for Kraus channels (amplitude and phase damping, thermal relaxation): the operator is sampled from the reduced density matrix of the affected qubits, and only that operator is applied.
    - `collapse_one` returns the measured value (0 or 1). New `wavefunction.copy()`.
    - `bivariate_lognormal` (used by basket options) computes each cell as the mass of a bivariate-normal rectangle. Both marginals are now exact for any correlation, and a correlation of ±1 no longer gives NaN.
    - `QPCA` no longer drops components whose eigenvalues are close. A peak's tail is cleared only while it keeps falling. Components that share an unresolved peak are separated through the post-measurement state.
    - `QNN` encodes every feature: feature i goes on qubit i % n_qubits, with alternating RY / RZ rotations beyond n_qubits. A refit on data with a different number of features re-derives `n_qubits`.
    - `optimal_iterations` and `query_complexity('grover')` choose the number of iterations that maximizes sin²((2k+1)θ). The floor formula was wrong when many items are marked (N = 16, M = 9: 0.316 instead of 0.5625).
    - `ConnectedCorrelator.u4` subtracts ⟨Zi⟩⟨Zj⟩⟨Zk⟩⟨Zl⟩ once (it added 3×), so a product state gives 0.
    - `hadamard_test` returns Re⟨ψ₁|ψ₂⟩ (Im with `imaginary=True`). Before, its CNOT circuit returned neither the overlap nor its square.
    - New test suite in `tests/`.
  - Dec 05, 2026: new algorithms in `Qsun.Qalgorithms`:
    - `Qhhl`: HHL linear-system solver.
    - `Qsignal_processing`: Quantum Signal Processing (phase finding by Newton's method on symmetric phases).
    - `Qsvt`: block encodings, the QSVT sequence as gates or as a matrix, polynomial transformations of singular values or eigenvalues, and a QSVT linear solver.
    - `complexity_profile` now has entries for `hhl`, `qsp` and `qsvt`.
  - Dec 05, 2026: new sub-package `Qsun.Qsimulator`. It adds lazy circuits and stabilizer, Clifford+T, MPS, sparse and state-vector simulators behind one interface. `simulate(circuit)` chooses the cheapest, and `Qanalysis.simulation_cost` now estimates every method from the gate log.
  - Dec 05, 2026: `Qsun/Qdata.py` became the sub-package `Qsun.Qdata`, with `Classical` and `Quantum` data complexity metrics (arXiv:2509.16410). The old names still import from `Qsun.Qdata`.
  - Dec 05, 2026: new modules in `Qsun.Qfinance`:
    - `Qiterative_estimation`: iterative amplitude estimation (Grinko et al. 2021). It is available as `method='iae'` in `quantum_expectation`, `EuropeanOption`, `BasketOption` and `RiskAnalysis.expected_loss_quantum`, and through `estimate_objective`.
    - `Qstate_preparation`: state-preparation circuits (Grover–Rudolph loading with uniformly controlled RY, exact and linear payoff rotations, comparator, and a gate-level European call with `EuropeanOption.quantum_price_circuit`).
- **1.x (2021 – Jan 2026)**
  - Jan 2026: new data encodings (`YZ_CX`, `HighDim`, `HZY_CZ`, `Chebyshev`, `ZFeatureMap`, `ZZFeatureMap`, ...).
  - Dec 2025: `ISWAP`, `SISWAP`, Hadamard test, many-body correlators and entanglement entropy.
  - Oct 2025: controlled rotations `CRX`, `CRY`, `CRZ`, Pauli expectations and the projected quantum kernel.
  - 2021: first release (state-vector simulator, gates, measurements, encodings, quantum kernels, quantum walks).

## Citation policy

If you use Qsun in a scientific publication, we would appreciate a citation to the following papers, including the introduction of the library and the original introduction of measures used:

```
@article{Nguyen_2022,
doi = {10.1088/2632-2153/ac5997},
url = {https://doi.org/10.1088/2632-2153/ac5997},
year = {2022},
month = {mar},
publisher = {IOP Publishing},
volume = {3},
number = {1},
pages = {015034},
author = {Nguyen, Quoc Chuong and Ho, Le Bin and Nguyen Tran, Lan and Nguyen, Hung Q},
title = {Qsun: an open-source platform towards practical quantum machine learning applications},
journal = {Machine Learning: Science and Technology},
abstract = {Currently, quantum hardware is restrained by noises and qubit numbers. Thus, a quantum virtual machine (QVM) that simulates operations of a quantum computer on classical computers is a vital tool for developing and testing quantum algorithms before deploying them on real quantum computers. Various variational quantum algorithms (VQAs) have been proposed and tested on QVMs to surpass the limitations of quantum hardware. Our goal is to exploit further the VQAs towards practical applications of quantum machine learning (QML) using state-of-the-art quantum computers. In this paper, we first introduce a QVM named Qsun, whose operation is underlined by quantum state wavefunctions. The platform provides native tools supporting VQAs. Especially using the parameter-shift rule, we implement quantum differentiable programming essential for gradient-based optimization. We then report two tests representative of QML: quantum linear regression and quantum neural network.}
}
```
