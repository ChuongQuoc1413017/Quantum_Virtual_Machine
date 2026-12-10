# Qsun 2.0: Quantum Virtual Machine using NumPy

**Qsun** is an open-source quantum virtual machine written in Python. It simulates a quantum computer through its wavefunction (state vector). It provides native tools for:
- variational algorithms and quantum machine learning;
- textbook and advanced quantum algorithms;
- noise;
- simulators beyond the state vector;
- data complexity;
- quantum networks;
- quantum verification.

**Version** 2.0.0 · **Paper** [doi:10.1088/2632-2153/ac5997](https://doi.org/10.1088/2632-2153/ac5997) · **Documentation** [chuongquoc1413017.github.io/Quantum_Virtual_Machine](https://chuongquoc1413017.github.io/Quantum_Virtual_Machine/)

## Highlights
- **Fast.**
  - Vectorized, in-place gates, up to ~100× faster than Qsun 1.x.
  - About 28 qubits on a 16 GB laptop.
  - Optional Numba backend (all CPU cores, gate fusion), on par with Qiskit Aer.
  - Optional CuPy backend for NVIDIA GPUs.
  - Optional JAX backend: `jax.grad`, `jax.jit` and `jax.vmap` over circuits written with the usual gates.
- **Light.** NumPy is the only requirement.
- **Compatible.** All 1.x code runs unchanged. Circuits import and export as **OpenQASM 2 and 3**.
- **Beyond 30 qubits.** Lazy circuits run on stabilizer, Clifford+T, MPS or sparse simulators. Qsun picks the cheapest one.
- **Batteries included.** Ten sub-packages, from textbook algorithms to quantum networks and verification, with example notebooks.

| Sub-package | What it does |
|---|---|
| core (`Qcircuit`, `Qgates`, `Qmeas`, `Qvisual`, `Qbackend`) | 26 gates incl. `Unitary`, `Permutation`, `Diagonal`; measurements and Pauli expectations; text and matplotlib drawings; NumPy / Numba / CuPy / JAX backends |
| `Qqasm` | OpenQASM 2.0 / 3 import and export, checked against Qiskit |
| `Qalgorithms` | QFT, phase estimation, Grover, Shor, Deutsch–Jozsa, Bernstein–Vazirani, Quantum Monte Carlo, HHL, QSP, QSVT |
| `Qoptimization` | VQE, QAOA, QUBO tools, Grover Adaptive Search, quantum annealing, QWOA |
| `Qml` | Quantum kernels, QSVC, QNN, quantum PCA, quantum reservoir computing |
| `Qnoise` | Kraus channels, T1/T2, readout errors, trajectories, exact density matrices, mitigation |
| `Qanalysis` | Entanglement, coherence, magic, T-count, simulation cost, query complexity, barren plateaus, dynamical Lie algebras |
| `Qfinance` | Option pricing, portfolio optimization, VaR / CVaR, credit risk; QPE-based and iterative amplitude estimation, gate-level state preparation |
| `Qdata` | Data complexity (arXiv:2509.16410): `Classical` (entropy, intrinsic dimension, mutual information, compressibility, topology) and `Quantum` (entanglement, magic, QFI, kernel rank, embedded data) |
| `Qsimulator` | Lazy circuits (hundreds of qubits); stabilizer, Clifford+T, MPS, sparse and state-vector simulators; `simulate()` picks the cheapest |
| `Qnetwork` | **New.** Quantum networks: protocols (teleportation, swapping, purification), routing and repeater chains, QEC across nodes (erasures, noisy syndromes, distributed qubits), network sampling, graph states |
| `Qverify` | **New.** Verification: exact state / circuit / channel checks, direct fidelity estimation, stabilizer testing, classical shadows, hypothesis tests, diamond distance, algorithm specifications, cross-check with Qiskit |

## Installation
```bash
git clone https://github.com/ChuongQuoc1413017/Quantum_Virtual_Machine.git
```
```bash
pip install numpy
```
Run your scripts from the repository folder, or add it to your `PYTHONPATH`. The optional packages are:
- `numba`: compiled backend.
- `cupy-cuda12x`: GPU backend.
- `jax`: JAX backend (automatic differentiation, `jit`, `vmap`).
- `matplotlib`: drawings.
- `networkx`: graph import and export.
- `ripser`: faster persistent homology in `Qdata`.
- `qiskit`: cross-checks.
- `pytest`: the unit tests.

## Quick start
```python
import numpy as np
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import H, CNOT, RY
from Qsun.Qmeas import measure_all, pauli_string_expectation

circuit = Qubit(3)                       # |000>
H(circuit, 0)
CNOT(circuit, 0, 1)
CNOT(circuit, 1, 2)                      # GHZ state (|000> + |111>)/sqrt(2)
RY(circuit, 2, np.pi/8)

print(circuit.probabilities())
print(measure_all(circuit, 1000))        # (bitstrings, counts)
print(pauli_string_expectation(circuit, 'ZZI'))
circuit.visual_circuit()                 # text drawing; circuit.draw() for matplotlib
print(circuit.to_qasm())                 # OpenQASM 2.0
```
```
|Q_0> : ──H──●──────────────M
             │
|Q_1> : ─────⊕──●───────────M
                │
|Q_2> : ────────⊕──RY(π/8)──M
```
A taste of the sub-packages:
```python
from Qsun.Qalgorithms import shor, grover_search, hhl
from Qsun.Qsimulator import Circuit, simulate
from Qsun.Qnetwork import waxman_network, route, steane_code
from Qsun.Qverify import circuit_equivalence, direct_fidelity_estimation, depolarized_state

print(shor(21, seed=1))                                         # (3, 7)
print(grover_search(8, ['10110011'])[2])                        # success probability 0.9999...
print(hhl([[1.5, 0.5], [0.5, 1.5]], [1, 0], n_clock=4)['x'].real)  # [ 0.75 -0.25]

big = Circuit(300); H(big, 0)                                   # lazy: no 2^300 amplitudes
for q in range(299): CNOT(big, q, q + 1)
print(simulate(big).chosen_method)                              # a cheap exact simulator (MPS here)

net = waxman_network(25, seed=7)
print(route(net, 0, 13, metric='fidelity'))                     # best path, end-to-end fidelity, time
print(steane_code().logical_error_rate(0.0025, 0.0025, 0.0025, seed=0)['logical_error_rate'])

ghz = np.zeros(8); ghz[[0, 7]] = 2**-0.5
print(direct_fidelity_estimation(depolarized_state(ghz, 0.1), ghz, seed=0)['fidelity'])   # ~0.91
```
Speed up large circuits with `from Qsun.Qbackend import set_backend; set_backend('numba')`. The gate API does not change.

## Examples
Every notebook in [`examples/`](examples) explains each step: the problem, why it matters, the data and formulas, and how Qsun solves it. Each comes with a workflow figure and references.

| Notebook | Topic |
|---|---|
| [`Tutorial_Qsun`](examples/Tutorial_Qsun.ipynb) | **Start here**: circuits, gates, drawing, measurement, noise, gradients, a tour of every sub-package |
| [`VQE_Ising_Qsun`](examples/VQE_Ising_Qsun.ipynb) | VQE for the transverse-field Ising model |
| [`Quantum_Algorithms_Qsun`](examples/Quantum_Algorithms_Qsun.ipynb) | QFT, QPE, Grover, Deutsch–Jozsa, Bernstein–Vazirani, Shor |
| [`Quantum_Optimization_Qsun`](examples/Quantum_Optimization_Qsun.ipynb) | VQE, QAOA (Max-Cut), QWOA, Grover Adaptive Search, annealing |
| [`Quantum_ML_Qsun`](examples/Quantum_ML_Qsun.ipynb) | Quantum kernels, QSVC, QNN, QPCA, reservoir computing |
| [`Quantum_Analysis_Qsun`](examples/Quantum_Analysis_Qsun.ipynb) | Resource and complexity analysis of algorithms |
| [`Quantum_Finance_Qsun`](examples/Quantum_Finance_Qsun.ipynb) | Option pricing, portfolios, VaR / CVaR, credit risk |
| [`Quantum_Network_Qsun`](examples/Quantum_Network_Qsun.ipynb) | **New**: protocols, repeaters, network QEC, network sampling |
| [`Quantum_Verification_Qsun`](examples/Quantum_Verification_Qsun.ipynb) | **New**: learn quantum verification, from exact checks to finite-shot certification |
| [`Comparison_Qsun`](examples/Comparison_Qsun.ipynb) | Qsun 2.0 vs Qsun 1.0, Qiskit Aer, PennyLane, Cirq, Qulacs |

## Documentation and tests
- **Website.** The [documentation website](https://chuongquoc1413017.github.io/Quantum_Virtual_Machine/) has a user guide for every sub-package, the API reference, performance numbers, an upgrade guide and the changelog. Build it locally with:
  ```bash
  sphinx-build -b html docs docs/_build/html
  ```
- **Tests.** The unit tests check:
  - every gate against an independent reference, on every backend;
  - OpenQASM against Qiskit;
  - the network protocols against their closed forms, and every verification method;
  - known answers of every sub-package, plus regression tests for fixed bugs.

  Run them with:
  ```bash
  python -m pytest tests -q
  ```
- **CI.** GitHub Actions runs the tests and publishes the website on every push to `main`.

## Performance
**Qsun 1.x vs 2.0.** Benchmark: one layer of H, RY and RZ on every qubit, a CNOT chain, then ⟨Z⟩, on a 10-core Apple laptop with 16 GB.

| Qubits | Qsun 1.x | Qsun 2.0 |
|---:|---:|---:|
| 18 | 5.7 s | 0.05 s |
| 24 | ~10 min (estimated) | 3.6 s |
| 28 | out of memory | 94 s (48 s with `complex64`) |

**Backends.** Benchmark: four layers of RY, RZ and a CNOT chain, on a 10-core Apple M4. Time in seconds.

| Qubits | NumPy | Numba, 10 threads + fusion | Qiskit Aer 0.18 |
|---:|---:|---:|---:|
| 22 | 2.04 | **0.19** | 0.23 |
| 26 | 39.9 | **7.8** | 9.6 |

Memory is 16·2ⁿ bytes, or 8·2ⁿ with `Qubit(n, dtype=np.complex64)`. More numbers are on the [performance page](https://chuongquoc1413017.github.io/Quantum_Virtual_Machine/guide/performance.html).

## Citation
If you use Qsun in a scientific publication, please cite:
```
@article{Nguyen_2022,
  doi       = {10.1088/2632-2153/ac5997},
  year      = {2022},
  publisher = {IOP Publishing},
  volume    = {3},
  number    = {1},
  pages     = {015034},
  author    = {Nguyen, Quoc Chuong and Ho, Le Bin and Nguyen Tran, Lan and Nguyen, Hung Q},
  title     = {Qsun: an open-source platform towards practical quantum machine learning applications},
  journal   = {Machine Learning: Science and Technology}
}
```

## License
MIT. See [LICENSE](LICENSE).
