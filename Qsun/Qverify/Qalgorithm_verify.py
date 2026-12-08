# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 08, 2026

Verification of quantum algorithms against their mathematical specification
    verify_qft            : the QFT circuit equals the DFT matrix F_jk = exp(2 pi i jk/N)/sqrt(N) (exact)
    verify_grover         : the success probability equals sin^2((2k + 1) theta), sin^2 theta = M/N (exact), and the
                            measured success rate is compatible with it (Wilson interval, finite shots)
    verify_phase_estimation: the probability of reading one of the two nearest k-bit phases is >= 8/pi^2
                            (exactly 1 when the phase has k bits) (Cleve et al. 1998)
    verify_teleportation  : for random input states and every measurement outcome, Bob's qubit equals the input
    verify_vqe            : the variational energy is >= the exact ground energy (variational principle) and within
                            tolerance of it
    linear_xeb            : linear cross-entropy benchmark F_XEB = 2^n E_samples[p_ideal(x)] - 1 (1 for the ideal
                            device on a random circuit, 0 for uniform noise)

References: M. A. Nielsen and I. L. Chuang, Sections 5.1, 5.2, 6.1; R. Cleve et al., Proc. R. Soc. A 454, 339 (1998);
            F. Arute et al., Nature 574, 505 (2019) (cross-entropy benchmarking)
"""
import numpy as np
from Qsun.Qverify.Qresult import VerificationResult
from Qsun.Qverify.Qcircuit_verify import circuit_unitary, unitary_distance
from Qsun.Qverify.Qstatistics import wilson_interval

def verify_qft(qubit_num, tolerance=1e-8):
    """exact check of Qsun.Qalgorithms.QFT against the discrete Fourier transform (global phase ignored)"""
    from Qsun.Qalgorithms import QFT
    N = 2**qubit_num
    F = np.exp(2j*np.pi*np.outer(np.arange(N), np.arange(N))/N)/np.sqrt(N)
    U = circuit_unitary(lambda w: QFT(w), qubit_num)
    distance = unitary_distance(U, F)
    return VerificationResult(distance <= tolerance, 'qft_vs_dft', distance, threshold=tolerance)

def verify_grover(qubit_num, marked, iterations=None, shots=2000, confidence=0.99, seed=None):
    """the exact success probability of Qsun's Grover circuit must equal the theory, and the success rate of
    `shots` simulated measurements must contain it in its Wilson interval"""
    from Qsun.Qalgorithms import grover, optimal_iterations
    from Qsun.Qalgorithms.Qgrover import _to_index
    marked = list(_to_index(marked, qubit_num))            # repeated items count once, as in grover() (Dec 09, 2026)
    k = optimal_iterations(qubit_num, len(marked)) if iterations is None else iterations
    theta = np.arcsin(np.sqrt(len(marked)/2**qubit_num))
    theory = float(np.sin((2*k + 1)*theta)**2)
    circuit = grover(qubit_num, marked, k)
    probs = np.asarray(circuit.probabilities(), dtype=float)
    exact = float(probs[_to_index(marked, qubit_num)].sum())
    rng = np.random.default_rng(seed)
    outcomes = rng.choice(len(probs), shots, p=probs/probs.sum())
    successes = int(np.isin(outcomes, _to_index(marked, qubit_num)).sum())
    interval = wilson_interval(successes, shots, confidence)
    ok = abs(exact - theory) < 1e-9 and interval[0] <= theory <= interval[1]
    return VerificationResult(ok, 'grover_success_probability', successes/shots, interval, confidence, shots,
                              theory=theory, exact=exact, iterations=k)

def verify_phase_estimation(phase, n_count, tolerance=1e-9):
    """QPE of U = diag(1, exp(2 pi i phase)) with eigenstate |1>: P(nearest two estimates) >= 8/pi^2"""
    from Qsun.Qalgorithms import QPE
    from Qsun.Qmeas import register_probabilities
    U = np.diag([1, np.exp(2j*np.pi*phase)])
    circuit = QPE(U, np.array([0, 1]), n_count)
    probs = register_probabilities(circuit, range(n_count))
    N = 2**n_count
    lower = int(np.floor(phase*N)) % N
    upper = (lower + 1) % N
    p_near = float(probs[lower] + (probs[upper] if upper != lower else 0))
    exact_bits = abs(phase*N - round(phase*N)) < 1e-12
    bound = 1.0 if exact_bits else 8/np.pi**2
    return VerificationResult(p_near >= bound - tolerance, 'qpe_nearest_estimates', p_near, threshold=bound,
                              most_probable=int(np.argmax(probs))/N)

def verify_teleportation(n_states=20, seed=None, tolerance=1e-10):
    """random one-qubit states are teleported with Qsun gates (Qsun.Qnetwork.teleportation_circuit); after the
    measurement and corrections, qubit 2 must hold exactly the input state for every outcome"""
    from Qsun.Qnetwork import teleportation_circuit
    rng = np.random.default_rng(seed)
    fidelities, outcomes = [], []
    for k in range(n_states):
        v = rng.normal(size=2) + 1j*rng.normal(size=2)
        psi = v/np.linalg.norm(v)
        circuit, (m0, m1) = teleportation_circuit(psi, seed=int(rng.integers(2**31)))
        bob = np.asarray(circuit.amplitude).reshape(2, 2, 2)[m0, m1]
        fidelities.append(abs(np.vdot(psi, bob))**2/np.vdot(bob, bob).real)
        outcomes.append((m0, m1))
    fidelities = np.array(fidelities)
    return VerificationResult(np.all(fidelities >= 1 - tolerance), 'teleportation', fidelities.min(),
                              threshold=1 - tolerance, outcomes=outcomes, n_states=n_states)

def verify_vqe(hamiltonian, energy, tolerance=1e-2):
    """variational principle E >= E_0 and |E - E_0| <= tolerance, E_0 from exact diagonalization (small n)"""
    from Qsun.Qoptimization import ground_state
    E0, _ = ground_state(hamiltonian)
    gap = energy - E0
    return VerificationResult(gap >= -1e-9 and gap <= tolerance, 'vqe_energy', energy, threshold=tolerance,
                              exact_energy=E0, error=gap, variational_principle=bool(gap >= -1e-9))

def linear_xeb(outcomes, counts, ideal_probabilities):
    """F_XEB = 2^n sum_x counts(x) p_ideal(x) / N - 1"""
    p = np.asarray(ideal_probabilities, dtype=float)
    index = np.array([int(o, 2) if isinstance(o, str) else int(o) for o in outcomes])
    counts = np.asarray(counts, dtype=float)
    return float(len(p)*np.sum(counts*p[index])/counts.sum() - 1)
