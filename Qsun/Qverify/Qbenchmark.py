# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 08, 2026

Benchmarking verification methods and cross-checking Qsun against an independent simulator
    depolarized_state   : rho_p = (1 - p)|psi><psi| + p I/d, exact fidelity 1 - p + p/d (a family of 'devices')
    benchmark_methods   : runs fidelity tests ('dfe', 'shadow', 'stabilizer') many times on devices of known
                          quality and reports accuracy, shots, runtime, false-acceptance and false-rejection rates
    cross_check         : exports a Qsun circuit to OpenQASM, runs it in Qiskit and compares the state vectors
                          (an independent reference: agreement of Qsun with itself proves nothing)
    report              : a text table of several VerificationResults (verdicts, estimates, intervals, samples)

References: J. Eisert et al., Nat. Rev. Phys. 2, 382 (2020) (quantum certification and benchmarking);
            M. Kliesch and I. Roth, PRX Quantum 2, 010201 (2021) (tutorial on certification)
"""
import time
import numpy as np
from Qsun.Qverify.Qstate_verify import as_vector, fidelity
from Qsun.Qverify.Qstatistics import fidelity_test

def depolarized_state(target, p):
    """(1 - p)|psi><psi| + p I/d"""
    psi = as_vector(target)
    d = len(psi)
    return (1 - p)*np.outer(psi, psi.conj()) + p*np.eye(d)/d

def benchmark_methods(target, noise_levels, threshold=0.9, methods=('dfe', 'shadow', 'stabilizer'), trials=20,
                      epsilon=0.05, delta=0.05, stabilizers=None, n_snapshots=None, seed=None):
    """for every noise level p and method, run `trials` fidelity tests on depolarized_state(target, p)
    returns a list of dicts: method, p, true_fidelity, mean_estimate, std_estimate, mean_samples, accept_rate,
    correct_rate (verdict == [true F >= threshold] for dfe/shadow, [true F >= 1 - epsilon] for the stabilizer test),
    seconds per test"""
    rng = np.random.default_rng(seed)
    rows = []
    for p in noise_levels:
        rho = depolarized_state(target, p)
        F = fidelity(rho, target)
        for method in methods:
            if method == 'stabilizer' and stabilizers is None:
                continue
            estimates, samples, accepted = [], [], []
            start = time.perf_counter()
            for t in range(trials):
                r = fidelity_test(rho, target, threshold, method, epsilon, delta, stabilizers=stabilizers,
                                  n_snapshots=n_snapshots, seed=int(rng.integers(2**31)))
                estimates.append(r.estimate)
                samples.append(r.samples)
                accepted.append(r.accepted)
            seconds = (time.perf_counter() - start)/trials
            truth = F >= (1 - epsilon if method == 'stabilizer' else threshold)
            accepted = np.array(accepted)
            rows.append({'method': method, 'p': float(p), 'true_fidelity': float(F),
                         'mean_estimate': float(np.mean(estimates)), 'std_estimate': float(np.std(estimates)),
                         'mean_samples': float(np.mean(samples)), 'accept_rate': float(accepted.mean()),
                         'correct_rate': float(np.mean(accepted == truth)), 'seconds': seconds})
    return rows

def cross_check(circuit, tolerance=1e-8):
    """compare the final state of a Qsun circuit with Qiskit's (via OpenQASM 2); needs qiskit
    returns dict: fidelity (|<psi_qsun|psi_qiskit>|^2), agree (bool), qasm (the exported program)"""
    from Qsun.Qqasm import to_qasm
    try:
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Statevector
    except ImportError:
        raise ImportError("cross_check needs Qiskit: pip install qiskit")
    text = to_qasm(circuit, version=2)
    qc = QuantumCircuit.from_qasm_str(text)
    reference = np.asarray(Statevector.from_instruction(qc).reverse_qargs().data)
    # Updated on Wednesday Dec 09, 2026: the QASM program starts from |0...0>, so Qsun's gate log is replayed from
    # |0...0> too (a circuit started from a prepared state was reported as disagreeing with Qiskit)
    from Qsun.Qverify.Qcircuit_verify import _run
    zero = np.zeros(2**circuit.qubit_num, dtype=complex)
    zero[0] = 1
    psi = _run(circuit, circuit.qubit_num, zero)
    F = float(abs(np.vdot(psi, reference))**2)
    return {'fidelity': F, 'agree': F >= 1 - tolerance, 'qasm': text}

def report(results):
    """text table of {name: VerificationResult}"""
    lines = [f"{'test':32s} {'verdict':9s} {'method':28s} {'estimate':>11s}  {'interval':23s} {'samples':>8s}"]
    lines.append('-'*len(lines[0]))
    for name, r in results.items():
        interval = '' if r.interval is None else f"[{r.interval[0]:.4f}, {r.interval[1]:.4f}]"
        estimate = '' if r.estimate is None else f"{r.estimate:.5g}"
        lines.append(f"{name[:32]:32s} {'accept' if r.accepted else 'REJECT':9s} {r.method[:28]:28s} {estimate:>11s}  "
                     f"{interval:23s} {r.samples:8d}")
    return '\n'.join(lines)
