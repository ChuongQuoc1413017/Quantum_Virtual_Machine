# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 08, 2026

Quantum communication protocols between network nodes (exact density matrices of a few qubits)
    teleportation_circuit : one run of teleportation with Qsun gates (Bell pair, Bell measurement, corrections)
    teleport              : exact output state and fidelity of teleportation with a noisy shared pair
    entanglement_swapping : Bell measurement on B, C of the pairs (A, B) and (C, D) -> a pair (A, D)
                            (imperfect gates and measurement errors included); Werner parameters multiply
    purify                : one round of entanglement purification of two pairs (circuit level, exact):
                            'bbpssw' (Bennett et al. 1996, twirled Werner pairs) or 'dejmps' (Deutsch et al. 1996)
    purify_werner, purify_bell_diagonal : the closed-form maps of the two protocols
    decohere              : memory decoherence of a stored pair during a waiting time
    generate_pair         : heralded entanglement generation on a link (geometric number of attempts)

References: C. H. Bennett et al., Phys. Rev. Lett. 70, 1895 (1993) (teleportation); M. Zukowski et al.,
            Phys. Rev. Lett. 71, 4287 (1993) (swapping); C. H. Bennett et al., Phys. Rev. Lett. 76, 722 (1996);
            D. Deutsch et al., Phys. Rev. Lett. 77, 2818 (1996); W. Dur and H. J. Briegel, Rep. Prog. Phys. 70,
            1381 (2007)
"""
import numpy as np
from Qsun.Qnetwork.Qstates import (PAULI, bell_state, bell_coefficients, pair_fidelity, werner_state,
                                   werner_parameter, werner_fidelity, depolarize_pair, apply_local_channel)

_I, _X, _Z = PAULI['I'], PAULI['X'], PAULI['Z']
_H = np.array([[1, 1], [1, -1]], dtype=complex)/np.sqrt(2)

def _on(n, ops):
    """kron of single-qubit operators {qubit: matrix} on n qubits (identity elsewhere)"""
    M = np.array([[1.0 + 0j]])
    for q in range(n):
        M = np.kron(M, ops.get(q, _I))
    return M

def _cnot(n, control, target):
    P0, P1 = np.diag([1, 0]).astype(complex), np.diag([0, 1]).astype(complex)
    return _on(n, {control: P0}) + _on(n, {control: P1, target: _X})

def _project(n, rho, qubit, bit):
    P = _on(n, {qubit: np.diag([1 - bit, bit]).astype(complex)})
    return P @ rho @ P

def _partial_trace(rho, n, keep):
    """reduced density matrix on the qubits in keep (in increasing order)"""
    keep = sorted(keep)
    r = rho.reshape([2]*(2*n))
    traced = [q for q in range(n) if q not in keep]
    for k, q in enumerate(sorted(traced, reverse=True)):
        m = r.ndim//2
        r = np.trace(r, axis1=q, axis2=q + m)
    d = 2**len(keep)
    return r.reshape(d, d)

def _state_vector(state):
    """a one-qubit state given as a Qsun Wavefunction or as 2 amplitudes"""
    psi = np.asarray(state.amplitude if hasattr(state, 'amplitude') else state, dtype=complex)
    if psi.shape != (2,):
        raise ValueError("a one-qubit state (2 amplitudes) is expected")
    return psi/np.linalg.norm(psi)

"""
teleportation
"""
def teleportation_circuit(state, seed=None):
    """one run of quantum teleportation with Qsun gates
    qubit 0: message |psi> (Alice), qubits 1 (Alice) and 2 (Bob): Bell pair (H, CNOT)
    Bell measurement on 0, 1 (CNOT, H, collapse), then Bob applies X^m1 Z^m0
    returns (circuit, (m0, m1)); the state of qubit 2 is then |psi>"""
    from Qsun.Qcircuit import Qubit
    from Qsun.Qgates import H, X, Z, CNOT, Unitary
    from Qsun.Qmeas import collapse_one, measure_one
    if seed is not None:
        np.random.seed(seed)
    psi = _state_vector(state)
    U = np.array([psi, [-np.conj(psi[1]), np.conj(psi[0])]]).T          # U|0> = |psi>
    circuit = Qubit(3)
    Unitary(circuit, [0], U)
    H(circuit, 1)
    CNOT(circuit, 1, 2)
    CNOT(circuit, 0, 1)
    H(circuit, 0)
    collapse_one(circuit, 0)
    collapse_one(circuit, 1)
    m0, m1 = int(measure_one(circuit, 0)[1] > 0.5), int(measure_one(circuit, 1)[1] > 0.5)
    if m1:
        X(circuit, 2)
    if m0:
        Z(circuit, 2)
    return circuit, (m0, m1)

def teleport(state, pair=None):
    """exact teleportation of a one-qubit state through a shared pair (4x4 density matrix, default perfect Phi+)
    returns dict: output (2x2 density matrix of Bob), fidelity <psi|output|psi>, outcome probabilities
    (for a Werner pair with fidelity F the teleportation fidelity is (2F + 1)/3)"""
    psi = _state_vector(state)
    pair = bell_state('phi+') if pair is None else np.asarray(pair, dtype=complex)
    rho = np.kron(np.outer(psi, psi.conj()), pair)
    U = _on(3, {0: _H}) @ _cnot(3, 0, 1)
    rho = U @ rho @ U.conj().T
    out, probs = np.zeros((2, 2), dtype=complex), {}
    for m0 in (0, 1):
        for m1 in (0, 1):
            r = _project(3, _project(3, rho, 0, m0), 1, m1)
            C = _on(3, {2: np.linalg.matrix_power(_Z, m0) @ np.linalg.matrix_power(_X, m1)})
            r = C @ r @ C.conj().T
            probs[(m0, m1)] = float(np.real(np.trace(r)))
            out += _partial_trace(r, 3, [2])
    return {'output': out, 'fidelity': float(np.real(np.vdot(psi, out @ psi))), 'probabilities': probs}

def average_teleportation_fidelity(pair):
    """fidelity averaged over all input states: (2F + 1)/3 with F the Bell fidelity of the pair
    (Horodecki et al. 1999; the classical limit without entanglement is 2/3)"""
    return (2*pair_fidelity(pair) + 1)/3

"""
entanglement swapping
"""
def entanglement_swapping(pair_1, pair_2, gate_fidelity=1.0, measurement_fidelity=1.0):
    """Bell-state measurement on qubits B, C of the pairs (A, B) and (C, D); D applies X^mC Z^mB
    gate_fidelity        : Werner factor of the imperfect measurement (output w multiplied by it)
    measurement_fidelity : probability that each measured bit is read correctly (else a wrong correction)
    returns dict: pair (4x4 density matrix of A, D), fidelity, probabilities of the four outcomes"""
    rho = np.kron(np.asarray(pair_1, dtype=complex), np.asarray(pair_2, dtype=complex))     # A, B, C, D
    U = _on(4, {1: _H}) @ _cnot(4, 1, 2)
    rho = U @ rho @ U.conj().T
    e = 1 - measurement_fidelity
    out, probs = np.zeros((16, 16), dtype=complex), {}
    for mB in (0, 1):
        for mC in (0, 1):
            r = _project(4, _project(4, rho, 1, mB), 2, mC)
            probs[(mB, mC)] = float(np.real(np.trace(r)))
            for rB in (0, 1):                                   # reported bits (measurement errors)
                for rC in (0, 1):
                    weight = (e if rB != mB else 1 - e)*(e if rC != mC else 1 - e)
                    if weight == 0:
                        continue
                    C = _on(4, {3: np.linalg.matrix_power(_Z, rB) @ np.linalg.matrix_power(_X, rC)})
                    out += weight*(C @ r @ C.conj().T)
    pair = _partial_trace(out, 4, [0, 3])
    if gate_fidelity < 1:
        pair = depolarize_pair(pair, gate_fidelity)
    return {'pair': pair, 'fidelity': pair_fidelity(pair), 'probabilities': probs}

def swap_werner(w_1, w_2, gate_fidelity=1.0):
    """Werner parameter after swapping two Werner pairs: w = w_1 w_2 (times the gate factor)"""
    return w_1*w_2*gate_fidelity

"""
entanglement purification
"""
def _rx(theta):
    return np.cos(theta/2)*_I - 1j*np.sin(theta/2)*_X

def purify(pair_1, pair_2, protocol='dejmps'):
    """one round of recurrence purification (circuit level, exact): pair_1 is kept, pair_2 is measured
    qubits: A1, B1 (pair 1), A2, B2 (pair 2); Alice owns A1, A2 and Bob B1, B2
    'bbpssw' : both pairs are twirled to Werner states, bilateral CNOT (A1 -> A2, B1 -> B2),
               Z measurement of A2 and B2, success if the outcomes agree
    'dejmps' : Alice applies RX(pi/2), Bob RX(-pi/2) on both of their qubits, then the same bilateral CNOT
    returns dict: pair (4x4, after success), fidelity, success_probability"""
    rho_1, rho_2 = np.asarray(pair_1, dtype=complex), np.asarray(pair_2, dtype=complex)
    if protocol == 'bbpssw':
        rho_1, rho_2 = werner_state(pair_fidelity(rho_1)), werner_state(pair_fidelity(rho_2))
    elif protocol != 'dejmps':
        raise ValueError("protocol must be 'bbpssw' or 'dejmps'")
    rho = np.kron(rho_1, rho_2)                                     # A1, B1, A2, B2
    if protocol == 'dejmps':
        R = _on(4, {0: _rx(np.pi/2), 2: _rx(np.pi/2), 1: _rx(-np.pi/2), 3: _rx(-np.pi/2)})
        rho = R @ rho @ R.conj().T
    U = _cnot(4, 1, 3) @ _cnot(4, 0, 2)
    rho = U @ rho @ U.conj().T
    kept = sum(_project(4, _project(4, rho, 2, b), 3, b) for b in (0, 1))
    p = float(np.real(np.trace(kept)))
    if p < 1e-15:
        raise ValueError("purification never succeeds on these pairs")
    pair = _partial_trace(kept, 4, [0, 1])/p
    return {'pair': pair, 'fidelity': pair_fidelity(pair), 'success_probability': p}

def purify_werner(fidelity_1, fidelity_2=None):
    """BBPSSW on two Werner pairs (closed form): returns (new fidelity, success probability)"""
    F1 = fidelity_1
    F2 = fidelity_1 if fidelity_2 is None else fidelity_2
    a1, a2 = (1 - F1)/3, (1 - F2)/3
    p = F1*F2 + F1*a2 + a1*F2 + 5*a1*a2
    return (F1*F2 + a1*a2)/p, p

def purify_bell_diagonal(coefficients_1, coefficients_2=None):
    """DEJMPS on two Bell-diagonal pairs with coefficients (A, B, C, D) = (Phi+, Psi-, Psi+, Phi-) (closed form):
    returns (new coefficients, success probability)"""
    A1, B1, C1, D1 = coefficients_1
    A2, B2, C2, D2 = coefficients_1 if coefficients_2 is None else coefficients_2
    N = (A1 + B1)*(A2 + B2) + (C1 + D1)*(C2 + D2)
    new = np.array([A1*A2 + B1*B2, C1*D2 + D1*C2, C1*C2 + D1*D2, A1*B2 + B1*A2])/N
    return new, N

def purification_rounds(fidelity, rounds, protocol='dejmps'):
    """fidelity after k recurrence rounds starting from Werner pairs, and the expected number of raw pairs
    needed for one output pair (2/p per round); returns arrays of length rounds + 1"""
    coefficients = bell_coefficients(werner_state(fidelity))
    F, cost = [fidelity], [1.0]
    for r in range(rounds):
        if protocol == 'dejmps':
            coefficients, p = purify_bell_diagonal(coefficients)
            F.append(coefficients[0])
        else:
            f, p = purify_werner(F[-1])
            F.append(f)
        cost.append(2*cost[-1]/p)
    return np.array(F), np.array(cost)

"""
memories and links
"""
def decohere(pair, time, coherence_time, model='depolarizing', qubits=(0, 1)):
    """decoherence of the stored qubits of a pair during time (same units as coherence_time)
    'depolarizing': rho -> l rho + (1 - l) I/2 on each qubit with l = exp(-time/coherence_time)
    'dephasing'   : coherences decay as exp(-time/coherence_time) (phase damping)"""
    if not np.isfinite(coherence_time) or time <= 0:
        return np.asarray(pair, dtype=complex)
    from Qsun.Qnoise import depolarizing, phase_damping
    l = np.exp(-time/coherence_time)
    rho = np.asarray(pair, dtype=complex)
    for q in qubits:
        if model == 'depolarizing':
            rho = apply_local_channel(rho, depolarizing(1 - l), q)
        elif model == 'dephasing':
            rho = apply_local_channel(rho, phase_damping(1 - l**2), q)
        else:
            raise ValueError("model must be 'depolarizing' or 'dephasing'")
    return rho

def generate_pair(network, u, v, rng=None, max_attempts=10**7):
    """heralded entanglement generation on the link u - v: attempts until success (probability p each)
    returns dict: pair (Werner state of the link), attempts, time = attempts * attempt_time"""
    rng = np.random.default_rng(rng)
    p = network.success_probability(u, v)
    if p <= 0:
        raise ValueError(f"the link {u} - {v} never succeeds")
    attempts = int(min(rng.geometric(p), max_attempts))
    return {'pair': network.pair_state(u, v), 'attempts': attempts,
            'time': attempts*network.edge(u, v)['attempt_time']}
