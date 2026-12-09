# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 08, 2026

Verification of quantum circuits
    circuit_unitary      : the 2^n x 2^n unitary of a circuit given as a function f(wavefunction) that applies gates,
                           or as a Qsun Wavefunction whose gate log is replayed
    unitary_distance     : min_phi ||U - e^{i phi} V||_F = sqrt(2d - 2|tr(U^dagger V)|) (global phase ignored)
    process_fidelity     : |tr(U^dagger V)|^2 / d^2,   average_gate_fidelity = (d F_pro + 1)/(d + 1)
    circuit_equivalence  : three levels
        'unitary' : exact comparison of the unitaries (small n)
        'basis'   : outputs on the 2^n computational-basis inputs (blind to relative phases: NOT a proof)
        'random'  : outputs on Haar-random input states (detects any difference with high probability)
    hoare_triple         : {P} C {Q}: every pre-state in P is mapped into the subspace Q (tr(Q C(rho)) >= 1 - tol)
    assert_state         : runtime assertions on qubits: 'classical', 'superposition', 'entangled', 'product'

References: M. A. Nielsen, Phys. Lett. A 303, 249 (2002) (average gate fidelity); M. Ying, ACM TOPLAS 33, 19 (2011)
            (quantum Hoare logic); Y. Huang and M. Martonosi, ISCA 2019 (statistical assertions);
            G. Li et al., OOPSLA 2020 (projection-based runtime assertions); L. Burgholzer and R. Wille,
            IEEE TCAD 40, 1810 (2021) (random-stimuli equivalence checking)
"""
import numpy as np
from Qsun.Qverify.Qresult import VerificationResult
from Qsun.Qverify.Qstate_verify import as_density, reduced_state, purity

def replay(log, wavefunction):
    """apply the gates of a Qsun gate log (wavefunction.visual of another circuit) to wavefunction"""
    from Qsun.Qnoise.Qdensity import gate_matrix
    from Qsun.Qgates import _matrix_on, _amplitude
    from Qsun.Qbackend import array_module, is_jax
    for entry in log:
        qubits, M = gate_matrix(entry)
        if isinstance(M, tuple):
            kind, d = M
            amplitude = _amplitude(wavefunction)
            xp = array_module(amplitude)
            psi = amplitude.reshape([2]*wavefunction.qubit_num)
            order = qubits + [q for q in range(wavefunction.qubit_num) if q not in qubits]
            view = xp.moveaxis(psi, order, list(range(wavefunction.qubit_num)))     # a view of the amplitudes
            sub = view.reshape(2**len(qubits), -1)                                 # may be a copy
            if kind == 'diagonal':
                sub = sub*np.asarray(d)[:, None]
            else:                                                       # Grover diffusion 2|s><s| - I
                sub = 2*sub.mean(axis=0, keepdims=True) - sub
            if is_jax(amplitude):                 # Updated on Wednesday Dec 09, 2026: JAX arrays are immutable
                wavefunction.amplitude = xp.moveaxis(sub.reshape(view.shape), list(range(wavefunction.qubit_num)),
                                                     order).reshape(-1)
            else:
                view[...] = sub.reshape(view.shape)
        else:
            _matrix_on(wavefunction, qubits, M)
    return wavefunction

def circuit_unitary(circuit, qubit_num=None):
    """unitary of a circuit: a function f(wavefunction) (qubit_num needed) or a Qsun Wavefunction with a gate log
    (column j = the circuit applied to the basis state |j>)"""
    from Qsun.Qcircuit import Qubit
    if hasattr(circuit, 'visual'):
        qubit_num = circuit.qubit_num
        apply = lambda w: replay(circuit.visual, w)
    else:
        if qubit_num is None:
            raise ValueError("qubit_num is needed when the circuit is a function")
        apply = circuit
    if qubit_num > 12:
        raise ValueError("the unitary of more than 12 qubits is too large: use method='random'")
    d = 2**qubit_num
    U = np.zeros((d, d), dtype=complex)
    for j in range(d):
        w = Qubit(qubit_num)
        w.amplitude = np.eye(d, dtype=complex)[j]
        apply(w)
        U[:, j] = np.asarray(w.amplitude)
    return U

def _unitary(x, qubit_num=None):
    if isinstance(x, np.ndarray) and x.ndim == 2:
        return x
    return circuit_unitary(x, qubit_num)

def unitary_distance(U, V):
    """min over the global phase of the Frobenius distance ||U - e^{i phi} V||_F"""
    U, V = np.asarray(U, dtype=complex), np.asarray(V, dtype=complex)
    phase = np.exp(1j*np.angle(np.trace(V.conj().T @ U)))         # the optimal global phase
    return float(np.linalg.norm(U - phase*V))

def process_fidelity(U, V):
    """entanglement (process) fidelity of two unitaries |tr(U^dagger V)|^2 / d^2"""
    return float(abs(np.trace(np.asarray(U).conj().T @ np.asarray(V)))**2/len(U)**2)

def average_gate_fidelity(U, V):
    """average over pure input states of |<psi|U^dagger V|psi>|^2 = (d F_pro + 1)/(d + 1)"""
    d = len(U)
    return (d*process_fidelity(U, V) + 1)/(d + 1)

def random_state(qubit_num, rng=None):
    """Haar-random pure state (normalized complex Gaussian vector)"""
    rng = np.random.default_rng(rng)
    v = rng.normal(size=2**qubit_num) + 1j*rng.normal(size=2**qubit_num)
    return v/np.linalg.norm(v)

def _run(circuit, qubit_num, psi):
    from Qsun.Qcircuit import Qubit
    w = Qubit(qubit_num)
    w.amplitude = np.array(psi, dtype=complex)
    if hasattr(circuit, 'visual'):
        replay(circuit.visual, w)
    elif isinstance(circuit, np.ndarray):
        w.amplitude = circuit @ w.amplitude
    else:
        circuit(w)
    return np.asarray(w.amplitude)

def circuit_equivalence(reference, implementation, qubit_num=None, method='unitary', n_tests=20, tolerance=1e-8, seed=None):
    """are two circuits equal up to a global phase?
    reference, implementation: functions f(wavefunction), Qsun Wavefunctions with a gate log, or unitary matrices
    method: 'unitary' (exact), 'basis' (computational-basis inputs only, can miss phase errors) or 'random'"""
    if qubit_num is None:
        for c in (reference, implementation):
            if hasattr(c, 'qubit_num'):
                qubit_num = c.qubit_num
            elif isinstance(c, np.ndarray):
                qubit_num = len(c).bit_length() - 1
    if method == 'unitary':
        U, V = _unitary(reference, qubit_num), _unitary(implementation, qubit_num)
        if U.shape != V.shape:
            raise ValueError("the two circuits act on different numbers of qubits")
        distance = unitary_distance(U, V)
        return VerificationResult(distance <= tolerance*np.sqrt(len(U)), 'unitary_equivalence', distance,
                                  threshold=tolerance*np.sqrt(len(U)), process_fidelity=process_fidelity(U, V),
                                  average_gate_fidelity=average_gate_fidelity(U, V))
    rng = np.random.default_rng(seed)
    if method == 'basis':
        inputs = np.eye(2**qubit_num, dtype=complex)
    elif method == 'random':
        inputs = [random_state(qubit_num, rng) for _ in range(n_tests)]
    else:
        raise ValueError("method must be 'unitary', 'basis' or 'random'")
    outputs = [(_run(reference, qubit_num, psi), _run(implementation, qubit_num, psi)) for psi in inputs]
    fidelities = np.array([abs(np.vdot(a, b))**2 for a, b in outputs])
    # Updated on Wednesday Dec 09, 2026: a non-unitary implementation (2I, [[1, 0], [1, 1]]) also reaches
    # |<a|b>|^2 >= 1, so the outputs must also keep their norm
    norm_error = max(abs(np.vdot(b, b).real - 1) for a, b in outputs)
    worst = float(fidelities.min())
    return VerificationResult(worst >= 1 - tolerance and norm_error <= tolerance, f'{method}_inputs', worst, threshold=1 - tolerance,
                              n_inputs=len(fidelities), fidelities=fidelities,
                              warning='agreement on basis states does not prove equivalence (relative phases)'
                                      if method == 'basis' else None)

def _projector(post):
    P = np.asarray(post, dtype=complex)
    if P.ndim == 1:
        P = np.outer(P/np.linalg.norm(P), (P/np.linalg.norm(P)).conj())
    return P

def hoare_triple(pre, circuit, post, qubit_num=None, tolerance=1e-8):
    """{pre} circuit {post}: for every pre-state (vector or density matrix, or a list of them) the output lies in the
    subspace of the projector `post` (a state vector means its one-dimensional projector):
    tr(post U rho U^dagger) >= 1 - tolerance"""
    # a list of numbers is one state vector, a list of arrays / circuits is a list of states (Dec 09, 2026)
    single = not isinstance(pre, (list, tuple)) or (len(pre) and np.isscalar(pre[0]))
    states = [np.asarray(pre) if isinstance(pre, (list, tuple)) else pre] if single else list(pre)
    first = as_density(states[0])
    qubit_num = len(first).bit_length() - 1 if qubit_num is None else qubit_num
    U = _unitary(circuit, qubit_num)
    P = _projector(post)
    values = np.array([float(np.real(np.trace(P @ U @ as_density(s) @ U.conj().T))) for s in states])
    return VerificationResult(np.all(values >= 1 - tolerance), 'hoare_triple', values.min(), threshold=1 - tolerance,
                              values=values)

def assert_state(state, qubits, kind, tolerance=1e-8):
    """runtime assertion on a subset of qubits of a state
    'classical'    : the qubits are in one computational-basis state (reduced state = |b><b|)
    'superposition': not classical
    'entangled'    : the qubits are entangled with the rest (global state pure, reduced state mixed)
    'product'      : the qubits are not entangled with the rest (reduced state pure)"""
    rho = reduced_state(state, qubits)
    p = np.real(np.diag(rho))
    if kind in ('classical', 'superposition'):
        value = float(p.max())
        ok = value >= 1 - tolerance
        return VerificationResult(ok if kind == 'classical' else not ok, f'assert_{kind}', value,
                                  threshold=1 - tolerance, outcome=int(np.argmax(p)))
    if kind in ('entangled', 'product'):
        if purity(state) < 1 - 1e-9:
            raise ValueError("entanglement assertions need a pure global state")
        value = purity(rho)
        ok = value >= 1 - tolerance
        return VerificationResult(ok if kind == 'product' else not ok, f'assert_{kind}', value, threshold=1 - tolerance)
    raise ValueError("kind must be 'classical', 'superposition', 'entangled' or 'product'")
