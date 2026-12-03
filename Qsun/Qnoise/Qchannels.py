# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Quantum noise channels in the Kraus (operator-sum) representation
    E(rho) = sum_k K_k rho K_k^dagger,   sum_k K_k^dagger K_k = I  (completely positive, trace preserving)

    bit_flip(p)              : X with probability p
    phase_flip(p)            : Z with probability p
    bit_phase_flip(p)        : Y with probability p
    pauli_channel(px, py, pz): X, Y, Z with probabilities px, py, pz
    depolarizing(p, k=1)     : rho -> (1 - p) rho + p I/2^k on k qubits (p <= 4^k/(4^k - 1))
    amplitude_damping(gamma) : energy relaxation |1> -> |0> with probability gamma
    phase_damping(lam)       : loss of coherence without energy loss
    thermal_relaxation(T1, T2, time): amplitude damping 1 - exp(-t/T1) + pure dephasing, so that
                               populations decay with T1 and coherences with T2 (requires T2 <= 2 T1)
    unitary_error(U), coherent_rotation(axis, angle): systematic (coherent) errors

References: M. A. Nielsen and I. L. Chuang, Chapter 8; J. Preskill, Lecture Notes for Physics 229, Chapter 3;
            K. Georgopoulos, C. Emary, P. Zuliani, Phys. Rev. A 104, 062432 (2021) (device noise modelling)
"""
import itertools
import numpy as np

_PAULI = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex),
          'Y': np.array([[0, -1j], [1j, 0]]), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}

class Channel:
    def __init__(self, name, kraus, n_qubits, params, builder=None, mixture=None):
        """
        kraus   : list of 2^k x 2^k Kraus matrices
        params  : parameters of the channel (used to rescale it, e.g. for zero-noise extrapolation)
        builder : function(**params) -> Channel
        mixture : (probabilities, unitaries) when the channel is a random unitary (Pauli channels):
                  then a trajectory only samples which unitary to apply (fast)
        """
        self.name = name
        self.kraus = [np.asarray(K, dtype=complex) for K in kraus]
        self.n_qubits = n_qubits
        self.params = dict(params)
        self.builder = builder
        self.mixture = mixture
        total = sum(K.conj().T @ K for K in self.kraus)
        if not np.allclose(total, np.eye(2**n_qubits), atol=1e-9):
            raise ValueError(f"{name}: the Kraus operators do not sum to the identity (not trace preserving)")

    def superoperator(self):
        """S = sum_k K_k (x) conj(K_k), acting on vec(rho) with the row indices first"""
        return sum(np.kron(K, K.conj()) for K in self.kraus)

    def apply_to_density(self, rho):
        """E(rho) for a 2^k x 2^k density matrix"""
        return sum(K @ rho @ K.conj().T for K in self.kraus)

    def scaled(self, factor):
        """the same channel with its error parameter multiplied by factor (zero-noise extrapolation)"""
        if self.builder is None:
            raise ValueError(f"{self.name} cannot be rescaled")
        params = dict(self.params)
        key = params.pop('_scale')
        params[key] = params[key]*factor
        return self.builder(**params)

    def __repr__(self):
        shown = {k: v for k, v in self.params.items() if not k.startswith('_')}
        return f"Channel({self.name}, {shown})"

def _pauli_mixture(name, probabilities, n_qubits, params, builder):
    """random Pauli channel: probabilities of the Pauli strings (dict 'XI' -> p)"""
    labels = list(probabilities)
    probs = np.array([probabilities[l] for l in labels], dtype=float)
    if np.any(probs < -1e-12) or probs.sum() > 1 + 1e-12:
        raise ValueError(f"{name}: invalid probabilities")
    identity = 'I'*n_qubits
    labels = [identity] + labels
    probs = np.concatenate([[1 - probs.sum()], probs])
    unitaries = []
    for l in labels:
        m = np.array([[1.0]])
        for ch in l:
            m = np.kron(m, _PAULI[ch])
        unitaries.append(m)
    kraus = [np.sqrt(max(p, 0))*U for p, U in zip(probs, unitaries)]
    return Channel(name, kraus, n_qubits, params, builder, mixture=(np.clip(probs, 0, 1), unitaries))

def bit_flip(p):
    return _pauli_mixture('bit_flip', {'X': p}, 1, {'p': p, '_scale': 'p'}, bit_flip)

def phase_flip(p):
    return _pauli_mixture('phase_flip', {'Z': p}, 1, {'p': p, '_scale': 'p'}, phase_flip)

def bit_phase_flip(p):
    return _pauli_mixture('bit_phase_flip', {'Y': p}, 1, {'p': p, '_scale': 'p'}, bit_phase_flip)

def pauli_channel(px, py, pz, scale=1.0):
    """X, Y, Z errors with probabilities px, py, pz (all multiplied by scale)"""
    ch = _pauli_mixture('pauli', {'X': px*scale, 'Y': py*scale, 'Z': pz*scale}, 1,
                        {'px': px, 'py': py, 'pz': pz, 'scale': scale, '_scale': 'scale'}, pauli_channel)
    return ch

def depolarizing(p, n_qubits=1):
    """rho -> (1 - p) rho + p I/d: each of the 4^k - 1 non-identity Pauli strings with probability p/4^k"""
    d2 = 4**n_qubits
    if p < 0 or p > d2/(d2 - 1) + 1e-12:
        raise ValueError("depolarizing: p must be in [0, 4^k/(4^k - 1)]")
    labels = [''.join(t) for t in itertools.product('IXYZ', repeat=n_qubits)][1:]
    return _pauli_mixture('depolarizing', {l: p/d2 for l in labels}, n_qubits,
                          {'p': p, 'n_qubits': n_qubits, '_scale': 'p'}, depolarizing)

def amplitude_damping(gamma):
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]])
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]])
    return Channel('amplitude_damping', [K0, K1], 1, {'gamma': gamma, '_scale': 'gamma'}, amplitude_damping)

def phase_damping(lam):
    K0 = np.array([[1, 0], [0, np.sqrt(1 - lam)]])
    K1 = np.array([[0, 0], [0, np.sqrt(lam)]])
    return Channel('phase_damping', [K0, K1], 1, {'lam': lam, '_scale': 'lam'}, phase_damping)

def thermal_relaxation(T1, T2, time):
    """relaxation during a gate of duration `time`: <1|rho|1> decays as exp(-t/T1), coherence as exp(-t/T2)"""
    if T2 > 2*T1 + 1e-12:
        raise ValueError("thermal_relaxation: T2 must be <= 2 T1")
    gamma = 1 - np.exp(-time/T1)
    lam = 1 - np.exp(-2*time/T2 + time/T1)          # extra pure dephasing
    ad = amplitude_damping(gamma).kraus
    pd = phase_damping(max(lam, 0.0)).kraus
    kraus = [P @ A for P in pd for A in ad]
    return Channel('thermal_relaxation', kraus, 1, {'T1': T1, 'T2': T2, 'time': time, '_scale': 'time'}, thermal_relaxation)

def unitary_error(U, name='unitary_error'):
    """coherent error: the gate is followed by an unwanted unitary U"""
    U = np.asarray(U, dtype=complex)
    k = len(U).bit_length() - 1
    return Channel(name, [U], k, {}, None, mixture=(np.array([1.0]), [U]))

def coherent_rotation(axis, angle):
    """systematic over-rotation exp(-i angle P/2) about axis P in {'X', 'Y', 'Z'}"""
    U = np.cos(angle/2)*np.eye(2) - 1j*np.sin(angle/2)*_PAULI[axis]
    ch = unitary_error(U, 'coherent_rotation')
    ch.params = {'axis': axis, 'angle': angle, '_scale': 'angle'}
    ch.builder = coherent_rotation
    return ch

def compose(first, second):
    """channel 'first then second' on the same qubits"""
    if first.n_qubits != second.n_qubits:
        raise ValueError("channels act on different numbers of qubits")
    kraus = [B @ A for B in second.kraus for A in first.kraus]
    return Channel(f'{first.name}+{second.name}', kraus, first.n_qubits, {})
