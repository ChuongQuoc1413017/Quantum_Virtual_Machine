# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

Complexity of classical data once embedded into quantum states |phi(x)> (interaction vector q(D, phi))
    encodings (all start from |0...0>, n qubits, feature x_i on qubit i):
        'angle-none'   : RY(x_i) on every qubit
        'angle-linear' : RY(x_i), then CNOT(i, i+1) for i = 0..n-2
        'angle-ring'   : RY(x_i), then CNOT(i, (i+1) mod n)
        'zz-r{1,2}-{linear,full}' : ZZ feature map with r repetitions of
                         [H on every qubit, RZ(2 x_i), exp(-i theta_ij Z_i Z_j / 2) with theta_ij = 2 (pi - x_i)(pi - x_j)]
                         on nearest neighbours (linear) or all pairs (full)
        'amplitude'    : |x> / ||x|| (2^n features, zero-padded)
        'reup-{2,4}'   : data re-uploading, the angle-linear block repeated 2 or 4 times
    prepare_features : standardize, then PCA to n components (zero-padded when there are fewer features)
    interaction_vector q(D, phi):
        entanglement mean and variance of the embedded states (half cut, nats), effective rank of the embedded
        fidelity kernel, expressibility of the embedded ensemble, persistent-homology complexity of the embedded
        point cloud under the Fubini-Study distance, and the light-cone width of the encoding circuit
        (qubits in the backward light cone of the read-out qubit 0, a measure of locality)

Reference: C. Pere, arXiv:2509.16410 (2025), Sections 4.2 (Eq. 10) and 6; V. Havlicek et al., Nature 567, 209 (2019);
           A. Perez-Salinas et al., Quantum 4, 226 (2020)
"""
import numpy as np
from Qsun.Qwave import Wavefunction
from Qsun.Qgates import H, RY, RZ, CNOT
from Qsun.Qdata.Quantum.Qensemble import (ensemble_entanglement, kernel_effective_rank, ensemble_expressibility,
                                          fubini_study_persistence)

ENCODINGS = ('angle-none', 'angle-linear', 'angle-ring', 'zz-r1-linear', 'zz-r1-full', 'zz-r2-linear',
             'zz-r2-full', 'amplitude', 'reup-2', 'reup-4')

def _zero(n):
    amplitude = np.zeros(2**n, dtype=complex)
    amplitude[0] = 1
    return Wavefunction(None, amplitude)

def _angle_block(circuit, x, pattern):
    n = len(x)
    for q in range(n):
        RY(circuit, q, x[q])
    if pattern == 'linear':
        for q in range(n - 1):
            CNOT(circuit, q, q + 1)
    elif pattern == 'ring' and n > 1:
        for q in range(n if n > 2 else 1):
            CNOT(circuit, q, (q + 1) % n)

def encode(x, encoding='angle-linear'):
    """the Qsun wavefunction |phi(x)> of one sample (n = len(x) qubits; 2^n = len(x) for 'amplitude')"""
    x = np.asarray(x, dtype=float).reshape(-1)
    if encoding == 'amplitude':
        n = max(int(np.ceil(np.log2(max(len(x), 2)))), 1)
        amplitude = np.zeros(2**n, dtype=complex)
        amplitude[:len(x)] = x
        norm = np.linalg.norm(amplitude)
        if norm == 0:
            amplitude[0], norm = 1, 1
        return Wavefunction(None, amplitude/norm)
    n = len(x)
    circuit = _zero(n)
    if encoding.startswith('angle-'):
        _angle_block(circuit, x, encoding.split('-')[1])
    elif encoding.startswith('reup-'):
        for _ in range(int(encoding.split('-')[1])):
            _angle_block(circuit, x, 'linear')
    elif encoding.startswith('zz-'):
        _, reps, pattern = encoding.split('-')
        pairs = [(i, i + 1) for i in range(n - 1)] if pattern == 'linear' else \
                [(i, j) for i in range(n) for j in range(i + 1, n)]
        for _ in range(int(reps[1:])):
            for q in range(n):
                H(circuit, q)
            for q in range(n):
                RZ(circuit, q, 2*x[q])
            for i, j in pairs:                         # exp(-i theta Z_i Z_j / 2) = CNOT . RZ_j(theta) . CNOT
                CNOT(circuit, i, j)
                RZ(circuit, j, 2*(np.pi - x[i])*(np.pi - x[j]))
                CNOT(circuit, i, j)
    else:
        raise ValueError(f"unknown encoding, choose from {ENCODINGS}")
    return circuit

def prepare_features(X, n_components, mean=None, components=None):
    """standardize X and project it on its first n_components principal axes (zero-pad if fewer features);
    return (features, (mean, std, axes)) so that the same map can be applied to test data:
        prepare_features(X_test, n_components, transform)        transform = the (mean, std, axes) of the training call
        prepare_features(X_test, n_components, mean, (std, axes))
    Updated on Wednesday Dec 09, 2026: mean and components were accepted but ignored (test data were standardized
    and projected with their own statistics instead of the training map)"""
    X = np.asarray(X, dtype=float)
    if mean is None:
        mu, sd = X.mean(axis=0), np.maximum(X.std(axis=0), 1e-12)
        Z = (X - mu)/sd
        axes = np.linalg.svd(Z - Z.mean(axis=0), full_matrices=False)[2][:n_components].T \
            if Z.shape[1] > n_components else None
    else:
        if isinstance(mean, tuple) and len(mean) == 3:
            mu, sd, axes = mean
        else:
            if components is None:
                raise ValueError("give the map (mean, std, axes) returned by prepare_features, or mean and (std, axes)")
            mu, (sd, axes) = mean, components
        mu, sd = np.asarray(mu, dtype=float), np.asarray(sd, dtype=float)
        if mu.shape != (X.shape[1],) or sd.shape != (X.shape[1],) or \
                (axes is not None and np.shape(axes) != (X.shape[1], n_components)):
            raise ValueError("the map does not match the number of features or of components")
        Z = (X - mu)/sd
    if axes is not None:
        F = Z @ axes
    else:
        F = np.hstack([Z, np.zeros((len(Z), n_components - Z.shape[1]))])
    return F, (mu, sd, axes)

def encode_dataset(X, encoding='angle-linear', n_qubits=8, feature_scale=1.0, prepare=True):
    """(N, 2^n) array of embedded states of the rows of X (features prepared to n_qubits, or 2^n_qubits for
    'amplitude', and multiplied by feature_scale)"""
    X = np.asarray(X, dtype=float)
    width = 2**n_qubits if encoding == 'amplitude' else n_qubits
    F = prepare_features(X, width)[0] if prepare else X
    return np.array([np.asarray(encode(feature_scale*f, encoding).amplitude) for f in F])

def lightcone_width(encoding, n_qubits=8, readout=0):
    """number of qubits in the backward light cone of the read-out qubit through the two-qubit gates of the
    encoding circuit (n for the amplitude encoding: a generic state-preparation circuit)"""
    if encoding == 'amplitude':
        return n_qubits
    log = encode(np.full(n_qubits, 0.3), encoding).visual
    cone = {readout}
    for entry in reversed(log):
        qubits = {q for q in entry if isinstance(q, (int, np.integer))}
        if len(qubits) > 1 and qubits & cone:
            cone |= qubits
    return len(cone)

def interaction_vector(X, encoding='angle-linear', n_qubits=8, n_states=200, feature_scale=1.0, seed=0,
                       topology=True):
    """q(D, phi) as a dict (embedded states of at most n_states random samples)"""
    X = np.asarray(X, dtype=float)
    if len(X) > n_states:
        X = X[np.random.default_rng(seed).choice(len(X), n_states, replace=False)]
    states = encode_dataset(X, encoding, n_qubits, feature_scale)
    mean, var = ensemble_entanglement(states)
    q = {'entanglement_mean': mean, 'entanglement_var': var,
         'kernel_effective_rank': kernel_effective_rank(states),
         'expressibility': ensemble_expressibility(states, seed=seed),
         'lightcone_width': lightcone_width(encoding, n_qubits)}
    if topology:
        q['topology'] = fubini_study_persistence(states, max_states=min(n_states, 100), seed=seed)
    return q
