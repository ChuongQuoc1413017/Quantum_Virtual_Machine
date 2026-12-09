# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

NoiseModel: which errors happen after which gates, and readout (measurement) errors
    model = NoiseModel(seed=1)
    model.add_all_qubit_error(depolarizing(0.01), ['single'])          # after every 1-qubit gate
    model.add_all_qubit_error(depolarizing(0.05, 2), ['CX', 'CP'])      # 2-qubit channel on both qubits of the gate
    model.add_qubit_error(amplitude_damping(0.02), ['all'], qubits=[0]) # only on qubit 0
    model.add_readout_error(p01=0.02, p10=0.05)                         # P(read 1 | 0), P(read 0 | 1)

Gate names are the names of the gate log: H X Y Z S T XS RX RY RZ P CX CCX OR CRX CRY CRZ CP SWAP CSWAP ISWAP SISWAP
U Perm Diag Oracle Diffusion (aliases: CNOT -> CX, CPhase -> CP, CCNOT -> CCX, Xsquare -> XS, Phase -> P),
or the groups 'all', 'single' (1-qubit gates), 'two' (2-qubit gates).
A 1-qubit channel after a multi-qubit gate acts on each of the gate's qubits; a k-qubit channel acts on the k qubits.

Use it with
    - Qubit(n, noise=model)  : one quantum trajectory (state vector), errors sampled after every gate
    - Qsun.Qnoise.run_trajectories / density_matrix : averages over trajectories / exact density matrix
"""
import numpy as np
from Qsun import Qbackend
from Qsun.Qgates import _matrix_on, _amplitude, _register, _apply_raw

_ALIASES = {'CNOT': 'CX', 'CPHASE': 'CP', 'CCNOT': 'CCX', 'TOFFOLI': 'CCX', 'XSQUARE': 'XS', 'PHASE': 'P',
            'UNITARY': 'U', 'PERMUTATION': 'Perm', 'DIAGONAL': 'Diag'}

def _gate_name(name):
    key = str(name).upper()
    if key in _ALIASES:
        return _ALIASES[key]
    if key in ('ALL', 'SINGLE', 'TWO'):
        return key.lower()
    return {'PERM': 'Perm', 'DIAG': 'Diag', 'ORACLE': 'Oracle', 'DIFFUSION': 'Diffusion'}.get(key, key)

def entry_qubits(entry):
    """name and qubits of a gate-log entry"""
    k = next(i for i, x in enumerate(entry) if isinstance(x, str))
    return entry[k], [int(q) for q in entry[:k]]

class NoiseModel:
    def __init__(self, seed=None):
        self.rules = []                 # (channel, set of gate names, qubits or None)
        self.readout = {}               # qubit (or None = all) -> (p01, p10)
        self.rng = np.random.default_rng(seed)

    def add_all_qubit_error(self, channel, gates=('all',)):
        """apply channel after the given gates, on whatever qubits they act"""
        self.rules.append((channel, {_gate_name(g) for g in gates}, None))
        return self

    def add_qubit_error(self, channel, gates=('all',), qubits=()):
        """apply channel after the given gates only when they act on one of the listed qubits (only on those)"""
        self.rules.append((channel, {_gate_name(g) for g in gates}, set(int(q) for q in qubits)))
        return self

    def add_readout_error(self, p01, p10=None, qubits=None):
        """measurement error: read 1 instead of 0 with probability p01, 0 instead of 1 with p10 (default p10 = p01)"""
        p10 = p01 if p10 is None else p10
        for q in (qubits if qubits is not None else [None]):
            self.readout[q] = (float(p01), float(p10))
        return self

    def readout_matrix(self, qubit):
        """confusion matrix A[measured, true] of one qubit"""
        p01, p10 = self.readout.get(qubit, self.readout.get(None, (0.0, 0.0)))
        return np.array([[1 - p01, p10], [p01, 1 - p10]])

    def scaled(self, factor):
        """copy of the model with every gate error scaled by factor (readout errors unchanged)"""
        model = NoiseModel()
        model.rules = [(ch.scaled(factor), gates, qubits) for ch, gates, qubits in self.rules]
        model.readout = dict(self.readout)
        model.rng = self.rng
        return model

    def errors_after(self, entry):
        """list of (channel, qubits) applied after a gate-log entry"""
        name, qubits = entry_qubits(entry)
        out = []
        for channel, gates, only in self.rules:
            if not ('all' in gates or name in gates or ('single' in gates and len(qubits) == 1)
                    or ('two' in gates and len(qubits) == 2)):
                continue
            targets = [q for q in qubits if only is None or q in only]
            if channel.n_qubits == 1:
                out.extend((channel, [q]) for q in targets)
            elif len(targets) == channel.n_qubits:
                out.append((channel, targets))
            elif len(targets) > channel.n_qubits:
                out.append((channel, targets[-channel.n_qubits:]))   # e.g. a 2-qubit error on the last 2 qubits of a Toffoli
        return out

    def after_gate(self, wavefunction, entry):
        """quantum-trajectory step: sample one Kraus operator of every error channel after the gate"""
        for channel, qubits in self.errors_after(entry):
            apply_channel(wavefunction, channel, qubits, self.rng)

    def __repr__(self):
        lines = [f'NoiseModel with {len(self.rules)} gate-error rules']
        for ch, gates, only in self.rules:
            lines.append(f'  {ch} after {sorted(gates)}' + ('' if only is None else f' on qubits {sorted(only)}'))
        for q, (p01, p10) in self.readout.items():
            lines.append(f'  readout error on {"all qubits" if q is None else "qubit " + str(q)}: P(1|0) = {p01}, P(0|1) = {p10}')
        return '\n'.join(lines)

def apply_channel(wavefunction, channel, qubits, rng=None):
    """one stochastic Kraus jump on a state vector: pick K_k with probability ||K_k psi||^2, then renormalize"""
    rng = np.random.default_rng() if rng is None else rng
    amplitude = _amplitude(wavefunction)
    if channel.mixture is not None:
        probs, unitaries = channel.mixture
        k = int(rng.choice(len(probs), p=probs/probs.sum()))
        if not np.allclose(unitaries[k], np.eye(len(unitaries[k]))):
            _matrix_on(wavefunction, qubits, unitaries[k])
        return k
    # Updated on Friday Dec 04, 2026: ||K_k psi||^2 = tr(K_k rho K_k^dagger) with rho the reduced density matrix
    # of the channel's qubits, so the weights of all Kraus operators come from one small 2^k x 2^k matrix and only
    # the chosen operator is applied (before: every operator was applied to a copy of the whole state)
    qubits = list(qubits)
    sub = _register(wavefunction, qubits, [])
    flat = sub.reshape(2**len(qubits), -1)
    rho = Qbackend.to_numpy(flat @ flat.conj().T)
    del sub, flat
    weights = np.array([max(float(np.real(np.sum((K @ rho)*K.conj()))), 0.0) for K in channel.kraus])
    k = int(rng.choice(len(weights), p=weights/weights.sum()))
    K = channel.kraus[k]/np.sqrt(weights[k])
    if len(qubits) == 1 and not Qbackend.is_jax(amplitude):     # JAX arrays are immutable: _matrix_on returns a new one
        _apply_raw(amplitude, wavefunction.qubit_num, qubits[0], K, {})      # in-place 2x2 kernel (diagonal fast path)
    else:
        _matrix_on(wavefunction, qubits, K)
    return k
