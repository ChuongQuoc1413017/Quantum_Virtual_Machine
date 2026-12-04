# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Resource counting of a circuit from its gate log (wavefunction.visual)
    - gate counts, 1-, 2- and 3-qubit gates, depth (gates packed in layers), two-qubit depth, parameters
    - Clifford / non-Clifford classification (Gottesman-Knill: Clifford circuits are classically easy)
    - T-count estimate in the Clifford+T gate set:
        T, P(odd*pi/4), RZ(odd*pi/4) ... : 1 T        Toffoli (CCX), Fredkin (CSWAP), OR : 7 T
        sqrt(iSWAP) : 2 T                              controlled rotations / CP : decomposed into 2-3 single rotations
        arbitrary rotation angle : ~ 3 log2(1/epsilon) T gates (Ross-Selinger synthesis to precision epsilon)
    - black boxes (Unitary, Permutation, Diagonal, Oracle, Diffusion) are counted but not decomposed

References: D. Gottesman, arXiv:quant-ph/9807006 (1998); S. Aaronson and D. Gottesman, Phys. Rev. A 70, 052328 (2004);
            M. Amy, D. Maslov, M. Mosca, M. Roetteler, IEEE TCAD 32, 818 (2013) (T-count 7 for Toffoli);
            N. J. Ross and P. Selinger, Quantum Inf. Comput. 16, 901 (2016) (rotation synthesis)
"""
import numbers
import numpy as np
from Qsun.Qvisual import layers

_ALWAYS_CLIFFORD = {'H', 'X', 'Y', 'Z', 'S', 'XS', 'CX', 'SWAP', 'ISWAP'}
_ROTATIONS = {'RX', 'RY', 'RZ', 'P'}
_CONTROLLED_ROTATIONS = {'CRX': 2, 'CRY': 2, 'CRZ': 2, 'CP': 3}     # number of single-qubit rotations (angle/2)
_BLACK_BOXES = {'U', 'Perm', 'Diag', 'Oracle', 'Diffusion', 'O', 'D'}

def _entry(entry):
    k = next(i for i, x in enumerate(entry) if isinstance(x, str))
    angles = [x for x in entry[k+1:] if isinstance(x, numbers.Number) and not isinstance(x, bool)]
    return [int(q) for q in entry[:k]], entry[k], (complex(angles[0]).real if angles else None)

def _rotation_class(angle, tol=1e-9):
    """'identity', 'clifford' (multiple of pi/2), 't' (odd multiple of pi/4) or 'arbitrary'"""
    if angle is None:
        return 'arbitrary'
    k = angle/(np.pi/4)
    if abs(k - round(k)) > tol:
        return 'arbitrary'
    k = int(round(k)) % 8
    return 'identity' if k == 0 else ('clifford' if k % 2 == 0 else 't')

def circuit_resources(wavefunction, epsilon=1e-3):
    """resource summary of the circuit that produced the wavefunction (dict)"""
    log = wavefunction.visual
    counts = {}
    n1 = n2 = n3 = n_params = clifford = non_clifford = black_boxes = 0
    t_exact = 0                       # T gates needed exactly (T-like angles, Toffoli, Fredkin, sqrt(iSWAP))
    arbitrary = 0                     # rotations with arbitrary angles (need synthesis)
    pairs = set()
    for entry in log:
        qubits, name, angle = _entry(entry)
        counts[name] = counts.get(name, 0) + 1
        size = len(qubits)
        n1 += size == 1
        n2 += size == 2
        n3 += size >= 3
        n_params += angle is not None
        if size == 2:
            pairs.add(tuple(sorted(qubits)))
        if name in _ALWAYS_CLIFFORD:
            clifford += 1
        elif name == 'T':
            non_clifford += 1
            t_exact += 1
        elif name in _ROTATIONS:
            c = _rotation_class(angle)
            if c in ('identity', 'clifford'):
                clifford += 1
            else:
                non_clifford += 1
                t_exact += c == 't'
                arbitrary += c == 'arbitrary'
        elif name in _CONTROLLED_ROTATIONS:
            c = _rotation_class(None if angle is None else angle/2)
            if c in ('identity', 'clifford'):
                clifford += 1                     # angle multiple of pi: controlled Pauli times a phase on the control
            else:
                non_clifford += 1
                m = _CONTROLLED_ROTATIONS[name]
                t_exact += m*(c == 't')
                arbitrary += m*(c == 'arbitrary')
        elif name in ('CCX', 'CSWAP', 'OR'):              # OR = Toffoli conjugated by X gates (De Morgan)
            non_clifford += 1
            t_exact += 7
        elif name == 'SISWAP':
            non_clifford += 1
            t_exact += 2
        elif name in _BLACK_BOXES:
            black_boxes += 1
        else:
            non_clifford += 1
    # Updated on Friday Dec 04, 2026: real depth (a gate only blocks the qubits it acts on, not the wires it crosses in a drawing)
    columns = layers(log, compact=True, span=False)
    two_qubit_log = [e for e in log if len(_entry(e)[0]) >= 2]
    t_per_rotation = int(np.ceil(3*np.log2(1/epsilon)))
    return {
        'qubits': wavefunction.qubit_num,
        'gates': len(log),
        'gate_counts': dict(sorted(counts.items(), key=lambda kv: -kv[1])),
        'single_qubit_gates': int(n1), 'two_qubit_gates': int(n2), 'multi_qubit_gates': int(n3),
        'depth': len(columns),
        'two_qubit_depth': len(layers(two_qubit_log, compact=True, span=False)),
        'parameters': int(n_params),
        'clifford_gates': int(clifford), 'non_clifford_gates': int(non_clifford), 'black_boxes': int(black_boxes),
        'is_clifford': non_clifford == 0 and black_boxes == 0,
        't_count_exact_part': int(t_exact),
        'arbitrary_rotations': int(arbitrary),
        't_count_estimate': int(t_exact + arbitrary*t_per_rotation),
        't_per_arbitrary_rotation': t_per_rotation,
        'connectivity': sorted(pairs),
    }
