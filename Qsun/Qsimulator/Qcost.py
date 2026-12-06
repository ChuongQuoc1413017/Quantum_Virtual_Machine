# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

Cost estimates of every simulator in Qsun.Qsimulator, from the gate log alone (before simulating)
    state_vector : memory 16 * 2^n bytes, ~ 4 * 2^n operations per gate
    stabilizer   : Clifford circuits only; n generators updated by a table lookup: ~ n 2^k / 64 word operations per
                   gate, plus n^3 / 64 for the canonical form used by amplitudes and expectations
    clifford_t   : terms <= product over the non-Clifford gates of their number of Pauli terms (T, RZ: 2,
                   CRZ: 4, Toffoli: 8); ~ (n + terms) 2^k / 64 per Clifford gate, terms * (Pauli terms) * n / 64 per
                   other gate, plus terms * n^2 / 64 for the outputs
    mps          : bond dimension across cut c is at most prod (operator Schmidt rank across c of every gate that
                   spans c) and at most 2^min(c, n - c); ~ chi^3 * 2^k operations per gate (plus SWAPs for distant
                   qubits); capped by max_bond (above it the MPS is truncated, i.e. approximate)
    sparse       : non-zero amplitudes <= product over gates of the largest number of non-zero entries in a
                   column of the gate matrix (1 for permutations and diagonal gates), at most 2^n; ~ nnz * 2^k * (8 + log2 nnz) per gate
                   (indices are gathered, sorted and merged: slower per amplitude than the in-place state vector)
All of them are upper bounds: interference can make the real cost smaller (e.g. H H = I).
"""
import numpy as np
from Qsun.Qsimulator.Qgates_log import entry_matrix, entry_name_qubits
from Qsun.Qsimulator.Qpauli import clifford_table, pauli_decomposition, diagonal_decomposition

_CACHE = {}

def _analyse(entry):
    """dict(qubits, clifford, pauli_terms, column_nonzeros, schmidt) of one gate (cached by matrix)"""
    qubits, M = entry_matrix(entry)
    if isinstance(M, tuple):
        d = np.asarray(M[1])
        key = ('diag', d.tobytes())
        if key not in _CACHE:
            terms = len(diagonal_decomposition(d)[2]) if len(qubits) <= 16 else 2**len(qubits)
            _CACHE[key] = {'clifford': terms == 1, 'pauli_terms': terms, 'column_nonzeros': 1,
                           'schmidt': None, 'k': len(qubits), 'diagonal': True}
        return qubits, _CACHE[key]
    key = (len(qubits), M.tobytes())
    if key not in _CACHE:
        k = len(qubits)
        table = clifford_table(M) if k <= 4 else None
        terms = 1 if table is not None else (len(pauli_decomposition(M)[2]) if k <= 4 else 4**k)
        nonzeros = int(np.max(np.sum(np.abs(M) > 1e-12, axis=0)))
        schmidt = {}
        for split in range(1, k):                     # operator Schmidt rank between the first `split` qubits and the rest
            T = M.reshape([2]*(2*k))
            for left in _subsets(k, split):
                right = [i for i in range(k) if i not in left]
                perm = list(left) + [k + i for i in left] + right + [k + i for i in right]
                R = np.transpose(T, perm).reshape(4**len(left), -1)
                schmidt[tuple(left)] = int(np.sum(np.linalg.svd(R, compute_uv=False) > 1e-10))
        _CACHE[key] = {'clifford': table is not None, 'pauli_terms': terms, 'column_nonzeros': nonzeros,
                       'schmidt': schmidt, 'k': k, 'diagonal': False}
    return qubits, _CACHE[key]

def _subsets(k, size):
    from itertools import combinations
    return list(combinations(range(k), size))

def estimate_costs(log, n, max_bond=256, max_terms=2**20):
    """per-method estimates (dict) for a gate log on n qubits; a method that cannot run has applicable = False"""
    gates = len(log)
    try:
        info = [_analyse(e) for e in log]
    except ValueError as error:                     # an entry without matrix data (old logs, Grover diffusion)
        return {'state_vector': _sv(n, gates), 'error': str(error)}
    # stabilizer / Clifford+T
    terms, ct_ops, decomposable = 1.0, 0.0, True
    for qubits, g in info:
        if g['clifford']:
            ct_ops += (n + terms)/64*2**g['k']          # tableau rows + term rows, one table lookup each
        else:
            if g['k'] > 4 and not g['diagonal']:
                decomposable = False
            ct_ops += terms*g['pauli_terms']*max(n, 1)/64
            terms = min(terms*g['pauli_terms'], 4.0**n)
    non_clifford = sum(not g['clifford'] for _, g in info)
    # MPS bond bounds
    log_chi = np.zeros(max(n - 1, 0))
    cap = np.array([min(c, n - c) for c in range(1, n)], dtype=float)
    mps_ops, max_block = 0.0, 0
    for qubits, g in info:
        k = g['k']
        max_block = max(max_block, k)
        if k == 1:
            mps_ops += 4*np.exp2(2*min(log_chi.max(initial=0), np.log2(max_bond)))
            continue
        span = range(min(qubits), max(qubits))
        for c in span:                              # cut between qubit c and c+1
            left = tuple(i for i, q in enumerate(qubits) if q <= c)
            if g['diagonal'] or g['schmidt'] is None:
                rank = 2**(2*min(len(left), k - len(left)))
            else:
                rank = g['schmidt'].get(left, 2**(2*min(len(left), k - len(left))))
            log_chi[c] = min(log_chi[c] + np.log2(max(rank, 1)), cap[c])
        chi = 2**min(log_chi.max(initial=0), np.log2(max_bond))
        mps_ops += (chi**3)*(2**k)*(1 + max(qubits) - min(qubits) - (k - 1))
    chi_bound = [int(round(2**v)) for v in log_chi]
    # sparse
    log_nnz, sparse_ops = 0.0, 0.0
    for qubits, g in info:
        log_nnz = min(log_nnz + np.log2(g['column_nonzeros']), n)
        sparse_ops += 2**log_nnz*2**g['k']*(8 + log_nnz)     # gather, sort and merge of the indices
    methods = {
        'state_vector': _sv(n, gates),
        'stabilizer': {'applicable': non_clifford == 0,
                       'operations': sum(n/64*2**g['k'] for _, g in info) + n**3/64,    # gate updates + canonical form
                       'memory': 2*n*n/8 + 8*n, 'reason': None if non_clifford == 0 else f'{non_clifford} non-Clifford gates'},
        'clifford_t': {'applicable': decomposable and terms <= max_terms, 'terms_bound': terms,
                       'non_clifford_gates': non_clifford, 'operations': ct_ops + n**3/64 + terms*n*n/64,
                       'memory': terms*(2*n/8 + 16) + 2*n*n/8,
                       'reason': None if decomposable and terms <= max_terms else
                                 ('non-Clifford gates on > 4 qubits' if not decomposable else f'more than {max_terms} terms')},
        'mps': {'applicable': max_block <= 6 and n >= 1, 'bond_dimension_bound': chi_bound,
                'max_bond_bound': max(chi_bound, default=1), 'exact': max(chi_bound, default=1) <= max_bond,
                'operations': mps_ops, 'memory': 16*n*2*min(max(chi_bound, default=1), max_bond)**2,
                'reason': None if max_block <= 6 else f'gates on {max_block} > 6 qubits'},
        'sparse': {'applicable': n <= 62, 'nonzeros_bound': 2**log_nnz, 'operations': sparse_ops,
                   'memory': 24*2**log_nnz, 'reason': None if n <= 62 else 'more than 62 qubits'},
    }
    return methods

def _sv(n, gates):
    return {'applicable': True, 'memory': 16.0*2**n, 'operations': 4.0*gates*2**n}

def choose(methods, max_memory=8*2**30, exact=True):
    """cheapest applicable method (exact ones only when exact=True) with memory <= max_memory"""
    best, best_cost = None, np.inf
    for name, m in methods.items():
        if not isinstance(m, dict) or not m.get('applicable', False):
            continue
        if exact and name == 'mps' and not m.get('exact', True):
            continue
        if m['memory'] > max_memory:
            continue
        if m['operations'] < best_cost:
            best, best_cost = name, m['operations']
    if best is None:
        best = 'mps' if methods.get('mps', {}).get('applicable') else 'state_vector'
    return best
