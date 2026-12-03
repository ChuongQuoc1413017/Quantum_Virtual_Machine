# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Compiled state-vector kernels (used by the 'numba' backend of Qsun.Qbackend)
    the state vector a (length 2^n) is indexed directly: qubit q is bit b = n - 1 - q of the index
    gates with controls only visit the indices where every control has its value: the bits of the target(s)
    and of the controls (fixed_bits, increasing order) are inserted into a running counter, then the
    control values cval are added, so a gate with c controls costs 2^(n-c) work instead of 2^n
    every kernel exists twice: a multithreaded version (numba.prange on all cores) for large registers
    and a serial one for small registers, where starting threads costs more than the work itself
"""
import types
import numpy as np
from numba import njit, prange

PARALLEL_MIN_SIZE = 2**14         # state vectors smaller than this use the serial kernels

@njit
def _insert_zero(value, b):
    """insert a 0 bit at position b of value"""
    return ((value >> b) << (b + 1)) | (value & ((1 << b) - 1))

@njit
def _index(k, fixed_bits):
    """insert a 0 bit at every fixed bit position (k itself is not modified: it is the parallel loop index,
    which Numba may type as unsigned, so it is converted to int64 like fixed_bits)"""
    index = np.int64(k)
    for s in range(fixed_bits.shape[0]):
        index = _insert_zero(index, fixed_bits[s])
    return index

def _apply_1q(a, b, m00, m01, m10, m11, fixed_bits, cval):
    """2x2 matrix on the qubit of bit b (fixed_bits: target and control bits, increasing)"""
    step = 1 << b
    for k in prange(a.shape[0] >> fixed_bits.shape[0]):
        i0 = _index(k, fixed_bits) | cval
        i1 = i0 | step
        x0 = a[i0]
        x1 = a[i1]
        a[i0] = m00*x0 + m01*x1
        a[i1] = m10*x0 + m11*x1

def _apply_diag_1q(a, b, d0, d1, fixed_bits, cval):
    """diag(d0, d1) on the qubit of bit b"""
    step = 1 << b
    for k in prange(a.shape[0] >> fixed_bits.shape[0]):
        i0 = _index(k, fixed_bits) | cval
        a[i0] = d0*a[i0]
        a[i0 | step] = d1*a[i0 | step]

def _apply_swap(a, b1, b2, phase, fixed_bits, cval):
    """exchange |bit b1 = 0, bit b2 = 1> and |bit b1 = 1, bit b2 = 0>, times phase"""
    for k in prange(a.shape[0] >> fixed_bits.shape[0]):
        base = _index(k, fixed_bits) | cval
        i = base | (1 << b2)
        j = base | (1 << b1)
        x = a[i]
        a[i] = phase*a[j]
        a[j] = phase*x

def _apply_matrix(a, fixed_bits, offsets, m, cval, n_chunks):
    """2^k x 2^k matrix m; offsets[t] = index offset of target pattern t (matrix order);
    the groups are split into n_chunks chunks, each with one small work array"""
    dim = offsets.shape[0]
    groups = a.shape[0] >> fixed_bits.shape[0]
    chunks = max(1, min(groups, n_chunks))
    size = (groups + chunks - 1)//chunks
    for c in prange(chunks):
        x = np.empty(dim, dtype=a.dtype)
        for g in range(c*size, min(groups, (c + 1)*size)):
            base = _index(g, fixed_bits) | cval
            for t in range(dim):
                x[t] = a[base + offsets[t]]
            for r in range(dim):
                total = 0j
                for t in range(dim):
                    total += m[r, t]*x[t]
                a[base + offsets[r]] = total

def _multiply(a, d):
    """a *= d elementwise"""
    for i in prange(a.shape[0]):
        a[i] = a[i]*d[i]

def _renamed(function, suffix):
    """a copy of function under another name: Numba's disk cache is keyed by the function name, so the parallel
    and the serial compilation of the same source must not share a name"""
    copy = types.FunctionType(function.__code__, function.__globals__, function.__name__ + suffix,
                              function.__defaults__, function.__closure__)
    copy.__qualname__ = function.__qualname__ + suffix
    return copy

_KERNELS = {}
for _name, _function in [('apply_1q', _apply_1q), ('apply_diag_1q', _apply_diag_1q), ('apply_swap', _apply_swap),
                         ('apply_matrix', _apply_matrix), ('multiply', _multiply)]:
    _KERNELS[_name] = (njit(parallel=True, cache=True)(_renamed(_function, '_parallel')),
                       njit(cache=True)(_renamed(_function, '_serial')))

def kernel(name, size):
    """the multithreaded kernel for large state vectors, the serial one for small ones"""
    parallel, serial = _KERNELS[name]
    return parallel if size >= PARALLEL_MIN_SIZE else serial
