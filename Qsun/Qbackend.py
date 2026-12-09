# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Qsun.Qbackend: how the state vector is computed (same gate API for every backend)
    set_backend('numpy', threads=1, fusion=False)   default: pure NumPy (threads > 1: large registers are
                                                    split into blocks processed by a thread pool)
    set_backend('numba', threads=None, fusion=True) compiled kernels (Numba) running on all CPU cores
    set_backend('cupy', fusion=True)                state vector on an NVIDIA GPU (CuPy arrays)
    set_backend('jax')                              JAX arrays (CPU, GPU or TPU): gates return new arrays, so circuits
                                                    can be traced by jax.jit / jax.grad / jax.vmap (Qsun.Qjax)
    get_backend()                                   current settings (dict)
    to_numpy(array), array_module(array)            helpers for code that needs NumPy arrays

    fusion = True: consecutive uncontrolled single-qubit gates on the same qubit are multiplied into one
                   2x2 matrix and applied when the state is next needed (fewer passes over the state vector);
                   used from FUSION_MIN_QUBITS qubits (on small registers the bookkeeping costs more than it saves)

The backend is a global setting: create circuits after choosing it. Circuits created with the CuPy backend keep
their amplitudes on the GPU; the core modules (Qgates, Qmeas, Qwave) work on them, other sub-packages expect
NumPy arrays (use to_numpy or set_backend('numpy')).

The 'jax' backend turns on double precision in JAX (jax_enable_x64) so results match the NumPy backend, and has no
gate fusion (XLA fuses the operations of a jitted circuit itself).
"""
import os
import numpy as np
from concurrent.futures import ThreadPoolExecutor

_STATE = {'name': 'numpy', 'threads': 1, 'fusion': False, 'xp': np}
FUSION_MIN_QUBITS = 12
_POOL = {'executor': None, 'size': 0}

def set_backend(name='numpy', threads=None, fusion=None):
    """choose the backend: 'numpy' (default), 'numba' (compiled, multithreaded) or 'cupy' (NVIDIA GPU)"""
    name = str(name).lower()
    if name not in ('numpy', 'numba', 'cupy', 'jax'):
        raise ValueError("backend must be 'numpy', 'numba', 'cupy' or 'jax'")
    xp = np
    if name == 'numba':
        try:
            import numba
        except ImportError:
            raise ImportError("the 'numba' backend needs Numba: pip install numba")
        from Qsun import Qcompiled          # compiles the kernels on first use
        threads = numba.config.NUMBA_NUM_THREADS if threads is None else int(threads)
        numba.set_num_threads(max(1, min(threads, numba.config.NUMBA_NUM_THREADS)))
        threads = numba.get_num_threads()
    elif name == 'cupy':
        try:
            import cupy
        except ImportError:
            raise ImportError("the 'cupy' backend needs CuPy and an NVIDIA GPU with CUDA: pip install cupy-cuda12x")
        if cupy.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError("the 'cupy' backend needs an NVIDIA GPU")
        xp = cupy
        threads = 1
    elif name == 'jax':
        try:
            import jax
        except ImportError:
            raise ImportError("the 'jax' backend needs JAX: pip install jax")
        jax.config.update('jax_enable_x64', True)      # complex128 amplitudes, as with NumPy
        import jax.numpy as jnp
        xp = jnp
        threads = 1
        if fusion:
            raise ValueError("the 'jax' backend has no gate fusion (jit the circuit instead)")
        fusion = False
    else:
        threads = 1 if threads is None else max(1, int(threads))
    _STATE.update({'name': name, 'threads': threads, 'xp': xp,
                   'fusion': (name != 'numpy') if fusion is None else bool(fusion)})
    return get_backend()

def get_backend():
    """current backend settings"""
    return {k: v for k, v in _STATE.items() if k != 'xp'}

def is_jax(array):
    """True for JAX arrays, including tracers inside jax.jit / jax.grad"""
    return type(array).__module__.startswith(('jax', 'jaxlib'))

def is_tracer(value):
    """True for values traced by jax.jit / jax.grad / jax.vmap (they have no concrete value)
    Updated on Wednesday Dec 09, 2026: used to refuse traced gate parameters on a non-JAX state vector"""
    if not is_jax(value):
        return False
    import jax
    return isinstance(value, jax.core.Tracer)

def array_module(array):
    """numpy, cupy for CuPy arrays, or jax.numpy for JAX arrays"""
    module = type(array).__module__
    if module.startswith('cupy'):
        import cupy
        return cupy
    if module.startswith(('jax', 'jaxlib')):
        import jax.numpy as jnp
        return jnp
    return np

def to_numpy(array):
    """copy a CuPy or JAX array to the CPU (NumPy arrays are returned unchanged)"""
    module = type(array).__module__
    if module.startswith('cupy'):
        return array.get()
    return np.asarray(array)

def zeros(size, dtype):
    """new state vector on the device of the current backend"""
    return _STATE['xp'].zeros(size, dtype=dtype)

def basis_vector(size, dtype, index=0):
    """state vector |index> on the device of the current backend"""
    xp = _STATE['xp']
    if _STATE['name'] == 'jax':
        return xp.zeros(size, dtype=dtype).at[index].set(1.0)
    vector = xp.zeros(size, dtype=dtype)
    vector[index] = 1.0
    return vector

def threads():
    return _STATE['threads'] if _STATE['name'] == 'numpy' else 1

def for_blocks(function, blocks):
    """run function(block) for every block, on a thread pool when the NumPy backend has threads > 1
    (NumPy releases the GIL inside its array operations, so the blocks really run in parallel)"""
    n = threads()
    if n <= 1 or len(blocks) < 2:
        for block in blocks:
            function(block)
        return
    if _POOL['executor'] is None or _POOL['size'] != n:
        if _POOL['executor'] is not None:
            _POOL['executor'].shutdown(wait=False)
        _POOL['executor'], _POOL['size'] = ThreadPoolExecutor(max_workers=n), n
    list(_POOL['executor'].map(function, blocks))

def cpu_count():
    return os.cpu_count() or 1
