# -*- coding: utf-8 -*-
"""
Created on Thu Apr 29 21:26:23 2021

@author: ASUS
"""
import numpy as np
import cmath
from functools import lru_cache
from Qsun import Qbackend

"""

Updated on Thursday Dec 03, 2026

All gates are vectorized with NumPy and applied in place on the amplitude vector:
    - no Python loop over the 2**n basis states
    - no list of bitstrings, no new 2**n array per gate
Qubit 0 is the most significant bit (same convention as before).

Updated on Monday Dec 07, 2026: with the 'jax' backend the amplitude is a JAX array; every gate computes a new
array with the pure kernels of Qsun.Qjax and stores it back in the wavefunction, and gate angles may be traced
values (jax.jit / jax.grad over the angles of a circuit).
"""
_TRACED_MESSAGE = ("traced gate parameters (jax.grad, jax.jit, jax.vmap) need the 'jax' backend: call "
                   "Qsun.Qbackend.set_backend('jax') before creating the circuit")

def _check_angle(phi):
    """a traced angle outside the 'jax' backend would become a constant (zero gradient): refuse it
    (only called for JAX values, so plain floats pay nothing)"""
    if Qbackend._STATE['name'] != 'jax' and Qbackend.is_tracer(phi):
        raise TypeError(_TRACED_MESSAGE)

def _cos_sin(phi):
    """cos(phi/2), sin(phi/2) with cmath, or with jax.numpy when phi is a JAX tracer
    Updated on Wednesday Dec 09, 2026: a concrete (not traced) JAX angle is used as a Python number: the NumPy kernels
    update the state in place, and an in-place product with a JAX scalar silently built a new array instead"""
    if Qbackend.is_jax(phi):
        if not Qbackend.is_tracer(phi):
            phi = phi.item()
            return cmath.cos(phi/2), cmath.sin(phi/2)
        _check_angle(phi)
        import jax.numpy as jnp
        return jnp.cos(phi/2), jnp.sin(phi/2)
    return cmath.cos(phi/2), cmath.sin(phi/2)

def _exp_i(phi):
    """exp(1j*phi) with cmath, or with jax.numpy when phi is a JAX tracer (a concrete JAX angle as a Python number)"""
    if Qbackend.is_jax(phi):
        if not Qbackend.is_tracer(phi):
            return cmath.exp(1j*phi.item())
        _check_angle(phi)
        import jax.numpy as jnp
        return jnp.exp(1j*phi)
    return cmath.exp(1j*phi)

def _check_traced(wavefunction, values):
    """traced gate parameters (jax.grad / jax.jit / jax.vmap) need a JAX state vector: NumPy kernels would turn them
    into constants, so jax.grad would silently return a zero gradient
    Updated on Wednesday Dec 09, 2026"""
    if Qbackend.is_jax(wavefunction.amplitude):
        return
    if any(Qbackend.is_tracer(x) for x in values):
        raise TypeError(_TRACED_MESSAGE)

def _matrix(rows):
    """a nested list of entries as an array (jax.numpy when an entry is traced)"""
    if any(Qbackend.is_jax(x) for row in rows for x in row):
        import jax.numpy as jnp
        return jnp.stack([jnp.stack([jnp.asarray(x, dtype=complex) for x in row]) for row in rows])
    return rows

def _amplitude(wavefunction):
    """return the amplitude as a contiguous complex array (stored back in the wavefunction)
    pending fused gates are applied first; CuPy arrays stay on the GPU"""
    amplitude = wavefunction.amplitude
    xp = Qbackend.array_module(amplitude)
    if Qbackend.is_jax(amplitude):
        if not xp.iscomplexobj(amplitude):
            amplitude = amplitude.astype(complex)
            wavefunction.amplitude = amplitude
        return amplitude
    if xp is np:
        if not (isinstance(amplitude, np.ndarray) and np.iscomplexobj(amplitude) and amplitude.flags.c_contiguous):
            amplitude = np.ascontiguousarray(amplitude, dtype = complex)
            wavefunction.amplitude = amplitude
    elif not (xp.iscomplexobj(amplitude) and amplitude.flags.c_contiguous):
        amplitude = xp.ascontiguousarray(amplitude, dtype = xp.complex128)
        wavefunction.amplitude = amplitude
    return amplitude

def _bits(qubit_num, targets, controls):
    """bit positions of the targets and controls (increasing, as int64 array) and the value of the control bits
    (qubit q = bit qubit_num - 1 - q of the index), for the compiled kernels"""
    value = 0
    for q, v in controls.items():
        value |= int(v) << (qubit_num - 1 - q)
    fixed = sorted(qubit_num - 1 - q for q in list(targets) + list(controls.keys()))
    return np.array(fixed, dtype=np.int64), value

def _use_compiled(amplitude):
    return Qbackend._STATE['name'] == 'numba' and isinstance(amplitude, np.ndarray)

_LOG_DATA_LIMIT = 14            # store the data of black-box gates in the log only up to this many qubits

def _record(wavefunction, entry):
    """append the gate to the log; if a noise model is attached (wavefunction.noise),
    apply its errors after the gate (quantum-trajectory simulation, Qsun.Qnoise)
    Updated on Thursday Dec 03, 2026"""
    (wavefunction.visual).append(entry)
    noise = getattr(wavefunction, 'noise', None)
    if noise is not None:
        noise.after_gate(wavefunction, entry)

def _check(qubit_num, *qubits):
    """check that qubit indices are in range"""
    for q in qubits:
        if q >= qubit_num or q < 0:
            raise TypeError("Index is out of range")

def _split(amplitude, qubit_num, qubits, shape_only=False):
    """reshape the amplitude (view, no copy) so that every qubit in qubits has its own axis of size 2,
    return the view and a dict {qubit: axis}"""
    sorted_qubits = sorted(qubits)
    shape = []
    axis = {}
    previous = -1
    for q in sorted_qubits:
        shape.append(2**(q - previous - 1))
        axis[q] = len(shape)
        shape.append(2)
        previous = q
    shape.append(2**(qubit_num - previous - 1))
    if shape_only:
        return shape, axis
    return amplitude.reshape(shape), axis

def _slice(view, axis, values):
    """sub-array (view) where qubit q has the value values[q]"""
    index = [slice(None)]*view.ndim
    for q, v in values.items():
        index[axis[q]] = v
    return view[tuple(index)]

def _blocks(shape, block_size=2**16):
    """split an array shape into blocks of about block_size elements (along its longest axis),
    so the temporary arrays stay small (cache friendly, no extra 2**n memory)"""
    axis = int(np.argmax(shape))
    rest = int(np.prod(shape)) // shape[axis]
    step = max(1, block_size // max(rest, 1))
    for start in range(0, shape[axis], step):
        index = [slice(None)]*len(shape)
        index[axis] = slice(start, start + step)
        yield tuple(index)

@lru_cache(maxsize=4096)
def _plan(qubit_num, target, controls):
    """shape of the view and indices of |target=0>, |target=1> (cached, small circuits are called many times)"""
    controls = dict(controls)
    _check(qubit_num, target, *controls.keys())
    shape, axis = _split(None, qubit_num, [target] + list(controls.keys()), shape_only=True)
    index = []
    for value in [0, 1]:
        i = [slice(None)]*len(shape)
        for q, v in {**controls, target: value}.items():
            i[axis[q]] = v
        index.append(tuple(i))
    blocks = list(_blocks(tuple(shape[k] for k in range(len(shape)) if index[0][k] == slice(None))))
    return tuple(shape), index[0], index[1], blocks

def _apply(wavefunction, target, matrix, controls={}):
    """apply a 2x2 matrix on the target qubit when every control qubit has its given value
    with gate fusion (Qsun.Qbackend), uncontrolled gates are only multiplied into a pending 2x2 matrix"""
    if Qbackend._STATE['name'] == 'jax' and not Qbackend.is_jax(wavefunction.amplitude):    # circuit made before set_backend('jax')
        _check_traced(wavefunction, [x for row in matrix for x in row] if isinstance(matrix, list) else [matrix])
    if Qbackend._STATE['fusion'] and not controls and wavefunction.qubit_num >= Qbackend.FUSION_MIN_QUBITS:
        _check(wavefunction.qubit_num, target)
        m = np.array(matrix, dtype=complex)
        pending = wavefunction._pending
        pending[target] = m @ pending[target] if target in pending else m
        return
    amplitude = _amplitude(wavefunction)
    if Qbackend.is_jax(amplitude):
        from Qsun import Qjax
        _check(wavefunction.qubit_num, target, *controls.keys())
        wavefunction.amplitude = Qjax.apply_matrix(amplitude, _matrix(matrix), wavefunction.qubit_num, (target,),
                                                   tuple(controls.items()))
        return
    _apply_raw(amplitude, wavefunction.qubit_num, target, matrix, controls)

def _flush(wavefunction):
    """apply the pending fused single-qubit gates of a wavefunction"""
    pending, wavefunction._pending = wavefunction._pending, {}
    amplitude = _amplitude(wavefunction)
    for target, m in pending.items():
        if not np.allclose(m, np.eye(2)):
            _apply_raw(amplitude, wavefunction.qubit_num, target, m, {})

def _apply_raw(amplitude, qubit_num, target, matrix, controls):
    """the 2x2 kernel: compiled (Numba backend) or NumPy / CuPy views"""
    (m00, m01), (m10, m11) = matrix
    if _use_compiled(amplitude):
        from Qsun import Qcompiled
        _check(qubit_num, target, *controls.keys())
        fixed, value = _bits(qubit_num, [target], controls)
        b = qubit_num - 1 - target
        if m01 == 0 and m10 == 0:
            Qcompiled.kernel('apply_diag_1q', amplitude.size)(amplitude, b, complex(m00), complex(m11), fixed, value)
        else:
            Qcompiled.kernel('apply_1q', amplitude.size)(amplitude, b, complex(m00), complex(m01), complex(m10), complex(m11), fixed, value)
        return
    shape, index_0, index_1, blocks = _plan(qubit_num, target, tuple(controls.items()))
    view = amplitude.reshape(shape)
    a_0 = view[index_0]
    a_1 = view[index_1]
    if m01 == 0 and m10 == 0:
        # diagonal gate
        if m00 != 1:
            a_0 *= m00
        if m11 != 1:
            a_1 *= m11
        return
    def update(block):
        b_0 = a_0[block]
        b_1 = a_1[block]
        temp = b_0.copy()
        if m00 == 0 and m11 == 0:
            # anti-diagonal gate (X, Y)
            b_0[...] = b_1
            b_1[...] = temp
            if m01 != 1:
                b_0 *= m01
            if m10 != 1:
                b_1 *= m10
        else:
            b_0 *= m00
            b_0 += m01*b_1
            b_1 *= m11
            b_1 += m10*temp
    Qbackend.for_blocks(update, blocks)

def _swap(wavefunction, target_1, target_2, phase=1, controls={}):
    """exchange |..0..1..> and |..1..0..> (multiplied by phase) when every control has its value"""
    amplitude = _amplitude(wavefunction)
    qubit_num = wavefunction.qubit_num
    _check(qubit_num, target_1, target_2, *controls.keys())
    if Qbackend.is_jax(amplitude):
        from Qsun import Qjax
        matrix = [[1, 0, 0, 0], [0, 0, phase, 0], [0, phase, 0, 0], [0, 0, 0, 1]]
        wavefunction.amplitude = Qjax.apply_matrix(amplitude, _matrix(matrix), qubit_num, (target_1, target_2),
                                                   tuple(controls.items()))
        return
    if _use_compiled(amplitude):
        from Qsun import Qcompiled
        fixed, value = _bits(qubit_num, [target_1, target_2], controls)
        Qcompiled.kernel('apply_swap', amplitude.size)(amplitude, qubit_num - 1 - target_1, qubit_num - 1 - target_2,
                                                       complex(phase), fixed, value)
        return
    view, axis = _split(amplitude, qubit_num, [target_1, target_2] + list(controls.keys()))
    a_01 = _slice(view, axis, {**controls, target_1: 0, target_2: 1})
    a_10 = _slice(view, axis, {**controls, target_1: 1, target_2: 0})
    def update(block):
        temp = a_01[block].copy()
        a_01[block] = a_10[block]
        a_10[block] = temp
    Qbackend.for_blocks(update, list(_blocks(a_01.shape)))
    if phase != 1:
        a_01 *= phase
        a_10 *= phase

def H(wavefunction, n):
    """Hadamard gate"""
    _apply(wavefunction, n, [[2**-0.5, 2**-0.5], [2**-0.5, -2**-0.5]])
    _record(wavefunction, [n, 'H'])

def X(wavefunction, n):
    """Pauli-X"""
    _apply(wavefunction, n, [[0, 1], [1, 0]])
    _record(wavefunction, [n, 'X'])

def Y(wavefunction, n):
    """Pauli-Y"""
    _apply(wavefunction, n, [[0, -1j], [1j, 0]])
    _record(wavefunction, [n, 'Y'])

def Z(wavefunction, n):
    """Pauli-Z"""
    _apply(wavefunction, n, [[1, 0], [0, -1]])
    _record(wavefunction, [n, 'Z'])

def RX(wavefunction, n, phi=0):
    """Rotation around X-axis gate"""
    c, s = _cos_sin(phi)
    _apply(wavefunction, n, [[c, -1j*s], [-1j*s, c]])
    _record(wavefunction, [n, 'RX', phi])

def RY(wavefunction, n, phi=0):
    """Rotation around Y-axis gate"""
    c, s = _cos_sin(phi)
    _apply(wavefunction, n, [[c, -s], [s, c]])
    _record(wavefunction, [n, 'RY', phi])

def RZ(wavefunction, n, phi=0):
    """Rotation around Z-axis gate"""
    _apply(wavefunction, n, [[_exp_i(-phi/2), 0], [0, _exp_i(phi/2)]])
    _record(wavefunction, [n, 'RZ', phi])
"""

Updated on Tuesday Oct 14, 2025

"""
def _distinct(control, target):
    if control == target:
        raise TypeError("Control qubit and target qubit must be distinct.")

def CRX(wavefunction, control, target, phi=0):
    """ Controlled RX gate - implements controlled rotation around X-axis."""
    _distinct(control, target)
    c, s = _cos_sin(phi)
    _apply(wavefunction, target, [[c, -1j*s], [-1j*s, c]], {control: 1})
    _record(wavefunction, [control, target, 'CRX', phi])

def CRY(wavefunction, control, target, phi=0):
    """ Controlled RY gate - implements controlled rotation around Y-axis."""
    _distinct(control, target)
    c, s = _cos_sin(phi)
    _apply(wavefunction, target, [[c, -s], [s, c]], {control: 1})
    _record(wavefunction, [control, target, 'CRY', phi])

def CRZ(wavefunction, control, target, phi=0):
    """Controlled RZ gate - implements controlled rotation around Z-axis"""
    _distinct(control, target)
    _apply(wavefunction, target, [[_exp_i(-phi/2), 0], [0, _exp_i(phi/2)]], {control: 1})
    _record(wavefunction, [control, target, 'CRZ', phi])

def Phase(wavefunction, n, phi=0):
    """PHASE gate"""
    _apply(wavefunction, n, [[1, 0], [0, _exp_i(phi)]])
    _record(wavefunction, [n, 'P', phi])

def S(wavefunction, n):
    """Phase(pi/2)"""
    _apply(wavefunction, n, [[1, 0], [0, 1j]])
    _record(wavefunction, [n, 'S'])

def T(wavefunction, n):
    """Phase(pi/4)"""
    _apply(wavefunction, n, [[1, 0], [0, cmath.exp(1j*cmath.pi/4)]])
    _record(wavefunction, [n, 'T'])

def Xsquare(wavefunction, n):
    """a square root of the NOT gate."""
    _apply(wavefunction, n, [[(1+1j)/2, (1-1j)/2], [(1-1j)/2, (1+1j)/2]])
    _record(wavefunction, [n, 'XS'])

def CNOT(wavefunction, control, target):
    """Flip target if control is |1>"""
    _distinct(control, target)
    _apply(wavefunction, target, [[0, 1], [1, 0]], {control: 1})
    _record(wavefunction, [control, target, 'CX'])

def CPhase(wavefunction, control, target, phi=0):
    """Controlled PHASE gate"""
    _distinct(control, target)
    _apply(wavefunction, target, [[1, 0], [0, _exp_i(phi)]], {control: 1})
    _record(wavefunction, [control, target, 'CP', phi])

def CCNOT(wavefunction, control_1, control_2, target):
    """CCNOT - double-controlled-X"""
    if control_1 == target or control_2 == target or control_1 == control_2:
        raise TypeError("Control qubit and target qubit must be distinct")
    _apply(wavefunction, target, [[0, 1], [1, 0]], {control_1: 1, control_2: 1})
    _record(wavefunction, [control_1, control_2, target, 'CCX'])

def OR(wavefunction, control_1, control_2, target):
    """flip target if control_1 OR control_2 is |1>"""
    if control_1 == target or control_2 == target or control_1 == control_2:
        raise TypeError("Control qubit and target qubit must be distinct")
    for value_1, value_2 in [(0, 1), (1, 0), (1, 1)]:
        _apply(wavefunction, target, [[0, 1], [1, 0]], {control_1: value_1, control_2: value_2})
    # Updated on Friday Dec 04, 2026: the gate is logged (it was missing from drawings, resource counts,
    # noise models and density-matrix replays)
    _record(wavefunction, [control_1, control_2, target, 'OR'])

def SWAP(wavefunction, target_1, target_2):
    """Swap gate"""
    if target_1 == target_2:
        raise TypeError("Target qubits must be distinct")
    _swap(wavefunction, target_1, target_2)
    _record(wavefunction, [target_1, target_2, 'SWAP'])

def CSWAP(wavefunction, control, target_1, target_2):
    """CSwap gate"""
    if control == target_1 or control == target_2 or target_1 == target_2:
        raise TypeError("Control qubit and target qubit must be distinct")
    _swap(wavefunction, target_1, target_2, controls = {control: 1})
    _record(wavefunction, [target_1, target_2, control, 'CSWAP'])
"""

Updated on Sunday Dec 07, 2025

"""

def ISWAP(wavefunction, target_1, target_2):
    """iSWAP gate"""
    if target_1 == target_2:
        raise TypeError("Target qubits must be distinct")
    _swap(wavefunction, target_1, target_2, phase = 1j)
    _record(wavefunction, [target_1, target_2, 'ISWAP'])

def SISWAP(wavefunction, target_1, target_2):
    """square root of iSWAP gate"""
    if target_1 == target_2:
        raise TypeError("Target qubits must be distinct")
    amplitude = _amplitude(wavefunction)
    qubit_num = wavefunction.qubit_num
    _check(qubit_num, target_1, target_2)
    c = 1.0 / np.sqrt(2.0)
    if _use_compiled(amplitude) or Qbackend.is_jax(amplitude):
        _matrix_on(wavefunction, [target_1, target_2],
                   np.array([[1, 0, 0, 0], [0, c, 1j*c, 0], [0, 1j*c, c, 0], [0, 0, 0, 1]], dtype=complex))
        _record(wavefunction, [target_1, target_2, 'SISWAP'])
        return
    view, axis = _split(amplitude, qubit_num, [target_1, target_2])
    a = _slice(view, axis, {target_1: 0, target_2: 1})
    b = _slice(view, axis, {target_1: 1, target_2: 0})
    def update(block):
        b_a = a[block]
        b_b = b[block]
        temp = b_a.copy()
        b_a *= c
        b_a += 1j*c*b_b
        b_b *= c
        b_b += 1j*c*temp
    Qbackend.for_blocks(update, list(_blocks(a.shape)))
    _record(wavefunction, [target_1, target_2, 'SISWAP'])

def E(wavefunction, p, n):
    """Quantum depolarizing channel"""
    amplitude = _amplitude(wavefunction)
    qubit_num = wavefunction.qubit_num
    _check(qubit_num, n)
    view, axis = _split(amplitude, qubit_num, [n])
    prob = Qbackend.array_module(view).abs(view)**2
    new_amplitude = (1-p/2)*prob + (p/2)*prob[:, ::-1, :]
    xp = Qbackend.array_module(amplitude)
    if Qbackend.is_jax(amplitude):
        # Updated on Wednesday Dec 09, 2026: sqrt has an infinite derivative at 0, which made jax.grad return nan
        # for basis states with zero probability; those entries are 0 with a zero derivative
        positive = new_amplitude > 0
        new_amplitude = xp.where(positive, xp.sqrt(xp.where(positive, new_amplitude, 1.0)), 0.0)
    else:
        new_amplitude = xp.sqrt(new_amplitude)
    new_amplitude = new_amplitude.astype(amplitude.dtype).reshape(-1)
    # same sign convention as before: negative if real < 0 (or real == 0 and imag < 0)
    negative = (amplitude.real < 0) | ((amplitude.real == 0) & (amplitude.imag < 0))
    wavefunction.amplitude = xp.where(negative, -new_amplitude, new_amplitude)

def E_all(wavefunction, p_noise, qubit_num):
    if p_noise > 0:
        for i in range(qubit_num):
            E(wavefunction, p_noise, i)
""" 

Updated on Thursday Dec 03, 2026: general gates used by Qsun.Qalgorithms

"""
def _register(wavefunction, targets, controls):
    """view of the amplitude where every control is |1>, with the target qubits moved to the first axes"""
    amplitude = _amplitude(wavefunction)
    qubit_num = wavefunction.qubit_num
    targets, controls = list(targets), list(controls)
    _check(qubit_num, *targets, *controls)
    if len(set(targets + controls)) != len(targets) + len(controls):
        raise TypeError("Control qubit and target qubit must be distinct")
    psi = amplitude.reshape([2]*qubit_num)
    index = [slice(None)]*qubit_num
    for c in controls:
        index[c] = 1
    sub = psi[tuple(index)]
    axes = [t - sum(c < t for c in controls) for t in targets]
    return Qbackend.array_module(sub).moveaxis(sub, axes, list(range(len(targets))))

def _matrix_on(wavefunction, targets, matrix, controls=()):
    """apply any 2**k x 2**k matrix (not necessarily unitary) on the targets, without logging"""
    _check_traced(wavefunction, [matrix])
    targets = list(targets)
    k = len(targets)
    amplitude = _amplitude(wavefunction)
    if Qbackend.is_jax(amplitude):
        from Qsun import Qjax
        controls = list(controls)
        _check(wavefunction.qubit_num, *targets, *controls)
        if len(set(targets + controls)) != len(targets) + len(controls):
            raise TypeError("Control qubit and target qubit must be distinct")
        wavefunction.amplitude = Qjax.apply_matrix(amplitude, matrix, wavefunction.qubit_num, tuple(targets),
                                                   tuple((c, 1) for c in controls))
        return
    if _use_compiled(amplitude) and k <= 8:
        from Qsun import Qcompiled
        qubit_num = wavefunction.qubit_num
        controls = list(controls)
        _check(qubit_num, *targets, *controls)
        if len(set(targets + controls)) != len(targets) + len(controls):
            raise TypeError("Control qubit and target qubit must be distinct")
        bits = [qubit_num - 1 - t for t in targets]
        offsets = np.array([sum(((r >> (k - 1 - j)) & 1) << bits[j] for j in range(k)) for r in range(2**k)], dtype=np.int64)
        fixed, value = _bits(qubit_num, targets, {c: 1 for c in controls})
        import numba
        Qcompiled.kernel('apply_matrix', amplitude.size)(amplitude, fixed, offsets, np.ascontiguousarray(matrix, dtype=complex),
                                                         value, 8*numba.get_num_threads())
        return
    sub = _register(wavefunction, targets, controls)
    xp = Qbackend.array_module(sub)
    new = xp.tensordot(xp.asarray(matrix).reshape([2]*(2*k)), sub, axes=(list(range(k, 2*k)), list(range(k))))
    sub[...] = new

def Unitary(wavefunction, targets, matrix, controls=[]):
    """apply a 2**k x 2**k unitary matrix on the k target qubits (targets[0] is the most significant bit),
    only on the basis states where every control qubit is |1>"""
    targets = list(targets)
    matrix = matrix if Qbackend.is_jax(matrix) else np.asarray(matrix)
    if matrix.shape != (2**len(targets), 2**len(targets)):
        raise TypeError("The matrix must have the shape (2**len(targets), 2**len(targets))")
    _matrix_on(wavefunction, targets, matrix, controls)
    _record(wavefunction, list(controls) + targets + ['U', {'controls': len(list(controls)), 'matrix': matrix}])

def CUnitary(wavefunction, control, targets, matrix):
    """Controlled unitary gate"""
    Unitary(wavefunction, targets, matrix, controls=[control])

def Permutation(wavefunction, targets, permutation, controls=[]):
    """|y> -> |permutation[y]> on the target register (targets[0] is the most significant bit),
    only on the basis states where every control qubit is |1>. Cheaper than Unitary for classical functions"""
    targets = list(targets)
    permutation = np.asarray(permutation, dtype=np.int64)
    if len(permutation) != 2**len(targets) or not np.array_equal(np.sort(permutation), np.arange(2**len(targets))):
        raise TypeError("permutation must be a permutation of range(2**len(targets))")
    amplitude = _amplitude(wavefunction)
    if Qbackend.is_jax(amplitude):
        from Qsun import Qjax
        _register(wavefunction, targets, controls)           # index checks
        wavefunction.amplitude = Qjax.apply_permutation(amplitude, permutation, wavefunction.qubit_num, tuple(targets),
                                                        tuple((c, 1) for c in controls))
        _record(wavefunction, list(controls) + targets + ['Perm', {'controls': len(list(controls)), 'permutation': permutation}])
        return
    sub = _register(wavefunction, targets, controls)
    xp = Qbackend.array_module(sub)
    flat = sub.reshape(2**len(targets), -1)
    new = xp.empty_like(flat)
    new[xp.asarray(permutation)] = flat
    sub[...] = new.reshape(sub.shape)
    _record(wavefunction, list(controls) + targets + ['Perm', {'controls': len(list(controls)), 'permutation': permutation}])

def Diagonal(wavefunction, diagonal):
    """multiply each amplitude by the given phase: |x> -> diagonal[x]|x>
    (e.g. diagonal = exp(-i*gamma*C(x)) for a cost function C, as in QAOA)"""
    _check_traced(wavefunction, [diagonal])
    amplitude = _amplitude(wavefunction)
    xp = Qbackend.array_module(amplitude)
    if diagonal.__class__.__module__.startswith('cupy') and xp is np:
        diagonal = diagonal.get()
    diagonal = xp.asarray(diagonal)
    if diagonal.shape != amplitude.shape:
        raise TypeError("The diagonal must have the same length as the amplitude vector")
    if Qbackend.is_jax(amplitude):
        from Qsun import Qjax
        wavefunction.amplitude = Qjax.apply_diagonal(amplitude, diagonal)
    elif _use_compiled(amplitude):
        from Qsun import Qcompiled
        Qcompiled.kernel('multiply', amplitude.size)(amplitude, np.ascontiguousarray(diagonal, dtype=amplitude.dtype))
    else:
        amplitude *= diagonal
    meta = {'diagonal': diagonal} if wavefunction.qubit_num <= _LOG_DATA_LIMIT else {}
    _record(wavefunction, list(range(wavefunction.qubit_num)) + ['Diag', meta])

"""
Updated on Saturday Dec 05, 2026: lazy circuits (Qsun.Qsimulator.Circuit)
A gate called on an object with `_lazy = True` is only written to its log (circuit.visual), in the same format as
a real gate, without touching any amplitudes: circuits with too many qubits for a state vector can be described
with the usual gate functions and run later by a simulator chosen for them (MPS, stabilizer, ...).
"""
import functools as _functools

_LAZY_ENTRIES = {
    'H': lambda n: [n, 'H'], 'X': lambda n: [n, 'X'], 'Y': lambda n: [n, 'Y'], 'Z': lambda n: [n, 'Z'],
    'S': lambda n: [n, 'S'], 'T': lambda n: [n, 'T'], 'Xsquare': lambda n: [n, 'XS'],
    'RX': lambda n, phi=0: [n, 'RX', phi], 'RY': lambda n, phi=0: [n, 'RY', phi], 'RZ': lambda n, phi=0: [n, 'RZ', phi],
    'Phase': lambda n, phi=0: [n, 'P', phi],
    'CRX': lambda c, t, phi=0: [c, t, 'CRX', phi], 'CRY': lambda c, t, phi=0: [c, t, 'CRY', phi],
    'CRZ': lambda c, t, phi=0: [c, t, 'CRZ', phi], 'CPhase': lambda c, t, phi=0: [c, t, 'CP', phi],
    'CNOT': lambda c, t: [c, t, 'CX'], 'CCNOT': lambda c1, c2, t: [c1, c2, t, 'CCX'],
    'OR': lambda c1, c2, t: [c1, c2, t, 'OR'], 'SWAP': lambda a, b: [a, b, 'SWAP'],
    'CSWAP': lambda c, a, b: [a, b, c, 'CSWAP'], 'ISWAP': lambda a, b: [a, b, 'ISWAP'],
    'SISWAP': lambda a, b: [a, b, 'SISWAP'],
    'Unitary': lambda targets, matrix, controls=[]: list(controls) + list(targets) +
               ['U', {'controls': len(list(controls)), 'matrix': np.asarray(matrix)}],
    'Permutation': lambda targets, permutation, controls=[]: list(controls) + list(targets) +
               ['Perm', {'controls': len(list(controls)), 'permutation': np.asarray(permutation, dtype=np.int64)}],
}

def _lazy_checked(entry, qubit_num):
    k = next(i for i, x in enumerate(entry) if isinstance(x, str))
    qubits = [int(q) for q in entry[:k]]
    _check(qubit_num, *qubits)
    if len(set(qubits)) != len(qubits):
        raise TypeError("Control qubit and target qubit must be distinct")
    return entry

def _lazy(gate):
    make = _LAZY_ENTRIES[gate.__name__]
    @_functools.wraps(gate)
    def wrapper(wavefunction, *args, **kwargs):
        if getattr(wavefunction, '_lazy', False):
            wavefunction.visual.append(_lazy_checked(make(*args, **kwargs), wavefunction.qubit_num))
            return
        return gate(wavefunction, *args, **kwargs)
    return wrapper

for _name in _LAZY_ENTRIES:
    globals()[_name] = _lazy(globals()[_name])

def _lazy_diagonal(gate):
    @_functools.wraps(gate)
    def wrapper(wavefunction, diagonal):
        if getattr(wavefunction, '_lazy', False):
            diagonal = np.asarray(diagonal)
            if diagonal.shape != (2**wavefunction.qubit_num,):
                raise TypeError("The diagonal must have the same length as the amplitude vector")
            wavefunction.visual.append(list(range(wavefunction.qubit_num)) + ['Diag', {'diagonal': diagonal}])
            return
        return gate(wavefunction, diagonal)
    return wrapper

Diagonal = _lazy_diagonal(Diagonal)
