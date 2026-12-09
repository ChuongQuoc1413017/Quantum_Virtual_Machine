# -*- coding: utf-8 -*-
"""
Created on Monday Dec 07, 2026

Qsun.Qjax: pure (functional) state-vector kernels used by the 'jax' backend (Qsun.Qbackend.set_backend('jax'))

JAX arrays are immutable, so every kernel takes the amplitude vector and returns a new one instead of writing
into it. The qubit indices are static (Python ints, hashable tuples), the state and the matrix are dynamic:
the kernels are compiled once per gate layout and can be traced by jax.jit, jax.grad and jax.vmap, with
gate angles that are traced values.

    apply_matrix(state, matrix, qubit_num, targets, controls)    any 2**k x 2**k matrix on the targets
    apply_permutation(state, permutation, qubit_num, targets, controls)
    apply_diagonal(state, diagonal)
    collapse(state, qubit_num, qubit, value, probability)

targets  : tuple of qubits, targets[0] is the most significant bit of the matrix index
controls : tuple of (qubit, value) pairs, the matrix acts only where every control qubit has its value
Qubit 0 is the most significant bit of the amplitude index (same convention as Qsun.Qgates).
"""
from functools import partial
import jax
import jax.numpy as jnp


def _layout(qubit_num, targets, controls):
    """index fixing the control qubits and the axes of the targets in the sub-array it selects"""
    index = [slice(None)]*qubit_num
    for q, v in controls:
        index[q] = int(v)
    fixed = [q for q, _ in controls]
    axes = [t - sum(c < t for c in fixed) for t in targets]
    return tuple(index), axes


@partial(jax.jit, static_argnums=(2, 3, 4))
def apply_matrix(state, matrix, qubit_num, targets, controls=()):
    """apply a 2**k x 2**k matrix (not necessarily unitary) on the k target qubits"""
    k = len(targets)
    psi = state.reshape((2,)*qubit_num)
    index, axes = _layout(qubit_num, targets, controls)
    sub = psi[index] if controls else psi
    tensor = jnp.asarray(matrix, dtype=state.dtype).reshape((2,)*(2*k))
    new = jnp.tensordot(tensor, sub, axes=(tuple(range(k, 2*k)), tuple(axes)))
    new = jnp.moveaxis(new, tuple(range(k)), tuple(axes))
    psi = psi.at[index].set(new) if controls else new
    return psi.reshape(-1)


@partial(jax.jit, static_argnums=(2, 3, 4))
def apply_permutation(state, permutation, qubit_num, targets, controls=()):
    """|y> -> |permutation[y]> on the target register where every control has its value"""
    k = len(targets)
    psi = state.reshape((2,)*qubit_num)
    index, axes = _layout(qubit_num, targets, controls)
    sub = psi[index] if controls else psi
    moved = jnp.moveaxis(sub, tuple(axes), tuple(range(k)))
    flat = moved.reshape(2**k, -1)
    new = flat[jnp.argsort(jnp.asarray(permutation))].reshape(moved.shape)
    new = jnp.moveaxis(new, tuple(range(k)), tuple(axes))
    psi = psi.at[index].set(new) if controls else new
    return psi.reshape(-1)


@jax.jit
def apply_diagonal(state, diagonal):
    """|x> -> diagonal[x]|x>"""
    return state*jnp.asarray(diagonal, dtype=state.dtype)


@partial(jax.jit, static_argnums=(1, 2, 3))
def collapse(state, qubit_num, qubit, value, probability):
    """project qubit on |value> and renormalize by sqrt(probability)"""
    psi = state.reshape((2,)*qubit_num)
    index = [slice(None)]*qubit_num
    index[qubit] = 1 - value
    psi = psi.at[tuple(index)].set(0)
    return (psi/jnp.sqrt(probability)).reshape(-1)
