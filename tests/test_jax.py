# -*- coding: utf-8 -*-
"""
Created on Monday Dec 07, 2026

'jax' backend: circuits built with the usual gate API can be traced by jax.jit, jax.grad and jax.vmap
"""
import numpy as np
import pytest

jax = pytest.importorskip('jax')
import jax.numpy as jnp

from Qsun import Qbackend
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import H, RX, RY, RZ, CNOT, CRY, CRZ, Phase, CPhase, Unitary
from Qsun.Qmeas import pauli_expectation, pauli_string_expectation


@pytest.fixture(autouse=True)
def _jax_backend():
    Qbackend.set_backend('jax')
    yield
    Qbackend.set_backend('numpy')


def _ansatz(params, n=3):
    """hardware-efficient ansatz, every rotation angle traced"""
    circuit = Qubit(n)
    for q in range(n):
        H(circuit, q)
        RY(circuit, q, params[q])
    for q in range(n - 1):
        CNOT(circuit, q, q + 1)
        CRY(circuit, q, q + 1, params[n + q])
    for q in range(n):
        RZ(circuit, q, params[2*n - 1 + q])
        RX(circuit, q, params[3*n - 1 + q])
    Phase(circuit, 0, params[0])
    CPhase(circuit, 1, 2, params[1])
    CRZ(circuit, 2, 0, params[2])
    return circuit


def _energy(params):
    circuit = _ansatz(params)
    return pauli_string_expectation(circuit, 'ZZI') + 0.5*pauli_expectation(circuit, 2, 'X')


def _numpy_energy(params):
    Qbackend.set_backend('numpy')
    try:
        return _energy(np.asarray(params))
    finally:
        Qbackend.set_backend('jax')


def test_backend_settings():
    settings = Qbackend.get_backend()
    assert settings['name'] == 'jax' and settings['fusion'] is False
    assert Qubit(2).amplitude.dtype == jnp.complex128
    with pytest.raises(ValueError):
        Qbackend.set_backend('jax', fusion=True)


def test_rx_gradient():
    def z(theta):
        circuit = Qubit(1)
        RX(circuit, 0, theta)
        return pauli_expectation(circuit, 0, 'Z')
    for theta in [0.0, 0.3, 1.7, -2.4]:
        assert abs(jax.grad(z)(theta) + np.sin(theta)) < 1e-12


def test_jit_matches_numpy():
    params = np.random.default_rng(0).uniform(-np.pi, np.pi, 11)
    value = jax.jit(_energy)(jnp.asarray(params))
    assert abs(float(value) - _numpy_energy(params)) < 1e-12


def test_grad_matches_parameter_shift():
    params = np.random.default_rng(1).uniform(-np.pi, np.pi, 11)
    grad = np.asarray(jax.jit(jax.grad(_energy))(jnp.asarray(params)))
    # central finite differences on the NumPy backend (angles appear in several gates, so no plain shift rule)
    eps = 1e-6
    reference = np.array([(_numpy_energy(params + eps*e) - _numpy_energy(params - eps*e))/(2*eps) for e in np.eye(11)])
    assert np.allclose(grad, reference, atol=1e-7)


def test_vmap_over_angles():
    batch = jnp.asarray(np.random.default_rng(2).uniform(-np.pi, np.pi, (5, 11)))
    values = np.asarray(jax.vmap(_energy)(batch))
    assert np.allclose(values, [_numpy_energy(np.asarray(p)) for p in batch], atol=1e-12)


def test_traced_unitary():
    def overlap(theta):
        U = jnp.array([[jnp.cos(theta), -jnp.sin(theta)], [jnp.sin(theta), jnp.cos(theta)]], dtype=complex)
        circuit = Qubit(2)
        H(circuit, 0)
        Unitary(circuit, [1], U, controls=[0])
        return pauli_expectation(circuit, 1, 'Z')
    # <Z_1> = (1 + cos(2 theta))/2, derivative -sin(2 theta)
    assert abs(jax.grad(overlap)(0.4) + np.sin(0.8)) < 1e-12


def test_traced_angles_need_the_jax_backend():
    """Updated on Wednesday Dec 09, 2026: a traced angle on a NumPy state vector used to give a zero gradient"""
    def z(theta):
        circuit = Qubit(2)
        RY(circuit, 0, theta)
        return pauli_expectation(circuit, 0, 'Z')
    def z_unitary(theta):
        circuit = Qubit(1)
        Unitary(circuit, [0], jnp.array([[jnp.cos(theta), -jnp.sin(theta)], [jnp.sin(theta), jnp.cos(theta)]]))
        return pauli_expectation(circuit, 0, 'Z')
    Qbackend.set_backend('numpy')
    for f in (z, z_unitary):
        with pytest.raises(TypeError, match="'jax' backend"):
            jax.grad(f)(0.3)
        with pytest.raises(TypeError, match="'jax' backend"):
            jax.jit(f)(0.3)
    numpy_value = z(0.3)                                     # plain floats still work on the NumPy backend
    Qbackend.set_backend('jax')
    assert abs(float(z(0.3)) - numpy_value) < 1e-12 and abs(jax.grad(z)(0.3) + np.sin(0.3)) < 1e-12
