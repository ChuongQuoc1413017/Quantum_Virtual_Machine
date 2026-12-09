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


"""
Updated on Wednesday Dec 09, 2026: regression tests from the JAX-backend audit
"""
def _central_difference(f, x, eps=1e-6):
    """derivative of f (a function of a NumPy vector) on the NumPy backend"""
    Qbackend.set_backend('numpy')
    try:
        x = np.asarray(x, dtype=float)
        return np.array([(f(x + eps*e) - f(x - eps*e))/(2*eps) for e in np.eye(len(x))])
    finally:
        Qbackend.set_backend('jax')


def test_concrete_jax_angles_on_the_numpy_backend():
    """a concrete JAX angle made the NumPy kernels skip the gate (in-place product with a JAX scalar)"""
    Qbackend.set_backend('numpy')
    for gate, args in [(RY, (0,)), (RX, (0,)), (RZ, (0,)), (Phase, (0,)), (CRY, (1, 0)), (CPhase, (1, 0))]:
        expected, got = Qubit(2), Qubit(2)
        for c in (expected, got):
            H(c, 0); H(c, 1)
        gate(expected, *args, 0.3)
        gate(got, *args, jnp.asarray(0.3))
        assert np.allclose(got.amplitude, expected.amplitude, atol=1e-7), gate.__name__


def test_traced_measurement_probabilities():
    """measure_one and register_probabilities could not be differentiated"""
    from Qsun.Qmeas import measure_one, register_probabilities
    def f(v):
        c = Qubit(3)
        RY(c, 0, v[0]); CNOT(c, 0, 1); RX(c, 2, v[1])
        return measure_one(c, 1)[1] + 2*register_probabilities(c, [2, 0])[3]
    a, b = 0.37, -1.21
    # f = sin^2(a/2) (1 + 2 sin^2(b/2)); measure_one rounds to 10 digits on NumPy, so finite differences are too coarse
    exact = [np.sin(a)/2*(1 + 2*np.sin(b/2)**2), np.sin(a/2)**2*np.sin(b)]
    assert np.allclose(np.asarray(jax.grad(f)(jnp.asarray([a, b]))), exact, atol=1e-12)
    c = Qubit(2); H(c, 0)                                    # concrete values: NumPy arrays, as before
    assert isinstance(measure_one(c, 0), np.ndarray) and isinstance(register_probabilities(c, [0]), np.ndarray)


@pytest.mark.parametrize('name', ['qubit_encode', 'amplitude_encode', 'dense_encode', 'ZZFeatureMap_encode',
                                  'HighDim_encode', 'ZFeatureMap_encode', 'Chebyshev_encode'])
def test_traced_data_in_encodings(name):
    """encodings converted the sample with NumPy (no jax.grad / jax.vmap over data) or returned NumPy states"""
    import Qsun.Qencodes as encodes
    encode = getattr(encodes, name)
    params = {'Chebyshev_encode': dict(params=np.linspace(0.2, 1.4, 4 + 2*(4 + 4) + 4))}.get(name, {})
    def f(x):
        circuit = encode(x, **params)
        return pauli_string_expectation(circuit, 'Z' + 'I'*(circuit.qubit_num - 1))
    x = np.array([0.3, 0.8, 0.5, 0.1])
    assert Qbackend.is_jax(encode(jnp.asarray(x), **params).amplitude)             # stays a JAX state
    assert np.allclose(np.asarray(jax.grad(f)(jnp.asarray(x))), _central_difference(f, x), atol=1e-6)
    batch = np.random.default_rng(3).uniform(0, 1, (3, 4))
    values = np.asarray(jax.vmap(f)(jnp.asarray(batch)))
    Qbackend.set_backend('numpy')
    assert np.allclose(values, [f(b) for b in batch], atol=1e-12)


def test_traced_walk_time():
    """ctqw_complete used np.exp on the walk time, so QWOA angles could not be differentiated"""
    from Qsun.Qoptimization.Qwalk_optimization import ctqw_complete
    def f(v):
        c = Qubit(3)
        for q in range(3): H(c, q)
        RZ(c, 0, v[0]); ctqw_complete(c, v[1], feasible=[1, 2, 4]); ctqw_complete(c, v[0])
        return c.probabilities()[2]
    x = np.array([0.7, -0.4])
    assert np.allclose(np.asarray(jax.grad(f)(jnp.asarray(x))), _central_difference(f, x), atol=1e-7)


def test_legacy_noise_gradient_is_finite():
    """E took sqrt(0) for basis states with zero probability, which made jax.grad return nan"""
    from Qsun.Qgates import E
    def f(v):
        c = Qubit(2); RY(c, 0, v[0]); E(c, 0.1, 0); RY(c, 1, v[1])
        return pauli_expectation(c, 0, 'Z')
    x = np.array([0.37, -1.21])
    grad = np.asarray(jax.grad(f)(jnp.asarray(x)))
    assert np.all(np.isfinite(grad)) and np.allclose(grad, _central_difference(f, x), atol=1e-6)
