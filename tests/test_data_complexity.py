# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

Tests of Qsun.Qdata (Classical and Quantum data complexity metrics, arXiv:2509.16410)
"""
import numpy as np
import pytest
from Qsun import Qdata
from Qsun.Qdata import Classical as C, Quantum as Q
from Qsun.Qdata._persistence import persistence_diagrams, pairwise_distances

def test_backward_compatible_names():
    for name in ('intrinsic_dim_from_cov', 'sepctral_complex_kernel', 'kolmogorov_complex', 'PauliZExpectation',
                 'ConnectedCorrelator', 'EntanglementEntropy'):
        assert hasattr(Qdata, name)
    K = np.eye(4)
    assert abs(Qdata.sepctral_complex_kernel(K, 1.0) - 2.0) < 1e-12
    assert Qdata.kolmogorov_complex(np.zeros((10, 3)))['best_bytes'] < 0.5

def test_persistence_engine():
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    h0, h1 = persistence_diagrams(pairwise_distances(square), 1, backend='numpy')
    assert len(h0) == 4 and np.isinf(h0[:, 1]).sum() == 1
    assert np.allclose(h1, [[1, np.sqrt(2)]])
    rng = np.random.default_rng(1)
    sphere = rng.normal(size=(30, 3))
    sphere /= np.linalg.norm(sphere, axis=1)[:, None]
    h2 = persistence_diagrams(pairwise_distances(sphere), 2, backend='numpy')[2]
    lifetimes = h2[:, 1] - h2[:, 0]
    assert np.sort(lifetimes)[-1] > 3*np.sort(lifetimes)[-2] if len(lifetimes) > 1 else lifetimes[0] > 0.3

def test_classical_entropy_and_information():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 3))
    assert abs(C.differential_entropy(X) - 1.5*np.log(2*np.pi*np.e)) < 0.1
    assert abs(C.differential_entropy(2*X) - C.differential_entropy(X) - 3*np.log(2)) < 1e-9
    rho = 0.8
    G = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], 1000)
    assert abs(C.mutual_information(G[:, 0], G[:, 1]) + 0.5*np.log(1 - rho**2)) < 0.06
    S = np.array([[1, .6, .3], [.6, 1, .5], [.3, .5, 1]])
    G3 = rng.multivariate_normal([0, 0, 0], S, 1000)
    tc = 0.5*np.log(np.prod(np.diag(S))/np.linalg.det(S))
    assert abs(C.total_correlation(G3) - tc) < 0.06
    assert abs(C.total_correlation(G3, 'mine', steps=600) - tc) < 0.1
    assert C.interaction_order(X) == 1
    assert C.interaction_order(np.c_[G3, G3[:, 0]*G3[:, 1]*G3[:, 2]]) >= 3

def test_classical_dimension_compression_kernel():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(800, 10))
    Z[:, 3:] = 0
    Z = Z @ rng.normal(size=(10, 10))
    assert abs(C.intrinsic_dim_twonn(Z) - 3) < 0.4
    assert abs(C.intrinsic_dim_twonn(rng.random((800, 3))) - 3) < 0.4
    assert C.intrinsic_dim_pca(np.c_[rng.normal(size=500), np.zeros(500)]) == pytest.approx(1)
    assert C.compression_ratio(np.ones((100, 5))) < 0.1 < 0.9 < C.compression_ratio(rng.random((100, 5)))
    assert 1 <= C.kernel_effective_rank(rng.normal(size=(200, 4))) <= 200
    assert C.mdl_autoencoder(rng.normal(size=(200, 4)), steps=50)['bits_per_sample'] > 0

def test_classical_topology():
    rng = np.random.default_rng(0)
    t = rng.uniform(0, 2*np.pi, 80)
    circle = np.c_[np.cos(t), np.sin(t)]
    blob = rng.normal(size=(80, 2))
    assert C.normalized_topological_complexity(circle) > 10*C.normalized_topological_complexity(blob)
    assert abs(C.normalized_topological_complexity(10*circle) - C.normalized_topological_complexity(circle)) < 1e-9
    assert abs(C.topological_complexity(10*circle) - 10*C.topological_complexity(circle)) < 1e-6   # not scale invariant
    assert C.betti_numbers(circle, theta=0.3) == [1, 1]

def test_profile_and_rank_normalization():
    rng = np.random.default_rng(0)
    profiles = [C.complexity_profile(rng.normal(size=(120, 4))*s, components=('H', 'd_pca', 'K')) for s in (1, 2, 3)]
    normalizer = C.RankNormalizer().fit(profiles)
    v = normalizer.vector(profiles[1])
    assert v.shape == (3,) and np.all((0 <= v) & (v <= 1))
    assert C.rank_normalize(5, [1, 2, 3, 4]) == 1.0 and C.rank_normalize(0, [1, 2]) == 0.0
    assert np.isnan(C.rank_normalize(np.nan, [1, 2])) and C.rank_normalize(1.5, [1, np.nan, 2]) == 0.5
    assert np.isnan(C.intrinsic_dim_twonn(np.repeat(np.eye(3), 10, axis=0)))      # duplicates: no valid ratio
    full = C.complexity_profile(rng.normal(size=(100, 5)))
    assert set(full) == set(C.COMPONENTS)

def _ghz(n):
    psi = np.zeros(2**n, complex)
    psi[0] = psi[-1] = 1/np.sqrt(2)
    return psi

def test_quantum_validation_values():
    n = 4
    ghz, product = _ghz(n), np.eye(2**n)[0].astype(complex)
    W = np.zeros(2**n, complex)
    W[[1, 2, 4, 8]] = 0.5
    assert abs(Q.entanglement_entropy(ghz) - np.log(2)) < 1e-12 and abs(Q.entanglement_entropy(product)) < 1e-12
    assert abs(Q.total_correlation(ghz) - n*np.log(2)) < 1e-12
    assert abs(Q.quantum_mutual_information(ghz, [0], [1]) - np.log(2)) < 1e-12
    assert abs(Q.collective_spin_qfi(product) - 1/n) < 1e-12
    assert abs(Q.collective_spin_qfi(W) - (3*n - 2)/n**2) < 1e-12
    assert abs(Q.collective_spin_qfi(ghz) - 1) < 1e-12
    T_state = np.array([1, np.exp(1j*np.pi/4)])/np.sqrt(2)
    assert abs(Q.stabilizer_magic(T_state) - np.log2(4/3)) < 1e-12 and Q.stabilizer_magic(ghz) < 1e-12
    assert Q.mps_bond_dimension(ghz) == 2 and Q.mps_bond_dimension(product) == 1
    assert abs(Q.kernel_effective_rank([product]*5) - 1) < 1e-9 and abs(Q.kernel_effective_rank(np.eye(16)[:8]) - 8) < 1e-9

def test_quantum_ensembles():
    rng = np.random.default_rng(0)
    haar = rng.normal(size=(200, 16)) + 1j*rng.normal(size=(200, 16))
    product = [np.eye(16)[0]]*50
    assert Q.ensemble_expressibility(haar) < 0.05 < 10 < Q.ensemble_expressibility(product)
    assert Q.fubini_study_persistence(product) == 0
    assert 0 <= Q.fubini_study_persistence(haar[:50]) <= 2
    profile = Q.quantum_complexity_profile(haar[:40])
    assert 0.25 <= profile['qfi'] <= 1 and profile['entanglement_mean'] > 0.5

def test_embeddings_and_interaction_vector():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 5))
    for encoding in Q.ENCODINGS:
        states = Q.encode_dataset(X[:5], encoding, n_qubits=4)
        assert states.shape == (5, 16) and np.allclose(np.linalg.norm(states, axis=1), 1)
    assert Q.lightcone_width('angle-none', 4) == 1 and Q.lightcone_width('angle-ring', 4) == 4
    assert Q.lightcone_width('angle-linear', 4) == 2
    q = Q.interaction_vector(X, 'zz-r1-full', n_qubits=4, n_states=40)
    assert set(q) == {'entanglement_mean', 'entanglement_var', 'kernel_effective_rank', 'expressibility',
                      'lightcone_width', 'topology'}
    assert Q.interaction_vector(X, 'angle-none', n_qubits=4, n_states=40)['entanglement_mean'] < 1e-12
