# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 08, 2026

Statistical verification: deciding from a finite number of measurement shots (no access to the state vector)
    measure_pauli              : simulated shots of a Pauli observable (rotation with Qsun gates, sampling, parity)
    hoeffding_samples / hoeffding_interval / wilson_interval : finite-sample guarantees
    direct_fidelity_estimation : F = sum_k chi_target(k)^2 [<W_k>_rho / <W_k>_target], k sampled with probability
                                 chi_target(k)^2 (Flammia and Liu 2011); +- 2 epsilon with probability >= 1 - 2 delta
    stabilizer_test            : measure random stabilizers of the target; if all N tests pass, F >= 1 - epsilon
                                 with confidence 1 - delta for N = ln(delta)/ln(1 - nu epsilon),
                                 nu = 2^(n-1)/(2^n - 1) (Pallister, Linden, Montanaro 2018)
    classical_shadow, shadow_expectation, shadow_fidelity : random Pauli-basis measurements, median-of-means estimates
                                 of many observables from the same data (Huang, Kueng, Preskill 2020)
    fidelity_test              : hypothesis test H0: F < threshold vs H1: F >= threshold with any of the three methods
    distribution_test          : are the measured counts compatible with the ideal distribution? (L1 deviation bound,
                                 Weissman et al. 2003)
    samples_to_distinguish     : copies needed to tell two states at trace distance D apart with error <= delta

References: W. Hoeffding, J. Am. Stat. Assoc. 58, 13 (1963); S. T. Flammia and Y.-K. Liu, Phys. Rev. Lett. 106,
            230501 (2011); M. P. da Silva, O. Landon-Cardinal, D. Poulin, Phys. Rev. Lett. 107, 210404 (2011);
            S. Pallister, N. Linden, A. Montanaro, Phys. Rev. Lett. 120, 170502 (2018); H.-Y. Huang, R. Kueng,
            J. Preskill, Nat. Phys. 16, 1050 (2020); T. Weissman et al., HP Labs Tech. Rep. HPL-2003-97 (2003);
            C. W. Helstrom, Quantum Detection and Estimation Theory (1976)
"""
import itertools
import math
from statistics import NormalDist
import numpy as np
from Qsun.Qverify.Qresult import VerificationResult
from Qsun.Qverify.Qstate_verify import as_density, as_vector, pauli_expectation, fidelity

_ROT = {'X': np.array([[1, 1], [1, -1]], dtype=complex)/np.sqrt(2),
        'Y': np.array([[1, 1], [1, -1]], dtype=complex)/np.sqrt(2) @ np.diag([1, -1j]),
        'Z': np.eye(2, dtype=complex), 'I': np.eye(2, dtype=complex)}

"""
measurements
"""
def _is_pure(state):
    return hasattr(state, 'amplitude') or (not hasattr(state, 'rho') and np.ndim(state) == 1)

def rotated_probabilities(state, bases):
    """outcome probabilities when qubit q is measured in the eigenbasis of bases[q] ('X', 'Y', 'Z' or 'I')
    pure states: Qsun gates on a copy (X: H, Y: S^dagger then H); mixed states: U rho U^dagger"""
    if _is_pure(state):
        from Qsun.Qwave import Wavefunction
        from Qsun.Qgates import H, Phase
        psi = np.array(as_vector(state), dtype=complex)
        w = Wavefunction(None, psi)
        for q, b in enumerate(bases):
            if b == 'Y':
                Phase(w, q, -np.pi/2)
            if b in 'XY':
                H(w, q)
        p = np.asarray(w.probabilities(), dtype=float)
    else:
        rho = as_density(state)
        U = np.array([[1.0 + 0j]])
        for b in bases:
            U = np.kron(U, _ROT[b])
        p = np.real(np.diag(U @ rho @ U.conj().T))
    p = np.clip(p, 0, None)
    return p/p.sum()

def _parities(indices, support, n):
    """(-1)^(sum of the bits of the support) for every sampled basis index"""
    mask = sum(1 << (n - 1 - q) for q in support)
    bits = np.array([bin(int(i) & mask).count('1') for i in indices])
    return 1 - 2*(bits % 2)

def measure_pauli(state, pauli, shots, rng=None):
    """shots of the observable P (Pauli string, qubit 0 first): array of +1 / -1 outcomes"""
    rng = np.random.default_rng(rng)
    n = len(pauli)
    # Updated on Wednesday Dec 09, 2026: lower-case letters were measured as Z, and a string shorter than the
    # state put the parity mask on the wrong qubits
    if set(pauli) - set('IXYZ'):
        raise ValueError(f"a Pauli string uses only I, X, Y, Z: {pauli}")
    size = len(as_vector(state)) if _is_pure(state) else len(as_density(state))
    if size != 2**n:
        raise ValueError(f"Pauli string of length {n} for a {size.bit_length() - 1}-qubit state")
    support = [q for q, c in enumerate(pauli) if c != 'I']
    if not support:
        return np.ones(shots, dtype=int)
    p = rotated_probabilities(state, pauli)
    return _parities(rng.choice(len(p), shots, p=p), support, n)

"""
finite-sample bounds
"""
def _check_eps_delta(epsilon, delta):
    if not epsilon > 0 or not 0 < delta < 1:
        raise ValueError("epsilon must be > 0 and delta in (0, 1)")

def hoeffding_samples(epsilon, delta, value_range=2.0):
    """samples so that the mean of bounded values (range b - a) is within epsilon with probability >= 1 - delta"""
    _check_eps_delta(epsilon, delta)
    return int(math.ceil(value_range**2*math.log(2/delta)/(2*epsilon**2)))

def hoeffding_interval(values, delta, value_range=2.0):
    """(mean, (lower, upper)) at confidence 1 - delta"""
    values = np.asarray(values, dtype=float)
    half = value_range*math.sqrt(math.log(2/delta)/(2*len(values)))
    m = float(values.mean())
    return m, (m - half, m + half)

def wilson_interval(successes, n, confidence=0.95):
    """Wilson score interval of a binomial proportion"""
    if n <= 0:
        raise ValueError("the interval needs at least one trial")
    z = NormalDist().inv_cdf(1 - (1 - confidence)/2)
    p = successes/n
    centre = (p + z**2/(2*n))/(1 + z**2/n)
    half = z*math.sqrt(p*(1 - p)/n + z**2/(4*n**2))/(1 + z**2/n)
    # Updated on Tuesday Dec 08, 2026: the bounds are exactly 0 / 1 when no / every trial succeeds
    # (rounding gave 0.9999999999999999, so a theory value of exactly 1 fell outside the interval)
    lower = 0.0 if successes == 0 else max(0.0, centre - half)
    upper = 1.0 if successes == n else min(1.0, centre + half)
    return lower, upper

def samples_to_distinguish(trace_distance, delta):
    """copies so that the Helstrom measurement on each copy + majority vote errs with probability <= delta
    (each copy is right with probability (1 + D)/2; Hoeffding: N >= 2 ln(1/delta)/D^2)"""
    _check_eps_delta(trace_distance, delta)
    return int(math.ceil(2*math.log(1/delta)/trace_distance**2))

"""
Pauli algebra
"""
_MUL = {('I', 'I'): (1, 'I'), ('I', 'X'): (1, 'X'), ('I', 'Y'): (1, 'Y'), ('I', 'Z'): (1, 'Z'),
        ('X', 'I'): (1, 'X'), ('X', 'X'): (1, 'I'), ('X', 'Y'): (1j, 'Z'), ('X', 'Z'): (-1j, 'Y'),
        ('Y', 'I'): (1, 'Y'), ('Y', 'X'): (-1j, 'Z'), ('Y', 'Y'): (1, 'I'), ('Y', 'Z'): (1j, 'X'),
        ('Z', 'I'): (1, 'Z'), ('Z', 'X'): (1j, 'Y'), ('Z', 'Y'): (-1j, 'X'), ('Z', 'Z'): (1, 'I')}

def pauli_product(p, q):
    """P Q = phase * R for Pauli strings: returns (phase, R)"""
    phase, out = 1, []
    for a, b in zip(p, q):
        f, c = _MUL[(a, b)]
        phase *= f
        out.append(c)
    return phase, ''.join(out)

def stabilizer_group_element(generators, mask):
    """product of the generators selected by mask (with sign): returns (sign, Pauli string)"""
    sign, s = 1, 'I'*len(generators[0].lstrip('+-'))
    for g, use in zip(generators, mask):
        if use:
            gs = -1 if g.startswith('-') else 1
            phase, s = pauli_product(s, g.lstrip('+-'))
            sign *= gs*phase
    return int(np.real(sign)), s

"""
direct fidelity estimation
"""
def _pauli_spectrum(target):
    """all 4^n Pauli strings and <W_k>_target for a pure target (n <= 8)"""
    psi = as_vector(target)
    n = len(psi).bit_length() - 1
    if n > 8:
        raise ValueError("full Pauli enumeration is limited to 8 qubits: give the stabilizer generators instead")
    labels = [''.join(t) for t in itertools.product('IXYZ', repeat=n)]
    values = np.array([pauli_expectation(psi, l) for l in labels])
    return labels, values

def direct_fidelity_estimation(state, target, epsilon=0.05, delta=0.05, n_paulis=None, shots=None,
                               stabilizers=None, max_shots=10**6, seed=None):
    """estimate F = <psi|rho|psi> of the prepared state (rho: Wavefunction, vector, density matrix) with the pure target
    epsilon, delta : |estimate - F| <= 2 epsilon with probability >= 1 - 2 delta (with the default n_paulis, shots)
    stabilizers    : generators of the target's stabilizer group (stabilizer targets, any n): then every sampled
                     Pauli has <W>_target = +-1 and a fixed number of shots
    n_paulis       : number of sampled Pauli operators l (default ceil(1/(epsilon^2 delta)))
    shots          : shots per Pauli (default from the paper: ceil(2 ln(2/delta)/(d chi^2 l epsilon^2)))"""
    if not epsilon > 0 or not 0 < delta < 0.5:
        raise ValueError("epsilon must be > 0 and delta in (0, 0.5) (the confidence is 1 - 2 delta)")
    rng = np.random.default_rng(seed)
    l = int(math.ceil(1/(epsilon**2*delta))) if n_paulis is None else int(n_paulis)
    if stabilizers is not None:
        n = len(stabilizers[0].lstrip('+-'))
        picks = []
        for _ in range(l):
            sign, p = stabilizer_group_element(stabilizers, rng.integers(0, 2, len(stabilizers)))
            picks.append((p, float(sign)))
    else:
        labels, values = _pauli_spectrum(target)
        n = len(labels[0])
        weights = values**2/2**n                                    # chi^2, sums to 1 for a pure target
        idx = rng.choice(len(labels), l, p=weights/weights.sum())
        picks = [(labels[i], values[i]) for i in idx]
    d = 2**n
    estimates, total = [], 0
    for p, expected in picks:
        if shots is None:
            m = int(math.ceil(2*math.log(2/delta)/(d*(expected**2/d)*l*epsilon**2)))
            m = max(1, min(m, max_shots))
        else:
            m = int(shots)
        outcomes = measure_pauli(state, p, m, rng)
        total += m
        estimates.append(outcomes.mean()/expected)
    F = float(np.mean(estimates))
    return {'fidelity': F, 'interval': (F - 2*epsilon, F + 2*epsilon), 'confidence': 1 - 2*delta,
            'n_paulis': l, 'shots': total, 'values': np.array(estimates)}

"""
stabilizer testing
"""
def _symplectic_rank(paulis):
    """rank over GF(2) of the Pauli strings as rows (x bits | z bits)"""
    M = np.array([[c in 'XY' for c in p.lstrip('+-')] + [c in 'ZY' for c in p.lstrip('+-')] for p in paulis], dtype=np.uint8)
    rank = 0
    for col in range(M.shape[1]):
        pivot = next((r for r in range(rank, len(M)) if M[r, col]), None)
        if pivot is None:
            continue
        M[[rank, pivot]] = M[[pivot, rank]]
        for r in range(len(M)):
            if r != rank and M[r, col]:
                M[r] ^= M[rank]
        rank += 1
    return rank

def stabilizer_test_samples(epsilon, delta, n_qubits):
    """number of passed tests that certifies F >= 1 - epsilon with confidence 1 - delta"""
    _check_eps_delta(epsilon, delta)
    nu = 2**(n_qubits - 1)/(2**n_qubits - 1)
    if nu*epsilon >= 1:
        return 1                                     # one passed test already rules out F < 1 - epsilon
    return int(math.ceil(math.log(delta)/math.log(1 - nu*epsilon)))

def stabilizer_test(state, stabilizers, epsilon=0.05, delta=0.05, n_tests=None, seed=None):
    """each test measures one random non-identity element of the stabilizer group once and passes on +1
    accepted if every test passes (then F >= 1 - epsilon at confidence 1 - delta);
    the fidelity estimate 1 - (1 - pass rate)/nu is also returned (it is exact in expectation for the
    'all non-identity stabilizers' test)"""
    rng = np.random.default_rng(seed)
    n = len(stabilizers[0].lstrip('+-'))
    k = len(stabilizers)
    # Updated on Wednesday Dec 09, 2026: the bound needs n independent generators; with fewer, other states pass
    # every test (|000> passed the test for |111> with ZZI, IZZ only)
    if k != n or _symplectic_rank(stabilizers) != n:
        raise ValueError(f"the test needs n = {n} independent generators of the stabilizer group")
    N = stabilizer_test_samples(epsilon, delta, n) if n_tests is None else int(n_tests)
    if N < 1:
        raise ValueError("the stabilizer test needs at least one test")
    nu = 2**(n - 1)/(2**n - 1)
    passed = 0
    for _ in range(N):
        mask = np.zeros(k, dtype=int)
        while not mask.any():
            mask = rng.integers(0, 2, k)
        sign, p = stabilizer_group_element(stabilizers, mask)
        passed += int(sign*measure_pauli(state, p, 1, rng)[0] == 1)
    rate = passed/N
    estimate = 1 - (1 - rate)/nu
    return VerificationResult(passed == N, 'stabilizer_test', estimate, wilson_interval(passed, N, 1 - delta),
                              1 - delta, N, threshold=1 - epsilon, passed=passed, nu=nu,
                              note='the interval is for the pass rate')

"""
classical shadows
"""
def classical_shadow(state, n_snapshots, seed=None):
    """random Pauli-basis measurements: every snapshot draws a basis X, Y or Z for each qubit and one outcome
    returns dict: bases (snapshots x n array of 'X', 'Y', 'Z'), bits (snapshots x n array of 0/1)"""
    rng = np.random.default_rng(seed)
    n = (len(as_vector(state)) if _is_pure(state) else len(as_density(state))).bit_length() - 1
    bases = rng.choice(np.array(list('XYZ')), size=(n_snapshots, n))
    bits = np.zeros((n_snapshots, n), dtype=np.int8)
    shifts = np.arange(n - 1, -1, -1)
    cache = {}
    for s in range(n_snapshots):
        key = ''.join(bases[s])
        if key not in cache:
            cache[key] = rotated_probabilities(state, key)
        p = cache[key]
        index = rng.choice(len(p), p=p)
        bits[s] = (index >> shifts) & 1
    return {'bases': bases, 'bits': bits}

def _median_of_means(values, n_groups):
    values = np.asarray(values, dtype=float)
    n_groups = max(1, min(n_groups, len(values)))
    groups = np.array_split(values, n_groups)
    return float(np.median([g.mean() for g in groups]))

def shadow_expectation(shadow, pauli, n_groups=10):
    """estimate of <P>: each snapshot gives prod_q 3 (-1)^b_q if its bases match P on the support of P, else 0"""
    support = [q for q, c in enumerate(pauli) if c != 'I']
    if not support:
        return 1.0
    bases, bits = shadow['bases'], shadow['bits']
    match = np.all(bases[:, support] == np.array([pauli[q] for q in support]), axis=1)
    values = np.where(match, 3.0**len(support)*np.prod(1 - 2*bits[:, support], axis=1), 0.0)
    return _median_of_means(values, n_groups)

def shadow_snapshot_values(shadow, target):
    """<psi|rho_hat_s|psi> for every snapshot s, rho_hat_s = prod_q (3 U_q^dagger |b_q><b_q| U_q - I)"""
    psi = as_vector(target)
    n = len(psi).bit_length() - 1
    values = []
    for basis, b in zip(shadow['bases'], shadow['bits']):
        phi = psi.reshape([2]*n)
        for q in range(n):
            u = _ROT[basis[q]][b[q]]                            # row b of U: <b|U
            M = 3*np.outer(u.conj(), u) - np.eye(2)
            phi = np.moveaxis(np.tensordot(M, phi, axes=([1], [q])), 0, q)
        values.append(float(np.real(np.vdot(psi, phi.reshape(-1)))))
    return np.array(values)

def shadow_fidelity(shadow, target, n_groups=10):
    """median-of-means estimate of <psi|rho|psi> from a classical shadow"""
    return _median_of_means(shadow_snapshot_values(shadow, target), n_groups)

"""
hypothesis tests
"""
def fidelity_test(state, target, threshold=0.9, method='dfe', epsilon=0.05, delta=0.05, stabilizers=None,
                  n_snapshots=None, bound='empirical', seed=None):
    """accept 'F >= threshold' when the lower confidence bound of the estimated fidelity is above the threshold
    method: 'dfe' (direct fidelity estimation), 'shadow' (classical shadows) or 'stabilizer' (stabilizer testing,
    certifies F >= 1 - epsilon, so threshold is ignored)
    bound (shadows): 'empirical' (normal approximation from the data) or 'rigorous' (Huang et al., very wide for
    global observables such as a fidelity: shadows are designed for many local observables)"""
    if method == 'dfe':
        r = direct_fidelity_estimation(state, target, epsilon, delta, stabilizers=stabilizers, seed=seed)
        return VerificationResult(r['interval'][0] >= threshold, 'direct_fidelity_estimation', r['fidelity'],
                                  r['interval'], r['confidence'], r['shots'], threshold=threshold, n_paulis=r['n_paulis'])
    if method == 'shadow':
        psi = as_vector(target)
        n = len(psi).bit_length() - 1
        N = int(n_snapshots or min(20000, math.ceil(2*3**n*math.log(2/delta)/epsilon**2)))
        shadow = classical_shadow(state, N, seed)
        groups = max(1, int(math.ceil(2*math.log(2/delta))))
        F = shadow_fidelity(shadow, target, groups)
        if bound != 'rigorous':
            # Updated on Wednesday Dec 09, 2026: the normal interval z s / sqrt(N) is for the mean; centred on the
            # median of means it covered only about 91% instead of 95%
            F = float(shadow_snapshot_values(shadow, target).mean())
        if bound == 'rigorous':
            # Huang, Kueng, Preskill: K = 2 ln(2/delta) groups of 34 ||O||^2_shadow / eps^2 snapshots, with the
            # Pauli-measurement bound ||O||^2_shadow <= 4^n for an n-qubit observable of norm 1
            half = math.sqrt(68*4**n*math.log(2/delta)/N)
        else:
            # normal approximation from the spread of the per-snapshot estimates (much tighter, not a guarantee)
            values = shadow_snapshot_values(shadow, target)
            half = NormalDist().inv_cdf(1 - delta/2)*float(values.std(ddof=1))/math.sqrt(N)
        return VerificationResult(F - half >= threshold, 'classical_shadow', F, (F - half, F + half), 1 - delta, N,
                                  threshold=threshold, bound=bound)
    if method == 'stabilizer':
        if stabilizers is None:
            raise ValueError("the stabilizer test needs the stabilizer generators of the target")
        return stabilizer_test(state, stabilizers, epsilon, delta, seed=seed)
    raise ValueError("method must be 'dfe', 'shadow' or 'stabilizer'")

def distribution_test(outcomes, counts, expected, delta=0.05):
    """H0: the counts were sampled from the expected distribution
    outcomes: bitstrings (or integer indices) of the observed outcomes, counts: how many times each was seen,
    expected: the ideal probability vector over all 2^n outcomes
    reject H0 if ||p_hat - p||_1 > eps with eps = sqrt(2 (ln(2^k - 2) + ln(1/delta))/N) (k outcomes)"""
    expected = np.asarray(expected, dtype=float)
    if len(expected) < 2 or np.any(expected < -1e-12) or abs(expected.sum() - 1) > 1e-8:
        raise ValueError("expected must be a probability vector over at least 2 outcomes")
    if np.any(np.asarray(counts) < 0):
        raise ValueError("counts cannot be negative")
    observed = np.zeros(len(expected))
    for o, c in zip(outcomes, counts):
        observed[int(o, 2) if isinstance(o, str) else int(o)] += c
    N = observed.sum()
    if N <= 0:
        raise ValueError("the distribution test needs at least one measured outcome")
    k = len(expected)
    log_2k = k*math.log(2) if k > 60 else math.log(2**k - 2)
    eps = math.sqrt(2*(log_2k + math.log(1/delta))/N)
    l1 = float(np.abs(observed/N - expected).sum())
    return VerificationResult(l1 <= eps, 'distribution_test', l1, None, 1 - delta, int(N), threshold=eps,
                              total_variation=l1/2)

def exact_fidelity(state, target):
    """reference value (simulator only)"""
    return fidelity(state, target)
