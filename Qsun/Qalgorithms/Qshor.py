# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Shor's factoring algorithm
    1. classical: pick a random a < N with gcd(a, N) = 1
    2. quantum: find the order r of a (smallest r > 0 with a^r = 1 mod N) by phase estimation of
       U_a|y> = |a*y mod N>, whose eigenphases are s/r
    3. classical: continued fractions on the measured phase -> r, then gcd(a^(r/2) +- 1, N) are factors

Register layout: qubits 0..n_count-1 = counting register, the last n_work qubits = work register (|1> at start)

Reference: P. W. Shor, SIAM J. Comput. 26, 1484 (1997), arXiv:quant-ph/9508027; Nielsen & Chuang, Section 5.3
"""
import math
import numpy as np
from fractions import Fraction
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import H, X, Permutation
from Qsun.Qmeas import measure_register
from Qsun.Qalgorithms.Qfourier import IQFT

def modular_multiplication(wavefunction, control, targets, a, N):
    """controlled U_a: |y> -> |a*y mod N> for y < N (|y> unchanged for y >= N)"""
    size = 2**len(targets)
    permutation = np.arange(size)
    permutation[:N] = (a*np.arange(N)) % N
    Permutation(wavefunction, targets, permutation, controls=[control])

def order_finding_circuit(a, N, n_count=None):
    """Quantum part of Shor's algorithm, return (wavefunction, counting qubits)"""
    n_work = N.bit_length()
    if n_count is None:
        n_count = 2*n_work
    circuit = Qubit(n_count + n_work)
    counting = list(range(n_count))
    work = list(range(n_count, n_count + n_work))
    X(circuit, work[-1])                                    # work register = |1>
    for q in counting:
        H(circuit, q)
    for q in counting:
        # counting qubit q has weight 2**(n_count-1-q): controlled-U_a^(2**(n_count-1-q)) = U_(a^(2**...) mod N)
        modular_multiplication(circuit, q, work, pow(a, 2**(n_count-1-q), N), N)
    IQFT(circuit, counting)
    return circuit, counting

def order_finding(a, N, n_count=None, n_samples=10):
    """find the order r of a modulo N from n_samples measurements, return r (or None if it failed)"""
    if math.gcd(a, N) != 1:
        raise TypeError("a and N must be coprime")
    circuit, counting = order_finding_circuit(a, N, n_count)
    states, counts = measure_register(circuit, counting, n_samples)
    # continued fractions: measured y/2**n_count ~ s/r -> denominator r (or a divisor of r if gcd(s, r) > 1)
    denominators = sorted(set(Fraction(int(state, 2), 2**len(counting)).limit_denominator(N).denominator
                              for state in states))
    # the order is the lcm of the denominators of different shots: try single shots first, then pairs, then all
    candidates = set(denominators)
    candidates |= {d1*d2//math.gcd(d1, d2) for d1 in denominators for d2 in denominators}
    candidates.add(math.lcm(*denominators))
    for r in sorted(candidates):
        if pow(a, r, N) == 1:
            return r
    return None

def _is_prime(N):
    if N < 2:
        return False
    for p in range(2, int(math.isqrt(N)) + 1):
        if N % p == 0:
            return False
    return True

def _perfect_power(N):
    """return (b, k) with b**k = N and k >= 2, or None"""
    for k in range(2, N.bit_length() + 1):
        b = round(N**(1/k))
        for c in [b-1, b, b+1]:
            if c > 1 and c**k == N:
                return c, k
    return None

def shor(N, max_tries=10, n_samples=10, seed=None):
    """factor N, return (p, q) with p*q = N and 1 < p <= q < N
    the classical shortcuts (even N, perfect power, lucky gcd) are applied first"""
    if N < 4 or _is_prime(N):
        raise TypeError("N must be a composite number larger than 3")
    if N % 2 == 0:
        return 2, N//2
    power = _perfect_power(N)
    if power is not None:
        return power[0], N//power[0]
    rng = np.random.default_rng(seed)
    for attempt in range(max_tries):
        a = int(rng.integers(2, N - 1))
        g = math.gcd(a, N)
        if g > 1:
            # lucky guess: a already shares a factor with N
            return tuple(sorted((g, N//g)))
        r = order_finding(a, N, n_samples=n_samples)
        if r is None or r % 2 == 1:
            continue
        x = pow(a, r//2, N)
        if x == N - 1:
            continue
        for p in [math.gcd(x - 1, N), math.gcd(x + 1, N)]:
            if 1 < p < N:
                return tuple(sorted((p, N//p)))
    return None
