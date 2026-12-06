# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Complexity-theoretic analysis of quantum algorithms and circuits
    - simulation_cost  : cost of simulating the circuit classically with different methods (the simulators of
                         Qsun.Qsimulator: state vector, stabilizer, Clifford+T, MPS, sparse), from the gate log
          state vector            : memory 16 * 2^n bytes, ~ gates * 2^n operations
          stabilizer (Gottesman-Knill) : polynomial, only for Clifford circuits
          stabilizer rank (Clifford+T) : exact ~ 2^{0.468 t} (Bravyi-Smith-Smolin), approximate ~ 2^{0.228 t}
                                         (Bravyi-Gosset), t = T-count
          matrix product state    : bond dimension chi_k = Schmidt rank across cut k of the state
    - query_complexity : quantum vs classical query / sample counts for the algorithms in Qsun
    - complexity_profile : problem, best known classical and quantum costs, type of speed-up, caveats, references
    - fit_scaling      : decide from measured costs whether a resource grows polynomially or exponentially
    - COMPLEXITY_CLASSES : short definitions (P, BPP, BQP, NP, QMA, #P)

References: D. Gottesman, arXiv:quant-ph/9807006 (1998); S. Bravyi, G. Smith, J. A. Smolin, Phys. Rev. X 6, 021043 (2016);
            S. Bravyi and D. Gosset, Phys. Rev. Lett. 116, 250501 (2016); G. Vidal, Phys. Rev. Lett. 91, 147902 (2003);
            E. Bernstein and U. Vazirani, SIAM J. Comput. 26, 1411 (1997); S. Aaronson, Nat. Phys. 11, 291 (2015)
"""
import math
import numpy as np
from Qsun.Qanalysis.Qcircuit_cost import circuit_resources
from Qsun.Qanalysis.Qentanglement import schmidt_rank

COMPLEXITY_CLASSES = {
    'P':   'decision problems solvable by a deterministic classical computer in polynomial time',
    'BPP': 'solvable by a randomized classical computer in polynomial time with error probability <= 1/3',
    'BQP': 'solvable by a quantum computer in polynomial time with error probability <= 1/3 (BPP is contained in BQP)',
    'NP':  'yes-answers have a proof that a classical computer checks in polynomial time',
    'QMA': 'quantum analogue of NP: yes-answers have a quantum proof checked by a quantum computer in polynomial time',
    '#P':  'counting the solutions of NP problems (computing output probabilities of quantum circuits is #P-hard)',
}

def _bytes(x):
    for unit in ['B', 'KB', 'MB', 'GB', 'TB', 'PB']:
        if x < 1024:
            return f'{x:.3g} {unit}'
        x /= 1024
    return f'{x:.3g} EB'

def _pow2(x):
    """2**x as a float, inf when it does not fit (very large T-counts)"""
    return 2.0**x if x < 1000 else float('inf')

def simulation_cost(wavefunction, epsilon=1e-3, max_memory=8*2**30, max_bond=256, max_terms=2**20):
    """estimated cost of classical simulation methods for a circuit (dict)
    wavefunction: a Qsun circuit already run (its gate log, and its final state for the exact MPS bond dimensions),
                  or a lazy Qsun.Qsimulator.Circuit (only the gate log: estimates before any simulation)
    returns dict(resources, methods, cheapest_method, cheapest_exact_method)
        methods: state_vector, stabilizer (Gottesman-Knill), stabilizer_rank (theoretical cost with optimal
                 decompositions, Bravyi-Smith-Smolin / Bravyi-Gosset), clifford_t, mps, sparse (the simulators
                 of Qsun.Qsimulator), each with memory (bytes), operations and applicable
        cheapest_method: the cheapest applicable method of Qsun.Qsimulator within max_memory, that is exact
                 (an MPS that would need more than max_bond is not exact)
    Updated on Saturday Dec 05, 2026: estimates from the gate log for every Qsun.Qsimulator method (also for lazy
    circuits), memory limit, and the sparse and Clifford+T simulators"""
    from Qsun.Qsimulator.Qcost import estimate_costs, choose
    r = circuit_resources(wavefunction, epsilon)
    n, gates = r['qubits'], r['gates']
    t = r['t_count_estimate']
    estimates = estimate_costs(wavefunction.visual, n, max_bond, max_terms)
    methods = {}
    for name, m in estimates.items():
        if isinstance(m, dict):
            methods[name] = dict(m)
            methods[name]['memory_bytes'] = m['memory']
            methods[name]['memory'] = _bytes(m['memory'])
    if 'stabilizer' in methods and methods['stabilizer']['applicable']:
        methods['stabilizer']['method'] = 'Gottesman-Knill tableau'
    if not r['is_clifford']:
        methods['stabilizer_rank'] = {'applicable': False, 't_count': t,
                                      'exact_operations': _pow2(0.468*t)*gates*n**3,
                                      'approximate_operations': _pow2(0.228*t)*gates*n**3,
                                      'note': 'theoretical cost with optimal stabilizer decompositions (not implemented); '
                                              'Qsun.Qsimulator uses the clifford_t method'}
    has_state = not getattr(wavefunction, '_lazy', False)
    if n >= 2 and 'mps' in methods:
        if has_state and n <= 26:
            chi = [schmidt_rank(wavefunction, range(k + 1)) for k in range(n - 1)]
            methods['mps']['bond_dimensions'] = chi
            methods['mps']['max_bond_dimension'] = int(max(chi))
            methods['mps']['note'] = 'bond dimensions of the final state (intermediate states may need more)'
        else:
            methods['mps']['bond_dimensions'] = methods['mps']['bond_dimension_bound']
            methods['mps']['max_bond_dimension'] = methods['mps']['max_bond_bound']
            methods['mps']['note'] = 'upper bounds from the gate log'
    ops = {name: estimates[name] for name in estimates if isinstance(estimates[name], dict)}
    return {'resources': r, 'methods': methods,
            'cheapest_method': choose(ops, max_memory, exact=True),
            'cheapest_any_method': choose(ops, max_memory, exact=False)}

def query_complexity(algorithm, n=None, N=None, marked=1, epsilon=None):
    """quantum vs classical number of oracle queries (or samples / gates for Shor) -> dict"""
    a = algorithm.lower().replace('-', '_').replace(' ', '_')
    if a == 'grover':
        N = N if N is not None else 2**n
        theta = math.asin(math.sqrt(min(marked/N, 1.0)))       # iterations maximizing sin^2((2k+1) theta)
        q = max(range(int(math.pi/(4*theta)) + 2), key=lambda k: (math.sin((2*k + 1)*theta)**2, -k))
        c = (N + 1)/(marked + 1)
        return {'quantum': q, 'classical': c, 'speedup': c/max(q, 1), 'type': 'quadratic, optimal (BBBV 1997)',
                'classical_model': 'expected queries of random search without replacement'}
    if a == 'deutsch_jozsa':
        c = 2**(n - 1) + 1
        return {'quantum': 1, 'classical': c, 'speedup': c, 'type': 'exponential vs deterministic exact algorithms',
                'classical_model': 'deterministic, zero error (a randomized algorithm needs O(log 1/delta) queries)'}
    if a == 'bernstein_vazirani':
        return {'quantum': 1, 'classical': n, 'speedup': n, 'type': 'polynomial (n vs 1)',
                'classical_model': 'any classical algorithm, each query reveals at most one bit'}
    if a in ('amplitude_estimation', 'monte_carlo', 'quantum_monte_carlo'):
        q = math.ceil(math.pi/epsilon)
        c = math.ceil(1/(4*epsilon**2))
        return {'quantum': q, 'classical': c, 'speedup': c/q, 'type': 'quadratic (1/epsilon vs 1/epsilon^2)',
                'classical_model': 'Monte Carlo samples for standard error epsilon in the worst case a = 1/2'}
    if a in ('phase_estimation', 'qpe'):
        q = math.ceil(1/epsilon)
        c = math.ceil(1/epsilon**2)
        return {'quantum': q, 'classical': c, 'speedup': c/q, 'type': 'quadratic in precision (Heisenberg vs standard quantum limit)',
                'classical_model': 'repeated single-shot phase measurements (Hadamard tests) averaged'}
    if a == 'shor':
        if N is None:
            raise ValueError("give N, the number to factor")
        bits = int(N).bit_length()
        q = bits**3
        ln = math.log(N)
        c = math.exp((64/9)**(1/3)*ln**(1/3)*math.log(ln)**(2/3))
        return {'quantum': q, 'classical': c, 'speedup': c/q, 'type': 'superpolynomial',
                'classical_model': 'general number field sieve, heuristic L_N[1/3, (64/9)^(1/3)]',
                'quantum_model': 'O(n^3) gates with schoolbook modular arithmetic, n = bits of N'}
    raise ValueError("algorithm must be one of: grover, deutsch_jozsa, bernstein_vazirani, "
                     "amplitude_estimation, phase_estimation, shor")

_PROFILES = {
    'qft': dict(problem='discrete Fourier transform of the 2^n amplitudes of a quantum state',
                classical='FFT: O(n 2^n) operations', quantum='O(n^2) gates (O(n log n) approximate QFT)',
                speedup='exponential in gate count, but the output amplitudes cannot be read out directly',
                caveats='useful only as a subroutine (phase estimation, period finding)',
                references='D. Coppersmith, arXiv:quant-ph/0201067; Nielsen & Chuang, Section 5.1'),
    'qpe': dict(problem='estimate the eigenphase of a unitary to t bits',
                classical='no efficient general algorithm (depends on U)', quantum='O(2^t) controlled-U, O(t^2) gates for the QFT',
                speedup='Heisenberg-limited precision 1/epsilon instead of 1/epsilon^2; exponential within Shor and quantum chemistry',
                caveats='needs an (approximate) eigenstate and controlled powers of U', references='A. Y. Kitaev, arXiv:quant-ph/9511026'),
    'grover': dict(problem='unstructured search among N items', classical='Theta(N) queries', quantum='Theta(sqrt N) queries',
                   speedup='quadratic and provably optimal (Bennett, Bernstein, Brassard, Vazirani 1997)',
                   caveats='the oracle cost counts; does not solve NP-complete problems in polynomial time',
                   references='L. K. Grover, STOC 1996; C. H. Bennett et al., SIAM J. Comput. 26, 1510 (1997)'),
    'deutsch_jozsa': dict(problem='decide whether f is constant or balanced', classical='2^(n-1)+1 queries (deterministic)',
                          quantum='1 query', speedup='exponential vs deterministic algorithms only',
                          caveats='a randomized classical algorithm decides with high probability in O(1) queries',
                          references='D. Deutsch and R. Jozsa, Proc. R. Soc. A 439, 553 (1992)'),
    'bernstein_vazirani': dict(problem='find s from f(x) = s.x mod 2', classical='n queries', quantum='1 query',
                               speedup='polynomial (recursive version: superpolynomial oracle separation)',
                               caveats='oracle (black-box) model', references='E. Bernstein and U. Vazirani, SIAM J. Comput. 26, 1411 (1997)'),
    'shor': dict(problem='integer factoring and discrete logarithm', classical='GNFS: exp(O(n^(1/3) log^(2/3) n)) (heuristic)',
                 quantum='O(n^3) gates (O(n^2 log n loglog n) with fast multiplication)',
                 speedup='superpolynomial; factoring is in BQP and in NP and coNP, not believed NP-complete',
                 caveats='needs fault tolerance: ~20 million noisy qubits for RSA-2048 in Gidney & Ekera (2021)',
                 references='P. W. Shor, SIAM J. Comput. 26, 1484 (1997); C. Gidney and M. Ekera, Quantum 5, 433 (2021)'),
    'monte_carlo': dict(problem='estimate an expectation E[f] to precision epsilon', classical='O(1/epsilon^2) samples',
                        quantum='O(1/epsilon) uses of the state preparation (amplitude estimation)', speedup='quadratic',
                        caveats='p(x) and f must be loadable efficiently; deep coherent circuits (fault tolerance)',
                        references='A. Montanaro, Proc. R. Soc. A 471, 20150301 (2015)'),
    'hhl': dict(problem='prepare |x> proportional to A^-1 |b> for a sparse Hermitian N x N matrix A',
                classical='conjugate gradient O(N s kappa log(1/epsilon)) for the whole vector x',
                quantum='O(log(N) s^2 kappa^2 / epsilon) (phase estimation + controlled rotation)',
                speedup='exponential in N for the output state only; BQP-complete problem (Harrow-Hassidim-Lloyd)',
                caveats='needs efficient loading of |b>, sparse access to A, small kappa; reading x costs O(N) '
                        '(Aaronson 2015); dequantized for low-rank A (Tang 2019)',
                references='A. W. Harrow, A. Hassidim, S. Lloyd, Phys. Rev. Lett. 103, 150502 (2009); S. Aaronson, Nat. Phys. 11, 291 (2015)'),
    'qsp': dict(problem='apply a polynomial P(x) of degree d to a signal x encoded in a single-qubit rotation',
                classical='evaluating P is trivial; the point is the circuit: d signal calls + d + 1 phase rotations',
                quantum='d uses of the signal rotation (optimal for degree d)',
                speedup='building block: gives optimal Hamiltonian simulation and amplitude amplification',
                caveats='phases are found classically (Newton / optimization, numerically delicate for large d near |P| = 1)',
                references='G. H. Low and I. L. Chuang, Phys. Rev. Lett. 118, 010501 (2017); Y. Dong et al., Phys. Rev. A 103, 042419 (2021)'),
    'qsvt': dict(problem='apply a polynomial to the singular values of a block-encoded matrix',
                 classical='SVD: O(N^3) (dense) for the whole matrix function',
                 quantum='d queries to U, U^+ for a degree-d polynomial, plus O(d) projector rotations',
                 speedup='unifies search, amplitude estimation, Hamiltonian simulation (O(t + log 1/epsilon)) and '
                         'linear systems (O(kappa log(kappa/epsilon)) with polynomial 1/x)',
                 caveats='needs a block encoding (its normalization alpha enters the cost); post-selection or amplitude amplification',
                 references='A. Gilyen, Y. Su, G. H. Low, N. Wiebe, STOC 2019, arXiv:1806.01838; J. M. Martyn et al., PRX Quantum 2, 040203 (2021)'),
    'iterative_amplitude_estimation': dict(problem='estimate an amplitude a = P(good) to precision epsilon with confidence 1 - alpha',
                                           classical='O(1/epsilon^2 log(1/alpha)) samples',
                                           quantum='O(1/epsilon log(1/alpha)) Grover calls, no phase estimation (only Q^k A|0> and measurements)',
                                           speedup='quadratic, like QPE-based amplitude estimation, with shallower circuits and no extra qubits',
                                           caveats='the deepest circuit still has O(1/epsilon) Grover iterations (fault tolerance for small epsilon)',
                                           references='D. Grinko, J. Gacon, C. Zoufal, S. Woerner, npj Quantum Inf. 7, 52 (2021)'),
    'vqe': dict(problem='ground-state energy of a Hamiltonian', classical='exact: exponential; DMRG/QMC efficient for some classes',
                quantum='heuristic hybrid loop, no runtime guarantee',
                speedup='none proven; the local Hamiltonian problem is QMA-complete (Kitaev; Kempe-Kitaev-Regev)',
                caveats='barren plateaus, O(1/epsilon^2) shots per energy, ansatz expressibility',
                references='A. Peruzzo et al., Nat. Commun. 5, 4213 (2014); J. R. McClean et al., Nat. Commun. 9, 4812 (2018)'),
    'qaoa': dict(problem='approximate combinatorial optimization (NP-hard in general)', classical='heuristics, SDP (Goemans-Williamson 0.878 for Max-Cut)',
                 quantum='p layers, 2p parameters, heuristic', speedup='none proven for optimization',
                 caveats='sampling the p = 1 output is classically hard under complexity assumptions (Farhi-Harrow 2016); locality limits at low depth',
                 references='E. Farhi et al., arXiv:1411.4028; E. Farhi and A. W. Harrow, arXiv:1602.07674; S. Bravyi et al., Phys. Rev. Lett. 125, 260505 (2020)'),
    'qwoa': dict(problem='constrained combinatorial optimization', classical='heuristics', quantum='QAOA-like with a quantum walk on the feasible set',
                 speedup='none proven; avoids penalty terms', caveats='needs an efficient walk on the feasible set',
                 references='S. Marsh and J. B. Wang, Phys. Rev. Research 2, 023302 (2020)'),
    'grover_adaptive_search': dict(problem='minimize a QUBO', classical='O(N) exhaustive search (heuristics often much faster)',
                                   quantum='O(sqrt N) oracle calls', speedup='quadratic over brute force only',
                                   caveats='oracle cost grows with the problem; N = 2^n is still exponential',
                                   references='C. Durr and P. Hoyer, arXiv:quant-ph/9607014; A. Gilliam et al., Quantum 5, 428 (2021)'),
    'quantum_annealing': dict(problem='ground state of a cost Hamiltonian', classical='simulated annealing, exact solvers',
                              quantum='runtime ~ 1/Delta_min^2 (adiabatic theorem)',
                              speedup='adiabatic computation is polynomially equivalent to the circuit model (Aharonov et al. 2007); no general speed-up for optimization',
                              caveats='the minimum gap can close exponentially for hard instances',
                              references='E. Farhi et al., arXiv:quant-ph/0001106; D. Aharonov et al., SIAM J. Comput. 37, 166 (2007); B. Altshuler, H. Krovi, J. Roland, PNAS 107, 12446 (2010)'),
    'qsvm': dict(problem='classification with a quantum kernel', classical='kernel SVM with a classical kernel',
                 quantum='O(M^2) kernel entries, each estimated with O(1/epsilon^2) shots',
                 speedup='provable for specially constructed data (discrete-log based) under complexity assumptions; none known for generic data',
                 caveats='exponential kernel concentration for large n; HHL-based LS-SVM needs qRAM and well-conditioned matrices',
                 references='V. Havlicek et al., Nature 567, 209 (2019); Y. Liu, S. Arunachalam, K. Temme, Nat. Phys. 17, 1013 (2021); S. Aaronson, Nat. Phys. 11, 291 (2015)'),
    'qnn': dict(problem='supervised learning with a parameterized circuit', classical='neural networks, kernel methods',
                quantum='heuristic; 2P circuit evaluations per gradient (parameter shift)', speedup='none proven in general',
                caveats='barren plateaus for deep / global-cost circuits; generalization bounds grow with the number of gates',
                references='K. Mitarai et al., Phys. Rev. A 98, 032309 (2018); M. C. Caro et al., Nat. Commun. 13, 4919 (2022)'),
    'qpca': dict(problem='principal components of a density matrix rho', classical='O(d^3) eigendecomposition',
                 quantum='O(log d) per step given many copies of rho (density-matrix exponentiation)',
                 speedup='exponential only with quantum access to the data; dequantized for classical data with sampling access',
                 caveats='state preparation / qRAM assumptions (Tang 2021); clear advantage when the data are quantum states (Huang et al. 2022)',
                 references='S. Lloyd, M. Mohseni, P. Rebentrost, Nat. Phys. 10, 631 (2014); E. Tang, Phys. Rev. Lett. 127, 060503 (2021); H.-Y. Huang et al., Science 376, 1182 (2022)'),
    'reservoir': dict(problem='temporal learning with fixed dynamics', classical='echo state networks', quantum='fixed quantum dynamics + linear readout',
                      speedup='none proven', caveats='feature estimation needs many shots; fading memory requires dissipation / reset',
                      references='K. Fujii and K. Nakajima, Phys. Rev. Applied 8, 024030 (2017)'),
}

def complexity_profile(algorithm=None):
    """profile of an algorithm (dict), or the list of available names if algorithm is None"""
    if algorithm is None:
        return sorted(_PROFILES)
    key = algorithm.lower().replace('-', '_').replace(' ', '_')
    if key not in _PROFILES:
        raise ValueError(f"unknown algorithm, choose from {sorted(_PROFILES)}")
    return dict(_PROFILES[key])

def fit_scaling(sizes, costs):
    """fit cost = a * b^n (exponential) and cost = a * n^k (polynomial) on log scales
    return dict with both fits, their R^2 and the better model"""
    n = np.asarray(sizes, dtype=float)
    y = np.log(np.asarray(costs, dtype=float))
    def linear(x):
        A = np.column_stack([x, np.ones_like(x)])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        residual = y - A @ coef
        r2 = 1 - np.sum(residual**2)/max(np.sum((y - y.mean())**2), 1e-300)
        return coef, float(r2)
    (slope_e, icpt_e), r2_e = linear(n)
    (slope_p, icpt_p), r2_p = linear(np.log(n))
    return {'exponential': {'base': float(np.exp(slope_e)), 'log2_base': float(slope_e/np.log(2)), 'prefactor': float(np.exp(icpt_e)), 'r2': r2_e},
            'polynomial': {'degree': float(slope_p), 'prefactor': float(np.exp(icpt_p)), 'r2': r2_p},
            'best': 'exponential' if r2_e >= r2_p else 'polynomial'}
