# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

State-preparation circuits for quantum finance, built from Qsun gates
    1. loading a distribution  sum_x sqrt(p(x)) |x>  (Grover-Rudolph rotation tree)
           qubit j (most significant first) is rotated by RY(theta), cos^2(theta/2) = P(bit j = 0 | prefix),
           one angle per prefix value: a uniformly controlled RY (multiplexor), decomposed into 2^j RY and 2^j CNOT
           gates with the Gray-code construction of Mottonen et al.: 2^n - 1 RY and 2^n - 2 CNOT gates in total
           (exact for any distribution; efficient approximate loaders: log-concave densities by integration
           (Grover-Rudolph), trained circuits (qGAN), or matrix-product-state loaders)
    2. payoff rotation  |x>|0> -> |x>(sqrt(1 - f(x))|0> + sqrt(f(x))|1>)
           exact: a multiplexed RY controlled by the price register (2^n RY + 2^n CNOT)
           linear (Woerner-Egger / Stamatopoulos et al.): RY(2 (pi/4 + c (f(x) - 1/2))) with f affine in x needs
           only one RY plus one controlled RY per price qubit (O(n) gates), and
               P(1) = E[sin^2(pi/4 + c (f - 1/2))] ~ 1/2 + c (E[f] - 1/2)   (error O(c^3)),
           so E[f] ~ (P(1) - 1/2)/c + 1/2; a smaller c is more accurate but needs a more precise estimate of P(1)
    3. comparator  |x>|0> -> |x>|x >= threshold>  (a reversible classical circuit: O(n) Toffoli gates on hardware,
           applied here as a Permutation gate), used for the kink of call / put payoffs and for VaR (indicators)
    The full operator A of a European call: distribution + comparator + payoff rotation controlled by the comparator.
    Its output state is what amplitude estimation (QPE-based or iterative) uses.

References: L. Grover and T. Rudolph, arXiv:quant-ph/0208112 (2002);
            M. Mottonen, J. J. Vartiainen, V. Bergholm, M. M. Salomaa, Quantum Inf. Comput. 5, 467 (2005);
            S. Woerner and D. J. Egger, npj Quantum Inf. 5, 15 (2019);
            N. Stamatopoulos et al., Quantum 4, 291 (2020); C. Zoufal, A. Lucchi, S. Woerner, npj Quantum Inf. 5, 103 (2019)
"""
import numpy as np
from Qsun.Qwave import Wavefunction
from Qsun.Qgates import RY, CRY, CNOT, Unitary, Permutation

def _gray(i):
    return i ^ (i >> 1)

def uniformly_controlled_ry(circuit, controls, target, angles):
    """apply RY(angles[c]) on the target when the control register (controls[0] most significant) holds c,
    with 2^k RY and 2^k CNOT gates (k = number of controls; no CNOT for k = 0)"""
    controls = list(controls)
    k = len(controls)
    angles = np.asarray(angles, dtype=float)
    if len(angles) != 2**k:
        raise ValueError("one angle per value of the control register is needed")
    if k == 0:
        RY(circuit, target, angles[0])
        return
    N = 2**k
    # theta = M^-1 alpha, M[c, i] = (-1)^(c . gray(i))
    signs = np.array([[(-1)**bin(c & _gray(i)).count('1') for i in range(N)] for c in range(N)])
    theta = signs.T @ angles/N
    for i in range(N):
        RY(circuit, target, theta[i])
        changed = _gray(i) ^ _gray((i + 1) % N)            # one bit changes between consecutive Gray codes
        bit = changed.bit_length() - 1                    # bit position, 0 = least significant
        CNOT(circuit, controls[k - 1 - bit], target)

def rotation_tree_angles(probabilities):
    """Grover-Rudolph angles: list, level j has 2^j angles theta with cos^2(theta/2) = P(bit j = 0 | prefix)"""
    p = np.asarray(probabilities, dtype=float).reshape(-1)
    n = int(np.log2(len(p)))
    if 2**n != len(p) or np.any(p < 0) or p.sum() <= 0:
        raise ValueError("probabilities must be 2^n non-negative numbers, not all zero")
    p = p/p.sum()
    levels = []
    for j in range(n):
        blocks = p.reshape(2**j, 2, -1).sum(axis=2)       # prefix (j bits) x next bit
        parent = blocks.sum(axis=1)
        ratio = np.where(parent > 0, blocks[:, 0]/np.where(parent > 0, parent, 1), 1.0)
        levels.append(2*np.arccos(np.sqrt(np.clip(ratio, 0, 1))))
    return levels

def load_distribution(circuit, qubits, probabilities):
    """apply the Grover-Rudolph circuit on qubits (initially |0...0>, qubits[0] most significant):
    |0> -> sum_x sqrt(p(x)) |x>, with RY and CNOT gates only (real amplitudes)"""
    qubits = list(qubits)
    if 2**len(qubits) != np.size(probabilities):
        raise ValueError("2^len(qubits) probabilities are needed")
    for j, angles in enumerate(rotation_tree_angles(probabilities)):
        uniformly_controlled_ry(circuit, qubits[:j], qubits[j], angles)
    return circuit

def distribution_circuit(probabilities):
    """a new n-qubit wavefunction prepared by load_distribution"""
    n = int(np.log2(np.size(probabilities)))
    amplitude = np.zeros(2**n, dtype=complex)
    amplitude[0] = 1
    return load_distribution(Wavefunction(None, amplitude), range(n), probabilities)

def payoff_rotation(circuit, qubits, objective, values):
    """exact payoff loading |x>|0> -> |x>(sqrt(1 - f(x))|0> + sqrt(f(x))|1>), f = values in [0, 1]"""
    values = np.asarray(values, dtype=float).reshape(-1)
    if np.any(values < -1e-12) or np.any(values > 1 + 1e-12):
        raise ValueError("values must be in [0, 1] (rescale the payoff first)")
    uniformly_controlled_ry(circuit, qubits, objective, 2*np.arcsin(np.sqrt(np.clip(values, 0, 1))))

def comparator(circuit, qubits, ancilla, threshold):
    """|x>|a> -> |x>|a XOR (x >= threshold)> (x = integer value of the register qubits)"""
    qubits = list(qubits)
    N = 2**len(qubits)
    x, a = np.divmod(np.arange(2*N), 2)
    Permutation(circuit, qubits + [ancilla], 2*x + (a ^ (x >= threshold)))

def linear_rotation(circuit, qubits, objective, offset, slope, c, controls=(), constant=True):
    """RY(2 (pi/4 + c (offset + slope x - 1/2))) on the objective, x = integer value of the register qubits,
    with one RY on the objective and one controlled RY per register qubit (all controlled by `controls`)
    (offset + slope x should stay in [0, 1] on the states it acts on)
    constant=False: only the x-dependent part RY(2 c slope x)"""
    qubits = list(qubits)
    controls = list(controls)
    def ry(angle, extra):
        if abs(angle) < 1e-15:
            return
        if not controls and not extra:
            RY(circuit, objective, angle)
        elif len(controls) + len(extra) == 1:
            CRY(circuit, (controls + extra)[0], objective, angle)
        else:
            c_, s_ = np.cos(angle/2), np.sin(angle/2)
            Unitary(circuit, [objective], np.array([[c_, -s_], [s_, c_]]), controls=controls + extra)
    if constant:
        ry(2*(np.pi/4 + c*(offset - 0.5)), [])
    n = len(qubits)
    for i, q in enumerate(qubits):
        ry(2*c*slope*2**(n - 1 - i), [q])

def european_call_circuit(prices, probabilities, strike, c=0.25):
    """operator A of a European call on n + 2 qubits: price register (0..n-1), comparator ancilla (n), objective (n+1)
        distribution loading, comparator x >= index of the first price >= strike, and the linear payoff rotation
        f(x) = (S_x - K)/(S_max - K) for S_x >= K (0 otherwise), controlled by the comparator
    the price grid must be uniform (S_x = S_0 + x dS); return (circuit, decode) where decode(P(objective = 1))
    returns the estimated E[max(S - K, 0)] (undiscounted)
    trade-off: the bias of the linear approximation falls like c^2, but an error delta on P(1) becomes an error
    span * delta / c on the price, so a small c needs a more precise amplitude estimate"""
    prices = np.asarray(prices, dtype=float)
    n = int(np.log2(len(prices)))
    step = prices[1] - prices[0]
    if not np.allclose(np.diff(prices), step):
        raise ValueError("the price grid must be uniform")
    if strike >= prices[-1]:
        raise ValueError("the strike must be below the largest price of the grid")
    index = int(np.searchsorted(prices, strike))           # first x with S_x >= K
    span = prices[-1] - strike
    amplitude = np.zeros(2**(n + 2), dtype=complex)
    amplitude[0] = 1
    circuit = Wavefunction(None, amplitude)
    price_qubits = list(range(n))
    load_distribution(circuit, price_qubits, probabilities)
    comparator(circuit, price_qubits, n, index)
    # comparator |0>: f = 0;  comparator |1>: f = (S_0 - K + x dS)/span
    RY(circuit, n + 1, 2*(np.pi/4 - c/2))
    CRY(circuit, n, n + 1, 2*c*(prices[0] - strike)/span)
    linear_rotation(circuit, price_qubits, n + 1, 0.0, step/span, c, controls=[n], constant=False)
    decode = lambda p_one: float(span*((p_one - 0.5)/c + 0.5))
    return circuit, decode

def objective_probability(circuit, objective):
    """P(objective qubit = 1) of a prepared wavefunction"""
    from Qsun.Qmeas import register_probabilities
    return float(register_probabilities(circuit, [objective])[1])

def good_states(qubit_num, objective):
    """indices of the basis states with the objective qubit in |1> (for amplitude estimation)"""
    index = np.arange(2**qubit_num)
    return index[(index >> (qubit_num - 1 - objective)) & 1 == 1]
