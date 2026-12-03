# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Entanglement (resource theory of entanglement) of a pure state |psi> on n qubits
    - schmidt_coefficients / schmidt_rank across a bipartition A|B
    - entanglement_entropy: Renyi-alpha entropy of rho_A (alpha = 1: von Neumann)
    - negativity, log_negativity (pure state: ||rho^{T_A}||_1 = (sum_i s_i)^2)
    - meyer_wallach: global entanglement Q = 2 (1 - mean_k tr rho_k^2) in [0, 1]
    - concurrence: Wootters concurrence of the reduced state of two qubits (mixed in general)
    - entanglement_profile: entropy across every cut 0..k | k+1..n-1 (matrix-product-state picture)

References: M. A. Nielsen and I. L. Chuang, Section 2.5; R. Horodecki et al., Rev. Mod. Phys. 81, 865 (2009);
            G. Vidal and R. F. Werner, Phys. Rev. A 65, 032314 (2002); D. A. Meyer and N. R. Wallach,
            J. Math. Phys. 43, 4273 (2002); W. K. Wootters, Phys. Rev. Lett. 80, 2245 (1998)
"""
import numpy as np

def _psi(wavefunction):
    amplitude = np.asarray(wavefunction.amplitude, dtype=complex)
    return amplitude/np.linalg.norm(amplitude), len(amplitude).bit_length() - 1

def _matrix(wavefunction, subsystem):
    """amplitudes as a (2^|A|, 2^|B|) matrix, A = subsystem"""
    psi, n = _psi(wavefunction)
    subsystem = list(subsystem)
    if len(set(subsystem)) != len(subsystem) or any(q < 0 or q >= n for q in subsystem):
        raise ValueError("subsystem must contain distinct qubit indices in range")
    tensor = np.moveaxis(psi.reshape([2]*n), subsystem, list(range(len(subsystem))))
    return tensor.reshape(2**len(subsystem), -1)

def schmidt_coefficients(wavefunction, subsystem):
    """Schmidt coefficients s_i (sum s_i^2 = 1) across the bipartition subsystem | rest"""
    return np.linalg.svd(_matrix(wavefunction, subsystem), compute_uv=False)

def schmidt_rank(wavefunction, subsystem, tol=1e-10):
    """number of non-zero Schmidt coefficients (1 = product state across the cut)"""
    return int(np.sum(schmidt_coefficients(wavefunction, subsystem) > tol))

def reduced_density_matrix(wavefunction, subsystem):
    """rho_A = Tr_B |psi><psi| (qubit order of subsystem)"""
    M = _matrix(wavefunction, subsystem)
    return M @ M.conj().T

def entanglement_entropy(wavefunction, subsystem, alpha=1, base=2):
    """Renyi-alpha entanglement entropy S_alpha(rho_A) (alpha = 1: von Neumann, alpha = 'inf': min-entropy)"""
    p = schmidt_coefficients(wavefunction, subsystem)**2
    p = p[p > 1e-15]
    if alpha == 1:
        value = -np.sum(p*np.log(p))
    elif alpha in ('inf', np.inf):
        value = -np.log(np.max(p))
    else:
        value = np.log(np.sum(p**alpha))/(1 - alpha)
    return float(max(value/np.log(base), 0.0)) + 0.0          # + 0.0 turns -0.0 into 0.0

def negativity(wavefunction, subsystem):
    """N = (||rho^{T_A}||_1 - 1)/2"""
    s = schmidt_coefficients(wavefunction, subsystem)
    return float((np.sum(s)**2 - 1)/2)

def log_negativity(wavefunction, subsystem):
    """E_N = log2 ||rho^{T_A}||_1 (= Renyi-1/2 entropy for pure states)"""
    s = schmidt_coefficients(wavefunction, subsystem)
    return float(2*np.log2(np.sum(s)))

def meyer_wallach(wavefunction):
    """global entanglement Q = 2 (1 - 1/n sum_k tr rho_k^2): 0 for product states, 1 for e.g. GHZ states"""
    psi, n = _psi(wavefunction)
    purity = 0.0
    for k in range(n):
        rho = reduced_density_matrix(wavefunction, [k])
        purity += np.real(np.trace(rho @ rho))
    return float(max(0.0, 2*(1 - purity/n))) + 0.0

def concurrence(wavefunction, qubit_1=0, qubit_2=1):
    """Wootters concurrence of the (generally mixed) reduced state of two qubits: 0 separable, 1 maximal"""
    rho = reduced_density_matrix(wavefunction, [qubit_1, qubit_2])
    YY = np.kron(np.array([[0, -1j], [1j, 0]]), np.array([[0, -1j], [1j, 0]]))
    rho_tilde = YY @ rho.conj() @ YY
    eigenvalues = np.sort(np.sqrt(np.abs(np.linalg.eigvals(rho @ rho_tilde))))[::-1]
    return float(max(0.0, eigenvalues[0] - eigenvalues[1] - eigenvalues[2] - eigenvalues[3]))

def entanglement_profile(wavefunction, alpha=1):
    """entropy across each cut [0..k] | [k+1..n-1], k = 0..n-2 (area law vs volume law)"""
    psi, n = _psi(wavefunction)
    return np.array([entanglement_entropy(wavefunction, range(k + 1), alpha) for k in range(n - 1)])
