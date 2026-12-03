# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Analysis of parameterized quantum circuits (variational algorithms)
    - expressibility: KL divergence between the fidelity distribution of random circuit pairs and the Haar
      distribution P_Haar(F) = (d-1)(1-F)^(d-2); lower = closer to Haar = more expressive
    - entangling_capability: mean Meyer-Wallach entanglement over random parameters
    - gradient_variance: Var[dC/dtheta_k] over random parameters (parameter-shift rule)
    - barren_plateau_scan: gradient variance vs number of qubits for the hardware-efficient ansatz with a
      local cost <Z_0 Z_1> or a global cost <Z_0 Z_1 ... Z_n-1>, with an exponential fit

References: S. Sim, P. D. Johnson, A. Aspuru-Guzik, Adv. Quantum Technol. 2, 1900070 (2019);
            J. R. McClean et al., Nat. Commun. 9, 4812 (2018); M. Cerezo et al., Nat. Commun. 12, 1791 (2021)
"""
import numpy as np
from Qsun.Qmeas import pauli_string_expectation
from Qsun.Qanalysis.Qentanglement import meyer_wallach
from Qsun.Qanalysis.Qcomplexity import fit_scaling

def expressibility(circuit_fn, n_params, n_samples=500, bins=75, seed=None):
    """circuit_fn(theta) -> Wavefunction; return the KL divergence D_KL(P_circuit(F) || P_Haar(F))"""
    rng = np.random.default_rng(seed)
    fidelities = np.empty(n_samples)
    d = None
    for s in range(n_samples):
        a = np.asarray(circuit_fn(rng.uniform(0, 2*np.pi, n_params)).amplitude)
        b = np.asarray(circuit_fn(rng.uniform(0, 2*np.pi, n_params)).amplitude)
        d = len(a)
        fidelities[s] = abs(np.vdot(a, b))**2
    edges = np.linspace(0, 1, bins + 1)
    p = np.histogram(fidelities, bins=edges)[0]/n_samples
    q = (1 - edges[:-1])**(d - 1) - (1 - edges[1:])**(d - 1)          # Haar probability of each bin
    mask = p > 0
    return float(np.sum(p[mask]*np.log(p[mask]/np.maximum(q[mask], 1e-300))))

def entangling_capability(circuit_fn, n_params, n_samples=200, seed=None):
    """mean Meyer-Wallach entanglement of circuit_fn(theta) for random theta"""
    rng = np.random.default_rng(seed)
    return float(np.mean([meyer_wallach(circuit_fn(rng.uniform(0, 2*np.pi, n_params))) for s in range(n_samples)]))

def gradient_variance(circuit_fn, cost_fn, n_params, index=0, n_samples=200, seed=None):
    """mean and variance of dC/dtheta_index over random theta (parameter-shift rule, exact for rotation gates)"""
    rng = np.random.default_rng(seed)
    grads = np.empty(n_samples)
    for s in range(n_samples):
        theta = rng.uniform(0, 2*np.pi, n_params)
        e = np.zeros(n_params)
        e[index] = np.pi/2
        grads[s] = (cost_fn(circuit_fn(theta + e)) - cost_fn(circuit_fn(theta - e)))/2
    return {'mean': float(np.mean(grads)), 'variance': float(np.var(grads))}

def barren_plateau_scan(qubit_numbers, n_layers=None, cost='global', n_samples=200, seed=None):
    """gradient variance of the first parameter of the hardware-efficient RY-RZ ansatz vs number of qubits
    n_layers=None: as many layers as qubits (deep circuits); cost: 'local' <Z_0 Z_1> or 'global' <Z...Z>"""
    from Qsun.Qoptimization.Qvqe import hardware_efficient_ansatz, ansatz_num_params
    variances = []
    for n in qubit_numbers:
        L = n if n_layers is None else n_layers
        P = ansatz_num_params(n, L, 'RYRZ')
        observable = ('ZZ' + 'I'*(n - 2)) if cost == 'local' else 'Z'*n
        result = gradient_variance(lambda th: hardware_efficient_ansatz(th, n, L, 'RYRZ'),
                                   lambda wf: pauli_string_expectation(wf, observable), P, 0, n_samples, seed)
        variances.append(result['variance'])
    fit = fit_scaling(list(qubit_numbers), variances)
    return {'qubits': list(qubit_numbers), 'variance': variances, 'fit': fit,
            'decay_per_qubit': fit['exponential']['base']}
