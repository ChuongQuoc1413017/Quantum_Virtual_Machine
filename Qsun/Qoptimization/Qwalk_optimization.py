# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Quantum Walk Optimization Algorithm (QWOA)
    alternate the cost phase exp(-i gamma C) with a continuous-time quantum walk exp(-i t A) on a graph
    whose vertices are the (feasible) solutions:
        - 'complete' : complete graph on the feasible set F, exp(-i t |s_F><s_F|) (Grover-like mixer)
        - 'hypercube': hypercube graph = transverse-field mixer exp(-i t sum X_i) (standard QAOA)
        - 'cycle'    : cycle graph over the solutions ordered by index (walk diagonalized by the FFT)
    with a feasible set the walk never leaves the valid solutions (constrained problems without penalties)

Reference: S. Marsh and J. B. Wang, Phys. Rev. Research 2, 023302 (2020);
           A. M. Childs, Phys. Rev. Lett. 102, 180501 (2009) (continuous-time quantum walks)
"""
import numpy as np
from Qsun.Qwave import Wavefunction
from Qsun.Qgates import RX, _amplitude
from Qsun.Qbackend import is_jax
from Qsun.Qoptimization.Qqaoa import QAOA

def ctqw_complete(wavefunction, t, feasible=None):
    """exp(-i t |s_F><s_F|) with |s_F> the uniform superposition of the feasible states (all states if None)
    Updated on Wednesday Dec 09, 2026: a state listed twice in feasible was counted twice in the mean but updated
    once, so the walk was not unitary (the probabilities no longer summed to 1); the set is now made unique"""
    amplitude = _amplitude(wavefunction)
    if is_jax(amplitude):                      # JAX arrays are immutable: store the new array
        import jax.numpy as jnp
        phase = jnp.exp(-1j*t) - 1                 # Updated on Wednesday Dec 09, 2026: t may be traced (jax.grad)
        if feasible is None:
            wavefunction.amplitude = amplitude + phase*amplitude.mean()
        else:
            feasible = np.asarray(feasible)           # JAX indexes with arrays, not lists
            wavefunction.amplitude = amplitude.at[feasible].add(phase*amplitude[feasible].mean())
    elif feasible is None:
        amplitude += (np.exp(-1j*t) - 1)*np.mean(amplitude)
    else:
        feasible = np.unique(np.asarray(feasible, dtype=np.int64))
        amplitude[feasible] += (np.exp(-1j*t) - 1)*np.mean(amplitude[feasible])

def ctqw_hypercube(wavefunction, t):
    """exp(-i t sum X_i): quantum walk on the hypercube of bitstrings"""
    for q in range(wavefunction.qubit_num):
        RX(wavefunction, q, 2*t)

def ctqw_cycle(wavefunction, t):
    """exp(-i t A_cycle), A_cycle = adjacency of the cycle 0-1-2-...-(N-1)-0, eigenvalues 2cos(2 pi k/N)"""
    amplitude = _amplitude(wavefunction)
    N = len(amplitude)
    eigenvalues = 2*np.cos(2*np.pi*np.arange(N)/N)
    if is_jax(amplitude):
        import jax.numpy as jnp
        wavefunction.amplitude = jnp.fft.ifft(jnp.exp(-1j*t*eigenvalues)*jnp.fft.fft(amplitude))
        return
    amplitude[...] = np.fft.ifft(np.exp(-1j*t*eigenvalues)*np.fft.fft(amplitude))

class QWOA(QAOA):
    def __init__(self, cost, p=1, graph='complete', feasible=None, iterations=100, lr=0.05, n_restarts=3, seed=None):
        """
        Parameters:
        -----------
        cost : vector of C(x) for all 2**n bitstrings or a diagonal Hamiltonian
        graph : 'complete', 'hypercube' or 'cycle'
        feasible : indices (or bitstrings) of the valid solutions, only with graph='complete'
        """
        if graph not in ('complete', 'hypercube', 'cycle'):
            raise ValueError("graph must be 'complete', 'hypercube' or 'cycle'")
        super().__init__(cost, p, iterations, lr, n_restarts, seed)
        self.graph = graph
        self.feasible = None
        if feasible is not None:
            if graph != 'complete':
                raise TypeError("a feasible set is only supported with graph='complete'")
            # Updated on Wednesday Dec 09, 2026: repeated feasible states are kept once (see ctqw_complete)
            self.feasible = np.unique([int(f, 2) if isinstance(f, str) else int(f) for f in feasible])
            # only feasible solutions count: optimum and worst value are taken over the feasible set
            mask = np.zeros(len(self.cost), dtype=bool)
            mask[self.feasible] = True
            self.cost = np.where(mask, self.cost, np.inf)
            self._rescale()

    def _initial_circuit(self):
        amplitude = np.zeros(2**self.qubit_num, dtype=complex)
        if self.feasible is None:
            amplitude[:] = 1
        else:
            amplitude[self.feasible] = 1
        return Wavefunction(None, amplitude/np.linalg.norm(amplitude))

    def _mix(self, circuit, t):
        if self.graph == 'complete':
            ctqw_complete(circuit, t, self.feasible)
        elif self.graph == 'hypercube':
            ctqw_hypercube(circuit, t)
        elif self.graph == 'cycle':
            ctqw_cycle(circuit, t)
        else:
            raise TypeError("graph must be 'complete', 'hypercube' or 'cycle'")
