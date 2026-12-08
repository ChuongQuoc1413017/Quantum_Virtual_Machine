# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 08, 2026

Quantum models defined on a network (the graph is the structure of the model)
    graph_state            : |G> = prod_{(u,v) in E} CZ_uv |+>^n, built with Qsun gates (H, CPhase(pi))
    graph_state_stabilizers: K_v = X_v prod_{u in N(v)} Z_u, the n stabilizers of |G> (K_v |G> = |G>)
    graph_state_entropy    : entanglement entropy of |G> across A|B = rank over GF(2) of the adjacency block
                             Gamma_AB (in bits), no state vector needed (any number of nodes)
    continuous_walk        : continuous-time quantum walk exp(-i t A)|start> on the nodes (encoded in
                             ceil(log2 N) qubits, applied with Qsun's Unitary gate)
    network_hamiltonian    : Ising / XY / Heisenberg Hamiltonian on the links, as Pauli terms for Qsun.Qoptimization

References: M. Hein, J. Eisert, H. J. Briegel, Phys. Rev. A 69, 062311 (2004) (graph states and their entanglement);
            E. Farhi and S. Gutmann, Phys. Rev. A 58, 915 (1998) (continuous-time walks); A. M. Childs,
            Phys. Rev. Lett. 102, 180501 (2009)
"""
import numpy as np

def _order(network, nodes=None):
    nodes = network.node_list() if nodes is None else list(nodes)
    return nodes, {v: i for i, v in enumerate(nodes)}

def graph_state(network, nodes=None):
    """Qsun Wavefunction of the graph state of the network (qubit i = nodes[i]); at most ~25 nodes"""
    from Qsun.Qcircuit import Qubit
    from Qsun.Qgates import H, CPhase
    nodes, index = _order(network, nodes)
    circuit = Qubit(len(nodes))
    for i in range(len(nodes)):
        H(circuit, i)
    for u, v in network.edge_list():
        if u in index and v in index:
            CPhase(circuit, index[u], index[v], np.pi)
    return circuit

def graph_state_stabilizers(network, nodes=None):
    """Pauli strings K_v = X_v Z_N(v), one per node (qubit i = nodes[i])"""
    nodes, index = _order(network, nodes)
    out = []
    for v in nodes:
        s = ['I']*len(nodes)
        s[index[v]] = 'X'
        for u in network.neighbors(v):
            if u in index:
                s[index[u]] = 'Z'
        out.append(''.join(s))
    return out

def _gf2_rank(M):
    M = (np.asarray(M) % 2).astype(np.uint8)
    rank, rows, cols = 0, M.shape[0], M.shape[1]
    for c in range(cols):
        pivot = next((r for r in range(rank, rows) if M[r, c]), None)
        if pivot is None:
            continue
        M[[rank, pivot]] = M[[pivot, rank]]
        for r in range(rows):
            if r != rank and M[r, c]:
                M[r] ^= M[rank]
        rank += 1
        if rank == rows:
            break
    return rank

def graph_state_entropy(network, subset, nodes=None):
    """entanglement entropy (bits) of the graph state across subset | rest = rank_GF(2)(Gamma[subset, rest])"""
    nodes, index = _order(network, nodes)
    A = network.adjacency_matrix(nodes)
    inside = [index[v] for v in subset if v in index]
    outside = [i for i in range(len(nodes)) if i not in set(inside)]
    if not inside or not outside:
        return 0
    return _gf2_rank(A[np.ix_(inside, outside)])

def graph_state_entanglement(network, n_cuts=50, seed=None, nodes=None):
    """mean entanglement entropy of the graph state over random balanced bipartitions, divided by its maximum
    floor(n/2) (1 = as entangled as possible across typical cuts)"""
    nodes, _ = _order(network, nodes)
    n = len(nodes)
    if n < 2:
        return 0.0
    rng = np.random.default_rng(seed)
    values = [graph_state_entropy(network, [nodes[i] for i in rng.permutation(n)[:n//2]], nodes) for _ in range(n_cuts)]
    return float(np.mean(values)/(n//2))

def continuous_walk(network, time, start, nodes=None):
    """continuous-time quantum walk |psi(t)> = exp(-i t A)|start> on the adjacency matrix A
    the N nodes are basis states of q = ceil(log2 N) qubits (A padded with zeros); the evolution is applied
    with Qsun's Unitary gate; returns (probabilities over the nodes, the Qsun Wavefunction)"""
    from Qsun.Qcircuit import Qubit
    from Qsun.Qgates import Unitary
    nodes, index = _order(network, nodes)
    N = len(nodes)
    q = max(1, int(np.ceil(np.log2(N))))
    A = np.zeros((2**q, 2**q))
    A[:N, :N] = network.adjacency_matrix(nodes)
    eigenvalues, V = np.linalg.eigh(A)
    U = (V*np.exp(-1j*time*eigenvalues)) @ V.conj().T
    circuit = Qubit(q)
    circuit.amplitude = np.eye(2**q, dtype=complex)[index[start]]
    Unitary(circuit, list(range(q)), U)
    return np.asarray(circuit.probabilities())[:N], circuit

def network_hamiltonian(network, model='ising', J=1.0, h=0.0, nodes=None):
    """Pauli-term Hamiltonian [(coefficient, 'pauli string'), ...] with one qubit per node (Qsun.Qoptimization format)
    'ising'      : J sum_links Z_u Z_v + h sum_v X_v   (J > 0: antiferromagnet = Max-Cut of the network)
    'xy'         : J sum_links (X_u X_v + Y_u Y_v)
    'heisenberg' : J sum_links (X_u X_v + Y_u Y_v + Z_u Z_v)
    J may be an edge attribute name (e.g. 'fidelity') to weight each link"""
    nodes, index = _order(network, nodes)
    n = len(nodes)
    def term(pairs):
        s = ['I']*n
        for q, p in pairs:
            s[q] = p
        return ''.join(s)
    paulis = {'ising': ['Z'], 'xy': ['X', 'Y'], 'heisenberg': ['X', 'Y', 'Z']}
    if model not in paulis:
        raise ValueError("model must be 'ising', 'xy' or 'heisenberg'")
    H = []
    for (u, v), data in network.edges.items():
        if u in index and v in index:
            coupling = data[J] if isinstance(J, str) else J
            for p in paulis[model]:
                H.append((float(coupling), term([(index[u], p), (index[v], p)])))
    if h:
        for v in nodes:
            H.append((float(h), term([(index[v], 'X')])))
    return H
