# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 08, 2026

Network-level benchmarks: how well does a sampled sub-network preserve the original network?
    structure : degree_distribution, degree_distance (Kolmogorov-Smirnov), clustering_coefficient,
                average_path_length, algebraic_connectivity (spectral gap of the Laplacian), spectral_distance
    quantum   : best_fidelity_matrix (Qrouting), graph_state_entanglement (Qmodels), route preservation
    compare_networks(original, sampled, terminal_pairs) : one dictionary with all of them

References: J. Leskovec and C. Faloutsos, KDD 2006 (D-statistic of degree distributions);
            M. Fiedler, Czech. Math. J. 23, 298 (1973) (algebraic connectivity)
"""
import numpy as np

def degree_distribution(network):
    """P(degree = k) for k = 0..max degree"""
    d = np.array(list(network.degree().values()), dtype=int)
    if len(d) == 0:
        return np.zeros(1)
    return np.bincount(d)/len(d)

def degree_distance(network_1, network_2):
    """Kolmogorov-Smirnov distance between the degree distributions (0 = identical)"""
    p, q = degree_distribution(network_1), degree_distribution(network_2)
    k = max(len(p), len(q))
    p, q = np.pad(p, (0, k - len(p))), np.pad(q, (0, k - len(q)))
    return float(np.max(np.abs(np.cumsum(p) - np.cumsum(q))))

def clustering_coefficient(network):
    """average local clustering coefficient (fraction of closed triangles around each node)"""
    values = []
    for v in network.node_list():
        nb = network.neighbors(v)
        k = len(nb)
        if k < 2:
            values.append(0.0)
            continue
        links = sum(network.has_edge(a, b) for i, a in enumerate(nb) for b in nb[i + 1:])
        values.append(2*links/(k*(k - 1)))
    return float(np.mean(values)) if values else 0.0

def average_path_length(network):
    """mean number of hops between connected pairs of nodes (breadth-first search)"""
    total, pairs = 0, 0
    for s in network.node_list():
        dist, queue = {s: 0}, [s]
        while queue:
            u = queue.pop(0)
            for v in network.neighbors(u):
                if v not in dist:
                    dist[v] = dist[u] + 1
                    queue.append(v)
        total += sum(dist.values())
        pairs += len(dist) - 1
    return float(total/pairs) if pairs else 0.0

def normalized_laplacian_spectrum(network):
    A = network.adjacency_matrix()
    d = A.sum(axis=1)
    inv = np.where(d > 0, 1/np.sqrt(np.where(d > 0, d, 1)), 0)
    L = np.diag((d > 0).astype(float)) - inv[:, None]*A*inv[None, :]     # isolated node: eigenvalue 0 (Chung)
    return np.sort(np.linalg.eigvalsh(L)) if len(A) else np.zeros(0)

def algebraic_connectivity(network):
    """second-smallest eigenvalue of the Laplacian (0 if disconnected; larger = harder to cut)"""
    if network.number_of_nodes() < 2:
        return 0.0
    return float(np.sort(np.linalg.eigvalsh(network.laplacian()))[1])

def spectral_distance(network_1, network_2, k=None):
    """L1 distance between the normalized Laplacian spectra, both resampled on k points (quantiles)"""
    a, b = normalized_laplacian_spectrum(network_1), normalized_laplacian_spectrum(network_2)
    if len(a) == 0 or len(b) == 0:
        return float('inf')
    k = min(len(a), len(b)) if k is None else k
    grid = np.linspace(0, 1, k)
    qa = np.interp(grid, np.linspace(0, 1, len(a)), a)
    qb = np.interp(grid, np.linspace(0, 1, len(b)), b)
    return float(np.mean(np.abs(qa - qb)))

def route_preservation(original, sampled, terminal_pairs):
    """best end-to-end fidelities of the terminal pairs in both networks and their mean absolute difference
    (a pair that is missing or disconnected in the sample has fidelity 0)"""
    from Qsun.Qnetwork.Qrouting import path_fidelity
    def best(net, u, v):
        if u == v:
            return 1.0 if u in net else 0.0
        path = net.shortest_path(u, v, 'fidelity') if (u in net and v in net) else None
        return path_fidelity(net, path) if path else 0.0
    f_original = np.array([best(original, u, v) for u, v in terminal_pairs])
    f_sampled = np.array([best(sampled, u, v) for u, v in terminal_pairs])
    return {'original': f_original, 'sampled': f_sampled, 'error': float(np.mean(np.abs(f_original - f_sampled)))}

def compare_networks(original, sampled, terminal_pairs=None, seed=0):
    """structural and quantum preservation metrics of a sampled network"""
    from Qsun.Qnetwork.Qmodels import graph_state_entanglement
    out = {'nodes': (original.number_of_nodes(), sampled.number_of_nodes()),
           'links': (original.number_of_edges(), sampled.number_of_edges()),
           'connected': sampled.is_connected(),
           'degree_distance': degree_distance(original, sampled),
           'clustering': (clustering_coefficient(original), clustering_coefficient(sampled)),
           'spectral_distance': spectral_distance(original, sampled),
           'graph_state_entanglement': (graph_state_entanglement(original, seed=seed),
                                        graph_state_entanglement(sampled, seed=seed))}
    if terminal_pairs:
        out['route_fidelity_error'] = route_preservation(original, sampled, terminal_pairs)['error']
    return out
