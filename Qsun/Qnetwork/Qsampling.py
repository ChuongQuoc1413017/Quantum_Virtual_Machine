# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 08, 2026

Network sampling: choose a small sub-network that keeps the important properties of a large quantum network
(only the sub-network has to be simulated)
    classical structural samplers (as in Little Ball of Fur):
        random_node, degree_node, random_edge, random_walk (with restarts), snowball (breadth-first),
        forest_fire (burns a geometric number of neighbours)
    quantum-aware samplers:
        route_sampling     : keeps the best-fidelity routes between terminal pairs, then fills up the budget
        functional_sampling: greedy growth that maximizes any objective(original, sub-network)
        route_objective, spectral_objective : objectives for functional_sampling
    sample_network(network, method, n_nodes, mode='induced' or 'contracted') returns the QuantumNetwork
    (contracted keeps an effective link for every path that went through removed nodes)

Every sampler returns a list of nodes; seed makes it reproducible.

References: J. Leskovec and C. Faloutsos, KDD 2006 (sampling from large graphs); B. Rozemberczki, O. Kiss,
            R. Sarkar, CIKM 2020 (Little Ball of Fur); P. Hu and W. C. Lau, arXiv:1308.5865 (survey)
"""
import numpy as np

def _rng(seed):
    return np.random.default_rng(seed)

def _check_budget(network, n_nodes):
    """True when there is nothing to sample (n_nodes = 0, also on an empty network)"""
    if n_nodes < 0 or n_nodes > network.number_of_nodes():
        raise ValueError("n_nodes must be between 0 and the number of nodes of the network")
    return n_nodes == 0

def random_node(network, n_nodes, seed=None):
    """uniform random nodes"""
    if _check_budget(network, n_nodes):
        return []
    nodes = network.node_list()
    return [nodes[i] for i in _rng(seed).choice(len(nodes), n_nodes, replace=False)]

def degree_node(network, n_nodes, seed=None):
    """random nodes with probability proportional to their degree (hubs first)"""
    if _check_budget(network, n_nodes):
        return []
    nodes = network.node_list()
    d = np.array([network.degree(v) for v in nodes], dtype=float) + 1e-9
    return [nodes[i] for i in _rng(seed).choice(len(nodes), n_nodes, replace=False, p=d/d.sum())]

def random_edge(network, n_nodes, seed=None):
    """end nodes of uniformly random links until n_nodes nodes are collected"""
    if _check_budget(network, n_nodes):
        return []
    rng = _rng(seed)
    edges = network.edge_list()
    chosen = []
    for i in rng.permutation(len(edges)):
        for k in rng.permutation(2):                           # random end first when one slot is left
            v = edges[i][k]                                    # (Updated on Wednesday Dec 09, 2026)
            if v not in chosen and len(chosen) < n_nodes:
                chosen.append(v)
        if len(chosen) >= n_nodes:
            break
    rest = [v for v in network.node_list() if v not in chosen]
    for i in rng.permutation(len(rest))[:n_nodes - len(chosen)]:
        chosen.append(rest[i])
    return chosen

def random_walk(network, n_nodes, start=None, restart=0.15, seed=None, max_steps=None):
    """random walk with restarts to the start node; jumps to a new random start if it gets stuck"""
    if _check_budget(network, n_nodes):
        return []
    rng = _rng(seed)
    nodes = network.node_list()
    start = nodes[rng.integers(len(nodes))] if start is None else start
    chosen, current = [start], start
    max_steps = 100*n_nodes*max(1, network.number_of_nodes()) if max_steps is None else max_steps
    steps = last_new = 0
    while len(chosen) < n_nodes:
        steps += 1
        neighbours = network.neighbors(current)
        if rng.random() < restart or not neighbours:
            current = start
        else:
            current = neighbours[rng.integers(len(neighbours))]
        if current not in chosen:
            chosen.append(current)
            last_new = steps
        # Updated on Wednesday Dec 09, 2026: jump only when stuck (no new node for 20 n steps) and nodes are still
        # missing (the periodic jump broke connected samples and crashed when every node was already taken)
        if steps - last_new >= 20*n_nodes and len(chosen) < n_nodes:
            rest = [v for v in nodes if v not in chosen]
            start = current = rest[rng.integers(len(rest))]
            chosen.append(start)
            last_new = steps
        if steps > max_steps:
            break
    return chosen[:n_nodes]

def snowball(network, n_nodes, start=None, seed=None):
    """breadth-first search from the start node (the neighbourhood of one node)"""
    if _check_budget(network, n_nodes):
        return []
    rng = _rng(seed)
    nodes = network.node_list()
    start = nodes[rng.integers(len(nodes))] if start is None else start
    chosen, queue = [start], [start]
    while len(chosen) < n_nodes:
        if not queue:
            rest = [v for v in nodes if v not in chosen]
            queue = [rest[rng.integers(len(rest))]]
            chosen.append(queue[0])
            continue
        u = queue.pop(0)
        neighbours = network.neighbors(u)
        for i in rng.permutation(len(neighbours)):
            v = neighbours[i]
            if v not in chosen and len(chosen) < n_nodes:
                chosen.append(v)
                queue.append(v)
    return chosen[:n_nodes]

def forest_fire(network, n_nodes, p_forward=0.4, seed=None):
    """forest fire sampling: each burning node sets fire to a geometric number (mean p/(1 - p)) of its
    unburnt neighbours; restarts from a random node when the fire dies out"""
    if _check_budget(network, n_nodes):
        return []
    rng = _rng(seed)
    nodes = network.node_list()
    chosen = []
    while len(chosen) < n_nodes:
        rest = [v for v in nodes if v not in chosen]
        fire = [rest[rng.integers(len(rest))]]
        chosen.append(fire[0])
        while fire and len(chosen) < n_nodes:
            u = fire.pop(0)
            unburnt = [v for v in network.neighbors(u) if v not in chosen]
            k = min(len(unburnt), rng.geometric(1 - p_forward) - 1)
            for i in rng.permutation(len(unburnt))[:k]:
                if len(chosen) < n_nodes:
                    chosen.append(unburnt[i])
                    fire.append(unburnt[i])
    return chosen

"""
quantum-aware sampling
"""
def route_sampling(network, n_nodes, terminals, metric='fidelity', fill='snowball', seed=None):
    """keep the nodes of the best routes between every pair of terminal nodes (their end-to-end fidelity is then
    unchanged), then add nodes next to them (fill='snowball') or at random until n_nodes"""
    if _check_budget(network, n_nodes):
        return []
    rng = _rng(seed)
    chosen = list(dict.fromkeys(terminals))
    for i, u in enumerate(terminals):
        for v in terminals[i + 1:]:
            path = network.shortest_path(u, v, metric) or []
            for x in path:
                if x not in chosen:
                    chosen.append(x)
    if len(chosen) > n_nodes:
        raise ValueError(f"the routes between the terminals need {len(chosen)} nodes (budget {n_nodes})")
    frontier = list(chosen)
    while len(chosen) < n_nodes:
        candidates = sorted({v for u in frontier for v in network.neighbors(u) if v not in chosen}, key=str) if fill == 'snowball' else []
        if not candidates:
            candidates = [v for v in network.node_list() if v not in chosen]
        v = candidates[rng.integers(len(candidates))]
        chosen.append(v)
        frontier.append(v)
    return chosen

def route_objective(terminal_pairs, mode='contracted'):
    """objective(original, sub) = - mean |F_best(sub) - F_best(original)| over the terminal pairs present
    (a missing terminal or route counts as the full original fidelity lost)"""
    from Qsun.Qnetwork.Qrouting import path_fidelity
    cache = {}
    def best(net, u, v):
        path = net.shortest_path(u, v, 'fidelity') if (u in net and v in net) else None
        return path_fidelity(net, path) if path else 0.0
    def objective(original, sub):
        # Updated on Wednesday Dec 09, 2026: the cache was keyed by id(original) only, so a network changed in place
        # (or a new network reusing the id) got stale fidelities; the key now also holds what the fidelities depend on
        key = (id(original), tuple((e, d['fidelity']) for e, d in original.edges.items()),
               tuple((v, d['gate_fidelity']) for v, d in original.nodes.items()))
        if key not in cache:
            cache.clear()                                   # one network at a time: keep the cache small
            cache[key] = (original, [best(original, u, v) for u, v in terminal_pairs])
        return -float(np.mean([abs(best(sub, u, v) - f) for (u, v), f in zip(terminal_pairs, cache[key][1])]))
    objective.mode = mode
    return objective

def spectral_objective(k=None):
    """objective = - distance between the normalized Laplacian spectra (sorted, interpolated to the same length)"""
    from Qsun.Qnetwork.Qmetrics import spectral_distance
    def objective(original, sub):
        return -spectral_distance(original, sub, k)
    objective.mode = 'induced'
    return objective

def functional_sampling(network, n_nodes, objective, start=None, mode=None, candidates='neighbors', seed=None):
    """greedy quantum-aware sampling: grow the node set one node at a time, adding the candidate that maximizes
    objective(network, sub-network); candidates = 'neighbors' (connected growth) or 'all'
    start: list of nodes to start from (e.g. the terminals), default one random node"""
    if _check_budget(network, n_nodes):
        return []
    rng = _rng(seed)
    mode = getattr(objective, 'mode', 'induced') if mode is None else mode
    nodes = network.node_list()
    chosen = list(dict.fromkeys(start)) if start is not None else [nodes[rng.integers(len(nodes))]]
    if len(chosen) > max(n_nodes, 1):
        raise ValueError(f"start has {len(chosen)} nodes (budget {n_nodes})")
    while len(chosen) < n_nodes:
        if candidates == 'neighbors':
            pool = sorted({v for u in chosen for v in network.neighbors(u) if v not in chosen}, key=str)
        else:
            pool = []
        if not pool:
            pool = [v for v in nodes if v not in chosen]
        scores = [objective(network, network.subnetwork(chosen + [v], mode)) for v in pool]
        best = np.flatnonzero(np.isclose(scores, np.max(scores)))
        chosen.append(pool[best[rng.integers(len(best))]])
    return chosen[:n_nodes]

SAMPLERS = {'random_node': random_node, 'degree_node': degree_node, 'random_edge': random_edge,
            'random_walk': random_walk, 'snowball': snowball, 'forest_fire': forest_fire}

def sample_network(network, method, n_nodes, mode='induced', seed=None, **kwargs):
    """sub-network sampled with a method name of SAMPLERS, 'route' (route_sampling, needs terminals=[...]) or a
    function(network, n_nodes, seed=..., **kwargs) -> nodes; mode = 'induced' or 'contracted'"""
    if callable(method):
        nodes = method(network, n_nodes, seed=seed, **kwargs)
    elif method == 'route':
        nodes = route_sampling(network, n_nodes, seed=seed, **kwargs)
    elif method in SAMPLERS:
        nodes = SAMPLERS[method](network, n_nodes, seed=seed, **kwargs)
    else:
        raise ValueError(f"unknown sampler {method}: use one of {sorted(SAMPLERS) + ['route']}")
    return network.subnetwork(nodes, mode)
