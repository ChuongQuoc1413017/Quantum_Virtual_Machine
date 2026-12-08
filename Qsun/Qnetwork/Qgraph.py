# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 08, 2026

QuantumNetwork: a graph G = (V, E) whose nodes are quantum processors / memories and whose edges are
quantum links (heralded entanglement generation between neighbouring nodes)

    node attributes : n_qubits (memory size), coherence_time (s, memory depolarizing time T: w -> w exp(-t/T)),
                      gate_fidelity (Werner factor of a Bell-state measurement / local gates, used in swapping),
                      measurement_fidelity, pos (x, y) in km
    edge attributes : fidelity (Bell fidelity F of the generated pair, Werner state), length (km),
                      attenuation (dB/km, 0.2 for telecom fibre), p_detect (detector and coupling efficiency),
                      success_probability p = p_detect 10^(-attenuation*length/10)  (one attempt),
                      attempt_time (s, default 2*length/c: photon travel + heralding signal back), capacity

    The quantum channel of an edge is the depolarizing channel with p = 1 - w (w the Werner parameter of the
    edge): sending half of a perfect Bell pair through it gives the edge's Werner state.

    No dependency besides NumPy: to_networkx / from_networkx convert to and from NetworkX graphs when it is
    installed (NetworkX provides many more graph algorithms and layouts).

References: S. Wehner, D. Elkouss, R. Hanson, Science 362, eaam9288 (2018);
            W. Kozlowski et al., RFC 9340, Architectural Principles for a Quantum Internet (2023)
"""
import heapq
import numpy as np
from Qsun.Qnetwork.Qstates import werner_state, werner_parameter, werner_fidelity

SPEED_OF_LIGHT_FIBRE = 2.0e5                     # km/s (light in optical fibre)

class QuantumNetwork:
    def __init__(self, name='quantum network'):
        self.name = name
        self.nodes = {}                          # node -> dict of attributes
        self.edges = {}                          # (u, v) with u < v (as str) -> dict of attributes
        self._adj = {}                           # node -> set of neighbours

    """
    construction
    """
    def add_node(self, node, n_qubits=2, coherence_time=np.inf, gate_fidelity=1.0, measurement_fidelity=1.0,
                 pos=None, **attributes):
        """add (or update) a node; returns the network so that calls can be chained"""
        data = self.nodes.setdefault(node, {})
        data.update({'n_qubits': int(n_qubits), 'coherence_time': float(coherence_time),
                     'gate_fidelity': float(gate_fidelity), 'measurement_fidelity': float(measurement_fidelity)})
        if pos is not None:
            data['pos'] = tuple(pos)
        data.update(attributes)
        self._adj.setdefault(node, set())
        return self

    def add_edge(self, u, v, fidelity=1.0, length=0.0, attenuation=0.2, p_detect=1.0, attempt_time=None,
                 capacity=1, **attributes):
        """add (or update) the quantum link u - v (missing nodes are created with default attributes)"""
        if u == v:
            raise ValueError("a quantum link needs two different nodes")
        if not 0 <= fidelity <= 1:
            raise ValueError("the link fidelity must be in [0, 1]")
        for node in (u, v):
            if node not in self.nodes:
                self.add_node(node)
        if attempt_time is None:
            attempt_time = max(2*float(length)/SPEED_OF_LIGHT_FIBRE, 1e-6)
        data = self.edges.setdefault(self._key(u, v), {})
        data.update({'fidelity': float(fidelity), 'length': float(length), 'attenuation': float(attenuation),
                     'p_detect': float(p_detect), 'attempt_time': float(attempt_time), 'capacity': int(capacity)})
        data.update(attributes)
        self._adj[u].add(v)
        self._adj[v].add(u)
        return self

    def remove_node(self, node):
        for v in list(self._adj[node]):
            self.remove_edge(node, v)
        del self._adj[node]
        del self.nodes[node]
        return self

    def remove_edge(self, u, v):
        del self.edges[self._key(u, v)]
        self._adj[u].discard(v)
        self._adj[v].discard(u)
        return self

    @staticmethod
    def _key(u, v):
        return (u, v) if str(u) <= str(v) else (v, u)

    """
    queries
    """
    def has_edge(self, u, v):
        return self._key(u, v) in self.edges

    def edge(self, u, v):
        """attributes of the link u - v"""
        if not self.has_edge(u, v):
            raise KeyError(f"no quantum link between {u} and {v}")
        return self.edges[self._key(u, v)]

    def neighbors(self, node):
        return sorted(self._adj[node], key=str)

    def degree(self, node=None):
        if node is None:
            return {v: len(self._adj[v]) for v in self.nodes}
        return len(self._adj[node])

    def node_list(self):
        return list(self.nodes)

    def edge_list(self):
        return list(self.edges)

    def number_of_nodes(self):
        return len(self.nodes)

    def number_of_edges(self):
        return len(self.edges)

    def __len__(self):
        return len(self.nodes)

    def __contains__(self, node):
        return node in self.nodes

    def __repr__(self):
        return f"QuantumNetwork('{self.name}', {self.number_of_nodes()} nodes, {self.number_of_edges()} links)"

    def success_probability(self, u, v):
        """probability that one attempt of entanglement generation on the link succeeds"""
        e = self.edge(u, v)
        return e['p_detect']*10**(-e['attenuation']*e['length']/10)

    def werner(self, u, v):
        """Werner parameter w of the pair generated on the link"""
        return werner_parameter(self.edge(u, v)['fidelity'])

    def pair_state(self, u, v):
        """4x4 density matrix (Werner state) of the pair generated on the link"""
        return werner_state(self.edge(u, v)['fidelity'])

    def channel(self, u, v):
        """the link as a quantum channel acting on a qubit sent from u to v (Qsun.Qnoise depolarizing channel)"""
        from Qsun.Qnoise import depolarizing
        return depolarizing(min(1 - self.werner(u, v), 4/3))

    def adjacency_matrix(self, nodes=None, weight=None):
        """adjacency matrix in the order of nodes (default: insertion order); weight = None (0/1) or an edge attribute"""
        nodes = self.node_list() if nodes is None else list(nodes)
        index = {v: i for i, v in enumerate(nodes)}
        A = np.zeros((len(nodes), len(nodes)))
        for (u, v), data in self.edges.items():
            if u in index and v in index:
                A[index[u], index[v]] = A[index[v], index[u]] = 1.0 if weight is None else data[weight]
        return A

    def laplacian(self, nodes=None):
        A = self.adjacency_matrix(nodes)
        return np.diag(A.sum(axis=1)) - A

    def connected_components(self):
        seen, components = set(), []
        for start in self.nodes:
            if start in seen:
                continue
            stack, component = [start], []
            seen.add(start)
            while stack:
                u = stack.pop()
                component.append(u)
                for v in self._adj[u]:
                    if v not in seen:
                        seen.add(v)
                        stack.append(v)
            components.append(component)
        return components

    def is_connected(self):
        return len(self.nodes) > 0 and len(self.connected_components()) == 1

    def edge_cost(self, u, v, metric='hops'):
        """additive cost of a link for shortest-path routing
            'hops'     : 1 per link
            'length'   : km
            'fidelity' : -log w (the Werner parameters multiply along a swapped path, so the cheapest path has
                         the highest end-to-end fidelity; the gate_fidelity of the intermediate nodes is included)
            'time'     : expected generation time attempt_time/p"""
        e = self.edge(u, v)
        if metric == 'hops':
            return 1.0
        if metric == 'length':
            return e['length']
        if metric == 'fidelity':
            w = werner_parameter(e['fidelity'])
            return np.inf if w <= 0 else -np.log(w)
        if metric == 'time':
            p = self.success_probability(u, v)
            return np.inf if p <= 0 else e['attempt_time']/p
        raise ValueError("metric must be 'hops', 'length', 'fidelity' or 'time'")

    def shortest_path(self, source, target, metric='hops'):
        """Dijkstra's algorithm with the additive cost edge_cost(metric); returns the list of nodes (None if none)"""
        for node in (source, target):
            if node not in self.nodes:
                raise KeyError(f"unknown node {node}")
        dist, previous, counter = {source: 0.0}, {}, 0
        heap = [(0.0, counter, source)]
        done = set()
        while heap:
            d, _, u = heapq.heappop(heap)
            if u in done:
                continue
            done.add(u)
            if u == target:
                break
            for v in sorted(self._adj[u], key=str):           # fixed order: ties give the same route in every run
                cost = self.edge_cost(u, v, metric)
                if metric == 'fidelity' and v != target:
                    g = self.nodes[v]['gate_fidelity']
                    cost = cost - np.log(g) if g > 0 else np.inf
                nd = d + cost
                if nd < dist.get(v, np.inf):
                    dist[v] = nd
                    previous[v] = u
                    counter += 1
                    heapq.heappush(heap, (nd, counter, v))
        if target not in done or not np.isfinite(dist[target]):
            return None
        path = [target]
        while path[-1] != source:
            path.append(previous[path[-1]])
        return path[::-1]

    def all_simple_paths(self, source, target, cutoff=None):
        """every path without repeated nodes from source to target (at most cutoff links)"""
        cutoff = len(self.nodes) - 1 if cutoff is None else cutoff
        paths, stack = [], [(source, [source])]
        while stack:
            u, path = stack.pop()
            if u == target:
                paths.append(path)
                continue
            if len(path) - 1 >= cutoff:
                continue
            for v in self.neighbors(u):
                if v not in path:
                    stack.append((v, path + [v]))
        return sorted(paths, key=len)

    """
    sub-networks, copies, conversions
    """
    def copy(self):
        net = QuantumNetwork(self.name)
        for v, data in self.nodes.items():
            net.nodes[v] = dict(data)
            net._adj[v] = set(self._adj[v])
        net.edges = {k: dict(d) for k, d in self.edges.items()}
        return net

    def subnetwork(self, nodes, mode='induced'):
        """network on the given nodes
            mode = 'induced'    : only the links between kept nodes (paths through removed nodes are lost)
            mode = 'contracted' : also an effective link u - v when the best (highest-fidelity) route between the kept
                                  nodes u, v only goes through removed nodes; it carries the product of the Werner
                                  parameters (and gate fidelities of the removed nodes), the sum of the lengths and
                                  the product of the success probabilities. The best-route fidelity between any two
                                  kept nodes is then the same as in the original network (a direct physical link is
                                  replaced by the effective one when the hidden route is better)."""
        nodes = [v for v in self.nodes if v in set(nodes)]
        keep = set(nodes)
        net = QuantumNetwork(self.name + ' (sampled)')
        for v in nodes:
            net.nodes[v] = dict(self.nodes[v])
            net._adj[v] = set()
        for (u, v), data in self.edges.items():
            if u in keep and v in keep:
                net.edges[(u, v)] = dict(data)
                net._adj[u].add(v)
                net._adj[v].add(u)
        if mode == 'induced':
            return net
        if mode != 'contracted':
            raise ValueError("mode must be 'induced' or 'contracted'")
        for i, u in enumerate(nodes):
            for v in nodes[i + 1:]:
                # Updated on Wednesday Dec 09, 2026: a direct link u - v no longer hides a better route through
                # removed nodes (the best-route fidelity was then lower than in the original network)
                path = self.shortest_path(u, v, 'fidelity')
                if path is None or len(path) < 3 or any(x in keep for x in path[1:-1]):
                    continue                                  # the best route is not hidden in removed nodes
                w = np.prod([werner_parameter(self.edge(a, b)['fidelity']) for a, b in zip(path[:-1], path[1:])])
                w *= np.prod([self.nodes[x]['gate_fidelity'] for x in path[1:-1]])
                p = np.prod([self.success_probability(a, b) for a, b in zip(path[:-1], path[1:])])
                length = sum(self.edge(a, b)['length'] for a, b in zip(path[:-1], path[1:]))
                net.add_edge(u, v, fidelity=werner_fidelity(max(w, -1/3)), length=length, p_detect=p, attenuation=0.0,
                             effective=True, hidden_path=path)
        return net

    def to_networkx(self):
        """NetworkX Graph with the same node and edge attributes (needs networkx)"""
        import networkx as nx
        G = nx.Graph(name=self.name)
        for v, data in self.nodes.items():
            G.add_node(v, **data)
        for (u, v), data in self.edges.items():
            G.add_edge(u, v, **data)
        return G

    @classmethod
    def from_networkx(cls, G, fidelity=1.0, length=0.0, **defaults):
        """QuantumNetwork from a NetworkX graph; edge attributes of G (fidelity, length, ...) are kept,
        missing ones take the given defaults"""
        net = cls(G.graph.get('name', 'quantum network') or 'quantum network')
        node_keys = ('n_qubits', 'coherence_time', 'gate_fidelity', 'measurement_fidelity', 'pos')
        for v, data in G.nodes(data=True):
            net.add_node(v, **{k: data[k] for k in node_keys if k in data})
        for u, v, data in G.edges(data=True):
            attributes = {'fidelity': fidelity, 'length': length, **defaults}
            attributes.update({k: val for k, val in data.items()})
            net.add_edge(u, v, **attributes)
        return net

    def positions(self):
        """node positions: the 'pos' attribute, or a circle"""
        nodes = self.node_list()
        if all('pos' in self.nodes[v] for v in nodes):
            return {v: np.array(self.nodes[v]['pos'], dtype=float) for v in nodes}
        angles = 2*np.pi*np.arange(len(nodes))/max(len(nodes), 1)
        return {v: np.array([np.cos(a), np.sin(a)]) for v, a in zip(nodes, angles)}

    def draw(self, ax=None, highlight=(), path=None, labels=True, edge_labels=None, node_size=320, title=None):
        """matplotlib drawing; links are coloured by fidelity, highlight = nodes to mark, path = route to mark
        edge_labels = None or an edge attribute name ('fidelity', 'length')"""
        import matplotlib.pyplot as plt
        if ax is None:
            fig, ax = plt.subplots(figsize=(5, 4))
        pos = self.positions()
        cmap = plt.get_cmap('viridis')
        path_edges = set()
        if path is not None:
            path_edges = {self._key(a, b) for a, b in zip(path[:-1], path[1:])}
        for (u, v), data in self.edges.items():
            on_path = (u, v) in path_edges
            color = '#D1495B' if on_path else cmap(np.clip((data['fidelity'] - 0.5)*2, 0, 1))
            ax.plot(*np.array([pos[u], pos[v]]).T, color=color, lw=3.2 if on_path else 1.6,
                    ls='--' if data.get('effective') else '-', zorder=1)
            if edge_labels:
                m = (pos[u] + pos[v])/2
                ax.text(m[0], m[1], f"{data[edge_labels]:.3g}", fontsize=7, ha='center', va='center',
                        bbox=dict(fc='white', ec='none', alpha=0.7, pad=0.5), zorder=2)
        highlight = set(highlight)
        for v, p in pos.items():
            ax.scatter(*p, s=node_size, c='#F4A259' if v in highlight else '#3B5B92', edgecolors='white', zorder=3)
            if labels:
                ax.text(*p, str(v), color='white', fontsize=7, ha='center', va='center', weight='bold', zorder=4)
        ax.set_aspect('equal')
        ax.axis('off')
        if title:
            ax.set_title(title, fontsize=10)
        return ax

"""
topologies
"""
def chain_network(n_nodes, fidelity=0.98, length=10.0, **kwargs):
    """repeater chain 0 - 1 - ... - (n-1); node attributes (coherence_time, gate_fidelity, ...) and edge
    attributes (attenuation, p_detect, ...) can be passed as keyword arguments"""
    node_kw, edge_kw = _split_kwargs(kwargs)
    net = QuantumNetwork(f'chain of {n_nodes} nodes')
    for i in range(n_nodes):
        net.add_node(i, pos=(i*length if length else i, 0.0), **node_kw)
    for i in range(n_nodes - 1):
        net.add_edge(i, i + 1, fidelity=fidelity, length=length, **edge_kw)
    return net

def ring_network(n_nodes, fidelity=0.98, length=10.0, **kwargs):
    node_kw, edge_kw = _split_kwargs(kwargs)
    net = QuantumNetwork(f'ring of {n_nodes} nodes')
    radius = n_nodes*length/(2*np.pi) if length else 1.0
    for i in range(n_nodes):
        a = 2*np.pi*i/n_nodes
        net.add_node(i, pos=(radius*np.cos(a), radius*np.sin(a)), **node_kw)
    for i in range(n_nodes):
        net.add_edge(i, (i + 1) % n_nodes, fidelity=fidelity, length=length, **edge_kw)
    return net

def star_network(n_leaves, fidelity=0.98, length=10.0, **kwargs):
    """hub 0 connected to the leaves 1..n_leaves"""
    node_kw, edge_kw = _split_kwargs(kwargs)
    net = QuantumNetwork(f'star with {n_leaves} leaves')
    net.add_node(0, pos=(0.0, 0.0), **node_kw)
    r = length if length else 1.0
    for i in range(1, n_leaves + 1):
        a = 2*np.pi*(i - 1)/n_leaves
        net.add_node(i, pos=(r*np.cos(a), r*np.sin(a)), **node_kw)
        net.add_edge(0, i, fidelity=fidelity, length=length, **edge_kw)
    return net

def grid_network(rows, cols, fidelity=0.98, length=10.0, **kwargs):
    """rows x cols square lattice, node (i, j) is labelled i*cols + j"""
    node_kw, edge_kw = _split_kwargs(kwargs)
    net = QuantumNetwork(f'{rows}x{cols} grid')
    d = length if length else 1.0
    for i in range(rows):
        for j in range(cols):
            net.add_node(i*cols + j, pos=(j*d, -i*d), **node_kw)
    for i in range(rows):
        for j in range(cols):
            if j + 1 < cols:
                net.add_edge(i*cols + j, i*cols + j + 1, fidelity=fidelity, length=length, **edge_kw)
            if i + 1 < rows:
                net.add_edge(i*cols + j, (i + 1)*cols + j, fidelity=fidelity, length=length, **edge_kw)
    return net

def random_network(n_nodes, p_edge=0.3, fidelity=(0.9, 0.99), length=(5.0, 30.0), seed=None, connected=True, **kwargs):
    """Erdos-Renyi network G(n, p) with link fidelities and lengths drawn uniformly from the given ranges
    (connected=True adds links between components until the network is connected)"""
    rng = np.random.default_rng(seed)
    node_kw, edge_kw = _split_kwargs(kwargs)
    net = QuantumNetwork(f'random G({n_nodes}, {p_edge})')
    draw = lambda r: float(rng.uniform(*r)) if isinstance(r, (tuple, list)) else float(r)
    for i in range(n_nodes):
        net.add_node(i, **node_kw)
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if rng.random() < p_edge:
                net.add_edge(i, j, fidelity=draw(fidelity), length=draw(length), **edge_kw)
    if connected:
        components = net.connected_components()
        for a, b in zip(components[:-1], components[1:]):
            net.add_edge(int(rng.choice(a)), int(rng.choice(b)), fidelity=draw(fidelity), length=draw(length), **edge_kw)
    return net

def waxman_network(n_nodes, alpha=0.4, beta=0.6, size=100.0, fidelity_per_km=0.002, seed=None, connected=True, **kwargs):
    """Waxman random geometric network (nodes in a size x size km square): link u - v with probability
    beta exp(-d(u, v)/(alpha L)), L the largest distance; the link fidelity decreases with its length:
    F = 1 - fidelity_per_km * length (at least 0.5)"""
    rng = np.random.default_rng(seed)
    node_kw, edge_kw = _split_kwargs(kwargs)
    pos = rng.uniform(0, size, (n_nodes, 2))
    net = QuantumNetwork(f'Waxman network of {n_nodes} nodes')
    for i in range(n_nodes):
        net.add_node(i, pos=tuple(pos[i]), **node_kw)
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    L = d.max() if n_nodes > 1 else 1.0
    link = lambda i, j: net.add_edge(i, j, fidelity=max(0.5, 1 - fidelity_per_km*d[i, j]), length=float(d[i, j]), **edge_kw)
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if rng.random() < beta*np.exp(-d[i, j]/(alpha*L)):
                link(i, j)
    if connected:
        components = net.connected_components()
        while len(components) > 1:
            a, b = components[0], [v for c in components[1:] for v in c]
            i, j = min(((i, j) for i in a for j in b), key=lambda e: d[e])          # closest pair of nodes
            link(i, j)
            components = net.connected_components()
    return net

_NODE_KEYS = ('n_qubits', 'coherence_time', 'gate_fidelity', 'measurement_fidelity')

def _split_kwargs(kwargs):
    node_kw = {k: v for k, v in kwargs.items() if k in _NODE_KEYS}
    edge_kw = {k: v for k, v in kwargs.items() if k not in _NODE_KEYS}
    return node_kw, edge_kw
