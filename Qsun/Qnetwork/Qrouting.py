# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 08, 2026

Routing and quantum repeaters: distributing entanglement between two distant nodes
    path_fidelity    : end-to-end fidelity of a path after swapping at every inner node (Werner model):
                       w = prod_links w_link * prod_inner_nodes gate_fidelity  (* memory decay)
    route            : best path for a metric ('fidelity', 'hops', 'length', 'time') and its figures of merit
    routing_table    : best route between every pair of nodes
    RepeaterChain    : a chain of links (from a path of the network or built by hand)
        .simulate    : Monte Carlo of the generation times: every link retries every slot until it succeeds,
                       waiting pairs decohere in memory, pairs older than a cutoff are discarded, swapping is
                       done when all links are ready; returns the distribution of time and fidelity
        .expected_time / .ideal_fidelity : closed-form values without decoherence
        .nested_purification : link-level purification rounds before swapping (fidelity and pair cost)

References: H.-J. Briegel, W. Dur, J. I. Cirac, P. Zoller, Phys. Rev. Lett. 81, 5932 (1998);
            N. Sangouard et al., Rev. Mod. Phys. 83, 33 (2011); S. Santra et al., New J. Phys. 21, 073002 (2019)
            (cutoffs); M. Caleffi, IEEE Access 5, 22299 (2017) (routing)
"""
import numpy as np
from Qsun.Qnetwork.Qstates import werner_parameter, werner_fidelity
from Qsun.Qnetwork.Qprotocols import purification_rounds

def path_fidelity(network, path, waiting_time=0.0):
    """Bell fidelity of the end-to-end pair obtained by swapping along path
    waiting_time: every link pair also decays for this time in the memories of its two end nodes"""
    if len(path) < 2:
        raise ValueError("a path needs at least two nodes")
    w = 1.0
    for a, b in zip(path[:-1], path[1:]):
        w *= werner_parameter(network.edge(a, b)['fidelity'])
        if waiting_time > 0:
            w *= np.exp(-waiting_time/network.nodes[a]['coherence_time'] - waiting_time/network.nodes[b]['coherence_time'])
    for v in path[1:-1]:
        w *= network.nodes[v]['gate_fidelity']
    return werner_fidelity(w)

def route(network, source, target, metric='fidelity'):
    """best route and its figures of merit: fidelity (ideal swapping, no waiting), hops, length (km),
    success probability of one round (all links at once), expected generation time (s)"""
    if source == target:                                   # nothing to distribute (as in transmit_logical)
        return {'path': [source], 'fidelity': 1.0, 'hops': 0, 'length': 0.0, 'expected_time': 0.0}
    path = network.shortest_path(source, target, metric)
    if path is None:
        return None
    chain = RepeaterChain.from_path(network, path)
    return {'path': path, 'fidelity': path_fidelity(network, path), 'hops': len(path) - 1,
            'length': float(sum(network.edge(a, b)['length'] for a, b in zip(path[:-1], path[1:]))),
            'expected_time': chain.expected_time()}

def routing_table(network, metric='fidelity', nodes=None):
    """{(u, v): route(u, v)} for every pair of the given nodes (default: all)"""
    nodes = network.node_list() if nodes is None else list(nodes)
    return {(u, v): route(network, u, v, metric) for i, u in enumerate(nodes) for v in nodes[i + 1:]}

def best_fidelity_matrix(network, nodes=None):
    """matrix of the best end-to-end fidelities between nodes (0 where there is no path)"""
    nodes = network.node_list() if nodes is None else list(nodes)
    M = np.eye(len(nodes))
    for i, u in enumerate(nodes):
        for j in range(i + 1, len(nodes)):
            path = network.shortest_path(u, nodes[j], 'fidelity')
            M[i, j] = M[j, i] = path_fidelity(network, path) if path is not None else 0.0
    return M

class RepeaterChain:
    def __init__(self, link_fidelity, success_probability, attempt_time, coherence_time=np.inf, gate_fidelity=1.0,
                 n_links=None):
        """
        n_links             : number of links (needed only when every other argument is a single number)
        link_fidelity       : Bell fidelity of each elementary link (list, or one number for all)
        success_probability : probability that one attempt on each link succeeds
        attempt_time        : duration of one attempt of each link (s)
        coherence_time      : memory depolarizing time of the nodes (list of n_links + 1, or one number)
        gate_fidelity       : Werner factor of the swap at each inner node (list of n_links - 1, or one number)
        """
        sizes = [len(x) for x in (link_fidelity, success_probability, attempt_time) if np.ndim(x)]
        n = int(n_links) if n_links is not None else (sizes[0] if sizes else 1)
        as_array = lambda x, k: np.full(k, float(x)) if np.ndim(x) == 0 else np.asarray(x, dtype=float)
        self.n_links = n
        self.w = werner_parameter(as_array(link_fidelity, n))
        self.p = as_array(success_probability, n)
        self.tau = as_array(attempt_time, n)
        self.T = as_array(coherence_time, n + 1)
        self.g = as_array(gate_fidelity, max(n - 1, 0))
        if len(self.w) != n or len(self.p) != n or len(self.tau) != n or len(self.T) != n + 1 or len(self.g) != max(n - 1, 0):
            raise ValueError("inconsistent number of links")
        if np.any(self.p <= 0) or np.any(self.p > 1):
            raise ValueError("success probabilities must be in (0, 1]")

    @classmethod
    def from_path(cls, network, path):
        links = list(zip(path[:-1], path[1:]))
        return cls([network.edge(a, b)['fidelity'] for a, b in links],
                   [network.success_probability(a, b) for a, b in links],
                   [network.edge(a, b)['attempt_time'] for a, b in links],
                   [network.nodes[v]['coherence_time'] for v in path],
                   [network.nodes[v]['gate_fidelity'] for v in path[1:-1]])

    @classmethod
    def uniform(cls, total_length, n_links, link_fidelity=0.99, attenuation=0.2, p_detect=0.8,
                coherence_time=np.inf, gate_fidelity=1.0, speed=2.0e5):
        """chain covering total_length km with n_links equal links (fibre loss attenuation dB/km)"""
        L0 = total_length/n_links
        p = p_detect*10**(-attenuation*L0/10)
        return cls(link_fidelity, p, 2*L0/speed, coherence_time, gate_fidelity, n_links=n_links)

    def __repr__(self):
        return f"RepeaterChain({self.n_links} links, p = {np.round(self.p, 4).tolist()}, F = {np.round(werner_fidelity(self.w), 4).tolist()})"

    def ideal_fidelity(self):
        """end-to-end fidelity if no time is spent waiting in memories"""
        return float(werner_fidelity(np.prod(self.w)*np.prod(self.g)))

    def expected_time(self, max_slots=10**8):
        """expected time until every link holds a pair (links retry independently, no cutoff)
        E[max_i tau_i K_i] with K_i geometric; computed on the common grid of slot durations, summed until the terms
        vanish (Monte Carlo when the attempt times differ or the sum needs more than max_slots slots)
        Updated on Wednesday Dec 09, 2026: the sum stopped silently after 10^6 slots (600 km, 2 links: 2634 s
        instead of 5625 s)"""
        if np.allclose(self.tau, self.tau[0]):
            # E[max K] = sum_{k >= 0} (1 - prod_i (1 - (1 - p_i)^k))
            q = 1 - self.p
            total, step = 0.0, min(max(4096, int(1/self.p.min())), 2**20)
            for start in range(0, max_slots, step):
                kk = np.arange(start, start + step)
                terms = 1 - np.prod(1 - q[:, None]**kk[None, :], axis=0)
                total += terms.sum()
                if terms[-1] < 1e-14:
                    return float(self.tau[0]*total)
        return float(np.mean(self.simulate(20000, seed=0)['time']))        # unequal tau, or not converged

    def simulate(self, n_runs=10000, cutoff=None, seed=None):
        """Monte Carlo of the chain (time in s, fidelity of the end-to-end pair)
        every link i succeeds after tau_i * Geometric(p_i); a pair created at time t_i waits until all links are
        ready (time t_end) and decays as exp(-(t_end - t_i)(1/T_left + 1/T_right)); with a cutoff, pairs older
        than cutoff are discarded and regenerated. Then all swaps are done at once."""
        rng = np.random.default_rng(seed)
        n = self.n_links
        times = self.tau[None, :]*rng.geometric(self.p[None, :], size=(n_runs, n))
        if cutoff is not None:
            for r in range(n_runs):
                t = times[r]
                while True:
                    end = t.max()
                    old = end - t > cutoff
                    if not np.any(old):
                        break
                    t[old] = t[old] + cutoff + self.tau[old]*rng.geometric(self.p[old])
        end = times.max(axis=1)
        decay = 1/self.T[:-1] + 1/self.T[1:]                       # memories at both ends of each link
        w = np.prod(self.w)*np.prod(self.g)*np.exp(-((end[:, None] - times)*decay[None, :]).sum(axis=1))
        fidelity = werner_fidelity(w)
        return {'time': end, 'fidelity': fidelity, 'mean_time': float(end.mean()), 'mean_fidelity': float(fidelity.mean()),
                'rate': float(1/end.mean())}

    def nested_purification(self, rounds):
        """every elementary link is purified with `rounds` DEJMPS rounds before the swaps
        returns dict: fidelity (end-to-end, no memory decay), pairs_per_link (expected raw pairs per purified link)"""
        F_links, costs = [], []
        for w in self.w:
            F, cost = purification_rounds(werner_fidelity(w), rounds)
            F_links.append(F[-1])
            costs.append(cost[-1])
        w_end = np.prod(werner_parameter(np.array(F_links)))*np.prod(self.g)
        return {'fidelity': float(werner_fidelity(w_end)), 'pairs_per_link': np.array(costs),
                'link_fidelity': np.array(F_links)}

def distribute_entanglement(network, source, target, n_runs=5000, metric='fidelity', cutoff=None, seed=None):
    """route source -> target, then simulate the repeater chain along the route"""
    path = network.shortest_path(source, target, metric)
    if path is None:
        raise ValueError(f"no path between {source} and {target}")
    out = RepeaterChain.from_path(network, path).simulate(n_runs, cutoff, seed)
    out['path'] = path
    return out
