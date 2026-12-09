# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 10, 2026

Partial-access tomography of network graph states: what observers who hold only some nodes R of the graph state |G>
of a QuantumNetwork (one qubit per node) can learn about the network, from exact reduced states or finite copies
    The reduced state is rho_R = 2^-|R| sum_{x in K} (-1)^{|E(G[x])|} X^x Z^{Gamma x},  K = ker Gamma_{B,R} (B = the
    other nodes): it is fixed by the stabilizer elements K_x that live inside R (the region view)

    region view  : region_stabilizers (signed Pauli strings of the elements inside R), same_region_view,
                   fiber_size (how many labelled graphs give the same rho_R), hidden_links (links inside R that
                   rho_R cannot see)
    k-views      : every k-node region measured separately; k_view_twin (a different network with the same k-view,
                   exact GF(2) search), identification_bound (proved: k_view_twin finds no twin for
                   k >= identification_bound(network) <= floor(2n/3)), two_hub_network (the networks that need
                   floor(2n/3)-node regions)
    finite copies: sample_region (copies measured in random X / Y / Z bases on R, exact stabilizer sampler; with
                   noise=True every link adds Z_u, Z_v or Z_u Z_v with probability (1 - w_e)/4, w_e its Werner
                   parameter), noisy_expectation (<K_x> = sign * prod of w_e over the links with an end in x),
                   string_mean, region_means, learn_region (accept strings with enough matching copies and
                   |mean product| >= threshold), copies_needed (uniform bases, O(3^r (r + log 1/delta))),
                   identification_copies (graph-aware bases, O(Delta w^-2Delta (Delta log n + log 1/delta)) per
                   observer), identify_network (the whole protocol)
    links        : link_design_matrix / link_identifiable (-ln|<K_x>| = sum of -ln w_e over the links touching x:
                   all w_e follow iff the matrix has full rank), estimate_link / estimate_links
                   (w_uv = |<K_u>| |<K_v>| / |<K_u K_v>| from the region N[u] u N[v])

References: M. Hein, J. Eisert, H. J. Briegel, Phys. Rev. A 69, 062311 (2004);
            L. Vandre et al., Phys. Rev. A 111, 052449 (2025) (marginals of graph states);
            H.-Y. Huang, R. Kueng, J. Preskill, Nat. Phys. 16, 1050 (2020) (random Pauli measurements);
            C. Ouyang, M. Tomamichel, ISIT 2022 (learning graph states with single-qubit measurements);
            A. K. Raghunadhan et al., arXiv:2603.05777 (quantum network tomography, rank conditions)
"""
import itertools
import math
import numpy as np
from Qsun.Qnetwork.Qgraph import QuantumNetwork

_LETTER = {(0, 0): 'I', (1, 0): 'X', (0, 1): 'Z', (1, 1): 'Y'}

"""
graphs as bitmasks (bit u of nb[v] = 1 when nodes v and u are linked)
"""
def _popcount(x):
    return bin(x).count('1')

def _bitmasks(network, nodes=None):
    nodes = network.node_list() if nodes is None else list(nodes)
    index = {v: i for i, v in enumerate(nodes)}
    nb = [0]*len(nodes)
    for u, v in network.edge_list():
        if u in index and v in index:
            nb[index[u]] |= 1 << index[v]
            nb[index[v]] |= 1 << index[u]
    return nb, nodes, index

def _network(nb, nodes, like=None, name='twin'):
    net = QuantumNetwork(name)
    for v in nodes:
        net.add_node(v, **(like.nodes[v] if like is not None and v in like.nodes else {}))
    for u in range(len(nb)):
        for v in range(u + 1, len(nb)):
            if nb[u] >> v & 1:
                data = like.edge(nodes[u], nodes[v]) if like is not None and like.has_edge(nodes[u], nodes[v]) else {}
                net.add_edge(nodes[u], nodes[v], **{k: d for k, d in data.items() if k in ('fidelity', 'length')})
    return net

def _region_indices(region, index):
    missing = [v for v in region if v not in index]
    if missing:
        raise ValueError(f"nodes not in the network: {missing}")
    if len(set(region)) != len(region):
        raise ValueError("a region lists each node once")
    return [index[v] for v in region]

"""
GF(2) linear algebra on bit vectors (integers)
"""
def _rref(vectors):
    basis = []
    for v in vectors:
        for p, b in basis:
            if v >> p & 1:
                v ^= b
        if v:
            p = v.bit_length() - 1
            basis = [(q, b ^ v if b >> p & 1 else b) for q, b in basis]
            basis.append((p, v))
    return tuple(b for p, b in sorted(basis, reverse=True))

def _kernel(rows, n_bits):
    pivots = {b.bit_length() - 1: b for b in _rref(rows)}
    out = []
    for f in range(n_bits):
        if f not in pivots:
            out.append((1 << f) | sum(1 << p for p, b in pivots.items() if b >> f & 1))
    return _rref(out)

def _compress(x, R):
    return sum(1 << i for i, v in enumerate(R) if x >> v & 1)

def _expand(y, R):
    return sum(1 << v for i, v in enumerate(R) if y >> i & 1)

def _region_kernel(nb, R):
    mask = _expand((1 << len(R)) - 1, R)
    return _kernel([_compress(nb[u], R) for u in range(len(nb)) if not mask >> u & 1], len(R))

def _cut_rank(nb, R):
    mask = _expand((1 << len(R)) - 1, R)
    return len(_rref([_compress(nb[u], R) for u in range(len(nb)) if not mask >> u & 1]))

def _z_part(nb, x):
    z = 0
    for v in range(len(nb)):
        if x >> v & 1:
            z ^= nb[v]
    return z

def _edge_parity(nb, x):
    return sum(_popcount(nb[v] & x) for v in range(len(nb)) if x >> v & 1)//2 % 2

"""
the region view
"""
def _stabilizers(nb, R):
    basis = [_expand(y, R) for y in _region_kernel(nb, R)]
    out = {}
    for coeffs in range(1, 2**len(basis)):
        x = 0
        for j, b in enumerate(basis):
            if coeffs >> j & 1:
                x ^= b
        z = _z_part(nb, x)
        y_count = _popcount(x & z)                     # (-1)^q X^x Z^z = (-1)^(q + #Y/2) * (string of X, Y, Z)
        letters = ''.join(_LETTER[(x >> v & 1, z >> v & 1)] for v in R)
        out[letters] = (-1)**((_edge_parity(nb, x) + y_count//2) % 2)
    return out

def region_stabilizers(network, region, nodes=None):
    """{Pauli string on the region (letters in the order of region): sign} for every element g != I of the
    stabilizer group inside R: rho_R = 2^-|R| (I + sum sign * string); measuring the letters' bases and multiplying
    the +-1 outcomes always gives the sign"""
    nb, nodes, index = _bitmasks(network, nodes)
    return _stabilizers(nb, _region_indices(region, index))

def same_region_view(network_1, network_2, region):
    """True if the two networks (same nodes) give the same reduced state on the region"""
    return region_stabilizers(network_1, region) == region_stabilizers(network_2, region, network_1.node_list())

def _ambiguity_basis(nb, R):
    k = len(R)
    pairs = list(itertools.combinations(range(k), 2))
    index = {p: i for i, p in enumerate(pairs)}
    rows = []
    for y in _region_kernel(nb, R):
        for i in range(k):                             # (M y)_i = 0
            rows.append(sum(1 << index[tuple(sorted((i, j)))] for j in range(k) if j != i and y >> j & 1))
        rows.append(sum(1 << index[(i, j)] for i, j in pairs if y >> i & 1 and y >> j & 1))   # even parity of M[y]
    return pairs, _kernel([r for r in rows if r], len(pairs))

def fiber_size(network, region):
    """log2 of the number of labelled graphs on the same nodes that give the same rho_R, and its three parts:
    links outside R (all free), the links between R and the rest (only their row space is fixed), and the invisible
    changes M of the links inside R (M symmetric, zero diagonal, M K = 0, even parity on K)"""
    nb, nodes, index = _bitmasks(network)
    R = _region_indices(region, index)
    m, r = len(nb) - len(R), _cut_rank(nb, R)
    outside = m*(m - 1)//2
    boundary = float(np.log2(float(np.prod([2**m - 2**i for i in range(r)], dtype=object)))) if r else 0.0
    inside = len(_ambiguity_basis(nb, R)[1])
    return outside + boundary + inside, {'outside links': outside, 'boundary': boundary, 'inside ambiguity': inside}

def hidden_links(network, region):
    """pairs of nodes in R whose link (present or not) the reduced state rho_R cannot see"""
    nb, nodes, index = _bitmasks(network)
    R = _region_indices(region, index)
    pairs, basis = _ambiguity_basis(nb, R)
    touched = 0
    for M in basis:
        touched |= M
    return [(nodes[R[i]], nodes[R[j]]) for t, (i, j) in enumerate(pairs) if touched >> t & 1]

"""
k-views: every k-node region measured separately
"""
def _kview_space(nb, k):
    n = len(nb)
    index = {p: i for i, p in enumerate(itertools.combinations(range(n), 2))}
    rows = set()
    for R in itertools.combinations(range(n), k):
        for y in _region_kernel(nb, R):
            x = [R[i] for i in range(k) if y >> i & 1]
            for i in range(n):                         # D x = 0 and even parity of D[x] for every x seen
                rows.add(sum(1 << index[tuple(sorted((i, j)))] for j in x if j != i))
            rows.add(sum(1 << index[(i, j)] for i, j in itertools.combinations(x, 2)))
    rows.discard(0)
    return _kernel(list(rows), n*(n - 1)//2)

def _kview_twin(nb, k, limit):
    n = len(nb)
    pairs = list(itertools.combinations(range(n), 2))
    basis = _kview_space(nb, k)
    if not basis:
        return None, 'unique'
    regions = list(itertools.combinations(range(n), k))
    ranks = [_cut_rank(nb, R) for R in regions]
    D = 0
    for t in range(1, min(2**len(basis), limit + 1)):
        D ^= basis[(t & -t).bit_length() - 1]          # Gray code
        twin = list(nb)
        for b, (u, v) in enumerate(pairs):
            if D >> b & 1:
                twin[u] ^= 1 << v
                twin[v] ^= 1 << u
        if all(_cut_rank(twin, R) == r for R, r in zip(regions, ranks)):
            return twin, 'twin'
    return None, 'unique' if 2**len(basis) - 1 <= limit else 'undecided'

def k_view_twin(network, k, limit=2**16):
    """(twin, status): a different network on the same nodes whose k-node reduced states are all equal to those of
    `network` ('twin'), or None with status 'unique' (the k-view identifies the network) or 'undecided' (more than
    `limit` candidates). Exact: G' = G + D with D x = 0 and even parity of D[x] for every element K_x seen by some
    k-node region (a GF(2) subspace of candidates), plus equal cut-ranks of all k-node regions"""
    nb, nodes, _ = _bitmasks(network)
    if not 1 <= k <= len(nb):
        raise ValueError("k must be between 1 and the number of nodes")
    twin, status = _kview_twin(nb, k, limit)
    return (_network(twin, nodes, network, network.name + ' (twin)') if twin is not None else None), status

def identification_bound(network):
    """proved upper bound on the smallest k whose k-view identifies the network: a twin must toggle some link u-v,
    and K_u, K_v, K_u K_v must then all be heavier than k; their weights are 1+a+c+e, 1+b+c+e and 2+a+b (a, b, c =
    nodes linked to u only, v only, both; e = 1 if u-v is a link), and in the graph without the link they sum to
    at most 2n, so the bound never exceeds floor(2n/3)"""
    nb, nodes, _ = _bitmasks(network)
    n, best = len(nb), 1
    for u in range(n):
        for w in range(u + 1, n):
            mask = ~((1 << u) | (1 << w))
            Nu, Nw = nb[u] & mask, nb[w] & mask
            a, b, c = _popcount(Nu & ~Nw), _popcount(Nw & ~Nu), _popcount(Nu & Nw)
            e = nb[u] >> w & 1
            best = max(best, min(1 + a + c + e, 1 + b + c + e, 2 + a + b))
    return min(best, max(1, 2*n//3))

def two_hub_network(a, b, c, link=False, fidelity=1.0):
    """hubs 'u' and 'w', c common neighbours, a pendant nodes on u, b on w (and the link u-w if link=True): the
    networks with and without the link have the same k-view for every k < min(1+a+c, 1+b+c, 2+a+b); with
    a = b = t - 1, c = t (n = 3t), the minimum is 2n/3"""
    net = QuantumNetwork(f'two-hub network F{"+" if link else ""}({a},{b},{c})')
    for i in range(c):
        net.add_edge('u', f'c{i}', fidelity=fidelity).add_edge('w', f'c{i}', fidelity=fidelity)
    for i in range(a):
        net.add_edge('u', f'p{i}', fidelity=fidelity)
    for i in range(b):
        net.add_edge('w', f'q{i}', fidelity=fidelity)
    if link:
        net.add_edge('u', 'w', fidelity=fidelity)
    return net

"""
finite copies: random Pauli measurements on a region
"""
def _link_w(network, nodes, u, v):
    return network.werner(nodes[u], nodes[v])

def _sample(nb, R, n_copies, rng, probs, link_w=None):
    r = len(R)
    stab = _stabilizers(nb, R)
    codes = rng.choice(3, size=(n_copies, r), p=np.asarray(probs, dtype=float)/np.sum(probs))
    bases = np.array(list('XYZ'))[codes]
    bits = rng.integers(0, 2, size=(n_copies, r)).astype(np.int8)
    keys = codes @ (3**np.arange(r))
    for key in np.unique(keys):
        rows = np.where(keys == key)[0]
        b = bases[rows[0]]
        echelon = []                                   # parity constraints of the elements matching this basis
        for letters, sign in stab.items():
            if all(l == 'I' or l == b[i] for i, l in enumerate(letters)):
                m, par = sum(1 << i for i, l in enumerate(letters) if l != 'I'), int(sign < 0)
                for pm, pp, piv in echelon:
                    if m >> piv & 1:
                        m, par = m ^ pm, par ^ pp
                if m:
                    piv = m.bit_length() - 1
                    echelon = [(pm ^ m, pp ^ par, q) if pm >> piv & 1 else (pm, pp, q) for pm, pp, q in echelon]
                    echelon.append((m, par, piv))
        for m, par, piv in echelon:                    # outcomes are uniform on the solutions
            others = [i for i in range(r) if m >> i & 1 and i != piv]
            bits[rows, piv] = par ^ (np.bitwise_xor.reduce(bits[np.ix_(rows, others)], axis=1) if others else 0)
    if link_w is not None:                             # Z errors of the noisy links flip X and Y outcomes
        pos = {v: i for i, v in enumerate(R)}
        flips = np.zeros((n_copies, r), dtype=np.int8)
        for (u, v), w in link_w.items():
            if u in pos or v in pos:
                e = rng.choice(4, size=n_copies, p=[(1 + 3*w)/4] + [(1 - w)/4]*3)
                if u in pos:
                    flips[:, pos[u]] ^= ((e == 1) | (e == 3)).astype(np.int8)
                if v in pos:
                    flips[:, pos[v]] ^= ((e == 2) | (e == 3)).astype(np.int8)
        bits ^= (flips & (bases != 'Z')).astype(np.int8)
    return bases, bits

def _links(nb, network=None, nodes=None):
    out = {}
    for u in range(len(nb)):
        for v in range(u + 1, len(nb)):
            if nb[u] >> v & 1:
                out[(u, v)] = _link_w(network, nodes, u, v) if network is not None else 1.0
    return out

def sample_region(network, region, n_copies, probs=(1/3, 1/3, 1/3), noise=False, seed=None):
    """n_copies of the graph state measured on the region: each qubit in X, Y or Z with probabilities probs
    returns (bases: n_copies x |R| letters, bits: n_copies x |R| outcomes, 0 = eigenvalue +1), columns in the order
    of region. noise=True: every link (u, v) delivers a Werner pair (w_e = network.werner(u, v)), i.e. adds Z_u, Z_v
    or Z_u Z_v with probability (1 - w_e)/4 each"""
    nb, nodes, index = _bitmasks(network)
    R = _region_indices(region, index)
    return _sample(nb, R, n_copies, np.random.default_rng(seed), probs, _links(nb, network, nodes) if noise else None)

def noisy_expectation(network, letters, region):
    """<P> on the noisy graph state of the network: 0 unless +-P = K_x is an element inside the region; then
    sign * prod of w_e over the links with an end in x (w_e = network.werner)"""
    nb, nodes, index = _bitmasks(network)
    R = _region_indices(region, index)
    stab = _stabilizers(nb, R)
    if letters not in stab:
        return 0.0
    x = sum(1 << R[i] for i, l in enumerate(letters) if l in 'XY')
    value = float(stab[letters])
    for (u, v), w in _links(nb, network, nodes).items():
        if x >> u & 1 or x >> v & 1:
            value *= w
    return value

def string_mean(bases, bits, letters):
    """(number of copies measured in the bases of the string, mean of their +-1 products)"""
    support = [i for i, l in enumerate(letters) if l != 'I']
    match = np.all(bases[:, support] == np.array([letters[i] for i in support]), axis=1)
    count = int(match.sum())
    if count == 0:
        return 0, 0.0
    return count, float(np.mean(1 - 2*(bits[match][:, support].sum(axis=1) % 2)))

def region_means(bases, bits):
    """{Pauli string: (number of matching copies, mean product)} for every string some copy measured"""
    n_copies, r = bits.shape
    codes = (bases == 'Y')*1 + (bases == 'Z')*2
    keys = codes @ (3**np.arange(r))
    subsets = np.array([[(s >> i) & 1 for i in range(r)] for s in range(1, 2**r)], dtype=np.int64)
    stats = {}
    for key in np.unique(keys):
        rows = keys == key
        products = 1 - 2*((bits[rows].astype(np.int64) @ subsets.T) % 2)
        b = bases[np.argmax(rows)]
        for j, sub in enumerate(range(1, 2**r)):
            letters = ''.join(b[i] if sub >> i & 1 else 'I' for i in range(r))
            c, total = stats.get(letters, (0, 0))
            stats[letters] = (c + int(rows.sum()), total + int(products[:, j].sum()))
    return {P: (c, total/c) for P, (c, total) in stats.items()}

def learn_region(bases, bits, matches, threshold=1.0):
    """{Pauli string: mean product} of the strings with >= matches matching copies and |mean| >= threshold
    threshold = 1 (noiseless): the products must all be equal, and the output is S_R with its signs (rounded means)
    threshold < 1 (noisy links): bias test, e.g. threshold = w_min^Delta / 2 for the generators K_v"""
    return {P: mean for P, (c, mean) in region_means(bases, bits).items()
            if c >= matches and abs(mean) >= threshold - 1e-12}

def copies_needed(r, delta=0.05):
    """(matches m, copies N) for learning rho_R exactly from uniform random bases on r qubits with probability
    >= 1 - delta: m = ceil(2r + 2 + log2(1/delta)), N = ceil(3^r max(2m, 8 ln(2^(r+1)/delta)))"""
    m = int(np.ceil(2*r + 2 + np.log2(1/delta)))
    return m, int(np.ceil(3**r*max(2*m, 8*np.log(2**(r + 1)/delta))))

def identification_copies(n, max_degree, delta=0.05, w_min=1.0):
    """parameters of graph-aware identification (an observer on every (Delta+1)-node region, X with probability
    q = 1/(Delta+1), Z otherwise, single-X strings X_v Z_T accepted as K_v): dict with q, matches, threshold, copies
    (per observer). Noiseless (w_min = 1): matches = ceil(log2(2|P|/delta)), threshold 1; noisy links: bias
    beta = w_min^Delta, threshold beta/2, matches = ceil(8/beta^2 ln(4|P|/delta)); |P| = C(n,k) k 2^(k-1);
    copies = ceil(e (Delta+1) max(2 matches, 8 ln(4n/delta))) = O(Delta w_min^-2Delta (Delta log n + log 1/delta))"""
    k = max_degree + 1
    candidates = math.comb(n, k)*k*2**(k - 1)
    if w_min >= 1:
        matches, threshold, tail = int(np.ceil(np.log2(2*candidates/delta))), 1.0, 8*np.log(2*n/delta)
    else:
        beta = w_min**max_degree
        matches, threshold, tail = int(np.ceil(8/beta**2*np.log(4*candidates/delta))), beta/2, 8*np.log(4*n/delta)
    return {'q': 1/k, 'matches': matches, 'threshold': threshold, 'copies': int(np.ceil(np.e*k*max(2*matches, tail)))}

def identify_network(network, n_copies=None, delta=0.05, noise=False, max_degree=None, seed=None):
    """graph-aware identification of the network from separate observers on all (Delta+1)-node regions, each with
    n_copies (default: identification_copies) measured with X with probability 1/(Delta+1), Z otherwise; a learned
    string X_v Z_T is K_v, so T = N(v). Returns (reconstructed QuantumNetwork or None if some node was not seen,
    parameters used). With noise=True the links' Werner parameters enter the copies and the bias test"""
    nb, nodes, _ = _bitmasks(network)
    n = len(nb)
    D = max(_popcount(x) for x in nb) if max_degree is None else max_degree
    links = _links(nb, network, nodes) if noise else None
    w_min = min(links.values()) if noise and links else 1.0
    params = identification_copies(n, D, delta, w_min)
    N = params['copies'] if n_copies is None else n_copies
    rng = np.random.default_rng(seed)
    neighbours = {}
    for R in itertools.combinations(range(n), min(D + 1, n)):
        bases, bits = _sample(nb, list(R), N, rng, (params['q'], 0, 1 - params['q']), links)
        for P in learn_region(bases, bits, params['matches'], params['threshold']):
            xs = [i for i, l in enumerate(P) if l in 'XY']
            if len(xs) == 1 and P[xs[0]] == 'X':
                neighbours[R[xs[0]]] = {R[i] for i, l in enumerate(P) if l == 'Z'}
    params = dict(params, copies=N)
    if len(neighbours) < n:
        return None, params
    found = [0]*n
    for v, Nv in neighbours.items():
        for u in Nv:
            found[v] |= 1 << u
            found[u] |= 1 << v
    return _network(found, nodes, network, network.name + ' (identified)'), params

"""
link tomography: -ln|<K_x>| = sum of lambda_e = -ln w_e over the links touching x
"""
def link_design_matrix(network, k=None, sets=None):
    """rows (one per node set x) with 1 on the links that have an end in x: all x whose element K_x some k-node
    observer sees (weight of K_x <= k), or the given node sets; returns (matrix, links, node sets)"""
    nb, nodes, index = _bitmasks(network)
    links = [(nodes[u], nodes[v]) for u, v in _links(nb)]
    if sets is None:
        if k is None:
            raise ValueError("give k or the node sets")
        masks = [x for x in range(1, 2**len(nb)) if _popcount(x | _z_part(nb, x)) <= k]
    else:
        masks = [sum(1 << index[v] for v in s) for s in sets]
    A = np.array([[1.0 if (x >> u & 1) or (x >> v & 1) else 0.0 for u, v in _links(nb)] for x in masks])
    return A.reshape(len(masks), len(links)), links, [tuple(nodes[v] for v in range(len(nb)) if x >> v & 1) for x in masks]

def link_identifiable(network, k=None, sets=None):
    """(rank, number of links): with 0 < w_e < 1, the data determine every link's Werner parameter iff they are
    equal. From the generators alone (sets = [[v] for v in nodes]) this holds iff every connected part is a tree or
    has exactly one cycle, of odd length; regions N[u] u N[v] (at most 2 Delta nodes) always suffice"""
    A, links, _ = link_design_matrix(network, k, sets)
    return (int(np.linalg.matrix_rank(A)) if len(A) else 0), len(links)

def estimate_link(network, u, v, n_copies, probs=None, seed=None):
    """estimate of the Werner parameter of the link u-v from n_copies of the noisy graph state measured on
    R = N[u] u N[v]: w_uv = |<K_u>| |<K_v>| / |<K_u K_v>|; bases X, Y with probability 1/(2 Delta) each and Z
    otherwise (Delta = larger degree of u, v, at least 2); returns (estimate, fewest matching copies of the 3 strings)"""
    nb, nodes, index = _bitmasks(network)
    iu, iv = index[u], index[v]
    if not nb[iu] >> iv & 1:
        raise ValueError(f"{u} - {v} is not a link")
    R = sorted({iu, iv} | {a for a in range(len(nb)) if (nb[iu] | nb[iv]) >> a & 1})
    D = max(_popcount(nb[iu]), _popcount(nb[iv]), 2)
    probs = probs or (1/(2*D), 1/(2*D), 1 - 1/D)
    bases, bits = _sample(nb, R, n_copies, np.random.default_rng(seed), probs, _links(nb, network, nodes))
    stab = _stabilizers(nb, R)
    def mean_of(xset):
        P = next(P for P in stab if {R[i] for i, l in enumerate(P) if l in 'XY'} == xset)
        return string_mean(bases, bits, P)
    (c1, m1), (c2, m2), (c3, m3) = mean_of({iu}), mean_of({iv}), mean_of({iu, iv})
    if 0 in (m1, m2, m3):
        return float('nan'), min(c1, c2, c3)
    return abs(m1)*abs(m2)/abs(m3), min(c1, c2, c3)

def estimate_links(network, n_copies, seed=None):
    """{link: estimated Werner parameter} with estimate_link on every link"""
    rng = np.random.default_rng(seed)
    return {(u, v): estimate_link(network, u, v, n_copies, seed=int(rng.integers(1 << 62)))[0]
            for u, v in network.edge_list()}
