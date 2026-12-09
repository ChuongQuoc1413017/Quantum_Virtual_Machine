.. _quantum-networks-qsunqnetwork:

Quantum networks (``Qsun.Qnetwork``)
====================================

A quantum network links quantum memories with **entangled pairs**. ``Qsun.Qnetwork`` models a network as a graph whose links generate noisy Bell pairs. It covers:

- **Communication protocols:** teleportation, swapping, purification.
- **Routing and repeater chains.**
- **Quantum error correction across nodes.**
- **Network sampling:** simulate a small sub-network that keeps what matters about a large one.
- **Partial-access tomography:** what observers who hold only some nodes of a network graph state can learn about the network and its links.

+----------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| Module         | Main functions / classes                                                                                                                                          | Content                                                                                                                                                             |
+================+===================================================================================================================================================================+=====================================================================================================================================================================+
| ``Qgraph``     | ``QuantumNetwork``, ``chain_network``, ``ring_network``, ``star_network``, ``grid_network``, ``random_network``, ``waxman_network``                               | Nodes = memories (coherence time, gate fidelity), links = heralded pair sources (fidelity, length, loss). Routing costs, sub-networks, NetworkX conversion, drawing |
+----------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| ``Qstates``    | ``werner_state``, ``bell_diagonal_state``, ``pair_fidelity``, ``concurrence``, ``is_entangled``                                                                   | Two-qubit pairs as 4×4 density matrices                                                                                                                             |
+----------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| ``Qprotocols`` | ``teleportation_circuit``, ``teleport``, ``entanglement_swapping``, ``purify``, ``purify_werner``, ``purification_rounds``, ``decohere``, ``generate_pair``       | Protocols simulated exactly; the circuits reproduce the closed forms                                                                                                |
+----------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| ``Qrouting``   | ``route``, ``path_fidelity``, ``routing_table``, ``RepeaterChain``, ``distribute_entanglement``                                                                   | Best-fidelity routes (Dijkstra on −log w), Monte Carlo repeater chains with memory decay and cutoffs, nested purification                                           |
+----------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| ``Qqec``       | ``StabilizerCode``, ``repetition_code``, ``shor_code``, ``steane_code``, ``five_qubit_code``, ``transmit_logical``, ``DistributedQEC``, ``teleportation_channel`` | Stabilizer codes, lookup decoder, Pauli-frame Monte Carlo (erasures, noisy syndromes) and state-vector simulation with any ``Qnoise`` channel                       |
+----------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| ``Qsampling``  | ``random_node``, ``random_edge``, ``random_walk``, ``snowball``, ``forest_fire``, ``route_sampling``, ``functional_sampling``, ``sample_network``                 | Classical structural samplers and quantum-aware samplers                                                                                                            |
+----------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| ``Qmodels``    | ``graph_state``, ``graph_state_stabilizers``, ``graph_state_entropy``, ``continuous_walk``, ``network_hamiltonian``                                               | Quantum models defined by the graph                                                                                                                                 |
+----------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| ``Qmetrics``   | ``compare_networks``, ``route_preservation``, ``degree_distance``, ``spectral_distance``, ``clustering_coefficient``                                              | How well a sample preserves structure and function                                                                                                                  |
+----------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| ``Qtomography``| ``region_stabilizers``, ``hidden_links``, ``k_view_twin``, ``identification_bound``, ``identify_network``, ``estimate_links``                                     | Reduced states of the network graph state on a region; k-views; finite-copy learners with noisy links; link tomography                                              |
+----------------+-------------------------------------------------------------------------------------------------------------------------------------------------------------------+---------------------------------------------------------------------------------------------------------------------------------------------------------------------+

**Physical model.**

- A link produces a Werner pair :math:`\rho_W = w|\Phi^+\rangle\langle\Phi^+| + (1-w)I/4` with fidelity :math:`F = (1+3w)/4`.
- One attempt succeeds with probability :math:`p = p_{det}\,10^{-\alpha L/10}`.
- Swapping multiplies Werner parameters: :math:`w_{AD} = w_{AB}\,w_{CD}`, times the gate fidelity of the swapping node.
- A stored pair decays as :math:`w \to w\,e^{-t/T}` in each memory.

.. code:: python

   import numpy as np
   from Qsun.Qnetwork import (waxman_network, route, RepeaterChain, teleport, werner_state, purify,
                              steane_code, transmit_logical, route_sampling, route_preservation)

   net = waxman_network(25, size=100, seed=7, coherence_time=0.05, gate_fidelity=0.995, p_detect=0.8)
   best = route(net, 0, 13, metric='fidelity')
   print(best['path'], best['fidelity'], best['expected_time'])

   chain = RepeaterChain.from_path(net, best['path'])
   print(chain.simulate(2000, cutoff=0.002, seed=1)['mean_fidelity'])     # memories decay while waiting

   print(teleport([0.6, 0.8j], werner_state(0.9))['fidelity'])            # (2F + 1)/3 on average
   print(purify(werner_state(0.8), werner_state(0.8), 'dejmps')['fidelity'])

   steane = steane_code()
   print(steane.logical_error_rate(0.01/4, 0.01/4, 0.01/4, n_shots=50000, seed=0)['logical_error_rate'])
   print(steane.logical_error_rate(0, 0, 0, 50000, erasure=0.1, seed=0)['logical_error_rate'])   # heralded losses
   low_loss = waxman_network(25, size=100, seed=7, fidelity_per_km=0.0005, p_detect=1.0, attenuation=0.02)
   print(transmit_logical(low_loss, 0, 13, 'five', seed=0))                 # encoded error below the unencoded one

   nodes = route_sampling(net, 10, terminals=[0, 13, 20], seed=0)
   print(route_preservation(net, net.subnetwork(nodes), [(0, 13), (0, 20), (13, 20)])['error'])     # 0.0

**Partial-access tomography** (``Qtomography``). The network shares the graph state :math:`|G\rangle` (one qubit per node). An observer holding a region :math:`R` sees

.. math::

   \rho_R = 2^{-|R|}\sum_{x\in K}(-1)^{|E(G[x])|}X^xZ^{\Gamma x},\qquad K=\ker\Gamma_{B,R},

so everything it can learn is GF(2) linear algebra: links outside :math:`R` are invisible, links to the outside are seen only through a row space, and some links inside :math:`R` are hidden (``hidden_links``). If every :math:`k`-node region has its own observer, every network on :math:`n` nodes is identified once :math:`k\ge\lfloor 2n/3\rfloor`, and some networks need that many (``identification_bound``, ``two_hub_network``). With noisy links (Werner parameter :math:`w_e`), :math:`\langle K_x\rangle` is multiplied by the :math:`w_e` of the links touching :math:`x`, which also gives the link qualities: :math:`w_{uv}=|\langle K_u\rangle\langle K_v\rangle/\langle K_uK_v\rangle|`.

.. code:: python

   from Qsun.Qnetwork import (grid_network, two_hub_network, region_stabilizers, hidden_links, k_view_twin,
                              identification_bound, identify_network, estimate_links)

   net = grid_network(3, 3, fidelity=0.95)
   print(region_stabilizers(net, net.node_list()[:4]))    # signed Pauli strings: rho_R = 2^-4 (I + sum)
   print(hidden_links(net, net.node_list()[:4]))           # links inside R that rho_R cannot see

   F = two_hub_network(2, 2, 3)                             # 9 nodes: needs 6-node regions
   print(k_view_twin(F, 5)[1], k_view_twin(F, 6)[1], identification_bound(F))     # twin unique 6

   found, params = identify_network(net, noise=True, seed=0)     # graph-aware learner, (Delta+1)-node observers
   print(found.edge_list() == net.edge_list(), params['copies'])  # copies per observer
   print(estimate_links(net, 100000, seed=0))   # Werner parameters 0.933 (error ~0.1 at 1e5 copies, falls as 1/sqrt(copies))

Notes:

- **Exact and Monte Carlo.** Protocols work on exact density matrices of 3 or 4 qubits. Repeater chains and QEC use Monte Carlo. The Pauli-frame simulator handles hundreds of thousands of shots per second for codes up to 9 qubits.
- **Sub-networks.** ``QuantumNetwork.subnetwork(nodes, mode)`` builds a sample in one of two ways:

  - ``'induced'`` drops every route that passed through removed nodes.
  - ``'contracted'`` replaces such a route by an effective link, so best-route fidelities between kept nodes are unchanged.

- **No extra dependency.** NetworkX is optional: ``QuantumNetwork.from_networkx`` and ``to_networkx`` convert graphs.

Further reading: Wehner, Elkouss, Hanson, Science 362 (2018); Hein, Eisert, Briegel, PRA 69, 062311 (2004); Ouyang and Tomamichel, ISIT 2022; Briegel et al., PRL 81, 5932 (1998); Dür and Briegel, Rep. Prog. Phys. 70, 1381 (2007); Muralidharan et al., Sci. Rep. 6, 20463 (2016); Leskovec and Faloutsos, KDD (2006). Related software: `NetSquid <https://netsquid.org>`__, `SeQUeNCe <https://github.com/sequence-toolbox/SeQUeNCe>`__, `Stim <https://github.com/quantumlib/Stim>`__, `Little Ball of Fur <https://github.com/benedekrozemberczki/littleballoffur>`__, `NetworkX <https://networkx.org>`__.
