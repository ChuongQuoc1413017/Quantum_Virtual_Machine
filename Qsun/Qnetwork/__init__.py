# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 08, 2026

Qsun.Qnetwork: quantum networks, network sampling and quantum error correction across networks
    Qgraph      : QuantumNetwork (nodes = quantum memories, links = heralded entanglement generation),
                  topologies (chain, ring, star, grid, random, Waxman), routing costs, sub-networks, NetworkX bridge
    Qstates     : Bell, Werner and Bell-diagonal pairs, pair fidelity, concurrence, PPT test
    Qprotocols  : teleportation (Qsun circuit and exact), entanglement swapping, purification (BBPSSW, DEJMPS),
                  memory decoherence, heralded pair generation
    Qrouting    : path fidelity, best routes, routing tables, RepeaterChain (Monte Carlo with cutoffs, nested purification)
    Qqec        : stabilizer codes (repetition, Shor, Steane, five-qubit), lookup decoder, Pauli-frame and state-vector
                  simulation, erasures, noisy syndromes, encoded transmission, DistributedQEC,
                  correlated node faults (exposure, node-erasure distance d_node, node_failure_rate,
                  correlated_logical_error_rate, optimize_placement)
    Qsampling   : classical samplers (random node / edge / walk, snowball, forest fire) and quantum-aware samplers
                  (route_sampling, functional_sampling)
    Qmodels     : graph states, their stabilizers and entanglement, continuous-time quantum walks, network Hamiltonians
    Qmetrics    : structural and quantum preservation metrics, compare_networks
    Qtomography : partial-access tomography of network graph states (region views, k-view twins and the
                  floor(2n/3) identification bound, finite-copy learners with noisy links, link tomography)
"""
from Qsun.Qnetwork.Qgraph import (QuantumNetwork, chain_network, ring_network, star_network, grid_network,
                                  random_network, waxman_network)
from Qsun.Qnetwork.Qstates import (bell_state, werner_state, werner_parameter, werner_fidelity, bell_diagonal_state,
                                   bell_coefficients, pair_fidelity, concurrence, is_entangled, partial_transpose)
from Qsun.Qnetwork.Qprotocols import (teleportation_circuit, teleport, average_teleportation_fidelity,
                                      entanglement_swapping, swap_werner, purify, purify_werner, purify_bell_diagonal,
                                      purification_rounds, decohere, generate_pair)
from Qsun.Qnetwork.Qrouting import (path_fidelity, route, routing_table, best_fidelity_matrix, RepeaterChain,
                                    distribute_entanglement)
from Qsun.Qnetwork.Qqec import (StabilizerCode, StabilizerGroup, css_code, bivariate_bicycle_code, repetition_code, shor_code, steane_code, five_qubit_code, get_code,
                                path_pauli_channel, teleportation_channel, transmit_logical, DistributedQEC, exposure,
                                node_disjoint_routes, node_erasure_distance, node_failure_rate, leading_failure_rate,
                                correlated_logical_error_rate, estimated_logical_error_rate, qubit_pauli_noise, placement_exposure,
                                nearest_placement, optimize_placement, delivery_noise, block_error_rate,
                                extraction_plan, circuit_logical_error_rate, calibrate_extraction)
from Qsun.Qnetwork.Qsampling import (random_node, degree_node, random_edge, random_walk, snowball, forest_fire,
                                     route_sampling, functional_sampling, route_objective, spectral_objective,
                                     sample_network, SAMPLERS)
from Qsun.Qnetwork.Qmodels import (graph_state, graph_state_stabilizers, graph_state_entropy, graph_state_entanglement,
                                   continuous_walk, network_hamiltonian)
from Qsun.Qnetwork.Qmetrics import (degree_distribution, degree_distance, clustering_coefficient, average_path_length,
                                    algebraic_connectivity, spectral_distance, route_preservation, compare_networks)
from Qsun.Qnetwork.Qtomography import (region_stabilizers, same_region_view, fiber_size, hidden_links, k_view_twin,
                                       identification_bound, two_hub_network, sample_region, noisy_expectation,
                                       string_mean, region_means, learn_region, copies_needed, identification_copies,
                                       identify_network, link_design_matrix, link_identifiable, estimate_link,
                                       estimate_links)
