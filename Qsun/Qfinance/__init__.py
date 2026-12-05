# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Qsun.Qfinance: applications of quantum algorithms in finance (one sub-package per application)
    Qoption_pricing : European (call, put, digital) and basket options with amplitude estimation
    Qportfolio      : Markowitz portfolio optimization with QAOA, QWOA, VQE, Grover Adaptive Search
    Qrisk           : market risk: expected loss, Value at Risk and CVaR with amplitude estimation
    Qcredit_risk    : credit-portfolio loss (Gaussian conditional independence model)
    shared modules  : Qdistributions (log-normal, normal, correlated assets), Qestimation (quantum vs classical)
                      Qiterative_estimation (iterative amplitude estimation, no phase estimation)   [Dec 05, 2026]
                      Qstate_preparation (distribution loading, payoff rotations, comparator circuits) [Dec 05, 2026]
"""
from Qsun.Qfinance import Qoption_pricing, Qportfolio, Qrisk, Qcredit_risk
from Qsun.Qfinance.Qdistributions import lognormal_distribution, normal_distribution, bivariate_lognormal
from Qsun.Qfinance.Qestimation import quantum_expectation, classical_expectation, estimate_objective
from Qsun.Qfinance.Qiterative_estimation import iterative_amplitude_estimation
from Qsun.Qfinance.Qstate_preparation import (uniformly_controlled_ry, rotation_tree_angles, load_distribution,
                                              distribution_circuit, payoff_rotation, comparator, linear_rotation,
                                              european_call_circuit, objective_probability, good_states)
