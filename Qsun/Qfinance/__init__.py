# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Qsun.Qfinance: applications of quantum algorithms in finance (one sub-package per application)
    Qoption_pricing : European (call, put, digital) and basket options with amplitude estimation
    Qportfolio      : Markowitz portfolio optimization with QAOA, QWOA, VQE, Grover Adaptive Search
    Qrisk           : market risk: expected loss, Value at Risk and CVaR with amplitude estimation
    Qcredit_risk    : credit-portfolio loss (Gaussian conditional independence model)
    shared modules  : Qdistributions (log-normal, normal, correlated assets), Qestimation (quantum vs classical)
"""
from Qsun.Qfinance import Qoption_pricing, Qportfolio, Qrisk, Qcredit_risk
from Qsun.Qfinance.Qdistributions import lognormal_distribution, normal_distribution, bivariate_lognormal
from Qsun.Qfinance.Qestimation import quantum_expectation, classical_expectation
