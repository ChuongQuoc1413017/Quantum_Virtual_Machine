.. _finance-qsunqfinance:

Finance (``Qsun.Qfinance``)
===========================

Each application is its own sub-package. They share these modules:

- ``Qdistributions``: discretized log-normal, normal and correlated distributions.
- ``Qestimation``: amplitude estimation alongside a classical Monte Carlo baseline. ``quantum_expectation(..., method='qpe' | 'iae')`` and ``estimate_objective(circuit, objective)`` work on any prepared circuit.
- ``Qiterative_estimation``: ``iterative_amplitude_estimation``. It needs no phase estimation, so there is no counting register and no QFT. Each round runs only Q^k A|0⟩ and measures it. Rounds stop once the interval on a is narrower than 2ε, at confidence 1 − α (Clopper–Pearson or Chernoff–Hoeffding intervals).
- ``Qstate_preparation``: circuits built from Qsun gates.

  - ``load_distribution`` / ``distribution_circuit``: a Grover–Rudolph tree with Möttönen multiplexors, using 2ⁿ − 1 RY and 2ⁿ − 2 CNOT gates.
  - ``payoff_rotation``: exact. ``linear_rotation``: O(n) controlled RY.
  - ``comparator``.
  - ``european_call_circuit``: the full operator A of a call on n + 2 qubits.

+------------------------------+----------------------------------------------------------------------------------------+--------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------+
| Sub-package                  | Main classes                                                                           | Application                                                                          | Quantum method                                                                           |
+==============================+========================================================================================+======================================================================================+==========================================================================================+
| ``Qfinance.Qoption_pricing`` | ``EuropeanOption``, ``BasketOption``, ``black_scholes``                                | European call, put and digital options, and basket options on two correlated assets  | Amplitude estimation, about 1/M error vs 1/√M for Monte Carlo                            |
+------------------------------+----------------------------------------------------------------------------------------+--------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------+
| ``Qfinance.Qportfolio``      | ``PortfolioOptimizer``, ``markowitz_qubo``, ``random_market``, ``returns_from_prices`` | Markowitz mean-variance selection of exactly B assets, efficient frontier            | QAOA (penalty), QWOA (walk on the feasible portfolios), CVaR-VQE, Grover Adaptive Search |
+------------------------------+----------------------------------------------------------------------------------------+--------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------+
| ``Qfinance.Qrisk``           | ``RiskAnalysis``, ``portfolio_loss_distribution``                                      | Expected loss, CDF, Value at Risk (bisection) and CVaR of a loss distribution        | Amplitude estimation                                                                     |
+------------------------------+----------------------------------------------------------------------------------------+--------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------+
| ``Qfinance.Qcredit_risk``    | ``CreditRiskAnalysis``                                                                 | Loss of a loan portfolio under the Gaussian conditional-independence (Vasicek) model | Amplitude estimation                                                                     |
+------------------------------+----------------------------------------------------------------------------------------+--------------------------------------------------------------------------------------+------------------------------------------------------------------------------------------+

.. code:: python

   from Qsun.Qfinance.Qoption_pricing import EuropeanOption
   from Qsun.Qfinance.Qportfolio import PortfolioOptimizer, random_market
   from Qsun.Qfinance.Qrisk import RiskAnalysis, portfolio_loss_distribution
   from Qsun.Qfinance.Qcredit_risk import CreditRiskAnalysis

   option = EuropeanOption(S0=100, K=105, r=0.05, sigma=0.25, T=0.5, kind='call', n_qubits=4)
   print(option.quantum_price(n_count=9))        # price, exact price on the grid, Black-Scholes, error bound, oracle calls
   print(option.classical_price(n_samples=511))  # Monte Carlo with the same budget is about 10x less accurate
   print(option.quantum_price(method='iae', epsilon=0.002, alpha=0.05))   # iterative AE: n_qubits + 1 qubits, a confidence interval
   print(option.quantum_price_circuit(c=0.1, epsilon=0.0005))             # IAE on the gate-level circuit (distribution + comparator + rotation)

   from Qsun.Qfinance import distribution_circuit, iterative_amplitude_estimation
   circuit = distribution_circuit(option.probabilities)                   # RY + CNOT gates: amplitudes sqrt(p)
   print(circuit.circuit_text())

   mu, sigma = random_market(6, seed=4)
   portfolio = PortfolioOptimizer(mu, sigma, risk_factor=0.5, budget=3)
   print(portfolio.solve_exact()['selection'], portfolio.solve_qwoa(p=3)['selection'], portfolio.solve_vqe()['selection'])

   losses, probabilities = portfolio_loss_distribution([0.5, 0.3, 0.2], mu[:3], sigma[:3, :3], value=1000, n_qubits=5)
   risk = RiskAnalysis(losses, probabilities)
   print(risk.var_quantum(alpha=0.95, n_count=9), risk.cvar(0.95))

   credit = CreditRiskAnalysis(default_probabilities=[0.15, 0.25, 0.1, 0.2], sensitivities=[0.1, 0.05, 0.2, 0.15],
                               loss_given_default=[1, 2, 1.5, 1], n_z=3)
   print(credit.expected_loss_quantum(n_count=8), credit.var_quantum(0.95, n_count=9))

Notes:

- **Distribution loading.** The pricing classes load the distribution exactly, as amplitudes. ``Qstate_preparation`` builds the same states from RY and CNOT gates. The exact loader needs O(2ⁿ) gates. Efficient loaders exist for log-concave densities, trained circuits (qGAN) and matrix-product states.
- **Linear payoff rotation.** ``european_call_circuit`` uses O(n) rotations instead of O(2ⁿ). Its bias falls like c², but an error δ in P(1) becomes an error of span·δ/c on the price. A small c therefore needs a small ε.
- **Iterative AE.** ``oracle_calls`` counts every Grover application over all shots. For the same precision, IAE needs about as many calls as QPE-based estimation, but its circuits are shallower and it uses no counting qubits.
- **Grid errors.** The quantum algorithms estimate the value on the discretized grid. That value approaches Black–Scholes as the grid gets finer and wider (``n_qubits``, ``n_std``).
- **VaR far in the tail.** Neighbouring loss levels can have CDF values closer together than the precision of amplitude estimation, so VaR can come out one grid level away from the exact value.
