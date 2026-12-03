# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Classical optimizers and gradients for variational quantum algorithms
    - parameter_shift_gradient: exact gradient for gates exp(-i*theta*P/2) (RX, RY, RZ, ...)
      dC/dtheta_k = [C(theta_k + pi/2) - C(theta_k - pi/2)] / 2
    - finite_difference_gradient: central differences, for any parameterized circuit
    - adam, gradient_descent, spsa

References: K. Mitarai et al., Phys. Rev. A 98, 032309 (2018); M. Schuld et al., Phys. Rev. A 99, 032331 (2019);
            D. P. Kingma and J. Ba, arXiv:1412.6980 (2014); J. C. Spall, IEEE Trans. Autom. Control 37, 332 (1992)
"""
import numpy as np

def parameter_shift_gradient(cost, theta, shift=np.pi/2):
    """exact gradient when every parameter enters one rotation gate exp(-i*theta*P/2)"""
    theta = np.asarray(theta, dtype=float)
    grad = np.zeros_like(theta)
    for k in range(len(theta)):
        e = np.zeros_like(theta)
        e[k] = shift
        grad[k] = (cost(theta + e) - cost(theta - e))/(2*np.sin(shift))
    return grad

def finite_difference_gradient(cost, theta, eps=1e-4):
    """central finite differences"""
    theta = np.asarray(theta, dtype=float)
    grad = np.zeros_like(theta)
    for k in range(len(theta)):
        e = np.zeros_like(theta)
        e[k] = eps
        grad[k] = (cost(theta + e) - cost(theta - e))/(2*eps)
    return grad

def adam(cost, theta, gradient, lr=0.05, iterations=100, beta1=0.9, beta2=0.999, eps=1e-8, callback=None):
    """minimize cost(theta) with Adam, gradient(cost, theta) returns the gradient
    return (best theta, history of the cost)"""
    theta = np.array(theta, dtype=float)
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    history = [cost(theta)]
    best_theta, best_cost = theta.copy(), history[0]
    for it in range(1, iterations + 1):
        g = gradient(cost, theta)
        m = beta1*m + (1 - beta1)*g
        v = beta2*v + (1 - beta2)*g**2
        theta -= lr*(m/(1 - beta1**it))/(np.sqrt(v/(1 - beta2**it)) + eps)
        history.append(cost(theta))
        if history[-1] < best_cost:
            best_theta, best_cost = theta.copy(), history[-1]
        if callback is not None:
            callback(it, theta, history[-1])
    return best_theta, history

def gradient_descent(cost, theta, gradient, lr=0.1, iterations=100, callback=None):
    """plain gradient descent, return (best theta, history of the cost)"""
    theta = np.array(theta, dtype=float)
    history = [cost(theta)]
    best_theta, best_cost = theta.copy(), history[0]
    for it in range(1, iterations + 1):
        theta -= lr*gradient(cost, theta)
        history.append(cost(theta))
        if history[-1] < best_cost:
            best_theta, best_cost = theta.copy(), history[-1]
        if callback is not None:
            callback(it, theta, history[-1])
    return best_theta, history

def spsa(cost, theta, iterations=200, a=0.2, c=0.1, alpha=0.602, gamma=0.101, seed=None, callback=None):
    """Simultaneous Perturbation Stochastic Approximation: 2 cost evaluations per iteration
    (suited to noisy costs, e.g. estimated from measurement shots)"""
    rng = np.random.default_rng(seed)
    theta = np.array(theta, dtype=float)
    history = [cost(theta)]
    best_theta, best_cost = theta.copy(), history[0]
    for it in range(1, iterations + 1):
        a_k = a/(it + 10)**alpha
        c_k = c/it**gamma
        delta = rng.choice([-1, 1], size=len(theta))
        g = (cost(theta + c_k*delta) - cost(theta - c_k*delta))/(2*c_k)*delta
        theta -= a_k*g
        history.append(cost(theta))
        if history[-1] < best_cost:
            best_theta, best_cost = theta.copy(), history[-1]
        if callback is not None:
            callback(it, theta, history[-1])
    return best_theta, history
