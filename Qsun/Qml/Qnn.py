# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Quantum Neural Network (QNN): variational quantum circuit trained with the parameter-shift rule
    f(x; theta) = <Z_0> after  encoding RY(x) on each qubit  ->  L x [RY(theta) RZ(theta) on each qubit + CNOT ring]
    data re-uploading (optional): the encoding is repeated before every layer (more expressive)
    loss: mean squared error, gradient: dL/dtheta = mean 2 (f - y) df/dtheta,
          df/dtheta_k = [f(theta_k + pi/2) - f(theta_k - pi/2)] / 2  (exact), optimizer: Adam

The whole batch is simulated at once: the samples are stacked as extra (most significant) qubits that no
trainable gate touches, so one circuit run evaluates all samples.

References: K. Mitarai et al., Phys. Rev. A 98, 032309 (2018); M. Schuld et al., Phys. Rev. A 101, 032308 (2020);
            A. Perez-Salinas et al., Quantum 4, 226 (2020) (data re-uploading)
"""
import numpy as np
from Qsun.Qwave import Wavefunction
from Qsun.Qgates import RY, RZ, CNOT

class QNN:
    def __init__(self, n_qubits=None, n_layers=2, task='classification', reuploading=True,
                 lr=0.1, epochs=50, batch_size=32, seed=None):
        """
        Parameters:
        -----------
        n_qubits : int, default = number of features (refitting on data with another number of features
                   re-derives it). Feature i is encoded on qubit i % n_qubits; qubits beyond the number of
                   features repeat the features (qubit q gets feature q % n_features), and features beyond
                   n_qubits are encoded on the same qubits with alternating RZ / RY rotations
        n_layers : int, number of trainable layers
        task : 'classification' (binary, output sign of <Z_0>) or 'regression' (targets rescaled to [-0.9, 0.9])
        reuploading : bool, re-encode the data before every layer
        features are used as rotation angles: scale them to about [0, pi] first
        """
        self.n_qubits = n_qubits
        self._n_qubits_requested = n_qubits
        self.n_layers = n_layers
        self.task = task
        self.reuploading = reuploading
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)

    def _encode(self, wavefunction, offset, angles):
        """per-sample encoding (batched): amplitude shape (batch, 2^q, 2, rest)
        angles has shape (batch, n_sublayers, n_qubits): sub-layer s rotates every qubit with RY (s even) or
        RZ (s odd), so features beyond n_qubits are not simply added to the angle of the first ones"""
        amplitude = wavefunction.amplitude
        B = 2**offset
        for layer in range(angles.shape[1]):
            for q in range(self.n_qubits):
                view = amplitude.reshape(B, 2**q, 2, -1)
                half = angles[:, layer, q]/2
                if layer % 2 == 0:
                    c = np.cos(half)[:, None, None]
                    s = np.sin(half)[:, None, None]
                    a_0 = view[:, :, 0, :].copy()
                    view[:, :, 0, :] = c*a_0 - s*view[:, :, 1, :]
                    view[:, :, 1, :] = s*a_0 + c*view[:, :, 1, :]
                else:
                    view[:, :, 0, :] *= np.exp(-1j*half)[:, None, None]
                    view[:, :, 1, :] *= np.exp(1j*half)[:, None, None]

    def _angles(self, X):
        """(batch, n_sublayers, n_qubits) encoding angles
        Updated on Friday Dec 04, 2026: qubit q received feature q % n_features, so features beyond n_qubits were
        ignored; feature i now goes to qubit i % n_qubits (sub-layer i // n_qubits), and qubits without a
        feature of their own repeat feature q % n_features as before"""
        n, f = self.n_qubits, X.shape[1]
        if f != self.n_features_:
            raise ValueError(f"expected {self.n_features_} features, got {f}")
        n_sub = max(int(np.ceil(f/n)), 1)
        angles = np.zeros((len(X), n_sub, n))
        for i in range(n_sub*n):
            if i < f:
                angles[:, i // n, i % n] = X[:, i]
            elif i < n:
                angles[:, 0, i] = X[:, i % f]
        return angles

    def _forward(self, theta, X):
        """<Z_0> for every sample of X"""
        n = self.n_qubits
        angles = self._angles(X)
        offset = max(int(np.ceil(np.log2(len(X)))), 0)
        B = 2**offset
        angles = np.concatenate([angles, np.zeros((B - len(X),) + angles.shape[1:])])
        amplitude = np.zeros((B, 2**n), dtype=complex)
        amplitude[:len(X), 0] = 1                     # |0...0> for every real sample, zero for the padding
        circuit = Wavefunction(None, amplitude.reshape(-1))
        k = 0
        for layer in range(self.n_layers):
            if layer == 0 or self.reuploading:
                self._encode(circuit, offset, angles)
            for q in range(n):
                RY(circuit, offset + q, theta[k])
                RZ(circuit, offset + q, theta[k + 1])
                k += 2
            for q in range(n if n > 2 else n - 1):
                CNOT(circuit, offset + q, offset + (q + 1) % n)
        probs = np.abs(circuit.amplitude.reshape(B, 2, -1))**2
        return (probs[:, 0, :].sum(axis=1) - probs[:, 1, :].sum(axis=1))[:len(X)]

    def _gradient(self, theta, X, t):
        f = self._forward(theta, X)
        grad = np.zeros_like(theta)
        for k in range(len(theta)):
            e = np.zeros_like(theta)
            e[k] = np.pi/2
            df = (self._forward(theta + e, X) - self._forward(theta - e, X))/2
            grad[k] = np.mean(2*(f - t)*df)
        return grad

    def _targets(self, y):
        if self.task == 'classification':
            return np.where(y == self.classes_[1], 1.0, -1.0)
        return -0.9 + 1.8*(y - self.y_min_)/max(self.y_max_ - self.y_min_, 1e-12)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        # Updated on Friday Dec 04, 2026: n_qubits is re-derived on every fit (a refit on data with more
        # features kept the n_qubits of the first fit)
        self.n_qubits = self._n_qubits_requested if self._n_qubits_requested is not None else X.shape[1]
        self.n_features_ = X.shape[1]
        if self.task == 'classification':
            self.classes_ = np.unique(y)
            if len(self.classes_) != 2:
                raise ValueError("classification is binary")
        else:
            self.y_min_, self.y_max_ = float(np.min(y)), float(np.max(y))
        t = self._targets(y)
        self.theta_ = self.rng.uniform(0, 2*np.pi, 2*self.n_qubits*self.n_layers)
        m = np.zeros_like(self.theta_)
        v = np.zeros_like(self.theta_)
        self.loss_ = []
        step = 0
        for epoch in range(self.epochs):
            order = self.rng.permutation(len(X))
            for start in range(0, len(X), self.batch_size):
                batch = order[start:start + self.batch_size]
                g = self._gradient(self.theta_, X[batch], t[batch])
                step += 1
                m = 0.9*m + 0.1*g
                v = 0.999*v + 0.001*g**2
                self.theta_ -= self.lr*(m/(1 - 0.9**step))/(np.sqrt(v/(1 - 0.999**step)) + 1e-8)
            self.loss_.append(float(np.mean((self._forward(self.theta_, X) - t)**2)))
        return self

    def decision_function(self, X):
        return self._forward(self.theta_, np.asarray(X, dtype=float))

    def predict(self, X):
        f = self.decision_function(X)
        if self.task == 'classification':
            return np.where(f >= 0, self.classes_[1], self.classes_[0])
        return self.y_min_ + (f + 0.9)/1.8*(self.y_max_ - self.y_min_)

    def score(self, X, y):
        """accuracy (classification) or R^2 (regression)"""
        y = np.asarray(y)
        if self.task == 'classification':
            return float(np.mean(self.predict(X) == y))
        return float(1 - np.sum((y - self.predict(X))**2)/np.sum((y - y.mean())**2))
