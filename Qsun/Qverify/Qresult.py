# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 08, 2026

VerificationResult: what every Qsun.Qverify test returns
    accepted   : the verdict (True / False)
    method     : how it was decided ('exact', 'direct_fidelity_estimation', 'stabilizer_test', ...)
    estimate   : the estimated quantity (fidelity, distance, success probability, ...)
    interval   : confidence interval (lower, upper) of the estimate, None for exact tests
    confidence : 1 - delta, the probability that the guarantee holds (exact tests: 1)
    samples    : number of measurement shots / copies used (0 for exact tests)
    details    : dictionary with everything else (threshold, seed, per-test values, ...)
and keeps the information needed to reproduce it (seed, Qsun and NumPy versions).

Exact verdicts hold within the simulator's mathematical model; statistical verdicts hold with probability at least
`confidence` under the stated assumptions (independent, identically prepared copies). Neither proves that a real
device behaves correctly.
"""
import numpy as np

class VerificationResult:
    def __init__(self, accepted, method, estimate=None, interval=None, confidence=1.0, samples=0, **details):
        self.accepted = bool(accepted)
        self.method = method
        self.estimate = None if estimate is None else float(np.real(estimate))
        self.interval = None if interval is None else (float(interval[0]), float(interval[1]))
        self.confidence = float(confidence)
        self.samples = int(samples)
        self.details = details
        from Qsun import __version__
        self.details.setdefault('versions', {'Qsun': __version__, 'numpy': np.__version__})

    def __bool__(self):
        return self.accepted

    def __getitem__(self, key):
        return getattr(self, key) if hasattr(self, key) else self.details[key]

    def summary(self):
        """one line"""
        verdict = 'ACCEPTED' if self.accepted else 'REJECTED'
        text = f"{verdict} [{self.method}]"
        if self.estimate is not None:
            text += f" estimate = {self.estimate:.6g}"
        if self.interval is not None:
            label = f"{100*self.confidence:.4g}% interval" if self.confidence < 1 else "bounds"
            text += f", {label} = [{self.interval[0]:.4g}, {self.interval[1]:.4g}]"
        if self.samples:
            text += f", samples = {self.samples}"
        if 'threshold' in self.details:
            text += f", threshold = {self.details['threshold']:.4g}"
        return text

    def __repr__(self):
        return f"VerificationResult({self.summary()})"

    def to_dict(self):
        """everything as a dictionary (to store with the experiment)"""
        out = {'accepted': self.accepted, 'method': self.method, 'estimate': self.estimate, 'interval': self.interval,
               'confidence': self.confidence, 'samples': self.samples}
        out.update({k: v for k, v in self.details.items()})
        return out
