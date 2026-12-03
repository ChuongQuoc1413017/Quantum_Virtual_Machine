# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Zero-noise extrapolation (ZNE): run the circuit with the noise amplified by factors c >= 1,
then extrapolate the measured expectation value back to c = 0
    - 'linear', 'quadratic' (polynomial fits) or 'richardson' (polynomial through all points)
    - 'exponential': E(c) = E0 exp(-k c), fitted on log|E| (signals that decay with the noise, one sign)

References: K. Temme, S. Bravyi, J. M. Gambetta, Phys. Rev. Lett. 119, 180509 (2017);
            Y. Li and S. C. Benjamin, Phys. Rev. X 7, 021050 (2017); A. Kandala et al., Nature 567, 491 (2019)
"""
import numpy as np

def extrapolate(scales, values, method='richardson'):
    """value at zero noise from values measured at the noise scales"""
    c = np.asarray(scales, dtype=float)
    v = np.asarray(values, dtype=float)
    if method == 'linear':
        return float(np.polyval(np.polyfit(c, v, 1), 0))
    if method == 'quadratic':
        return float(np.polyval(np.polyfit(c, v, 2), 0))
    if method == 'richardson':
        return float(np.polyval(np.polyfit(c, v, len(c) - 1), 0))
    if method == 'exponential':
        if np.any(v <= 0) and np.any(v >= 0):
            raise ValueError("exponential extrapolation needs values of one sign")
        sign = np.sign(v[0])
        slope, intercept = np.polyfit(c, np.log(np.abs(v)), 1)
        return float(sign*np.exp(intercept))
    raise ValueError("method must be 'linear', 'quadratic', 'richardson' or 'exponential'")

def zero_noise_extrapolation(run, noise_model, scales=(1, 2, 3), method='richardson'):
    """run(model) -> expectation value with the given noise model (exact or estimated)
    return dict: mitigated value, the values at every scale, and the scales"""
    values = [run(noise_model.scaled(c)) for c in scales]
    return {'mitigated': extrapolate(scales, values, method), 'values': values, 'scales': list(scales),
            'unmitigated': values[list(scales).index(1)] if 1 in scales else None}
