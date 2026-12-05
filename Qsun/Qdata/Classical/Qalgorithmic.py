# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026 (kolmogorov_complex from Qsun/Qdata.py, Jun 29, 2021)

Algorithmic (description-length) complexity of a classical dataset X
    - compression_ratio  : C(D) = compressed size / original size of the float64 bytes of X (gzip, level 9 by
                           default): a computable upper bound on the Kolmogorov complexity; low = compressible
    - kolmogorov_complex : compressed sizes with zlib, gzip, lzma and bz2 (Qsun 1.x)
    - mdl_autoencoder    : minimum description length (bits per sample) of X under a learned autoencoder:
                           L = b * bits_per_latent + sum_j 1/2 log2(2 pi e sigma_j^2) + n_params * bits_per_param / n
                           (latent code + Gaussian code of the reconstruction residuals + model cost)
    Higher = less compressible = more complex.

References: C. Pere, arXiv:2509.16410 (2025), Section 3.1.4 and Table 1; M. Li and P. Vitanyi, An Introduction to
            Kolmogorov Complexity and Its Applications, Springer (2008); J. Rissanen, Automatica 14, 465 (1978);
            G. E. Hinton and R. S. Zemel, NIPS (1993) (autoencoders and MDL)
"""
import bz2
import gzip
import lzma
import zlib
import numpy as np

def _compress(data, codec, level=9):
    if codec == 'gzip':
        return gzip.compress(data, compresslevel=level)
    if codec == 'zlib':
        return zlib.compress(data, level)
    if codec == 'lzma':
        return lzma.compress(data, preset=level)
    if codec == 'bz2':
        return bz2.compress(data, compresslevel=level)
    raise ValueError("codec must be 'gzip', 'zlib', 'lzma' or 'bz2'")

def compression_ratio(X, codec='gzip', level=9):
    """compressed size / original size of the C-ordered float64 bytes of X"""
    data = np.ascontiguousarray(X, dtype=np.float64).tobytes()
    return len(_compress(data, codec, level))/max(len(data), 1)

def kolmogorov_complex(dataset):
    """Return the estimated Kolmogorov complexity of the dataset: compressed sizes (bytes) with zlib, gzip, lzma
    and bz2 of a header (shape, dtype) + the raw bytes, the original size and the best ratio (Qsun 1.x)"""
    X = np.asarray(dataset)
    data = f"{X.shape}|{str(X.dtype)}|".encode('utf-8') + X.tobytes(order='C')
    sizes = {codec: len(_compress(data, codec)) for codec in ('zlib', 'gzip', 'lzma', 'bz2')}
    sizes['original_bytes'] = len(data)
    sizes['best_bytes'] = min(sizes[c]/len(data) for c in ('zlib', 'gzip', 'lzma', 'bz2'))
    return sizes

def mdl_autoencoder(X, bits_per_latent=16, bits_per_param=16, hidden_mult=2, steps=400, lr=1e-3, batch=256, seed=0):
    """description length in bits per sample of the standardized X under an autoencoder d -> h -> b -> h -> d
    (h = max(hidden_mult d, 2), bottleneck b = max(d // 2, 1), ReLU, Adam, `steps` minibatch steps)
    return dict(bits_per_sample, latent_bits, residual_bits, model_bits, residual_variance)"""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=float)
    X = (X - X.mean(axis=0))/np.maximum(X.std(axis=0), 1e-12)
    n, d = X.shape
    h, b = max(hidden_mult*d, 2), max(d//2, 1)
    sizes = [d, h, b, h, d]
    W = [rng.normal(0, np.sqrt(2/a), (a, c)) for a, c in zip(sizes[:-1], sizes[1:])]
    B = [np.zeros(c) for c in sizes[1:]]
    params = W + B
    first, second = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    def forward(Z):
        a, cache = Z, []
        for layer in range(4):
            z = a @ W[layer] + B[layer]
            cache.append((a, z))
            a = np.maximum(z, 0) if layer in (0, 2) else z       # ReLU after each hidden layer, linear code/output
        return a, cache
    for step in range(1, steps + 1):
        idx = rng.choice(n, min(batch, n), replace=False)
        out, cache = forward(X[idx])
        g = 2*(out - X[idx])/out.size
        gW, gB = [None]*4, [None]*4
        for layer in (3, 2, 1, 0):
            a, z = cache[layer]
            if layer in (0, 2):
                g = g*(z > 0)
            gW[layer], gB[layer] = a.T @ g, g.sum(axis=0)
            g = g @ W[layer].T
        for p, grad, m1, m2 in zip(params, gW + gB, first, second):
            m1 *= 0.9
            m1 += 0.1*grad
            m2 *= 0.999
            m2 += 0.001*grad*grad
            p -= lr*(m1/(1 - 0.9**step))/(np.sqrt(m2/(1 - 0.999**step)) + 1e-8)
    residual = forward(X)[0] - X
    variance = np.maximum(residual.var(axis=0), 1e-12)
    residual_bits = float(np.sum(0.5*np.log2(2*np.pi*np.e*variance)))
    n_params = sum(p.size for p in params)
    latent_bits = b*bits_per_latent
    model_bits = n_params*bits_per_param/n
    return {'bits_per_sample': latent_bits + residual_bits + model_bits, 'latent_bits': latent_bits,
            'residual_bits': residual_bits, 'model_bits': model_bits, 'residual_variance': variance}
