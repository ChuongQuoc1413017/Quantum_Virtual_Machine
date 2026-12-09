# -*- coding: utf-8 -*-
"""
Created on Friday Dec 04, 2026

Test suite of Qsun: run `python -m pytest tests` from the repository root
"""
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Qsun import Qbackend

def _has_numba():
    try:
        import numba
        return True
    except ImportError:
        return False

BACKENDS = [('numpy', dict(threads=1, fusion=False)), ('numpy', dict(threads=4, fusion=False)),
            ('numpy', dict(threads=1, fusion=True))]
def _has_jax():
    try:
        import jax
        return True
    except ImportError:
        return False

if _has_numba():
    BACKENDS += [('numba', dict(fusion=True)), ('numba', dict(fusion=False))]
if _has_jax():
    BACKENDS += [('jax', dict())]

@pytest.fixture(params=BACKENDS, ids=lambda b: b[0] + ''.join(f'-{k}{int(v)}' for k, v in b[1].items()))
def backend(request):
    """every backend, with gate fusion also used on small registers"""
    name, options = request.param
    minimum = Qbackend.FUSION_MIN_QUBITS
    Qbackend.FUSION_MIN_QUBITS = 1
    Qbackend.set_backend(name, **options)
    yield name
    Qbackend.FUSION_MIN_QUBITS = minimum
    Qbackend.set_backend('numpy')

@pytest.fixture(autouse=True)
def _seed():
    np.random.seed(1234)

@pytest.fixture(autouse=True)
def _default_backend():
    """tests that do not ask for the backend fixture run on QSUN_TEST_BACKEND (default 'numpy')
    Updated on Tuesday Dec 08, 2026:   QSUN_TEST_BACKEND=numba python -m pytest tests"""
    Qbackend.set_backend(os.environ.get('QSUN_TEST_BACKEND', 'numpy'))
    yield
    Qbackend.set_backend('numpy')
