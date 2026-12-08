# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 08, 2026

Sphinx configuration of the Qsun documentation website
    build locally : sphinx-build -b html docs docs/_build/html      (from the repository root)
    online        : .github/workflows/docs.yml builds it and publishes it on GitHub Pages
"""
import os
import sys

sys.path.insert(0, os.path.abspath('..'))                  # import Qsun from the repository, no install needed
import Qsun

project = 'Qsun'
author = 'Q. C. Nguyen, L. B. Ho, L. Nguyen Tran, H. Q. Nguyen'
copyright = '2021-2026, ' + author
release = Qsun.__version__
version = release

extensions = ['sphinx.ext.autodoc', 'sphinx.ext.autosummary', 'sphinx.ext.mathjax', 'sphinx.ext.viewcode',
              'sphinx.ext.githubpages']
autodoc_default_options = {'members': True, 'undoc-members': False, 'show-inheritance': True}
autodoc_member_order = 'bysource'
autodoc_mock_imports = ['numba', 'cupy']                    # optional backends
autosummary_generate = False
suppress_warnings = ['autodoc', 'docutils']               # docstrings are plain text, not reStructuredText
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

try:
    import furo                                           # noqa: F401  (installed by the GitHub workflow)
    html_theme = 'furo'
    html_theme_options = {'source_repository': 'https://github.com/ChuongQuoc1413017/Quantum_Virtual_Machine/',
                          'source_branch': 'main', 'source_directory': 'docs/'}
except ImportError:
    html_theme = 'alabaster'
    html_theme_options = {'github_user': 'ChuongQuoc1413017', 'github_repo': 'Quantum_Virtual_Machine',
                          'description': 'Quantum virtual machine using NumPy', 'fixed_sidebar': True}
html_title = f'Qsun {release}'
html_static_path = ['_static']

def _keep_layout(app, what, name, obj, options, lines):
    """Qsun docstrings are aligned plain text (tables of functions, formulas): show them as written"""
    if lines and any(l.strip() for l in lines):
        lines[:] = ['::', ''] + ['    ' + l for l in lines] + ['']

def setup(app):
    app.connect('autodoc-process-docstring', _keep_layout)
