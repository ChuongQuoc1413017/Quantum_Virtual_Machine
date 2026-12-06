# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

Reading Qsun gate logs (circuit.visual) for the simulators: name, qubits and matrix of every entry
(the matrices come from Qsun.Qnoise.gate_matrix, which replays any logged gate)
"""
from Qsun.Qnoise.Qnoise_model import entry_qubits
from Qsun.Qnoise.Qdensity import gate_matrix

def entry_name_qubits(entry):
    """(name, qubits) of a log entry"""
    return entry_qubits(entry)

def entry_matrix(entry):
    """(qubits, matrix) with the matrix acting on the qubits in the listed order (first = most significant),
    or (qubits, ('diagonal', d)) for diagonal black boxes"""
    qubits, M = gate_matrix(entry)
    if isinstance(M, tuple) and M[0] == 'diffusion':
        raise ValueError("the Grover diffusion black box is not supported by this simulator")
    return list(qubits), M
