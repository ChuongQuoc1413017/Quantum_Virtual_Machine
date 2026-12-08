# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 08, 2026

OpenQASM 2 / 3 import and export (Qsun.Qqasm)
"""
import os
import numpy as np
import pytest
from Qsun.Qcircuit import Qubit
from Qsun import Qgates as G
from Qsun.Qqasm import (to_qasm, from_qasm, save_qasm, load_qasm, qasm_operations, evaluate, zyz_angles, u3_matrix)
from Qsun.Qverify import circuit_unitary, unitary_distance

def all_gates_circuit():
    rng = np.random.default_rng(3)
    A = rng.normal(size=(2, 2)) + 1j*rng.normal(size=(2, 2))
    U, _ = np.linalg.qr(A)
    c = Qubit(4)
    G.H(c, 0); G.X(c, 1); G.Y(c, 2); G.Z(c, 3); G.S(c, 0); G.T(c, 1); G.Xsquare(c, 2)
    G.RX(c, 0, 0.3); G.RY(c, 1, -1.2); G.RZ(c, 2, np.pi/4); G.Phase(c, 3, 0.7)
    G.CNOT(c, 0, 1); G.CCNOT(c, 0, 1, 3); G.CRX(c, 1, 2, 0.5); G.CRY(c, 2, 3, 0.2); G.CRZ(c, 3, 0, 1.1)
    G.CPhase(c, 0, 2, 0.9); G.SWAP(c, 1, 3); G.CSWAP(c, 0, 1, 2); G.ISWAP(c, 1, 2); G.SISWAP(c, 0, 3); G.OR(c, 3, 1, 0)
    G.Unitary(c, [2], U); G.CUnitary(c, 1, [3], U.conj().T @ np.diag([1, 1j]))
    return c

@pytest.mark.parametrize('version', [2, 3])
def test_round_trip_every_gate(version):
    c = all_gates_circuit()
    back = from_qasm(to_qasm(c, version))
    assert back.qubit_num == 4
    assert unitary_distance(circuit_unitary(c), circuit_unitary(back)) < 1e-9

def test_headers_and_measure():
    c = Qubit(2); G.H(c, 0); G.CNOT(c, 0, 1)
    t2, t3 = to_qasm(c, 2, measure=True), to_qasm(c, 3, measure=True)
    assert t2.startswith('OPENQASM 2.0;') and 'qreg q[2];' in t2 and 'measure q -> c;' in t2
    assert t3.startswith('OPENQASM 3.0;') and 'qubit[2] q;' in t3 and 'c = measure q;' in t3
    back = from_qasm(t2)
    assert back.qasm['measurements'] == [(0, ('c', 0)), (1, ('c', 1))]
    assert np.allclose(back.amplitude, c.amplitude)

def test_angles_are_exact():
    assert evaluate('-3*pi/4') == pytest.approx(-3*np.pi/4)
    assert evaluate('2*sin(pi/6) + sqrt(4) - ln(1) + 2^3') == pytest.approx(11)
    assert evaluate('theta/2', {'theta': 1.0}) == 0.5
    with pytest.raises(ValueError):
        evaluate('__import__("os")')
    c = Qubit(1); G.RX(c, 0, 0.1234567890123456789)
    assert from_qasm(to_qasm(c)).visual[0][2] == 0.1234567890123456789

def test_zyz_decomposition():
    rng = np.random.default_rng(1)
    for _ in range(20):
        A = rng.normal(size=(2, 2)) + 1j*rng.normal(size=(2, 2))
        U, _ = np.linalg.qr(A)
        theta, phi, lam, alpha = zyz_angles(U)
        assert np.allclose(np.exp(1j*alpha)*u3_matrix(theta, phi, lam), U)
    for U in (np.diag([1, 1j]), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]])):
        theta, phi, lam, alpha = zyz_angles(U)
        assert np.allclose(np.exp(1j*alpha)*u3_matrix(theta, phi, lam), U)

def test_parser_features():
    program = '''
    OPENQASM 2.0;
    include "qelib1.inc";
    // a comment
    /* a block
       comment */
    gate bell(theta) a, b { h a; cx a, b; rz(theta/2) b; }
    qreg a[2];
    qreg b[1];
    creg c[3];
    x b;                      // broadcast over a one-qubit register
    bell(pi) a[0], a[1];
    barrier a, b;
    cz a[1], b[0];
    u2(0, pi) b[0];
    u3(pi/2, 0, pi) a[0];
    measure a -> c;
    '''
    n, ops, registers = qasm_operations(program)
    assert n == 3 and registers['qregs'] == {'a': (0, 2), 'b': (2, 1)}
    assert [op[1] for op in ops if op[0] == 'gate'][:4] == ['x', 'h', 'cx', 'rz']
    ref = Qubit(3)
    G.X(ref, 2); G.H(ref, 0); G.CNOT(ref, 0, 1); G.RZ(ref, 1, np.pi/2); G.CPhase(ref, 1, 2, np.pi); G.H(ref, 2); G.H(ref, 0)
    c = from_qasm(program)
    assert abs(np.vdot(c.amplitude, ref.amplitude))**2 == pytest.approx(1)

def test_qasm3_syntax():
    program = '''OPENQASM 3.0;
    include "stdgates.inc";
    qubit[2] q;
    qubit r;
    bit[3] c;
    h q[0];
    cx q[0], q[1];
    p(pi/2) r;
    cu(pi, 0, pi, pi/2) q[1], r;
    c[0] = measure q[0];
    '''
    c = from_qasm(program)
    assert c.qubit_num == 3
    assert c.qasm['measurements'] == [(0, ('c', 0))]

def test_mid_circuit_measurement_and_reset():
    program = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; creg c[1]; h q[0]; measure q[0] -> c[0]; cx q[0], q[1]; reset q[0];'
    for seed in range(5):
        c = from_qasm(program, seed=seed)
        p = np.asarray(c.probabilities())
        bit = c.qasm['mid_circuit_outcomes'][('c', 0)]
        assert np.isclose(p[bit], 1)                      # q[0] was reset to 0, q[1] holds the measured bit

def test_unsupported():
    c = Qubit(2); G.Diagonal(c, np.exp(1j*np.arange(4)))
    with pytest.raises(ValueError):
        to_qasm(c)
    with pytest.raises(ValueError):
        from_qasm('OPENQASM 2.0; qreg q[1]; creg c[1]; if (c==1) x q[0];')
    with pytest.raises(ValueError):
        from_qasm('OPENQASM 2.0; qreg q[1]; foo q[0];')

def test_noisy_import_and_density_matrix_replay():
    from Qsun.Qnoise import NoiseModel, depolarizing, density_matrix
    program = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; h q[0]; cx q[0], q[1];'
    model = NoiseModel(seed=0).add_all_qubit_error(depolarizing(1.0), ['CX'])
    noisy = from_qasm(program, noise=model)
    assert noisy.noise is model
    ideal = from_qasm(program)
    rho = density_matrix(ideal, model)                         # the imported gate log can be replayed with noise
    assert rho.fidelity(ideal) == pytest.approx(0.25)          # each qubit fully depolarized: I/4

def test_files(tmp_path):
    c = all_gates_circuit()
    filename = os.path.join(tmp_path, 'circuit.qasm')
    save_qasm(c, filename, version=3)
    assert unitary_distance(circuit_unitary(c), circuit_unitary(load_qasm(filename))) < 1e-9
    assert unitary_distance(circuit_unitary(c), circuit_unitary(from_qasm(filename))) < 1e-9

def test_against_qiskit():
    qiskit = pytest.importorskip('qiskit')
    from qiskit import QuantumCircuit, qasm2, qasm3
    from qiskit.circuit.random import random_circuit
    from qiskit.quantum_info import Statevector
    from Qsun.Qverify import cross_check
    # Qsun -> QASM -> Qiskit
    assert cross_check(all_gates_circuit())['agree']
    # Qiskit -> QASM 2 / 3 -> Qsun (random circuits with many gate kinds)
    for seed in range(25):
        qc = random_circuit(4, 6, max_operands=4, seed=seed)
        qc.remove_final_measurements()
        reference = Statevector(qc).reverse_qargs().data
        for dump in (qasm2.dumps, qasm3.dumps):
            c = from_qasm(dump(qc))
            assert abs(np.vdot(c.amplitude, reference))**2 == pytest.approx(1, abs=1e-9)

def test_lazy_import_for_large_programs():
    from Qsun.Qsimulator import Circuit, simulate
    lines = ['OPENQASM 2.0;', 'include "qelib1.inc";', 'qreg q[60];', 'creg c[60];', 'h q[0];']
    lines += [f'cx q[{k}], q[{k + 1}];' for k in range(59)] + ['measure q -> c;']
    c = from_qasm('\n'.join(lines), lazy=True)
    assert isinstance(c, Circuit) and c.qubit_num == 60 and len(c.visual) == 60
    assert len(c.qasm['measurements']) == 60
    assert simulate(c).chosen_method != 'state_vector'                 # 60-qubit GHZ without 2^60 amplitudes
    assert 'cx q[58], q[59];' in c.to_qasm()
    with pytest.raises(ValueError):
        from_qasm('OPENQASM 2.0; qreg q[1]; creg c[1]; measure q[0] -> c[0]; x q[0];', lazy=True)

def test_keyword_parameter_names_and_checks():                            # A1 and minor checks (Dec 09, 2026)
    c = from_qasm('OPENQASM 2.0;\ninclude "qelib1.inc";\ngate g(lambda) a { u1(lambda/2) a; }\nqreg q[1]; g(1.0) q[0];')
    assert c.visual[0][1] == 'P' and c.visual[0][2] == pytest.approx(0.5)
    for program in ('OPENQASM 2.0; qreg q[2]; rx(1) q[0], q[1];', 'OPENQASM 2.0; qreg q[2]; rx q[0];',
                    'OPENQASM 2.0; qreg q[2]; qreg q[1];', 'OPENQASM 2.0; qreg q[2]; cx q[0], q[0];'):
        with pytest.raises(ValueError):
            from_qasm(program)
    with pytest.raises(ValueError):
        evaluate('True')
