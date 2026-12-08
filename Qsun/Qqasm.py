# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 08, 2026

OpenQASM 2.0 / 3.0 import and export
    to_qasm(circuit, version=2)  : OpenQASM text of a Qsun circuit (from its gate log circuit.visual; also a lazy
                                   Qsun.Qsimulator.Circuit)
    save_qasm(circuit, filename) : the same, written to a file
    from_qasm(source)            : run an OpenQASM 2 or 3 program (text or file name) and return the Qsun Wavefunction
                                   (lazy=True: a Qsun.Qsimulator.Circuit for large programs)
    load_qasm(filename)          : the same for a file
    qasm_operations(source)      : the parsed program as a list of (gate, qubits, parameters) without running it

Conventions: Qsun's qubit 0 is the most significant bit of the state vector; in QASM q[0] is Qsun's qubit 0.
(Qiskit orders its state vectors the other way round: Statevector(...).reverse_qargs() matches Qsun.)

Export: H X Y Z S T Xsquare RX RY RZ Phase CNOT CCNOT CRX CRY CRZ CPhase SWAP CSWAP are standard gates (OR is
        written with X and CCX);
        ISWAP and SISWAP are written as gate definitions (qsun_iswap, qsun_siswap); one-qubit Unitary and
        singly-controlled one-qubit Unitary become u3 / cu3 (+ phase); other black-box gates (multi-qubit Unitary,
        Permutation, Diagonal, Oracle, Diffusion) have no QASM form and raise an error.
Import: qelib1.inc (with the usual extensions) and stdgates.inc gates, user gate definitions (expanded), several
        registers, broadcasting over registers, parameters with pi and sin/cos/tan/exp/ln/sqrt/asin/acos/atan,
        barrier, measure (mid-circuit measurements collapse the state when the qubit is used again), reset.
        Classical control (if, while, ...) and opaque gates are not supported.

References: A. W. Cross, L. S. Bishop, J. A. Smolin, J. M. Gambetta, arXiv:1707.03429 (OpenQASM 2.0);
            A. W. Cross et al., ACM Trans. Quantum Comput. 3, 12 (2022) (OpenQASM 3)
"""
import ast
import keyword
import math
import operator
import os
import re
import numpy as np

"""
export
"""
_SIMPLE = {'H': 'h', 'X': 'x', 'Y': 'y', 'Z': 'z', 'S': 's', 'T': 't', 'XS': 'sx', 'CX': 'cx', 'CCX': 'ccx',
           'SWAP': 'swap'}
_ROTATIONS = {'RX': 'rx', 'RY': 'ry', 'RZ': 'rz', 'CRX': 'crx', 'CRY': 'cry', 'CRZ': 'crz'}

_DEFINITIONS = {
    'qsun_iswap': 'gate qsun_iswap a, b {{ s a; s b; h a; cx a, b; cx b, a; h b; }}',
    'qsun_siswap': ('gate qsun_siswap a, b {{ h a; h b; cx a, b; rz(-pi/4) b; cx a, b; h a; h b; '
                    'rx(pi/2) a; rx(pi/2) b; cx a, b; rz(-pi/4) b; cx a, b; rx(-pi/2) a; rx(-pi/2) b; }}')}

def _angle(x):
    """angle as text: a simple multiple of pi when possible, else 17 significant digits"""
    x = float(np.real(x))
    for den in (1, 2, 3, 4, 6, 8, 16, 32, 64):
        num = x*den/math.pi
        if abs(num - round(num)) < 1e-12 and round(num) != 0:
            num = int(round(num))
            sign = '-' if num < 0 else ''
            num = abs(num)
            text = 'pi' if num == 1 else f'{num}*pi'
            return sign + (text if den == 1 else f'{text}/{den}')
    return repr(x)                                            # shortest text that gives back the same float

def zyz_angles(U):
    """U = exp(i alpha) u3(theta, phi, lambda); returns (theta, phi, lambda, alpha)"""
    U = np.asarray(U, dtype=complex)
    a, b = abs(U[0, 0]), abs(U[1, 0])
    theta = 2*math.atan2(b, a)
    if b < 1e-12:                                             # diagonal
        alpha = float(np.angle(U[0, 0]))
        return 0.0, 0.0, float(np.angle(U[1, 1])) - alpha, alpha
    if a < 1e-12:                                             # anti-diagonal
        alpha = float(np.angle(U[1, 0]))
        return math.pi, 0.0, float(np.angle(-U[0, 1])) - alpha, alpha
    alpha = float(np.angle(U[0, 0]))
    return theta, float(np.angle(U[1, 0])) - alpha, float(np.angle(-U[0, 1])) - alpha, alpha

def u3_matrix(theta, phi, lam):
    c, s = math.cos(theta/2), math.sin(theta/2)
    return np.array([[c, -np.exp(1j*lam)*s], [np.exp(1j*phi)*s, np.exp(1j*(phi + lam))*c]], dtype=complex)

def _export_entry(entry, version, used):
    """QASM statements (list of str) for one gate-log entry"""
    from Qsun.Qnoise.Qnoise_model import entry_qubits
    name, qubits = entry_qubits(entry)
    extras = entry[len(qubits) + 1:]
    meta = next((x for x in extras if isinstance(x, dict)), {})
    angles = [x for x in extras if isinstance(x, (int, float, complex, np.number)) and not isinstance(x, bool)]
    q = [f'q[{k}]' for k in qubits]
    phase_gate, cphase_gate = ('u1', 'cu1') if version == 2 else ('p', 'cp')
    if name in _SIMPLE:
        return [f"{_SIMPLE[name]} {', '.join(q)};"]
    if name in _ROTATIONS:
        return [f"{_ROTATIONS[name]}({_angle(angles[0])}) {', '.join(q)};"]
    if name == 'P':
        return [f"{phase_gate}({_angle(angles[0])}) {q[0]};"]
    if name == 'CP':
        return [f"{cphase_gate}({_angle(angles[0])}) {q[0]}, {q[1]};"]
    if name == 'CSWAP':                                        # log order: target_1, target_2, control
        return [f"cswap {q[2]}, {q[0]}, {q[1]};"]
    if name == 'OR':                                           # NOT(NOT a AND NOT b) on the target
        return [f"x {q[0]};", f"x {q[1]};", f"ccx {q[0]}, {q[1]}, {q[2]};", f"x {q[0]};", f"x {q[1]};", f"x {q[2]};"]
    if name in ('ISWAP', 'SISWAP'):
        gate = 'qsun_' + name.lower()
        used.add(gate)
        return [f"{gate} {q[0]}, {q[1]};"]
    if name == 'U' and 'matrix' in meta:
        M = np.asarray(meta['matrix'], dtype=complex)
        controls = meta.get('controls', 0)
        if M.shape == (2, 2) and controls == 0:
            theta, phi, lam, alpha = zyz_angles(M)
            out = [f"u3({_angle(theta)}, {_angle(phi)}, {_angle(lam)}) {q[0]};"]
            if version == 3 and abs(alpha) > 1e-12:
                out.append(f"gphase({_angle(alpha)});")
            return out
        if M.shape == (2, 2) and controls == 1:
            theta, phi, lam, alpha = zyz_angles(M)
            if version == 3:
                return [f"cu({_angle(theta)}, {_angle(phi)}, {_angle(lam)}, {_angle(alpha)}) {q[0]}, {q[1]};"]
            out = [f"cu3({_angle(theta)}, {_angle(phi)}, {_angle(lam)}) {q[0]}, {q[1]};"]
            if abs(alpha) > 1e-12:
                out.append(f"u1({_angle(alpha)}) {q[0]};")          # the global phase of U becomes a phase on the control
            return out
    raise ValueError(f"the gate {name} on {len(qubits)} qubits has no OpenQASM form (decompose it into standard gates)")

def to_qasm(circuit, version=2, measure=False, register='q'):
    """OpenQASM text of a Qsun circuit (its gate log); version 2 (qelib1.inc) or 3 (stdgates.inc)
    measure=True adds a measurement of every qubit into the classical register c"""
    if version not in (2, 3):
        raise ValueError("version must be 2 or 3")
    n = circuit.qubit_num
    used, body = set(), []
    for entry in circuit.visual:
        body.extend(_export_entry(entry, version, used))
    if register != 'q':
        body = [re.sub(r'\bq\[', register + '[', line) for line in body]
    if version == 2:
        lines = ['OPENQASM 2.0;', 'include "qelib1.inc";']
    else:
        lines = ['OPENQASM 3.0;', 'include "stdgates.inc";']
    lines += [_DEFINITIONS[g].format() for g in sorted(used)]
    if version == 2:
        lines.append(f'qreg {register}[{n}];')
        if measure:
            lines.append(f'creg c[{n}];')
    else:
        lines.append(f'qubit[{n}] {register};')
        if measure:
            lines.append(f'bit[{n}] c;')
    lines += body
    if measure:
        lines.append(f'measure {register} -> c;' if version == 2 else f'c = measure {register};')
    return '\n'.join(lines) + '\n'

def save_qasm(circuit, filename, version=2, measure=False):
    text = to_qasm(circuit, version, measure)
    with open(filename, 'w') as f:
        f.write(text)
    return text

"""
import: parser
"""
_FUNCTIONS = {'sin': math.sin, 'cos': math.cos, 'tan': math.tan, 'exp': math.exp, 'ln': math.log, 'log': math.log,
              'sqrt': math.sqrt, 'asin': math.asin, 'acos': math.acos, 'atan': math.atan, 'arcsin': math.asin,
              'arccos': math.acos, 'arctan': math.atan}
_CONSTANTS = {'pi': math.pi, 'π': math.pi, 'tau': 2*math.pi, 'τ': 2*math.pi, 'euler': math.e, 'ℇ': math.e}
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}

def evaluate(expression, variables=None):
    """value of a parameter expression such as '-3*pi/4' or 'theta/2 + sin(0.1)' (safe: no Python eval)"""
    # Updated on Wednesday Dec 09, 2026: QASM names that are Python keywords ('lambda' in qelib1.inc's cu1(lambda),
    # 'in', 'is', ...) gave a SyntaxError, and True / False were read as 1 / 0: they get a trailing '_' before parsing
    safe = lambda name: name + '_' if keyword.iskeyword(name) else name
    variables = {} if variables is None else {safe(k): v for k, v in variables.items()}
    text = re.sub(r'[^\W\d]\w*', lambda m: safe(m.group()), expression)
    text = text.replace('^', '**').replace('π', 'pi').replace('τ', 'tau').replace('ℇ', 'euler')
    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id in variables:
                return variables[node.id]
            if node.id in _CONSTANTS:
                return _CONSTANTS[node.id]
            name = node.id[:-1] if node.id.endswith('_') and keyword.iskeyword(node.id[:-1]) else node.id
            raise ValueError(f"unknown parameter '{name}'")
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS:
            return _FUNCTIONS[node.func.id](*[walk(a) for a in node.args])
        raise ValueError(f"unsupported expression: {expression}")
    return float(walk(ast.parse(text.strip(), mode='eval')))

def _split_top(text, sep=','):
    """split at separators that are not inside parentheses"""
    parts, depth, current = [], 0, ''
    for ch in text:
        if ch in '([':
            depth += 1
        elif ch in ')]':
            depth -= 1
        if ch == sep and depth == 0:
            parts.append(current)
            current = ''
        else:
            current += ch
    if current.strip():
        parts.append(current)
    return [p.strip() for p in parts]

_BUILTINS = {'id', 'i', 'x', 'y', 'z', 'h', 's', 'sdg', 't', 'tdg', 'sx', 'sxdg', 'rx', 'ry', 'rz', 'p', 'u1', 'phase',
             'u2', 'u3', 'u', 'U', 'cx', 'CX', 'cnot', 'cy', 'cz', 'ch', 'cp', 'cu1', 'cphase', 'crx', 'cry', 'crz',
             'cu3', 'cu', 'swap', 'cswap', 'ccx', 'toffoli', 'rxx', 'ryy', 'rzz', 'iswap', 'qsun_iswap',
             'qsun_siswap', 'gphase', 'csx', 'cs', 'csdg', 'ccz', 'c3x', 'c4x', 'c3sqrtx'}

# (number of parameters, number of qubits) of every built-in gate (Updated on Wednesday Dec 09, 2026)
_ARITY = {**{g: (0, 1) for g in ('id', 'i', 'x', 'y', 'z', 'h', 's', 'sdg', 't', 'tdg', 'sx', 'sxdg')},
          **{g: (1, 1) for g in ('rx', 'ry', 'rz', 'p', 'u1', 'phase')}, 'u2': (2, 1), 'u3': (3, 1), 'u': (3, 1),
          'U': (3, 1), **{g: (0, 2) for g in ('cx', 'CX', 'cnot', 'cy', 'cz', 'ch', 'swap', 'iswap', 'qsun_iswap',
                                              'qsun_siswap', 'csx', 'cs', 'csdg')},
          **{g: (1, 2) for g in ('cp', 'cu1', 'cphase', 'crx', 'cry', 'crz', 'rxx', 'ryy', 'rzz')}, 'cu3': (3, 2),
          'cu': (4, 2), **{g: (0, 3) for g in ('cswap', 'ccx', 'toffoli', 'ccz')}, 'c3x': (0, 4), 'c3sqrtx': (0, 4),
          'c4x': (0, 5), 'gphase': (1, 0)}

# relative-phase Toffoli gates of Qiskit's qelib1.inc (expanded like user definitions; a user definition wins)
_LIBRARY = '''
gate rccx a, b, c { u2(0, pi) c; u1(pi/4) c; cx b, c; u1(-pi/4) c; cx a, c; u1(pi/4) c; cx b, c; u1(-pi/4) c; u2(0, pi) c; }
gate rc3x a, b, c, d { u2(0, pi) d; u1(pi/4) d; cx c, d; u1(-pi/4) d; u2(0, pi) d; cx a, d; u1(pi/4) d; cx b, d;
                       u1(-pi/4) d; cx a, d; u1(pi/4) d; cx b, d; u1(-pi/4) d; u2(0, pi) d; u1(pi/4) d; cx c, d;
                       u1(-pi/4) d; u2(0, pi) d; }
'''

def _strip_comments(text):
    text = re.sub(r'/\*.*?\*/', ' ', text, flags=re.S)
    return re.sub(r'//[^\n]*', ' ', text)

def qasm_operations(source):
    """parse an OpenQASM 2 or 3 program: returns (number of qubits, list of operations, registers)
    operations: ('gate', name, [qubits], [parameters]) / ('measure', qubit, (creg, index)) / ('reset', qubit) /
                ('barrier', [qubits])"""
    if isinstance(source, str) and '\n' not in source and source.strip().endswith('.qasm') and os.path.exists(source):
        with open(source) as f:
            source = f.read()
    text = _strip_comments(source)
    gates = {}
    pattern = re.compile(r'gate\s+([A-Za-z_]\w*)\s*(\(([^)]*)\))?\s*([^{]*)\{([^}]*)\}', re.S)
    for m in list(pattern.finditer(_LIBRARY)) + list(pattern.finditer(text)):
        name = m.group(1)
        params = [p.strip() for p in (m.group(3) or '').split(',') if p.strip()]
        args = [a.strip() for a in m.group(4).split(',') if a.strip()]
        body = [s.strip() for s in m.group(5).split(';') if s.strip()]
        gates[name] = (params, args, body)
    text = pattern.sub(' ', text)
    if re.search(r'\bopaque\b', text):
        raise ValueError("opaque gates are not supported")
    qregs, cregs, n = {}, {}, 0
    ops = []

    def resolve(arg, registers):
        arg = arg.strip()
        m = re.fullmatch(r'([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]', arg)
        if m:
            name, k = m.group(1), int(m.group(2))
            if name not in registers:
                raise ValueError(f"unknown register '{name}'")
            offset, size = registers[name]
            if k >= size:
                raise ValueError(f"index {k} out of range for register '{name}'")
            return [offset + k]
        if arg in registers:
            offset, size = registers[arg]
            return list(range(offset, offset + size))
        raise ValueError(f"cannot read the operand '{arg}'")

    def expand(name, params, qubits, depth=0):
        if depth > 50:
            raise ValueError("gate definitions are nested too deeply (recursion?)")
        if name in gates and name not in ('qsun_iswap', 'qsun_siswap'):
            formal, args, body = gates[name]
            if len(formal) != len(params) or len(args) != len(qubits):
                raise ValueError(f"gate '{name}' called with the wrong number of parameters or qubits")
            values = dict(zip(formal, params))
            mapping = dict(zip(args, qubits))
            for statement in body:
                if statement.startswith('barrier'):
                    continue
                g, p, a = _call(statement)
                expand(g, [evaluate(x, values) for x in p], [mapping[x] for x in a], depth + 1)
            return
        if name not in _BUILTINS:
            raise ValueError(f"unknown gate '{name}'")
        if name in _ARITY and _ARITY[name] != (len(params), len(qubits)):    # Updated on Wednesday Dec 09, 2026
            raise ValueError(f"gate '{name}' takes {_ARITY[name][0]} parameter(s) and {_ARITY[name][1]} qubit(s), "
                             f"got {len(params)} and {len(qubits)}")
        if len(set(qubits)) != len(qubits):
            raise ValueError(f"gate '{name}' is applied to the same qubit twice")
        ops.append(('gate', name, list(qubits), list(params)))

    for statement in (s.strip() for s in text.split(';')):
        if not statement:
            continue
        head = statement.split()[0]
        if head in ('OPENQASM', 'include'):
            continue
        m = re.fullmatch(r'qreg\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]', statement)
        m3 = re.fullmatch(r'qubit\s*(\[\s*(\d+)\s*\])?\s+([A-Za-z_]\w*)', statement)
        if m or m3:
            name, size = (m.group(1), int(m.group(2))) if m else (m3.group(3), int(m3.group(2) or 1))
            if name in qregs:
                raise ValueError(f"the quantum register '{name}' is declared twice")
            qregs[name] = (n, size)
            n += size
            continue
        m = re.fullmatch(r'creg\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]', statement)
        m3 = re.fullmatch(r'bit\s*(\[\s*(\d+)\s*\])?\s+([A-Za-z_]\w*)', statement)
        if m or m3:
            name, size = (m.group(1), int(m.group(2))) if m else (m3.group(3), int(m3.group(2) or 1))
            if name in cregs:
                raise ValueError(f"the classical register '{name}' is declared twice")
            cregs[name] = size
            continue
        if head in ('if', 'while', 'for', 'def', 'defcal', 'cal', 'input', 'output', 'const', 'let', 'box', 'delay'):
            raise ValueError(f"'{head}' statements are not supported")
        m = re.fullmatch(r'measure\s+(.+?)\s*->\s*(.+)', statement)
        m3 = re.fullmatch(r'(.+?)\s*=\s*measure\s+(.+)', statement)
        if m or m3:
            qarg, carg = (m.group(1), m.group(2)) if m else (m3.group(2), m3.group(1))
            qubits = resolve(qarg, qregs)
            cname = re.match(r'\s*([A-Za-z_]\w*)', carg).group(1)
            cm = re.fullmatch(r'\s*[A-Za-z_]\w*\s*\[\s*(\d+)\s*\]\s*', carg)
            cbits = [int(cm.group(1))] if cm else list(range(len(qubits)))
            for q, c in zip(qubits, cbits):
                ops.append(('measure', q, (cname, c)))
            continue
        if head == 'measure':
            for q in resolve(statement[len('measure'):], qregs):
                ops.append(('measure', q, None))
            continue
        if head == 'reset':
            for q in resolve(statement[len('reset'):], qregs):
                ops.append(('reset', q))
            continue
        if head == 'barrier':
            continue
        name, params, args = _call(statement)
        values = [evaluate(p) for p in params]
        if name == 'gphase':
            ops.append(('gate', 'gphase', [], values))
            continue
        operands = [resolve(a, qregs) for a in args]
        width = max(len(o) for o in operands) if operands else 0
        for k in range(width):                                # broadcasting over whole registers
            expand(name, values, [o[k] if len(o) > 1 else o[0] for o in operands])
    return n, ops, {'qregs': qregs, 'cregs': cregs}

def _call(statement):
    """'name(p1, p2) a, b' -> (name, [p1, p2], [a, b])"""
    statement = statement.strip()
    m = re.match(r'([A-Za-z_]\w*)\s*', statement)
    if not m:
        raise ValueError(f"cannot parse '{statement}'")
    name, rest = m.group(1), statement[m.end():]
    params = []
    if rest.startswith('('):
        depth = 0
        for k, ch in enumerate(rest):
            depth += ch == '('
            depth -= ch == ')'
            if depth == 0:
                params = _split_top(rest[1:k])
                rest = rest[k + 1:]
                break
    return name, params, _split_top(rest)

"""
import: running the operations with Qsun gates
"""
def _apply(circuit, name, q, p):
    from Qsun import Qgates as G
    c, s = math.cos, math.sin
    if name in ('id', 'i'):
        return
    if name in ('x', 'y', 'z', 'h', 's', 't'):
        return getattr(G, name.upper())(circuit, q[0])
    if name == 'sx':
        return G.Xsquare(circuit, q[0])
    if name == 'sdg':
        return G.Phase(circuit, q[0], -math.pi/2)
    if name == 'tdg':
        return G.Phase(circuit, q[0], -math.pi/4)
    if name == 'sxdg':
        return G.Unitary(circuit, [q[0]], np.array([[1 - 1j, 1 + 1j], [1 + 1j, 1 - 1j]])/2)
    if name in ('rx', 'ry', 'rz'):
        return getattr(G, name.upper())(circuit, q[0], p[0])
    if name in ('p', 'u1', 'phase'):
        return G.Phase(circuit, q[0], p[0])
    if name == 'u2':
        return G.Unitary(circuit, [q[0]], u3_matrix(math.pi/2, p[0], p[1]))
    if name in ('u3', 'u', 'U'):
        return G.Unitary(circuit, [q[0]], u3_matrix(*p))
    if name in ('cx', 'CX', 'cnot'):
        return G.CNOT(circuit, q[0], q[1])
    if name == 'cy':
        return G.CUnitary(circuit, q[0], [q[1]], np.array([[0, -1j], [1j, 0]]))
    if name == 'cz':
        return G.CPhase(circuit, q[0], q[1], math.pi)
    if name == 'ch':
        return G.CUnitary(circuit, q[0], [q[1]], np.array([[1, 1], [1, -1]])/math.sqrt(2))
    if name in ('cp', 'cu1', 'cphase'):
        return G.CPhase(circuit, q[0], q[1], p[0])
    if name in ('crx', 'cry', 'crz'):
        return getattr(G, name.upper())(circuit, q[0], q[1], p[0])
    if name == 'cu3':
        return G.CUnitary(circuit, q[0], [q[1]], u3_matrix(*p))
    if name == 'cu':
        return G.CUnitary(circuit, q[0], [q[1]], np.exp(1j*p[3])*u3_matrix(*p[:3]))
    if name == 'swap':
        return G.SWAP(circuit, q[0], q[1])
    if name == 'cswap':
        return G.CSWAP(circuit, q[0], q[1], q[2])
    if name in ('ccx', 'toffoli'):
        return G.CCNOT(circuit, q[0], q[1], q[2])
    if name in ('csx', 'cs', 'csdg', 'ccz', 'c3x', 'c4x', 'c3sqrtx'):
        sx = np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]])/2
        matrix = {'csx': sx, 'cs': np.diag([1, 1j]), 'csdg': np.diag([1, -1j]), 'ccz': np.diag([1, -1]),
                  'c3x': np.array([[0, 1], [1, 0]]), 'c4x': np.array([[0, 1], [1, 0]]), 'c3sqrtx': sx}[name]
        return G.Unitary(circuit, [q[-1]], matrix, controls=q[:-1])
    if name in ('iswap', 'qsun_iswap'):
        return G.ISWAP(circuit, q[0], q[1])
    if name == 'qsun_siswap':
        return G.SISWAP(circuit, q[0], q[1])
    if name in ('rxx', 'ryy', 'rzz'):
        P = {'rxx': np.array([[0, 1], [1, 0]]), 'ryy': np.array([[0, -1j], [1j, 0]]), 'rzz': np.diag([1, -1])}[name]
        PP = np.kron(P, P)
        return G.Unitary(circuit, [q[0], q[1]], c(p[0]/2)*np.eye(4) - 1j*s(p[0]/2)*PP)
    if name == 'gphase':
        circuit.amplitude = circuit.amplitude*np.exp(1j*p[0])
        return
    raise ValueError(f"unknown gate '{name}'")

def from_qasm(source, seed=None, noise=None, lazy=False):
    """run an OpenQASM 2 or 3 program (text or .qasm file name) with Qsun gates and return the Wavefunction
    (final measurements are not applied: use Qsun.Qmeas on the result; their (qubit, classical bit) pairs are in
    circuit.qasm['measurements']). A qubit that is measured and then used again is collapsed (sampled with seed).
    noise: a Qsun.Qnoise.NoiseModel, its errors are applied after every gate (one quantum trajectory)
    lazy=True: return a Qsun.Qsimulator.Circuit (gate log only, no 2^n amplitudes), for large programs that
               Qsun.Qsimulator.simulate runs with the stabilizer, MPS or sparse simulators (final measurements only)"""
    from Qsun.Qcircuit import Qubit
    from Qsun.Qmeas import collapse_one, measure_one
    from Qsun.Qgates import X
    n, ops, registers = qasm_operations(source)
    if n == 0:
        raise ValueError("the program declares no qubits")
    if seed is not None:
        np.random.seed(seed)
    if lazy:
        from Qsun.Qsimulator import Circuit
        circuit = Circuit(n)
        measured_lazy = set()
        for op in ops:
            if op[0] == 'gate':
                if measured_lazy & set(op[2]):
                    raise ValueError("lazy=True supports final measurements only (a measured qubit is used again)")
                if op[1] != 'gphase':                         # a global phase changes nothing
                    _apply(circuit, op[1], op[2], op[3])
            elif op[0] == 'measure':
                measured_lazy.add(op[1])
            else:
                raise ValueError("lazy=True does not support reset")
        circuit.qasm = {'registers': registers, 'measurements': [(op[1], op[2]) for op in ops if op[0] == 'measure'],
                        'mid_circuit_outcomes': {}}
        return circuit
    circuit = Qubit(n, noise=noise)
    measured, measurements, outcomes = {}, [], {}
    def settle(qubits):
        for q in qubits:
            if q in measured:
                collapse_one(circuit, q)
                outcomes[measured.pop(q)] = int(measure_one(circuit, q)[1] > 0.5)
    for op in ops:
        if op[0] == 'gate':
            settle(op[2])
            _apply(circuit, op[1], op[2], op[3])
        elif op[0] == 'measure':
            measured[op[1]] = op[2] if op[2] is not None else ('meas', op[1])
            measurements.append((op[1], op[2]))
        elif op[0] == 'reset':
            collapse_one(circuit, op[1])
            measured.pop(op[1], None)
            if measure_one(circuit, op[1])[1] > 0.5:
                X(circuit, op[1])
    circuit.qasm = {'registers': registers, 'measurements': measurements, 'mid_circuit_outcomes': outcomes}
    return circuit

def load_qasm(filename, seed=None, noise=None, lazy=False):
    with open(filename) as f:
        return from_qasm(f.read(), seed, noise, lazy)
