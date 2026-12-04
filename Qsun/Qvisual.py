# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Circuit visualization from the gate log wavefunction.visual
    - text_circuit : text drawing (unicode or ascii), gates packed into layers, angles shown, long circuits wrapped
    - draw_circuit : matplotlib figure (boxes, control dots, CNOT targets, swaps), matplotlib is imported only here

Log format (one entry per gate): [qubits..., 'NAME', extras...]
    extras: the angle of a parameterized gate (number) and/or {'controls': k} (the first k qubits are controls)
"""
import numbers
import numpy as np

_SINGLE = {'H', 'X', 'Y', 'Z', 'S', 'T', 'XS', 'RX', 'RY', 'RZ', 'P'}
_CONTROLLED = {'CRX': 'RX', 'CRY': 'RY', 'CRZ': 'RZ', 'CP': 'P'}
_NAMES = {'XS': '√X', 'ISWAP': 'iSWAP', 'SISWAP': '√iSWAP', 'O': 'Oracle', 'D': 'Diag'}
_ASCII_NAMES = {'XS': 'SX', 'ISWAP': 'iSWAP', 'SISWAP': 'SiSWAP', 'O': 'Oracle', 'D': 'Diag'}

_SYMBOLS = {'unicode': {'wire': '─', 'control': '●', 'target': '⊕', 'swap': '×', 'vertical': '│', 'cross': '┼'},
            'ascii': {'wire': '-', 'control': 'o', 'target': '+', 'swap': 'x', 'vertical': '|', 'cross': '|'}}

def format_angle(phi, style='unicode'):
    """angle as a multiple of pi when possible (pi/2, -3pi/4, ...), otherwise 2 decimals"""
    phi = complex(phi).real if isinstance(phi, numbers.Number) else float(phi)
    pi = 'π' if style == 'unicode' else 'pi'
    for d in [1, 2, 3, 4, 6, 8]:
        k = phi*d/np.pi
        if abs(k - round(k)) < 1e-9 and round(k) != 0:
            k = int(round(k))
            sign = '-' if k < 0 else ''
            num = '' if abs(k) == 1 else str(abs(k))
            return sign + num + pi + ('' if d == 1 else '/' + str(d))
    return '0' if abs(phi) < 1e-12 else f'{phi:.2f}'

def parse_entry(entry, style='unicode'):
    """one log entry -> dict(controls, targets, kind, label); kind: 'box', 'xor' (CNOT target) or 'swap'"""
    k = next(i for i, x in enumerate(entry) if isinstance(x, str))
    qubits = [int(q) for q in entry[:k]]
    name = entry[k]
    extras = entry[k+1:]
    angles = [x for x in extras if isinstance(x, numbers.Number) and not isinstance(x, bool)]
    meta = next((x for x in extras if isinstance(x, dict)), {})
    names = _NAMES if style == 'unicode' else _ASCII_NAMES
    label = names.get(name, name)
    if name in _CONTROLLED:
        label = _CONTROLLED[name]
    if angles and (name in _SINGLE or name in _CONTROLLED):
        label += '(' + format_angle(angles[0], style) + ')'
    if name in ('CX', 'CCX'):
        return {'controls': qubits[:-1], 'targets': qubits[-1:], 'kind': 'xor', 'label': ''}
    if name in _CONTROLLED:
        return {'controls': qubits[:1], 'targets': qubits[1:], 'kind': 'box', 'label': label}
    if name == 'OR':                                  # the box on the target is flipped if any of the dotted qubits is |1>
        return {'controls': qubits[:2], 'targets': qubits[2:], 'kind': 'box', 'label': 'OR'}
    if name == 'SWAP':
        return {'controls': [], 'targets': qubits, 'kind': 'swap', 'label': ''}
    if name == 'CSWAP':
        return {'controls': qubits[2:], 'targets': qubits[:2], 'kind': 'swap', 'label': ''}
    n_controls = int(meta.get('controls', 0))
    return {'controls': qubits[:n_controls], 'targets': qubits[n_controls:], 'kind': 'box', 'label': label}

def layers(visual, compact=True, style='unicode', span=True):
    """group the gates into columns: a gate goes to the first column after every gate it touches
    span = True (drawings): it occupies all wires between its lowest and highest qubit, because of the vertical line
    span = False (circuit depth): it only occupies the qubits it acts on"""
    ops = [parse_entry(e, style) for e in visual]
    columns = []
    level = {}
    whole = span
    for op in ops:
        qubits = op['controls'] + op['targets']
        span = range(min(qubits), max(qubits) + 1) if whole else qubits
        column = max((level.get(q, 0) for q in span), default=0) if compact else len(columns)
        while len(columns) <= column:
            columns.append([])
        columns[column].append(op)
        for q in span:
            level[q] = column + 1
    return columns

def text_circuit(visual, qubit_num, compact=True, style='unicode', measure=True, max_width=100):
    """text drawing of the circuit, returned as a string"""
    sym = _SYMBOLS[style]
    columns = layers(visual, compact, style)
    blocks = []                                     # every column: (wire cells, gap cells)
    for column in columns:
        cells = {}
        gaps = set()
        for op in column:
            qubits = op['controls'] + op['targets']
            low, high = min(qubits), max(qubits)
            for q in op['controls']:
                cells[q] = sym['control']
            for q in op['targets']:
                cells[q] = {'xor': sym['target'], 'swap': sym['swap']}.get(op['kind'], op['label'])
            for q in range(low + 1, high):
                cells.setdefault(q, sym['cross'])
            gaps.update(range(low, high))           # vertical line between wire q and q+1
        width = max(len(c) for c in cells.values()) + 2
        wires = []
        for q in range(qubit_num):
            if q in cells:
                c = cells[q]
                left = (width - len(c))//2
                wires.append(sym['wire']*left + c + sym['wire']*(width - len(c) - left))
            else:
                wires.append(sym['wire']*width)
        middle = (width - 1)//2                     # column of the control dots and of the vertical line
        spacers = [(' '*middle + sym['vertical'] + ' '*(width - middle - 1)) if q in gaps else ' '*width
                   for q in range(qubit_num - 1)]
        blocks.append((wires, spacers, width))
    names = [f'|Q_{q}>' for q in range(qubit_num)]
    pad = max((len(s) for s in names), default=0)
    prefix = [s.ljust(pad) + ' : ' for s in names]
    end = (sym['wire'] + 'M') if measure else ''
    # wrap long circuits into several blocks of columns
    chunks, current, size = [], [], 0
    for b in blocks:
        if current and max_width is not None and size + b[2] + len(prefix[0]) + len(end) > max_width:
            chunks.append(current)
            current, size = [], 0
        current.append(b)
        size += b[2]
    chunks.append(current)
    lines = []
    for ci, chunk in enumerate(chunks):
        last = ci == len(chunks) - 1
        for q in range(qubit_num):
            row = prefix[q] + sym['wire'] + ''.join(b[0][q] for b in chunk) + (end if last else sym['wire'] + '»')
            lines.append(row)
            if q < qubit_num - 1:
                lines.append(' '*len(prefix[q]) + ' ' + ''.join(b[1][q] for b in chunk))
        if not last:
            lines.append('')
    return '\n'.join(line.rstrip() for line in lines)

def draw_circuit(visual, qubit_num, compact=True, measure=True, scale=1.0, title=None):
    """matplotlib drawing of the circuit, return the figure"""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Circle
    columns = layers(visual, compact, 'unicode')
    widths = [max([0.55] + [0.11*len(op['label']) + 0.3 for op in col if op['kind'] == 'box']) for col in columns]
    gap = 0.25
    x, centers = 0.6, []
    for w in widths:
        centers.append(x + w/2)
        x += w + gap
    x_end = x + (0.6 if measure else 0.1)
    fig, ax = plt.subplots(figsize=(scale*max(4, 0.9*x_end + 0.8), scale*(0.6*qubit_num + 0.6)))
    colors = {'single': ('#E8EEF7', '#3B5B92'), 'rotation': ('#E9F3EA', '#3E7B47'),
              'multi': ('#FFF4E0', '#A86B12'), 'controlled': ('#F6E8F1', '#8A3A6E')}
    for q in range(qubit_num):
        ax.plot([0.3, x_end], [-q, -q], color='#444444', lw=1, zorder=0)
        ax.text(0.25, -q, f'$q_{{{q}}}$', ha='right', va='center', fontsize=11)
    for col, xc, w in zip(columns, centers, widths):
        for op in col:
            qubits = op['controls'] + op['targets']
            if len(qubits) > 1:
                ax.plot([xc, xc], [-min(qubits), -max(qubits)], color='#444444', lw=1.2, zorder=1)
            for q in op['controls']:
                ax.add_patch(Circle((xc, -q), 0.09, color='#222222', zorder=3))
            if op['kind'] == 'xor':
                for q in op['targets']:
                    ax.add_patch(Circle((xc, -q), 0.19, fc='white', ec='#222222', lw=1.3, zorder=3))
                    ax.plot([xc - 0.19, xc + 0.19], [-q, -q], color='#222222', lw=1.3, zorder=4)
                    ax.plot([xc, xc], [-q - 0.19, -q + 0.19], color='#222222', lw=1.3, zorder=4)
            elif op['kind'] == 'swap':
                for q in op['targets']:
                    ax.plot([xc - 0.12, xc + 0.12], [-q - 0.12, -q + 0.12], color='#222222', lw=1.6, zorder=4)
                    ax.plot([xc - 0.12, xc + 0.12], [-q + 0.12, -q - 0.12], color='#222222', lw=1.6, zorder=4)
            else:
                targets = op['targets']
                if op['controls']:
                    fc, ec = colors['controlled']
                elif len(targets) > 1:
                    fc, ec = colors['multi']
                elif '(' in op['label']:
                    fc, ec = colors['rotation']
                else:
                    fc, ec = colors['single']
                bw = 0.11*len(op['label']) + 0.3
                # one box per run of adjacent target qubits (a box never covers a qubit the gate does not act on)
                runs = []
                for q in sorted(targets):
                    if runs and q == runs[-1][-1] + 1:
                        runs[-1].append(q)
                    else:
                        runs.append([q])
                for run in runs:
                    top, bottom = -run[0] + 0.3, -run[-1] - 0.3
                    ax.add_patch(FancyBboxPatch((xc - bw/2, bottom), bw, top - bottom, boxstyle='round,pad=0.0,rounding_size=0.06',
                                                fc=fc, ec=ec, lw=1.3, zorder=2))
                    ax.text(xc, (top + bottom)/2, op['label'], ha='center', va='center', fontsize=9, zorder=5)
    if measure:
        for q in range(qubit_num):
            xm = x_end - 0.3
            ax.add_patch(FancyBboxPatch((xm - 0.22, -q - 0.22), 0.44, 0.44, boxstyle='round,pad=0.0,rounding_size=0.05',
                                        fc='#EEEEEE', ec='#444444', lw=1.1, zorder=2))
            ax.add_patch(matplotlib_arc(xm, -q - 0.08))
            ax.plot([xm, xm + 0.13], [-q - 0.08, -q + 0.12], color='#444444', lw=1, zorder=4)
    ax.set_xlim(0, x_end + 0.1)
    ax.set_ylim(-qubit_num + 0.4, 0.6)
    ax.set_aspect('equal')
    ax.axis('off')
    if title:
        ax.set_title(title)
    plt.tight_layout()
    return fig

def matplotlib_arc(x, y):
    """measurement meter arc"""
    from matplotlib.patches import Arc
    return Arc((x, y), 0.3, 0.3, theta1=0, theta2=180, color='#444444', lw=1, zorder=4)
