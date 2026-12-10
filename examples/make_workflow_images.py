# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Workflow images of the example notebooks (one visual style for all of them)
    run from the examples/ folder:  python make_workflow_images.py
    every step box has the same layout: title (top), icon (middle), description (bottom)
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, Arc, Polygon, Wedge

BLUE, GREEN, ORANGE, PURPLE, GRAY, TEAL, RED = (('#E8EEF7', '#3B5B92'), ('#E9F3EA', '#3E7B47'), ('#FFF4E0', '#A86B12'),
                                                ('#F6E8F1', '#8A3A6E'), ('#EEEEEE', '#444444'), ('#E6F2F2', '#2A7070'),
                                                ('#F9E9E6', '#A8473A'))
PALETTE = [BLUE, GREEN, ORANGE, PURPLE, GRAY, TEAL, RED]
TITLE_SIZE, STEP_SIZE, TEXT_SIZE, NOTE_SIZE = 12.5, 9.5, 7.8, 7.4


# ---------------------------------------------------------------- icons (centre cx, cy; colour c; scale s)
def icon_circuit(ax, cx, cy, c, s=1.0):
    for dy in (0.1, -0.1):
        ax.plot([cx - 0.32*s, cx + 0.32*s], [cy + dy*s, cy + dy*s], color=c, lw=1.4, zorder=2)
    ax.add_patch(Rectangle((cx - 0.22*s, cy + 0.02*s), 0.16*s, 0.16*s, fc='white', ec=c, lw=1.4, zorder=3))
    ax.text(cx - 0.14*s, cy + 0.1*s, 'H', ha='center', va='center', fontsize=6.5*s, color=c, weight='bold', zorder=4)
    ax.add_patch(Circle((cx + 0.14*s, cy + 0.1*s), 0.035*s, color=c, zorder=3))
    ax.plot([cx + 0.14*s, cx + 0.14*s], [cy + 0.1*s, cy - 0.1*s], color=c, lw=1.4, zorder=2)
    ax.add_patch(Circle((cx + 0.14*s, cy - 0.1*s), 0.065*s, fc='white', ec=c, lw=1.4, zorder=3))
    ax.plot([cx + 0.075*s, cx + 0.205*s], [cy - 0.1*s, cy - 0.1*s], color=c, lw=1.2, zorder=4)
    ax.plot([cx + 0.14*s, cx + 0.14*s], [cy - 0.165*s, cy - 0.035*s], color=c, lw=1.2, zorder=4)

def icon_gate(ax, cx, cy, c, s=1.0, label='H'):
    ax.plot([cx - 0.3*s, cx + 0.3*s], [cy, cy], color=c, lw=1.4, zorder=2)
    ax.add_patch(Rectangle((cx - 0.12*s, cy - 0.12*s), 0.24*s, 0.24*s, fc='white', ec=c, lw=1.6, zorder=3))
    ax.text(cx, cy, label, ha='center', va='center', fontsize=9*s, color=c, weight='bold', zorder=4)

def icon_ket(ax, cx, cy, c, s=1.0, label='|0⟩'):
    ax.add_patch(Circle((cx, cy), 0.2*s, fc='white', ec=c, lw=1.6))
    ax.text(cx, cy, label, ha='center', va='center', fontsize=9.5*s, color=c, weight='bold')

def icon_symbol(ax, cx, cy, c, s=1.0, label='∇', size=15):
    ax.add_patch(Circle((cx, cy), 0.2*s, fc='white', ec=c, lw=1.6))
    ax.text(cx, cy - 0.01*s, label, ha='center', va='center', fontsize=size*s, color=c, weight='bold')

def icon_grid(ax, cx, cy, c, s=1.0):
    for i in range(3):
        for j in range(2):
            ax.add_patch(FancyBboxPatch((cx + (-0.3 + i*0.22)*s, cy + (-0.15 + j*0.17)*s), 0.16*s, 0.12*s,
                                        boxstyle='round,pad=0,rounding_size=0.02', fc=c if (i, j) == (0, 1) else 'white', ec=c, lw=1.3))

def icon_check(ax, cx, cy, c, s=1.0):
    ax.add_patch(Circle((cx, cy), 0.2*s, fc='white', ec=c, lw=1.6))
    ax.plot([cx - 0.1*s, cx - 0.025*s, cx + 0.11*s], [cy, cy - 0.08*s, cy + 0.09*s], color=c, lw=2.2, solid_capstyle='round')

def icon_stopwatch(ax, cx, cy, c, s=1.0):
    ax.add_patch(Circle((cx, cy - 0.02*s), 0.18*s, fc='white', ec=c, lw=1.6))
    ax.add_patch(Rectangle((cx - 0.035*s, cy + 0.16*s), 0.07*s, 0.05*s, color=c))
    ax.plot([cx, cx + 0.09*s], [cy - 0.02*s, cy + 0.07*s], color=c, lw=1.6, solid_capstyle='round')
    ax.add_patch(Circle((cx, cy - 0.02*s), 0.025*s, color=c))

def icon_memory(ax, cx, cy, c, s=1.0):
    ax.add_patch(FancyBboxPatch((cx - 0.17*s, cy - 0.12*s), 0.34*s, 0.24*s, boxstyle='round,pad=0,rounding_size=0.03', fc='white', ec=c, lw=1.6))
    for k in range(4):
        xx = cx + (-0.12 + k*0.08)*s
        ax.plot([xx, xx], [cy + 0.12*s, cy + 0.19*s], color=c, lw=1.4)
        ax.plot([xx, xx], [cy - 0.12*s, cy - 0.19*s], color=c, lw=1.4)
    ax.add_patch(Rectangle((cx - 0.08*s, cy - 0.05*s), 0.16*s, 0.1*s, color=c))

def icon_list(ax, cx, cy, c, s=1.0):
    for k in range(3):
        yy = cy + (0.12 - k*0.12)*s
        ax.add_patch(Rectangle((cx - 0.24*s, yy - 0.035*s), 0.07*s, 0.07*s, fc=c, ec=c))
        ax.plot([cx - 0.12*s, cx + (0.26 - 0.06*k)*s], [yy, yy], color=c, lw=1.6, solid_capstyle='round')

def icon_meter(ax, cx, cy, c, s=1.0):                     # measurement meter
    ax.add_patch(FancyBboxPatch((cx - 0.2*s, cy - 0.15*s), 0.4*s, 0.3*s, boxstyle='round,pad=0,rounding_size=0.04', fc='white', ec=c, lw=1.6))
    ax.add_patch(Arc((cx, cy - 0.08*s), 0.26*s, 0.26*s, theta1=15, theta2=165, color=c, lw=1.5))
    ax.plot([cx, cx + 0.1*s], [cy - 0.08*s, cy + 0.07*s], color=c, lw=1.6, solid_capstyle='round')

def icon_cycle(ax, cx, cy, c, s=1.0):                     # iterate / update
    ax.add_patch(Arc((cx, cy), 0.36*s, 0.36*s, theta1=20, theta2=170, color=c, lw=1.8))
    ax.add_patch(Arc((cx, cy), 0.36*s, 0.36*s, theta1=200, theta2=350, color=c, lw=1.8))
    for ang, d in [(20, -1), (200, -1)]:
        a = np.radians(ang)
        x, y = cx + 0.18*s*np.cos(a), cy + 0.18*s*np.sin(a)
        t = np.array([-np.sin(a), np.cos(a)])*d
        n = np.array([np.cos(a), np.sin(a)])
        tip = np.array([x, y]) + 0.07*s*t
        ax.add_patch(Polygon([tip, np.array([x, y]) + 0.05*s*n, np.array([x, y]) - 0.05*s*n], closed=True, color=c))

def icon_gear(ax, cx, cy, c, s=1.0):
    for k in range(8):
        a = k*np.pi/4
        ax.add_patch(Rectangle((cx + 0.17*s*np.cos(a) - 0.04*s, cy + 0.17*s*np.sin(a) - 0.04*s), 0.08*s, 0.08*s,
                               angle=np.degrees(a), rotation_point='center', color=c))
    ax.add_patch(Circle((cx, cy), 0.16*s, color=c))
    ax.add_patch(Circle((cx, cy), 0.07*s, color='white'))

def icon_eye(ax, cx, cy, c, s=1.0):
    xs = np.linspace(-0.25, 0.25, 50)*s
    ax.plot(cx + xs, cy + 0.13*s*np.cos(np.pi*xs/(0.5*s)), color=c, lw=1.6)
    ax.plot(cx + xs, cy - 0.13*s*np.cos(np.pi*xs/(0.5*s)), color=c, lw=1.6)
    ax.add_patch(Circle((cx, cy), 0.08*s, color=c))
    ax.add_patch(Circle((cx + 0.025*s, cy + 0.025*s), 0.022*s, color='white'))

def icon_magnifier(ax, cx, cy, c, s=1.0):
    ax.add_patch(Circle((cx - 0.04*s, cy + 0.04*s), 0.14*s, fc='white', ec=c, lw=1.8))
    ax.plot([cx + 0.06*s, cx + 0.19*s], [cy - 0.06*s, cy - 0.19*s], color=c, lw=3, solid_capstyle='round')

def icon_energy(ax, cx, cy, c, s=1.0):                     # energy levels of a Hamiltonian
    for k, (w, dy) in enumerate([(0.36, -0.15), (0.3, -0.02), (0.3, 0.06), (0.24, 0.16)]):
        ax.plot([cx - w/2*s, cx + w/2*s], [cy + dy*s, cy + dy*s], color=c, lw=2.2 if k == 0 else 1.4, solid_capstyle='round')
    ax.add_patch(Circle((cx, cy - 0.15*s), 0.035*s, color=c, zorder=3))

def icon_box_u(ax, cx, cy, c, s=1.0, label='U'):          # oracle / black box
    ax.add_patch(FancyBboxPatch((cx - 0.17*s, cy - 0.17*s), 0.34*s, 0.34*s, boxstyle='round,pad=0,rounding_size=0.04', fc=c, ec=c, lw=1.4))
    ax.text(cx, cy, label, ha='center', va='center', fontsize=10*s, color='white', weight='bold')

def icon_wave(ax, cx, cy, c, s=1.0):                      # interference
    xs = np.linspace(-0.3, 0.3, 80)*s
    ax.plot(cx + xs, cy + 0.06*s + 0.06*s*np.sin(2*np.pi*xs/(0.2*s)), color=c, lw=1.4, alpha=0.6)
    ax.plot(cx + xs, cy + 0.06*s + 0.06*s*np.sin(2*np.pi*xs/(0.2*s) + 0.6), color=c, lw=1.4, alpha=0.6)
    ax.plot(cx + xs, cy - 0.1*s + 0.11*s*np.sin(2*np.pi*xs/(0.2*s) + 0.3), color=c, lw=2)

def icon_graph(ax, cx, cy, c, s=1.0):                     # a small graph (Max-Cut, problem)
    pts = np.array([[-0.2, 0.12], [0.05, 0.18], [0.22, 0.0], [0.0, -0.17], [-0.2, -0.08]])*s + [cx, cy]
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (1, 3)]:
        ax.plot(*pts[[i, j]].T, color=c, lw=1.3, zorder=2)
    for k, p in enumerate(pts):
        ax.add_patch(Circle(p, 0.045*s, fc=c if k % 2 else 'white', ec=c, lw=1.4, zorder=3))

def icon_matrix(ax, cx, cy, c, s=1.0):                    # cost matrix / QUBO
    for i in range(4):
        for j in range(4):
            ax.add_patch(Rectangle((cx + (-0.18 + 0.09*j)*s, cy + (0.09 - 0.09*i)*s), 0.08*s, 0.08*s,
                                   color=c, alpha=0.9 if i == j else 0.3))

def icon_star(ax, cx, cy, c, s=1.0):
    ang = np.linspace(np.pi/2, np.pi/2 + 2*np.pi, 11)[:-1]
    r = np.where(np.arange(10) % 2 == 0, 0.2, 0.085)*s
    ax.add_patch(Polygon(np.c_[cx + r*np.cos(ang), cy + r*np.sin(ang)], closed=True, color=c))

def icon_scatter(ax, cx, cy, c, s=1.0):                   # data points of two classes
    rng = np.random.default_rng(3)
    for k in range(12):
        x, y = rng.uniform(-0.22, 0.22, 2)*s
        inside = x**2 + y**2 < (0.13*s)**2
        ax.add_patch(Circle((cx + x, cy + y), 0.028*s, fc=c if inside else 'white', ec=c, lw=1.1))

def icon_encode(ax, cx, cy, c, s=1.0):                    # x -> |phi(x)>
    ax.text(cx - 0.2*s, cy, 'x', ha='center', va='center', fontsize=9.5*s, color=c, weight='bold', style='italic')
    ax.add_patch(FancyArrowPatch((cx - 0.12*s, cy), (cx + 0.02*s, cy), arrowstyle='-|>', mutation_scale=8, lw=1.3, color=c))
    ax.text(cx + 0.17*s, cy, '|φ⟩', ha='center', va='center', fontsize=9*s, color=c, weight='bold')

def icon_network(ax, cx, cy, c, s=1.0):                   # classical learning (small neural network)
    layers = [[-0.12, 0.0, 0.12], [-0.06, 0.06], [0.0]]
    xs = [-0.22, 0.0, 0.22]
    for l in range(2):
        for y1 in layers[l]:
            for y2 in layers[l + 1]:
                ax.plot([cx + xs[l]*s, cx + xs[l + 1]*s], [cy + y1*s, cy + y2*s], color=c, lw=0.9, alpha=0.7)
    for l, ys in enumerate(layers):
        for y in ys:
            ax.add_patch(Circle((cx + xs[l]*s, cy + y*s), 0.04*s, fc='white', ec=c, lw=1.4, zorder=3))

def icon_target(ax, cx, cy, c, s=1.0):
    for r, fill in [(0.2, 'white'), (0.13, c), (0.065, 'white')]:
        ax.add_patch(Circle((cx, cy), r*s, fc=fill, ec=c, lw=1.4))

def icon_play(ax, cx, cy, c, s=1.0):
    ax.add_patch(Circle((cx, cy), 0.2*s, fc='white', ec=c, lw=1.6))
    ax.add_patch(Polygon([[cx - 0.06*s, cy - 0.1*s], [cx - 0.06*s, cy + 0.1*s], [cx + 0.1*s, cy]], closed=True, color=c))

def icon_entangled(ax, cx, cy, c, s=1.0):                 # two linked qubits
    ax.add_patch(Circle((cx - 0.1*s, cy), 0.13*s, fc='none', ec=c, lw=1.8))
    ax.add_patch(Circle((cx + 0.1*s, cy), 0.13*s, fc='none', ec=c, lw=1.8))
    ax.add_patch(Circle((cx - 0.1*s, cy), 0.035*s, color=c))
    ax.add_patch(Circle((cx + 0.1*s, cy), 0.035*s, color=c))

def icon_bars(ax, cx, cy, c, s=1.0):                      # cost counts
    for k, h in enumerate([0.14, 0.26, 0.2, 0.34]):
        ax.add_patch(Rectangle((cx + (-0.2 + 0.105*k)*s, cy - 0.17*s), 0.075*s, h*s, color=c))
    ax.plot([cx - 0.23*s, cx + 0.23*s], [cy - 0.17*s, cy - 0.17*s], color=c, lw=1.2)

def icon_scaling(ax, cx, cy, c, s=1.0):                   # polynomial vs exponential curves
    xs = np.linspace(0, 1, 40)
    ax.plot([cx - 0.22*s, cx - 0.22*s, cx + 0.24*s], [cy + 0.2*s, cy - 0.17*s, cy - 0.17*s], color=c, lw=1.2)
    ax.plot(cx - 0.2*s + 0.42*s*xs, cy - 0.15*s + 0.33*s*xs**4, color=c, lw=1.8)
    ax.plot(cx - 0.2*s + 0.42*s*xs, cy - 0.15*s + 0.13*s*xs, color=c, lw=1.4, ls='--')

def icon_balance(ax, cx, cy, c, s=1.0):                   # verdict / weighing
    ax.plot([cx, cx], [cy - 0.16*s, cy + 0.14*s], color=c, lw=1.6)
    ax.plot([cx - 0.22*s, cx + 0.22*s], [cy + 0.1*s, cy + 0.1*s], color=c, lw=1.6)
    ax.plot([cx - 0.09*s, cx + 0.09*s], [cy - 0.16*s, cy - 0.16*s], color=c, lw=1.8)
    for side in (-1, 1):
        ax.add_patch(Wedge((cx + side*0.17*s, cy - 0.01*s), 0.08*s, 180, 360, color=c))
        ax.plot([cx + side*0.17*s, cx + side*0.17*s], [cy - 0.01*s, cy + 0.1*s], color=c, lw=0.8)

def icon_chart(ax, cx, cy, c, s=1.0):                     # market data
    xs = np.array([-0.22, -0.13, -0.05, 0.03, 0.11, 0.21])*s
    ys = np.array([-0.1, 0.0, -0.05, 0.07, 0.03, 0.15])*s
    ax.plot([cx - 0.24*s, cx - 0.24*s, cx + 0.24*s], [cy + 0.19*s, cy - 0.17*s, cy - 0.17*s], color=c, lw=1.2)
    ax.plot(cx + xs, cy + ys, color=c, lw=1.8)

def icon_bell(ax, cx, cy, c, s=1.0):                      # probability distribution
    xs = np.linspace(-0.24, 0.24, 9)
    for x in xs:
        h = 0.32*np.exp(-x**2/(2*0.09**2))
        ax.add_patch(Rectangle((cx + (x - 0.022)*s, cy - 0.16*s), 0.044*s, h*s, color=c, alpha=0.85))
    ax.plot([cx - 0.27*s, cx + 0.27*s], [cy - 0.16*s, cy - 0.16*s], color=c, lw=1.2)

def icon_payoff(ax, cx, cy, c, s=1.0):                    # call payoff max(S - K, 0)
    ax.plot([cx - 0.24*s, cx - 0.24*s, cx + 0.24*s], [cy + 0.19*s, cy - 0.17*s, cy - 0.17*s], color=c, lw=1.2)
    ax.plot([cx - 0.2*s, cx + 0.0*s, cx + 0.22*s], [cy - 0.1*s, cy - 0.1*s, cy + 0.15*s], color=c, lw=2)

def icon_coin(ax, cx, cy, c, s=1.0):
    ax.add_patch(Circle((cx, cy), 0.2*s, fc=c, ec=c))
    ax.add_patch(Circle((cx, cy), 0.16*s, fc='none', ec='white', lw=1))
    ax.text(cx, cy - 0.005*s, '$', ha='center', va='center', fontsize=12*s, color='white', weight='bold')

def icon_subgraph(ax, cx, cy, c, s=1.0):                  # a sampled sub-network (kept nodes filled)
    pts = np.array([[-0.24, 0.12], [-0.06, 0.2], [0.14, 0.15], [0.25, -0.04], [0.06, -0.06], [-0.16, -0.12],
                    [0.08, -0.2]])*s + [cx, cy]
    kept = {1, 2, 4, 3}
    for i, j in [(0, 1), (1, 2), (2, 3), (1, 4), (2, 4), (4, 3), (0, 5), (5, 4), (4, 6), (3, 6)]:
        both = i in kept and j in kept
        ax.plot(*pts[[i, j]].T, color=c, lw=1.6 if both else 0.9, alpha=1 if both else 0.35, zorder=2)
    for k, p in enumerate(pts):
        ax.add_patch(Circle(p, 0.04*s, fc=c if k in kept else 'white', ec=c, lw=1.2, alpha=1 if k in kept else 0.5, zorder=3))

def icon_shield(ax, cx, cy, c, s=1.0):                    # error correction
    xs = np.array([-0.17, 0.17, 0.17, 0.0, -0.17])*s + cx
    ys = np.array([0.18, 0.18, -0.02, -0.2, -0.02])*s + cy
    ax.add_patch(Polygon(np.c_[xs, ys], closed=True, fc='white', ec=c, lw=1.8))
    ax.plot([cx - 0.08*s, cx - 0.015*s, cx + 0.09*s], [cy - 0.0*s, cy - 0.07*s, cy + 0.08*s], color=c, lw=2, solid_capstyle='round')

def icon_route(ax, cx, cy, c, s=1.0):                     # repeater chain: nodes linked by entangled pairs
    xs = np.array([-0.25, -0.08, 0.08, 0.25])*s + cx
    for k in range(3):
        ax.add_patch(Arc(((xs[k] + xs[k + 1])/2, cy), (xs[k + 1] - xs[k]), 0.2*s, theta1=0, theta2=180, color=c, lw=1.4))
    ax.plot([xs[0], xs[-1]], [cy - 0.12*s, cy - 0.12*s], color=c, lw=1.2, ls='--')
    for k, x in enumerate(xs):
        ax.add_patch(Circle((x, cy), 0.04*s, fc=c if k in (0, 3) else 'white', ec=c, lw=1.4, zorder=3))

def icon_spec(ax, cx, cy, c, s=1.0):                      # specification document
    ax.add_patch(FancyBboxPatch((cx - 0.14*s, cy - 0.19*s), 0.28*s, 0.38*s, boxstyle='round,pad=0,rounding_size=0.03', fc='white', ec=c, lw=1.6))
    for k in range(4):
        yy = cy + (0.11 - 0.07*k)*s
        ax.plot([cx - 0.09*s, cx + (0.09 - 0.03*(k % 2))*s], [yy, yy], color=c, lw=1.3)


# ---------------------------------------------------------------- layout helpers
def rbox(ax, x, y, w, h, fc, ec, lw=1.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.03,rounding_size=0.1', fc=fc, ec=ec, lw=lw))

def step_box(ax, x, y, w, h, title, icon, description, colors, icon_scale=1.0):
    fc, ec = colors
    rbox(ax, x, y, w, h, fc, ec)
    ax.text(x + w/2, y + h - 0.25, title, ha='center', va='center', fontsize=STEP_SIZE, weight='bold', color=ec)
    icon(ax, x + w/2, y + h/2 + 0.08, ec, icon_scale)
    ax.text(x + w/2, y + 0.32, description, ha='center', va='center', fontsize=TEXT_SIZE, color='#222222')

def flow(filename, title, steps, rows=None, rows_title=None, captions=None, loop=None):
    """a row of step boxes (title, icon, description) with optional captions, loop-back arrow and table rows
    steps: list of (title, icon function, description); rows: list of (name, [one cell per step])"""
    n = len(steps)
    gap, w, h = 0.27, (12.1 - (n - 1)*0.27)/n, 1.75
    centers = [0.2 + i*(w + gap) + w/2 for i in range(n)]
    rad = -0.15
    sag = abs(rad)*abs(centers[loop[0]] - centers[loop[1]])/2 if loop else 0     # depth of the loop-back arc
    top = 0.25 + (0.55 if captions else 0) + (sag + 0.55 if loop else 0) + (0.6 + 0.45*len(rows) if rows else 0)
    height = top + h + 0.7
    fig, ax = plt.subplots(figsize=(12.5, height*0.92), dpi=150)
    ax.set_xlim(0, 12.5); ax.set_ylim(0, height); ax.axis('off'); ax.set_aspect('equal')
    ax.text(6.25, height - 0.25, title, ha='center', fontsize=TITLE_SIZE, weight='bold')
    y = top
    for i, (t, icon, desc) in enumerate(steps):
        x = 0.2 + i*(w + gap)
        step_box(ax, x, y, w, h, t, icon, desc, PALETTE[i % len(PALETTE)])
        if i < n - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.02, y + h/2), (x + w + gap - 0.02, y + h/2), arrowstyle='-|>',
                                         mutation_scale=12, lw=1.3, color='#555555'))
    yy = y - 0.15
    if captions:
        for i, cap in enumerate(captions):
            ax.text(centers[i], yy - 0.25, cap, ha='center', va='center', fontsize=NOTE_SIZE, style='italic',
                    color=PALETTE[i % len(PALETTE)][1])
        yy -= 0.55
    if loop:
        a, b, label = loop
        ax.add_patch(FancyArrowPatch((centers[a], y - 0.05), (centers[b], y - 0.05), connectionstyle=f'arc3,rad={rad}',
                                     arrowstyle='-|>', mutation_scale=12, lw=1.4, color='#8A3A6E'))
        ax.text((centers[a] + centers[b])/2, y - 0.05 - sag - 0.25, label, ha='center', va='center', fontsize=8.5,
                style='italic', color='#8A3A6E')
        yy = y - 0.05 - sag - 0.45
    if rows:
        # first column shifted right just enough to clear the longest row label
        longest_name = max(len(name) for name, cells in rows)
        longest_cell = max(len(cells[0]) for name, cells in rows)
        offset = max(0.45, 0.45 + 0.105*longest_name + 0.034*longest_cell - centers[0]) if longest_cell else 0
        ax.text(0.2, yy - 0.2, rows_title, fontsize=9.5, weight='bold', color='#333333', va='center')
        for r, (name, cells) in enumerate(rows):
            ry = yy - 0.65 - r*0.45
            ax.add_patch(FancyBboxPatch((0.2, ry - 0.18), 12.1, 0.36, boxstyle='round,pad=0.0,rounding_size=0.06',
                                        fc='#F2F2F2' if r % 2 == 0 else '#FAFAFA', ec='none'))
            ax.text(0.3, ry, name, ha='left', va='center', fontsize=8.2, weight='bold', color='#333333')
            for i, cell in enumerate(cells):
                ax.text(centers[i] + (offset if i == 0 else 0), ry, cell, ha='center', va='center', fontsize=7.3,
                        color=PALETTE[i % len(PALETTE)][1])
    plt.savefig(filename, bbox_inches='tight', facecolor='white')
    plt.close(fig)


# ---------------------------------------------------------------- the images
def tutorial():
    flow('tutorial_workflow.png', 'How to use Qsun: from a circuit to an analyzed algorithm',
         [('1. Create', icon_ket, 'Qubit(n)\n|0...0⟩'),
          ('2. Apply gates', icon_gate, 'H, CNOT, RY(θ), ...\nUnitary, noise'),
          ('3. Look', icon_eye, 'visual_circuit(),\ndraw(), print_state()'),
          ('4. Measure', icon_meter, 'probabilities, shots,\n⟨Z⟩, ⟨P⟩'),
          ('5. Use', icon_gear, 'algorithms, QML,\noptimization, finance'),
          ('6. Analyze', icon_magnifier, 'entanglement, magic,\ncost, complexity')],
         captions=['Qcircuit, Qwave', 'Qgates, Qencodes, Qnoise', 'Qvisual', 'Qmeas',
                   'Qalgorithms, Qoptimization,\nQml, Qfinance', 'Qanalysis'])

def vqe():
    flow('vqe_workflow.png', 'Workflow: Variational Quantum Eigensolver with Qsun',
         [('1. Hamiltonian', icon_energy, 'H = -J Σ ZᵢZᵢ₊₁ - h Σ Xᵢ\n(data / formula)'),
          ('2. Ansatz', icon_circuit, 'RY(θ) layers + CNOT chain\nQubit(n), Qsun.Qgates'),
          ('3. Energy', icon_meter, 'E(θ) = ⟨ψ(θ)|H|ψ(θ)⟩\npauli_expectation'),
          ('4. Gradient', icon_symbol, 'parameter shift\n[E(θ+π/2) − E(θ−π/2)] / 2'),
          ('5. Update', icon_cycle, 'θ ← θ − η ∇E\n(Adam)')],
         loop=(4, 1, 'repeat until E(θ) converges  →  E(θ*) ≈ ground-state energy E₀'))

def algorithms():
    flow('algorithms_workflow.png', 'Workflow: quantum algorithms with Qsun.Qalgorithms',
         [('1. Initialize', icon_ket, 'Qubit(n)\n|0...0⟩'),
          ('2. Superposition', icon_gate, 'H on every qubit\n(Qgates.H)'),
          ('3. Oracle', icon_box_u, 'phase_oracle,\nCUnitary, Permutation'),
          ('4. Interference', icon_wave, 'IQFT or diffusion\nor H again'),
          ('5. Measure', icon_meter, 'measure_all,\nmeasure_register'),
          ('6. Post-process', icon_gear, 'continued fractions,\ngcd, argmax')],
         rows_title='Which steps each algorithm uses:',
         rows=[('Grover', ['yes', 'yes', 'phase_oracle', 'diffusion (repeat)', 'yes', 'argmax']),
               ('DJ / BV', ['yes', 'yes', 'function_oracle', 'H again', 'yes', 'read result']),
               ('QPE', ['+ eigenstate', 'counting reg.', 'CUnitary U^(2^k)', 'IQFT', 'counting reg.', 'phase = y / 2^t']),
               ('Shor', ['work = |1⟩', 'counting reg.', 'Permutation a^(2^k) mod N', 'IQFT', 'counting reg.', 'cont. fractions, gcd']),
               ('QMC', ['+ √p(x) state', 'counting reg.', 'CUnitary Q^(2^k)', 'IQFT', 'counting reg.', 'a = sin²(πy/2^t)'])])

def optimization():
    flow('optimization_workflow.png', 'Workflow: quantum optimization with Qsun.Qoptimization',
         [('1. Problem', icon_graph, 'Hamiltonian H or\nQUBO matrix Q'),
          ('2. Cost operator', icon_matrix, 'Pauli terms or\ndiagonal C(x)'),
          ('3. Evolution', icon_circuit, 'ansatz, QAOA layers,\nwalk, annealing'),
          ('4. Measure', icon_meter, '⟨H⟩, ⟨C⟩ or\nsampled bitstrings'),
          ('5. Update', icon_cycle, 'Adam, SPSA,\nthreshold update'),
          ('6. Solution', icon_star, 'ground energy or\nbest bitstring')],
         loop=(4, 2, 'repeat until converged'),
         rows_title='How each algorithm fills the steps:',
         rows=[('VQE', ['Heisenberg / TFIM', 'Pauli strings', 'RY-RZ + CNOT ansatz', '⟨H⟩', 'parameter shift + Adam', 'E₀, |ψ₀⟩']),
               ('QAOA', ['Max-Cut QUBO', 'diagonal C(x)', 'exp(-iγC) exp(-iβΣX)', '⟨C⟩', 'Adam (finite diff.)', 'best bitstring']),
               ('QWOA', ['constrained QUBO', 'C on feasible set', 'exp(-iγC) + quantum walk', '⟨C⟩', 'Adam', 'best feasible x']),
               ('GAS', ['QUBO', 'oracle C(x) < y', 'Grover iterations', 'sample x', 'y ← C(x) if better', 'minimum']),
               ('Anneal', ['QUBO', 'C(x) + mixer ΣX', 'H(s) = (1-s)Hx + sC', 'probabilities', '(fixed schedule)', 'ground state of C'])])

def ml():
    flow('ml_workflow.png', 'Workflow: quantum machine learning with Qsun.Qml',
         [('1. Data', icon_scatter, 'samples x,\nlabels / targets y'),
          ('2. Encoding', icon_encode, 'feature map |φ(x)⟩\n(Qsun.Qencodes, RY)'),
          ('3. Quantum part', icon_circuit, 'overlaps, trainable\ncircuit, reservoir, QPE'),
          ('4. Measure', icon_meter, 'kernel, ⟨Z⟩, ⟨ZZ⟩,\nphase register'),
          ('5. Learning', icon_network, 'SVM, ridge,\nAdam'),
          ('6. Model', icon_target, 'predict,\ntransform')],
         loop=(4, 2, 'trainable circuits: update θ'),
         rows_title='How each algorithm fills the steps:',
         rows=[('QSVC', ['circle dataset', 'qubit_encode, ZZ map', 'state overlaps', "K = |⟨φ|φ'⟩|²", 'SMO / LS-SVM / ridge', 'classifier']),
               ('QNN', ['circle, sin(x)', 'RY(x), re-uploading', 'trainable RY-RZ + CNOT', '⟨Z₀⟩', 'parameter shift + Adam', 'classifier / regressor']),
               ('QPCA', ['covariance ρ', 'purification of ρ', 'QPE of exp(2πiτρ)', 'eigenvalue peaks', 'eigenvector of peak', 'components']),
               ('QRC', ['time series s(t)', 'reset qubit 0 to s(t)', 'fixed random U', '⟨Zᵢ⟩, ⟨ZᵢZⱼ⟩', 'ridge readout', 'forecast'])])

def analysis():
    flow('analysis_workflow.png', 'Workflow: analyzing quantum algorithms with Qsun.Qanalysis',
         [('1. Algorithm', icon_circuit, 'QFT, Grover, Shor,\nVQE, QAOA, QNN ...'),
          ('2. Run in Qsun', icon_play, 'final state |ψ⟩\n+ gate log'),
          ('3. Resources', icon_entangled, 'entanglement,\ncoherence, magic'),
          ('4. Circuit cost', icon_bars, 'gates, depth,\nT-count'),
          ('5. Complexity', icon_scaling, 'simulation cost,\nqueries, scaling'),
          ('6. Verdict', icon_balance, 'where can a quantum\nadvantage come from?')],
         rows_title='Which tools answer each question:',
         rows=[('Resource theory', ['', '', 'entanglement_entropy,\nmeyer_wallach', '', '', 'no entanglement or\nno magic → easy']),
               ('', ['', '', 'stabilizer_renyi_entropy,\nl1_coherence', '', '', '']),
               ('Complexity theory', ['', '', '', 'circuit_resources', 'simulation_cost,\nquery_complexity', 'complexity_profile']),
               ('Variational circuits', ['', '', 'entangling_capability', 'expressibility', 'barren_plateau_scan,\nfit_scaling', 'trainable?']),
               ('Lie algebras', ['ansatz_generators', '', 'DynamicalLieAlgebra', '', 'dla_scan,\nlie_algebraic_variance', 'reachable?\nbarren plateau?'])])

def finance():
    flow('finance_workflow.png', 'Workflow: quantum finance with Qsun.Qfinance',
         [('1. Market data', icon_chart, 'S0, r, σ, T, μ, Σ,\ndefault probabilities'),
          ('2. Uncertainty', icon_bell, 'distribution loaded\nas √p on qubits'),
          ('3. Encode target', icon_payoff, 'payoff, loss or cost\n(rotation, QUBO)'),
          ('4. Algorithm', icon_circuit, 'amplitude estimation;\nQAOA, QWOA, VQE'),
          ('5. Post-process', icon_gear, 'rescale, discount,\nbisection, sampling'),
          ('6. Answer', icon_coin, 'price, portfolio,\nVaR, CVaR')],
         rows_title='How each application fills the steps:',
         rows=[('Options', ['S0, K, r, σ, T', 'log-normal S_T', 'payoff max(S-K, 0)', 'amplitude estimation', '× max payoff, × e^(-rT)', 'option price']),
               ('Portfolio', ['μ, Σ, budget B', 'all portfolios', 'Markowitz QUBO', 'QAOA, QWOA, VQE, GAS', 'most probable portfolio', 'selected assets']),
               ('Market', ['weights, μ, Σ', 'normal loss L', 'indicator 1[L ≤ l]', 'amplitude estimation', 'bisection over l', 'VaR, CVaR']),
               ('Credit', ['p_k, ρ_k, LGD_k', 'Z + defaults', 'loss Σ LGD_k X_k', 'amplitude estimation', 'bisection', 'expected loss, VaR'])])

def comparison():
    fig, ax = plt.subplots(figsize=(12.5, 4.2), dpi=150)
    ax.set_xlim(0, 12.5); ax.set_ylim(0.6, 4.75); ax.axis('off'); ax.set_aspect('equal')
    ax.text(6.25, 4.55, 'Comparison method: one set of circuits, six simulators, five criteria', ha='center', fontsize=TITLE_SIZE, weight='bold')
    fc, ec = BLUE
    rbox(ax, 0.2, 0.75, 2.3, 3.25, fc, ec)
    ax.text(1.35, 3.7, '1. Same circuits', ha='center', va='center', fontsize=STEP_SIZE, weight='bold', color=ec)
    icon_circuit(ax, 1.35, 3.2, ec)
    ax.text(1.35, 2.45, 'layered RY-RZ-CNOT\nQFT of a basis state\nnoisy GHZ state\nBell state', ha='center', va='center', fontsize=TEXT_SIZE, color='#222222', linespacing=1.5)
    ax.text(1.35, 1.35, 'aligned conventions:\nqubit order, rotation sign,\ndepolarizing p', ha='center', va='center', fontsize=NOTE_SIZE, color=ec, style='italic', linespacing=1.4)
    fc, ec = GREEN
    rbox(ax, 3.05, 0.75, 3.55, 3.25, fc, ec)
    ax.text(4.825, 3.7, '2. Six simulators', ha='center', va='center', fontsize=STEP_SIZE, weight='bold', color=ec)
    icon_grid(ax, 6.2, 3.7, ec, 0.7)
    sims = [('Qsun 1.0', 'Python loops', GREEN), ('Qsun 2.0', 'NumPy, in place', GREEN), ('Qiskit Aer', 'C++, OpenMP', GRAY),
            ('PennyLane', 'NumPy, C++ Lightning', GRAY), ('Cirq', 'Python + NumPy', GRAY), ('Qulacs', 'C++, OpenMP', GRAY)]
    for i, (name, engine, (sfc, sec)) in enumerate(sims):
        yy = 3.22 - i*0.42
        ax.add_patch(FancyBboxPatch((3.2, yy - 0.16), 3.25, 0.32, boxstyle='round,pad=0,rounding_size=0.06', fc='white', ec=sec, lw=1.1))
        ax.text(3.3, yy, name, ha='left', va='center', fontsize=8.2, weight='bold', color=sec)
        ax.text(4.35, yy, engine, ha='left', va='center', fontsize=7.2, color='#333333')
    for x0, x1 in [(2.56, 3.0), (6.66, 7.1)]:
        ax.add_patch(FancyArrowPatch((x0, 2.375), (x1, 2.375), arrowstyle='-|>', mutation_scale=14, lw=1.5, color='#555555'))
    crit = [('3. Correctness', icon_check, ORANGE, 'state fidelity = 1\nnoisy ρ: max |Δρ|'),
            ('4. Speed', icon_stopwatch, PURPLE, '8-24 qubits,\nmany 4-qubit circuits'),
            ('5. Memory', icon_memory, TEAL, 'bytes to create\nan n-qubit register'),
            ('6. Gradients', icon_symbol, GRAY, 'parameter shift,\nbackprop, adjoint'),
            ('7. Features', icon_list, RED, 'API, noise, hardware,\nGPU, applications')]
    bw, bh, gx, gy = 1.68, 1.55, 0.1, 0.15
    for i, (title, icon, (cfc, cec), desc) in enumerate(crit):
        col, row = i % 3, i // 3
        x = 7.15 + col*(bw + gx) + (0.89 if row == 1 else 0)
        y = 2.45 - row*(bh + gy)
        rbox(ax, x, y, bw, bh, cfc, cec, 1.5)
        ax.text(x + bw/2, y + bh - 0.22, title, ha='center', va='center', fontsize=9, weight='bold', color=cec)
        icon(ax, x + bw/2, y + bh/2 + 0.07, cec, 0.85)
        ax.text(x + bw/2, y + 0.3, desc, ha='center', va='center', fontsize=7.2, color='#222222')
    plt.savefig('comparison_workflow.png', bbox_inches='tight', facecolor='white')
    plt.close(fig)


def network():
    flow('network_workflow.png', 'Workflow: quantum networks with Qsun.Qnetwork',
         [('1. Network', icon_graph, 'nodes = memories,\nlinks = pair sources'),
          ('2. Links', icon_entangled, 'heralded Werner pairs\nF, p = 10^(-αL/10)'),
          ('3. Protocols', icon_cycle, 'swap, purify,\nteleport, decohere'),
          ('4. Routing', icon_route, 'best path, repeater\nchain, cutoffs'),
          ('5. QEC', icon_shield, 'codes, decoder,\nerasures, distributed'),
          ('6. Sampling', icon_subgraph, 'small sub-network that\nkeeps what matters')],
         captions=['Qgraph', 'Qstates', 'Qprotocols', 'Qrouting', 'Qqec', 'Qsampling, Qmetrics'],
         rows_title='Questions each step answers:',
         rows=[('Communication', ['', 'F, rate', 'F after k swaps', 'end-to-end F, time', '', '']),
               ('Error correction', ['', 'Pauli + loss', 'teleportation channel', 'path channel', 'logical error rate', '']),
               ('Sampling', ['', '', '', 'route fidelities', 'QEC on the sample', 'what is preserved?'])])

def verification():
    flow('verification_workflow.png', 'Workflow: quantum verification with Qsun.Qverify',
         [('1. Specification', icon_spec, 'target state, unitary,\nchannel, algorithm law'),
          ('2. Device', icon_circuit, 'Qsun circuit,\nnoisy device (Qnoise)'),
          ('3. Access', icon_meter, 'full state (exact) or\nfinite shots (statistical)'),
          ('4. Estimate', icon_bell, 'fidelity, distance,\nconfidence interval'),
          ('5. Decide', icon_balance, 'accept / reject\nwith confidence 1 − δ'),
          ('6. Report', icon_check, 'VerificationResult,\ncross-check')],
         rows_title='Which tools each level uses:',
         rows=[('States', ['target |ψ⟩', 'Qsun gates', 'state / Pauli shots', 'fidelity, DFE, shadows', 'fidelity_test', 'report']),
               ('Circuits', ['reference', 'compiled', 'unitary / inputs', 'unitary_distance', 'circuit_equivalence', 'cross_check']),
               ('Channels', ['ideal U', 'NoiseModel', 'Choi matrix', 'process fidelity', 'diamond distance', '']),
               ('Algorithms', ['law (theory)', 'Qalgorithms', 'probabilities, shots', 'success probability', 'interval ∋ theory?', ''])])


if __name__ == '__main__':
    for make in [tutorial, vqe, algorithms, optimization, ml, analysis, finance, comparison, network, verification]:
        make()
        print('written:', make.__name__)
