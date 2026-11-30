#!/usr/bin/env python3
"""
line_integral_lapw3.py — the potential integrated along a straight line (or over a cylinder) between two points

An electron enters the crystal at --entry and leaves it at --exit.  The script
prints  ∫ V_s ds  along the straight line between the two points [V·Å]
(V_s = -V_C, zero as lapw0 defines it).  Any direction, any length.

lapw3 gives the Fourier coefficients F(G) of case.vcoul up to s_max:
    V_C(r) = 1/Ω · Σ_G F(G) exp(i G·r)
Every term is integrated along the line in closed form (M = middle of the line,
D = exit - entry, S = |D|):
    ∫ exp(i G·r) ds = S · exp(i G·M) · sin(G·D/2) / (G·D/2)

With --radius R: a cylinder around the line, its end faces centred on the two
points.  The result is the integral over the cylinder divided by pi R², i.e. the
line integral averaged over the cross-section.  Every term gets one more factor
    2 J1(G⊥ R) / (G⊥ R),   G⊥ = the part of G perpendicular to the line.

The sum is used as it is, cut at s_max.  Near a nucleus (V_C = -2Z/r) the result
therefore depends on s_max.  Only lattice types H and P with an inversion
centre at the origin.

Usage (graphene: along c through the middle of a hexagon; a cylinder of 0.1 Å around c through a nucleus):
    python3 line_integral_lapw3.py --struct Graphene.struct --in2 Graphene.in2 \\
        --vcoul Graphene.vcoul_DFT --entry 0 0 -0.5 --exit 0 0 0.5
    python3 line_integral_lapw3.py --struct Graphene.struct --in2 Graphene.in2 \\
        --vcoul Graphene.vcoul_DFT --entry 1/3 2/3 -0.5 --exit 1/3 2/3 0.5 --radius 0.1

Dependencies: numpy, scipy; lapw3 on PATH ($WIENROOT)
"""

import argparse
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.special import j1

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lapw5grid import BOHR, conventional_vectors_ang, read_struct                    # noqa: E402
from plot_kurasch_fig2_lapw3 import reflections_in_sphere                            # noqa: E402
from vcoul2tiff_lapw3 import all_reflections, read_operations, run_lapw3             # noqa: E402
from vcoul2tiff_ulm import RY_TO_V                                                   # noqa: E402


def line_factor(hkl, G, cell, entry, exit_, radius):
    """
    The integral of exp(i G·r) along the line divided by its length S, one number per reflection.

    In fractional coordinates G·r = 2 pi hkl·x.  G and -G together turn exp(i G·M) into
    cos(2 pi hkl·m), and sin(G·D/2) / (G·D/2) is numpy's sinc(hkl·d) (sinc contains the pi).
    G [1/bohr], cell [bohr], radius [bohr].
    """
    d = exit_ - entry
    factor = np.cos(2 * np.pi * hkl @ ((entry + exit_) / 2)) * np.sinc(hkl @ d)
    if radius > 0:                                                      # the cylinder
        g_along = 2 * np.pi * (hkl @ d) / np.linalg.norm(d @ cell)      # component of G along the line
        x = radius * np.sqrt(np.maximum(G ** 2 - g_along ** 2, 0)) + 1e-12   # G⊥ R; + 1e-12: 2 J1(x)/x = 1 at x = 0
        factor *= 2 * j1(x) / x
    return factor


def main():
    ap = argparse.ArgumentParser(description="Line (or cylinder) integral of the Coulomb potential between two points")
    ap.add_argument('--struct', required=True, help='case.struct')
    ap.add_argument('--in2', required=True, help='case.in2 (lapw3 reads it)')
    ap.add_argument('--vcoul', required=True, nargs='+', help='case.vcoul_DFT [case.vcoul_IAM ...]')
    ap.add_argument('--entry', type=Fraction, nargs=3, required=True, metavar=('X', 'Y', 'Z'),
                    help='where the electron enters, fractional coordinates of the conventional cell (1/3 allowed)')
    ap.add_argument('--exit', type=Fraction, nargs=3, required=True, metavar=('X', 'Y', 'Z'), help='where it leaves')
    ap.add_argument('--radius', type=float, default=0.0, help='radius of a cylinder around the line [Å] (default 0: the line)')
    ap.add_argument('--smax', type=float, default=6.0, help='largest sin(theta)/lambda [1/Å] (default 6)')
    args = ap.parse_args()

    struct = read_struct(args.struct)
    operations, has_inversion = read_operations(args.struct)
    if struct['lattice'][0].upper() not in 'HP' or not has_inversion:
        sys.exit("Error: only lattice types H and P with an inversion centre at the origin")
    cell = conventional_vectors_ang(struct) / BOHR                      # rows a1, a2, a3 [bohr]
    volume = abs(np.linalg.det(cell))                                   # [bohr³]
    entry, exit_ = np.array(args.entry, float), np.array(args.exit, float)
    length = np.linalg.norm((exit_ - entry) @ cell)                     # [bohr]

    for vcoul in args.vcoul:
        listed = run_lapw3(args.struct, vcoul, args.in2, len(struct['atoms']), 1.01 * args.smax, plane=None)
        hkl, F, G = reflections_in_sphere(all_reflections(listed, operations), cell, 4 * np.pi * args.smax * BOHR)
        integral = length / volume * np.sum(F * line_factor(hkl, G, cell, entry, exit_, args.radius / BOHR))
        mean = F[G == 0].sum() / volume                                 # [Ry]
        print(f"{Path(vcoul).name}: {-integral * RY_TO_V * BOHR:.4f} V·Å   "
              f"(mean potential of the file {-mean * RY_TO_V:.4f} V)")              # Ry·bohr -> V·Å, V_s = -V_C


if __name__ == '__main__':
    main()
