#!/usr/bin/env python3
"""
line_integral_lapw3.py — the potential integrated along a straight line, from the Fourier coefficients of case.vcoul

An electron enters the crystal at one point and leaves it at another.  This
script integrates the Coulomb potential along the straight line between the
two points:

    ∫ V_s ds   from --entry to --exit        [V·Å],  V_s = -V_C

The line may have any direction and any length.  It need not be a lattice
direction, and nothing has to repeat along it.

Method:
  1. lapw3, run on case.vcoul, prints F(G) = ∫_cell V_C(r) exp(-i G·r) d³r
     [Ry·bohr³] for the reflections up to sin(theta)/lambda = s_max (as in
     plot_kurasch_fig2_lapw3.py).  The potential is the Fourier sum
         V_C(r) = 1/Ω · Σ_G F(G) exp(i G·r).
  2. Every term of the sum is integrated along the line in closed form.  With
     M the middle of the line, D the vector from entry to exit and S = |D|:
         ∫ exp(i G·r) ds = S · exp(i G·M) · sin(G·D/2) / (G·D/2)
     No points on the line and no step width are needed.  If D is a lattice
     vector, only the reflections with G·D = 0 remain: the projection of
     vcoul2tiff_lapw3.py.
  3. With --radius R the line becomes a cylinder: the two points are the centres
     of its end faces, and the result is the mean of the line integral over
     the cross-section (the integral over the cylinder divided by pi R²).  In
     the sum that is one more factor for every term,
         2 J1(G⊥ R) / (G⊥ R),   G⊥ = the part of G perpendicular to the line.

The sum is used as it is, cut at s_max.  Near a nucleus (V_C = -2Z/r) the
result therefore depends on s_max; it grows like 4Z ln(s_max) on a line
through the nucleus.

Zero of the potential: as lapw0 defines it (the mean value F(0)/Ω is printed).
A different zero changes the integral by a constant times the length.

Limits (the script stops otherwise): lattice types H and P; a structure with
an inversion centre at the origin (as vcoul2tiff_lapw3.py).

Usage (graphene, along c through the middle of a hexagon, and an oblique line):
    python3 line_integral_lapw3.py --struct Graphene.struct --in2 Graphene.in2 \\
        --vcoul Graphene.vcoul_DFT --entry 0 0 -0.5 --exit 0 0 0.5
    python3 line_integral_lapw3.py --struct Graphene.struct --in2 Graphene.in2 \\
        --vcoul Graphene.vcoul_DFT --entry 0.1 0.2 -0.3 --exit 0.45 0.3 0.3

Arguments and where they come from:
    --struct     case.struct of the WIEN2k case
    --in2        case.in2 of the case; lapw3 reads it (it gets a copy with a
                 larger GMAX, see vcoul2tiff_lapw3.py)
    --vcoul      one or more Coulomb potential files (case.vcoul_DFT,
                 case.vcoul_IAM, see the README)
    --entry      X Y Z, where the electron enters: fractional coordinates of the
                 conventional cell, like the atom positions in case.struct
                 (fractions such as 1/3 are accepted)
    --exit       X Y Z, where it leaves
    --radius     R [Å]: mean over a cylinder of this radius around the line
                 (default 0, the line itself)
    --smax       largest sin(theta)/lambda of the reflections [1/Å] (default 6;
                 lapw3 then takes about a minute per file for graphene)

Dependencies: numpy, scipy; lapw3 on PATH ($WIENROOT)
"""

import argparse
import math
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

TWO_PI = 2 * math.pi


def integrated_terms(hkl, G, cell, entry, exit_, radius):
    """
    Step 2: for every reflection the integral of exp(i G·r) from entry to exit, divided by the length.

    In fractional coordinates G·r = 2 pi hkl·x, so with the middle m and the difference d of the two
    points:  exp(i G·M) = exp(2 pi i hkl·m)  and  sin(G·D/2) / (G·D/2) = sin(pi hkl·d) / (pi hkl·d),
    which is numpy's sinc(hkl·d).  The imaginary parts of G and -G cancel, the cosine remains.

    Step 3, radius > 0: the mean over a disc of that radius perpendicular to the line multiplies the
    term by 2 J1(x)/x with x = G⊥ · radius.  Along the line G has the component G·D / S, and
    G⊥² = G² - (G·D / S)².
    G [1/bohr], cell [bohr], radius [bohr].  Returns one number per reflection.
    """
    middle = (entry + exit_) / 2
    d = exit_ - entry
    terms = np.cos(TWO_PI * (hkl @ middle)) * np.sinc(hkl @ d)
    if radius > 0:
        g_along = TWO_PI * (hkl @ d) / np.linalg.norm(d @ cell)
        x = np.sqrt(np.maximum(G ** 2 - g_along ** 2, 0.0)) * radius
        not_zero = x > 1e-9
        terms[not_zero] *= 2 * j1(x[not_zero]) / x[not_zero]             # the factor is 1 for x = 0
    return terms


def main():
    ap = argparse.ArgumentParser(description="Line integral of the Coulomb potential between two points, "
                                             "from the lapw3 coefficients")
    ap.add_argument('--struct', required=True, help='case.struct')
    ap.add_argument('--in2', required=True, help='case.in2')
    ap.add_argument('--vcoul', required=True, nargs='+', help='case.vcoul_DFT [case.vcoul_IAM ...]')
    ap.add_argument('--entry', type=Fraction, nargs=3, required=True, metavar=('X', 'Y', 'Z'),
                    help='where the electron enters, fractional coordinates of the cell')
    ap.add_argument('--exit', type=Fraction, nargs=3, required=True, metavar=('X', 'Y', 'Z'),
                    help='where it leaves')
    ap.add_argument('--radius', type=float, default=0.0, help='radius of a cylinder around the line [Å] (default 0)')
    ap.add_argument('--smax', type=float, default=6.0, help='largest sin(theta)/lambda [1/Å]')
    args = ap.parse_args()

    # the crystal
    struct = read_struct(args.struct)
    if struct['lattice'][:1].upper() not in ('H', 'P'):
        sys.exit(f"Error: lattice type '{struct['lattice']}' is not supported (only H and P)")
    operations, has_inversion = read_operations(args.struct)
    if not has_inversion:
        sys.exit("Error: the structure has no inversion centre at the origin (lapw3c would be needed; not supported)")
    cell = conventional_vectors_ang(struct) / BOHR                # rows a1, a2, a3 [bohr]
    volume = abs(np.linalg.det(cell))                             # [bohr³]

    # the line
    entry = np.array([float(x) for x in args.entry])
    exit_ = np.array([float(x) for x in args.exit])
    length = np.linalg.norm((exit_ - entry) @ cell)               # [bohr]
    if length < 1e-9:
        sys.exit("Error: --entry and --exit are the same point")
    print(f"line: from {entry} to {exit_} (fractions of the cell), length {length * BOHR:.4f} Å")
    radius = args.radius / BOHR                                   # [bohr]
    if radius > 0:
        print(f"cylinder of radius {args.radius:g} Å around the line: mean over its cross-section")

    g_cut = 4 * np.pi * args.smax * BOHR                          # [1/bohr]

    to_volt_ang = -RY_TO_V * BOHR                                 # Ry·bohr -> V·Å, and V_s = -V_C
    for vcoul in args.vcoul:
        listed = run_lapw3(args.struct, vcoul, args.in2, len(struct['atoms']), 1.01 * args.smax, plane=None)
        hkl, F, G = reflections_in_sphere(all_reflections(listed, operations), cell, g_cut)
        terms = integrated_terms(hkl, G, cell, entry, exit_, radius)
        result = length / volume * np.sum(F * terms)
        print(f"{Path(vcoul).name}: lapw3 listed {len(listed)} reflections, {len(hkl)} used")
        print(f"    integral up to s_max = {args.smax:g} 1/Å:   {result * to_volt_ang:14.4f} V·Å")
        print(f"    mean potential of the file:     {-F[G < 1e-9].sum() / volume * RY_TO_V:14.4f} V   (zero as lapw0 defines it)")


if __name__ == '__main__':
    main()
