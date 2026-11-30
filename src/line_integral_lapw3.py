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

Self-contained: numpy, scipy and the unchanged lapw3 of WIEN2k on PATH.  lapw3
lists one reflection per symmetry class; all_reflections adds the others.
line_integral_lapw3all.py does the same with lapw3_all, which lists them all itself.

Layout: the CORE first (all_reflections, line_integral), then reading
case.struct, the lapw3 run and main(), which calls them in order.

Usage (graphene: along c through the middle of a hexagon; a cylinder of 0.1 Å around c through a nucleus):
    python3 line_integral_lapw3.py --struct Graphene.struct --in2 Graphene.in2 \\
        --vcoul Graphene.vcoul_DFT --entry 0 0 -0.5 --exit 0 0 0.5
    python3 line_integral_lapw3.py --struct Graphene.struct --in2 Graphene.in2 \\
        --vcoul Graphene.vcoul_DFT --entry 1/3 2/3 -0.5 --exit 1/3 2/3 0.5 --radius 0.1
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.special import j1

BOHR = 0.529177210903          # bohr -> Å
RY_TO_V = 13.605693122994      # Ry -> V (potential energy of an electron -> potential)


# ═══════════════════════════════════════════════════════════════
# CORE: from the list of lapw3 to the integral along the line
#
#   all_reflections   F(G) for every reflection, from the one per symmetry class that lapw3 lists
#   line_integral     the Fourier sum integrated along the line (or averaged over the cylinder)
# ═══════════════════════════════════════════════════════════════

def all_reflections(listed, operations):
    """
    Every reflection with its F, from the one per symmetry class that lapw3 lists.

    An operation x' = M x + tau turns the listed reflection L into N = L M with
    F(N) = F(L) exp(2 pi i L·tau).  With the inversion centre at the origin 2 tau is a lattice vector
    (the inversion turns the operation into x' = M x - tau), so the factor is cos(2 pi L·tau) = +1 or -1.
    If two operations give N with different signs, N is forbidden by symmetry: F = 0.
    listed: {(h, k, l): F};  operations: list of (M, tau).   Returns {(h, k, l): F}.
    """
    hkl, F = np.array(list(listed)), np.array(list(listed.values()))
    F_of = {}
    for M, tau in operations:
        for N, value in zip(map(tuple, (hkl @ M).tolist()), F * np.round(np.cos(2 * np.pi * hkl @ tau))):
            if F_of.setdefault(N, value) != value:
                F_of[N] = 0.0
    return F_of


def line_integral(F_of, cell, entry, exit_, radius, s_max):
    """
    ∫ V_C ds from entry to exit [Ry·bohr] from the coefficients F(G) [Ry·bohr³] up to s_max [1/Å];
    for radius > 0 the mean over the cylinder.

    entry, exit_: fractional coordinates;  cell: rows a1, a2, a3 [bohr];  radius [bohr].
    In fractional coordinates G·r = 2 pi hkl·x.  G and -G together turn exp(i G·M) into
    cos(2 pi hkl·m), and sin(G·D/2) / (G·D/2) is numpy's sinc(hkl·d) (sinc contains the pi).
    """
    hkl, F = np.array(list(F_of)), np.array(list(F_of.values()))
    G = 2 * np.pi * np.linalg.norm(hkl @ np.linalg.inv(cell).T, axis=1)  # |G| [1/bohr]
    inside = G <= 4 * np.pi * s_max * BOHR                              # s = |G| / 4 pi
    hkl, F, G = hkl[inside], F[inside], G[inside]

    d = exit_ - entry
    length = np.linalg.norm(d @ cell)                                   # S [bohr]
    factor = np.cos(2 * np.pi * hkl @ ((entry + exit_) / 2)) * np.sinc(hkl @ d)
    if radius > 0:                                                      # the cylinder
        g_along = 2 * np.pi * (hkl @ d) / length                        # component of G along the line
        x = radius * np.sqrt(np.maximum(G ** 2 - g_along ** 2, 0))      # G⊥ R
        x_safe = np.where(x > 0, x, 1.0)                                # no division by zero at x = 0
        factor *= np.where(x > 0, 2 * j1(x_safe) / x_safe, 1.0)         # 2 J1(x)/x; at x = 0 its limit 1 (l'Hospital)
    return length / abs(np.linalg.det(cell)) * np.sum(F * factor)


# ═══════════════════════════════════════════════════════════════
# END OF CORE.  Below: reading case.struct, the lapw3 run, command line
# ═══════════════════════════════════════════════════════════════

def read_struct(path):
    """From case.struct: the lattice type, the cell vectors [bohr] as rows, the number of inequivalent
    atoms and the symmetry operations x' = M x + tau as (M, tau)."""
    lines = Path(path).read_text().splitlines()

    # line 4: a, b, c [bohr], alpha, beta, gamma [deg], 10 characters each; a along x, b in the xy plane
    a, b, c, alpha, beta, gamma = (float(lines[3][i:i + 10]) for i in range(0, 60, 10))
    al, be, ga = np.radians([alpha, beta, gamma])
    y3 = (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    cell = np.array([[a, 0, 0],
                     [b * np.cos(ga), b * np.sin(ga), 0],
                     [c * np.cos(be), c * y3, c * np.sqrt(np.sin(be) ** 2 - y3 ** 2)]])

    # every operation: three lines "M_row tau" (format 3I2,F10.8) and a line with its number
    i = next(i for i, line in enumerate(lines) if 'NUMBER OF SYMMETRY OPERATIONS' in line)
    operations = []
    for k in range(int(lines[i].split()[0])):
        rows = lines[i + 1 + 4 * k:i + 4 + 4 * k]
        operations.append((np.array([[int(r[j:j + 2]) for j in (0, 2, 4)] for r in rows]),
                           np.array([float(r[6:16]) for r in rows])))

    n_atoms = sum(line.startswith('ATOM') for line in lines)
    return lines[1][0], cell, n_atoms, operations


def run_lapw3(lapw3, struct_file, vcoul_file, in2_file, n_atoms, s_max):
    """Run lapw3 on the potential file in a temporary directory.  Returns {(h, k, l): F [Ry·bohr³]}."""
    with tempfile.TemporaryDirectory() as wd:
        wd = Path(wd)
        (wd / 'case.struct').symlink_to(Path(struct_file).resolve())
        shutil.copy(vcoul_file, wd / 'case.vcoul')          # a copy: lapw3 writes an end mark into this file
        # lapw3 takes the range of h, k, l from GMAX in case.in2 (the line after the atoms), not from s_max
        in2 = Path(in2_file).read_text().splitlines()
        in2[3 + n_atoms] = f" {max(20.0, 1.1 * 4 * np.pi * s_max * BOHR + 1.0):.1f}          GMAX"
        (wd / 'case.in2').write_text('\n'.join(in2) + '\n')
        (wd / 'lapw3.def').write_text("66,'case.output3','unknown','formatted',0\n"
                                      "4 ,'case.in2','old','formatted',0\n"
                                      "8 ,'case.vcoul','old','formatted',0\n"   # unit 8: normally the density
                                      "15,'case.tmp3','unknown','unformatted',0\n"
                                      "20,'case.struct','old','formatted',0\n")
        # the answers: s_max, then the normalisation.  ONE thread: lapw3 of WIEN2k 24.1 has a race in
        # USTPHX that can make every coefficient wrong.
        subprocess.run([lapw3, 'lapw3.def'], cwd=wd, input=f"{s_max:.4f}\nVAL\n", capture_output=True, text=True,
                       env=dict(os.environ, OMP_NUM_THREADS='1'))
        out = wd / 'case.output3'
        text = out.read_text(errors='replace') if out.exists() else ''
    if 'X - RAY STRUCTURFACTORS' not in text:
        sys.exit(f"Error: {lapw3} failed")

    # the list at the end of case.output3:   h k l   sin(theta)/lambda   F
    listed = {}
    for line in text[text.rindex('X - RAY STRUCTURFACTORS'):].splitlines():
        p = line.split()
        if len(p) == 5 and p[0].lstrip('-').isdigit():
            listed[(int(p[0]), int(p[1]), int(p[2]))] = float(p[4])
    return listed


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

    lattice, cell, n_atoms, operations = read_struct(args.struct)
    if lattice not in 'HP' or not any((M == -np.eye(3)).all() and not tau.any() for M, tau in operations):
        sys.exit("Error: only lattice types H and P with an inversion centre at the origin")
    entry, exit_ = np.array(args.entry, float), np.array(args.exit, float)

    for vcoul in args.vcoul:
        # lapw3 a little beyond s_max, so that no reflection on the sphere is missing; line_integral cuts at s_max
        listed = run_lapw3('lapw3', args.struct, vcoul, args.in2, n_atoms, 1.01 * args.smax)
        F_of = all_reflections(listed, operations)
        integral = line_integral(F_of, cell, entry, exit_, args.radius / BOHR, args.smax)   # [Ry·bohr]
        mean = F_of[(0, 0, 0)] / abs(np.linalg.det(cell))                                   # [Ry]
        print(f"{Path(vcoul).name}: {-integral * RY_TO_V * BOHR:.4f} V·Å   "
              f"(mean potential of the file {-mean * RY_TO_V:.4f} V)")              # Ry·bohr -> V·Å, V_s = -V_C


if __name__ == '__main__':
    main()
