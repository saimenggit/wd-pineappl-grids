# Demo of the grids. Running it computes the cross section of W + D in the
# bins of |eta(l)| or pT(D) from the grids with the pineappl command, at the
# 15 scale points. It prints the pineappl commands and, for W- and W+, the
# cross section per bin in pb: at the central scale (central) and the lowest
# and the highest value of the scale points (lower, upper).
#
# Needs pineappl, the grids, and in LHAPDF the PDF set and the FF set.
#
#   python3 demo.py

import os
import subprocess

import numpy as np

repo_dir = os.path.dirname(os.path.abspath(__file__))
grid_dir = os.path.join(repo_dir, 'grids')      # folder with the grids

order = 'LO'                # LO, NLO or NNLO
obs = 'eta'                 # eta or pt
pdf = 'MSHT20nnlo_as118'    # any PDF set of LHAPDF
ff = 'DMesonFFs/2'          # charm part of the D* FF, the bottom part is member 3

pieces_of_order = {'LO': ['LO'], 'NLO': ['LO', 'dNLO'], 'NNLO': ['LO', 'dNLO', 'dNNLO']}

# the 15 scale points (xir, xif, xia), the central scale first
scale_points = [(1., 1., 1.), (0.5, 0.5, 0.5), (0.5, 0.5, 1.), (0.5, 1., 0.5), (0.5, 1., 1.),
                (1., 0.5, 0.5), (1., 0.5, 1.), (1., 1., 0.5), (1., 1., 2.), (1., 2., 1.),
                (1., 2., 2.), (2., 1., 1.), (2., 1., 2.), (2., 2., 1.), (2., 2., 2.)]

obs_name = {'eta': '|eta(l)|', 'pt': 'pT(D) in GeV'}
bin_labels = {'eta': ['0.0 - 0.5', '0.5 - 1.0', '1.0 - 1.5', '1.5 - 2.0', '2.0 - 2.5'],
              'pt': ['8 - 12', '12 - 20', '20 - 40', '40 - 80', '> 80']}
title = {'Wm': 'W-', 'Wp': 'W+'}


def convolve(piece, sign, xi):
    # runs pineappl for one grid and returns the cross section in the 5 bins
    gridfile = os.path.join(grid_dir, 'WD_' + piece + '_' + sign + '_' + obs + '.pineappl.lz4')
    # the PDF set for the two protons and the FF, +f marks the FF
    functions = pdf + ',' + pdf + ',' + ff + '+f'
    command = ['pineappl', 'convolve', '-i', gridfile, functions,
               '--xir', str(xi[0]), '--xif', str(xi[1]), '--xia', str(xi[2])]
    print(' '.join(command))
    output = subprocess.check_output(command, text=True)
    values = []
    for line in output.split('\n'):
        words = line.split()
        if len(words) > 0 and words[0].isdigit():
            values.append(float(words[-1]))
    return np.array(values)


def prediction(sign, xi):
    total = np.zeros(5)
    for piece in pieces_of_order[order]:
        total = total + convolve(piece, sign, xi)
    if sign == 'Wp':
        total = -1.0 * total    # the W+ grids give negative values (OS-SS FFs), hence a sign flip
    return total


print(order + ' cross section in pb in the bins of ' + obs_name[obs] + ', with ' + pdf + ' and ' + ff)

for sign in ['Wm', 'Wp']:
    print()
    values = []
    for xi in scale_points:
        values.append(prediction(sign, xi))
    values = np.array(values)
    lower = values.min(axis=0)
    upper = values.max(axis=0)

    print()
    print(title[sign])
    print('bin            lower   central     upper')
    for b in range(5):
        print('%-10s %9.4f %9.4f %9.4f' % (bin_labels[obs][b], lower[b], values[0][b], upper[b]))
