# Makes a prediction table from the grids with the pineappl command. Running it
# prints the pineappl commands and writes the table into results/predictions/,
# with the name and the columns of the tables in tables/predictions/: the cross
# section per bin in pb, one row for every PDF member, FF member, scale point,
# piece (LO, dNLO, dNNLO), W- or W+ and bin of |eta(l)| or pT(D).
#
#   table = 'members'    all members of the PDF set at the central scale    members_<pdf>.csv
#   table = 'scales'     member 0 at the 15 scale points                    scales_<pdf>.csv
#   table = 'replicas'   member 0 with the 100 replicas of the D* FF        SKM18/members_<pdf>.csv
#
# The tables in tables/predictions/ have the three pieces (order = 'NNLO').
#
# Needs pineappl, the grids, and in LHAPDF the PDF set and the FF set
# (DMesonFFs, for the replicas SKM18).
#
#   python3 make_tables/predictions.py

import csv
import os
import subprocess

import lhapdf

here = os.path.dirname(os.path.abspath(__file__))
repo_dir = os.path.dirname(here)
grid_dir = os.path.join(repo_dir, 'grids')      # folder with the grids
out_dir = os.path.join(repo_dir, 'results', 'predictions')

pdf = 'MSHT20nnlo_as118'    # any PDF set of LHAPDF
table = 'members'           # members, scales or replicas
order = 'LO'                # LO, NLO or NNLO

# PDF members for table = 'members': all members of the set. For the alphas
# sets only the members that are needed, e.g. members = [0]
members = range(lhapdf.getPDFSet(pdf).size)

pieces_of_order = {'LO': ['LO'], 'NLO': ['LO', 'dNLO'], 'NNLO': ['LO', 'dNLO', 'dNNLO']}

central_scale = (1, 1, 1)
# the 15 scale points (xir, xif, xia)
scale_points = [(1, 1, 1), (0.5, 0.5, 0.5), (0.5, 0.5, 1), (0.5, 1, 0.5), (0.5, 1, 1),
                (1, 0.5, 0.5), (1, 0.5, 1), (1, 1, 0.5), (1, 1, 2), (1, 2, 1),
                (1, 2, 2), (2, 1, 1), (2, 1, 2), (2, 2, 1), (2, 2, 2)]

ffset = 'DMesonFFs'
if table == 'members':
    filename = 'members_' + pdf + '.csv'
if table == 'scales':
    filename = 'scales_' + pdf + '.csv'
if table == 'replicas':
    ffset = 'SKM18'
    filename = os.path.join('SKM18', 'members_' + pdf + '.csv')


def convolve(member, ff, xi):
    # runs pineappl with every grid for one PDF member, one FF member and one
    # scale point and writes the bins into the table
    # the PDF member for the two protons and the FF, +f marks the FF
    pdfmember = pdf + '/' + str(member)
    functions = pdfmember + ',' + pdfmember + ',' + ffset + '/' + str(ff) + '+f'
    for piece in pieces_of_order[order]:
        for sign in ['Wm', 'Wp']:
            for obs in ['eta', 'pt']:
                gridfile = os.path.join(grid_dir, 'WD_' + piece + '_' + sign + '_' + obs + '.pineappl.lz4')
                command = ['pineappl', 'convolve', '-i', '--digits-abs', '15', gridfile, functions,
                           '--xir', str(xi[0]), '--xif', str(xi[1]), '--xia', str(xi[2])]
                print(' '.join(command))
                output = subprocess.check_output(command, text=True)
                for line in output.split('\n'):
                    words = line.split()
                    if len(words) > 0 and words[0].isdigit():
                        writer.writerow([pdf, member, ff, xi[0], xi[1], xi[2], piece, sign, obs,
                                         words[0], words[1], words[2], float(words[3])])


outfile = os.path.join(out_dir, filename)
os.makedirs(os.path.dirname(outfile), exist_ok=True)
f = open(outfile, 'w', newline='')
writer = csv.writer(f)
writer.writerow(['set', 'member', 'ff', 'xir', 'xif', 'xia', 'piece', 'sign', 'obs', 'bin', 'low', 'high', 'value'])

# members of DMesonFFs: 2, 3 for D* (SKM18) and 4, 5 for D (SMSKA19), charm and bottom.
# 0, 1 are AKSRV17 for D*, for the FF uncertainty, only needed with member 0 of the PDF set
if table == 'members':
    for member in members:
        for ff in [2, 3, 4, 5]:
            convolve(member, ff, central_scale)
        if member == 0:
            for ff in [0, 1]:
                convolve(member, ff, central_scale)

if table == 'scales':
    for xi in scale_points:
        for ff in [2, 3, 4, 5]:
            convolve(0, ff, xi)

# member 0 of SKM18 is the central FF, 1 to 100 are the replicas
if table == 'replicas':
    for replica in range(101):
        convolve(0, replica, central_scale)

f.close()
print('written', outfile)
