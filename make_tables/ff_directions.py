# The two directions of the charm to D*+ FF that are the FF parameters of the
# fits. SKM18 has no error sets, so the directions are made from 100 replicas
# of the FF (LHAPDF set SKM18, member 0 is the central FF).
#
# A singular value decomposition of z D(z) of the replicas at the starting
# scale gives the directions, the first two are kept. Direction j is a sum
# over the replicas,
#   E_j(z) = sum_r w_jr * (z D_r(z) - average over the replicas)
# and one unit of E_j is one standard deviation of the replicas along it.
# With the same weights the fits get the shift of a prediction, from the
# predictions with the replicas in tables/predictions/SKM18/.
# Writes into tables/ff_directions/:
#   weights.csv   the weights w1, w2 of the 100 replicas
#   curves.csv    z, the central z D(z) and the two directions e1, e2
#
#   python3 make_tables/ff_directions.py

import csv
import math
import os

import numpy as np
import lhapdf

lhapdf.setVerbosity(0)

here = os.path.dirname(os.path.abspath(__file__))
out_dir = os.path.join(os.path.dirname(here), 'tables', 'ff_directions')

mu0 = 4.3011626     # starting scale of SKM18 in GeV (mu0^2 = 18.5 GeV^2)
z = np.arange(1, 1000) / 1000.

# z D(z) of the central FF and of the 100 replicas
zd = np.zeros((101, len(z)))
for m in range(101):
    member = lhapdf.mkPDF('SKM18', m)
    for i in range(len(z)):
        # the set holds D(z), so z D(z) is z times the value of LHAPDF
        zd[m][i] = z[i] * member.xfxQ(4, z[i], mu0)

replicas = zd[1:]
centered = replicas - replicas.mean(axis=0)
u, s, vt = np.linalg.svd(centered / math.sqrt(99), full_matrices=False)
# the sign of a direction is free, it is chosen positive where the direction is largest
for j in [0, 1]:
    largest = np.argmax(np.abs(vt[j]))
    if vt[j][largest] < 0:
        u[:, j] = -u[:, j]
weights = u.T[0:2] / math.sqrt(99)
e = np.dot(weights, centered)

share = (s[0] ** 2 + s[1] ** 2) / np.sum(s ** 2)
print('the two directions hold', round(100 * share, 3), '% of the variance of the replicas')

os.makedirs(out_dir, exist_ok=True)
f = open(os.path.join(out_dir, 'weights.csv'), 'w', newline='')
writer = csv.writer(f)
writer.writerow(['replica', 'w1', 'w2'])
for r in range(100):
    writer.writerow([r + 1, weights[0][r], weights[1][r]])
f.close()

f = open(os.path.join(out_dir, 'curves.csv'), 'w', newline='')
writer = csv.writer(f)
writer.writerow(['z', 'central', 'e1', 'e2'])
for i in range(len(z)):
    writer.writerow([z[i], zd[0][i], e[0][i], e[1][i]])
f.close()
print('written', out_dir)
