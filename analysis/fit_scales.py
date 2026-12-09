# The fits of the PDFs and the FF (see fit.py) repeated at the 15 scale points
# (xir, xif, xia). The scales are not fitted, the range of a result over the
# 15 points is its scale uncertainty.
# Only the prediction with member 0 is taken at the other scale. The shifts of
# the PDF members and of the FF directions are the ones at the central scale.
# Writes into results/:
#   scales_ff.csv        the four FF parameters at every scale point
#   scales_strange.csv   the strange sea x (s + sbar) / 2 at Q = 5 GeV after the fit
#
#   python3 analysis/fit_scales.py

import chi2
import predictions as pr
import profiling as pf

data_choices = ['eta', 'pt', 'eta+pt', 'eta-abs', 'eta-abs+pt']

scale_set = {'MSHT20nnlo_as118': 'MSHT20nnlo_as118', 'ATLASpdf21_T1': 'ATLASpdf21_T1',
             'ABMP16als118_5_nnlo': 'ABMP16als118_5_nnlo',
             'NNPDF31_nnlo_as_0118_hessian': 'NNPDF31_nnlo_as_0118',
             'NNPDF40_nnlo_as_01180_hessian': 'NNPDF40_nnlo_as_01180',
             'CT18ANNLO': 'CT18ANNLO', 'CT25NNLO': 'CT25NNLO'}

ff = pf.read_ff_directions()

tables = {}
replica_tables = {}
scale_tables = {}
strange = {}
for name in pf.sets:
    tables[name] = pr.read_table(name, scales=False)
    replica_tables[name] = pr.read_replica_table(name)
    scale_tables[name] = pr.read_table(scale_set[name])
    strange[name] = pf.strange_sea(name)

ff_rows = [['data', 'set', 'xir', 'xif', 'xia', 'phi1_D', 'phi2_D', 'phi1_Dstar', 'phi2_Dstar']]
strange_rows = [['data', 'set', 'xir', 'xif', 'xia', 'x', 'after']]

for obs in data_choices:
    for name in pf.sets:
        m = pf.model(name, tables[name], replica_tables[name], obs, ff['weights'])
        npdf = m['npdf']
        up, down, sym = pf.member_shifts(name, strange[name])
        central = chi2.theory_vector(scale_tables[name], 0, obs)
        for xi in pr.scale_points(scale_tables[name]):
            # the prediction at this scale point: t0 times the ratio to the central scale
            ratio = chi2.theory_vector(scale_tables[name], 0, obs, xi) / central
            m_xi = m.copy()
            m_xi['t0'] = m['t0'] * ratio
            theta, chi2_min = pf.fit(m_xi)

            ff_rows.append([obs, name, xi[0], xi[1], xi[2],
                            theta[npdf], theta[npdf + 1], theta[npdf + 2], theta[npdf + 3]])
            after = strange[name][0] + pf.shifted(up, down, theta[:npdf])
            for i in range(len(pf.x_grid)):
                strange_rows.append([obs, name, xi[0], xi[1], xi[2], pf.x_grid[i], after[i]])
        print(obs, name, 'done')

pf.write_csv('scales_ff.csv', ff_rows)
pf.write_csv('scales_strange.csv', strange_rows)
