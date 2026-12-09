# The fits of the seven PDF sets to the ATLAS data, for the five data choices
# (see chi2.py), with the PDFs alone and with the PDFs and the FF together.
# Writes into results/:
#   fit_chi2.csv         chi^2 before the fit, after the fit of the PDFs alone
#                        and after the fit of the PDFs and the FF
# and for the fit of the PDFs and the FF:
#   fit_parameters.csv   the parameters with their uncertainties
#   fit_points.csv       the data points and the predictions before and after
#   fit_strange.csv      the strange sea x (s + sbar) / 2 at Q = 5 GeV before and after
#   fit_ff.csv           the charm to D*+ FF, z D(z) at the starting scale, before and after
# "lower" and "upper" in the tables are the ends of the uncertainty.
#
#   python3 analysis/fit.py

import numpy as np

import chi2
import predictions as pr
import profiling as pf

data_choices = ['eta', 'pt', 'eta+pt', 'eta-abs', 'eta-abs+pt']

ff = pf.read_ff_directions()

tables = {}
replica_tables = {}
strange = {}
for name in pf.sets:
    tables[name] = pr.read_table(name, scales=False)
    replica_tables[name] = pr.read_replica_table(name)
    strange[name] = pf.strange_sea(name)

chi2_rows = [['data', 'set', 'before', 'pdf', 'pdf_ff']]
parameter_rows = [['data', 'set', 'parameter', 'value', 'lower', 'upper']]
point_rows = [['data', 'set', 'point', 'atlas', 'before', 'before_lower', 'before_upper',
               'after', 'after_lower', 'after_upper']]
strange_rows = [['data', 'set', 'x', 'before', 'before_lower', 'before_upper',
                 'after', 'after_lower', 'after_upper']]
ff_rows = [['data', 'set', 'z', 'before', 'before_lower', 'before_upper',
            'after', 'after_lower', 'after_upper']]

for obs in data_choices:
    for name in pf.sets:
        m = pf.model(name, tables[name], replica_tables[name], obs, ff['weights'])
        npdf = m['npdf']

        # chi^2 before the fit and after the fit of the PDFs alone
        chi2_before = chi2.chi2(m['d'], m['t0'], m['cov'])
        theta_pdf, chi2_pdf = pf.fit(pf.without_ff(m))

        # the fit of the PDFs and the FF
        theta, chi2_min = pf.fit(m)
        v = pf.covariance_after(m, theta)
        chi2_rows.append([obs, name, chi2_before, chi2_pdf, chi2_min])
        print(obs, name, ' chi2 before', round(chi2_before, 2), ' PDF', round(chi2_pdf, 2),
              ' PDF + FF', round(chi2_min, 2))

        for k in range(len(theta)):
            lower, upper = pf.interval(m, k, theta, chi2_min)
            parameter_rows.append([obs, name, m['names'][k], theta[k], lower, upper])

        # the points. The uncertainty is the one from the PDF and FF
        # parameters. The part from the variation members of ATLASpdf21 is
        # not changed by the fit and is added in quadrature on each side
        before = m['t0']
        after = before + pf.shifted(m['up'], m['down'], theta)
        band_before = np.sqrt(np.sum(m['sym'] ** 2, axis=1))
        band_after = pf.band(m['sym'], v)
        var_down, var_up = pf.variation_part(name, m['members'])
        before_lower = before - pr.add_in_quadrature(band_before, var_down)
        before_upper = before + pr.add_in_quadrature(band_before, var_up)
        after_lower = after - pr.add_in_quadrature(band_after, var_down)
        after_upper = after + pr.add_in_quadrature(band_after, var_up)
        for i in range(len(before)):
            point_rows.append([obs, name, i, m['d'][i], before[i], before_lower[i], before_upper[i],
                               after[i], after_lower[i], after_upper[i]])

        # the strange sea, it depends on the PDF parameters only
        up, down, sym = pf.member_shifts(name, strange[name])
        before = strange[name][0]
        after = before + pf.shifted(up, down, theta[:npdf])
        band_before = np.sqrt(np.sum(sym ** 2, axis=1))
        band_after = pf.band(sym, v[:npdf, :npdf])
        var_down, var_up = pf.variation_part(name, strange[name])
        before_lower = before - pr.add_in_quadrature(band_before, var_down)
        before_upper = before + pr.add_in_quadrature(band_before, var_up)
        after_lower = after - pr.add_in_quadrature(band_after, var_down)
        after_upper = after + pr.add_in_quadrature(band_after, var_up)
        for i in range(len(pf.x_grid)):
            strange_rows.append([obs, name, pf.x_grid[i], before[i], before_lower[i], before_upper[i],
                                 after[i], after_lower[i], after_upper[i]])

        # the FF of D*, its two parameters are the last two
        phi = theta[npdf + 2:]
        before = ff['central']
        after = before + np.dot(phi, ff['e'])
        band_before = np.sqrt(np.sum(ff['e'] ** 2, axis=0))
        band_after = pf.band(ff['e'].T, v[npdf + 2:, npdf + 2:])
        for i in range(len(before)):
            ff_rows.append([obs, name, ff['z'][i], before[i], before[i] - band_before[i],
                            before[i] + band_before[i], after[i], after[i] - band_after[i],
                            after[i] + band_after[i]])

pf.write_csv('fit_chi2.csv', chi2_rows)
pf.write_csv('fit_parameters.csv', parameter_rows)
pf.write_csv('fit_points.csv', point_rows)
pf.write_csv('fit_strange.csv', strange_rows)
pf.write_csv('fit_ff.csv', ff_rows)
