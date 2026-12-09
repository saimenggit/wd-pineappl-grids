# Functions for the fits (profiling) of the PDFs and the FF to the ATLAS data.
#
# The prediction for the data points depends on the parameters like
#   t = t0 + sum_k theta_k * shift_k + sum_l phi_l * B_l
# theta_k: one parameter for every eigenvector of the PDF set. For theta_k > 0
#          the shift is t(member 2k-1) - t0 and for theta_k < 0 it is
#          t0 - t(member 2k), so theta_k = +1 and -1 are the two members of the
#          eigenvector. A set with one member per eigenvector has the same
#          shift on both sides.
# phi_l:   two parameters for the FF of D and two for the FF of D*, along the
#          two directions of tables/ff_directions/. These are made from 100
#          replicas of SKM18 by make_tables/ff_directions.py.
# The fit minimizes
#   chi^2 = (d - t)^T C^-1 (d - t) + sum_k tol_k^2 theta_k^2 + sum_l phi_l^2
# where tol_k is the tolerance of the eigenvector.

import csv
import math
import os

import numpy as np
import lhapdf

import chi2
import predictions as pr

result_dir = os.path.join(pr.repo_dir, 'results')
ff_dir = os.path.join(pr.repo_dir, 'tables', 'ff_directions')

# the PDF sets that are fitted (LHAPDF names, NNPDF in the Hessian versions)
sets = ['MSHT20nnlo_as118', 'ATLASpdf21_T1', 'ABMP16als118_5_nnlo', 'NNPDF31_nnlo_as_0118_hessian',
        'NNPDF40_nnlo_as_01180_hessian', 'CT18ANNLO', 'CT25NNLO']

# number of eigenvectors of the sets
neigen = {'MSHT20nnlo_as118': 32, 'ATLASpdf21_T1': 21, 'ABMP16als118_5_nnlo': 29,
          'NNPDF31_nnlo_as_0118_hessian': 100, 'NNPDF40_nnlo_as_01180_hessian': 50,
          'CT18ANNLO': 29, 'CT25NNLO': 34}
# MSHT20, ATLASpdf21 and CT have two members for every eigenvector, ABMP16 and
# the Hessian versions of NNPDF have one
two_members = {'MSHT20nnlo_as118': True, 'ATLASpdf21_T1': True, 'ABMP16als118_5_nnlo': False,
               'NNPDF31_nnlo_as_0118_hessian': False, 'NNPDF40_nnlo_as_01180_hessian': False,
               'CT18ANNLO': True, 'CT25NNLO': True}

# tolerances of the 32 eigenvectors of MSHT20 for theta_k > 0 and for
# theta_k < 0 (arXiv:2012.04684, table 10)
msht_tplus = [3.75, 3.33, 2.58, 3.60, 3.00, 5.46, 4.37, 3.50,
              5.59, 3.58, 2.91, 1.71, 4.10, 1.50, 5.89, 0.52,
              2.54, 1.88, 2.18, 2.22, 5.36, 3.23, 2.43, 1.23,
              1.35, 2.51, 3.65, 1.92, 2.85, 3.92, 4.81, 4.27]
msht_tminus = [4.75, 2.56, 3.88, 2.90, 2.26, 4.79, 2.58, 3.50,
               3.64, 4.84, 4.94, 3.06, 4.14, 3.53, 2.83, 6.65,
               2.65, 2.38, 1.63, 3.97, 4.08, 2.97, 5.22, 4.43,
               3.11, 1.94, 5.51, 3.43, 1.83, 2.64, 3.62, 3.47]
# CT18A and CT25: Delta chi^2 = 100 at 90% CL. For members at 68% CL this is
# a tolerance of 10 / 1.645 (tolerance^2 = 37)
ct_tolerance = 10 / 1.6448536269514722

# the FF parameters, they come after the PDF parameters
ff_names = ['phi1_D', 'phi2_D', 'phi1_Dstar', 'phi2_Dstar']

# the strange sea is evaluated at Q = 5 GeV on this x grid
q_strange = 5.
x_grid = np.logspace(-5, math.log10(0.7), 100)


# the tables in results/

def write_csv(filename, rows):
    os.makedirs(result_dir, exist_ok=True)
    path = os.path.join(result_dir, filename)
    f = open(path, 'w', newline='')
    csv.writer(f).writerows(rows)
    f.close()
    print('written', path)


def read_csv(filename):
    # the rows of a table in results/, every row is a dictionary
    f = open(os.path.join(result_dir, filename))
    rows = list(csv.DictReader(f))
    f.close()
    return rows


def column(rows, obs, pdfname, name):
    # the numbers in the column name, for the rows of one data choice (obs)
    # and one PDF set
    values = []
    for row in rows:
        if row['data'] == obs and row['set'] == pdfname:
            values.append(float(row[name]))
    return np.array(values)


def parameter(rows, obs, pdfname, name):
    # one parameter of a fit from the rows of fit_parameters.csv: its value,
    # the lower end and the upper end of its uncertainty
    for row in rows:
        if row['data'] == obs and row['set'] == pdfname and row['parameter'] == name:
            return float(row['value']), float(row['lower']), float(row['upper'])


# the PDF members

def to_68(pdfname, values):
    # values[member][point]. The sets give their members at 68.27% CL (one
    # standard deviation), only CT18A (90%) and CT25 (68%) do not. For these
    # two the differences to member 0 are rescaled to 68.27%, with the factor
    # that LHAPDF uses for the uncertainty. Then theta_k = 1 is a shift at
    # 68% CL for every set.
    pdfset = lhapdf.getPDFSet(pdfname)
    if pdfname != 'CT18ANNLO' and pdfname != 'CT25NNLO':
        return values
    # the factor from a test: member 1 is different from member 0, its
    # uncertainty at 68.27% divided by the one at the CL of the set (-1)
    test = [0.] * pdfset.size
    test[1] = 1.
    factor = pdfset.uncertainty(test).errsymm_pdf / pdfset.uncertainty(test, -1).errsymm_pdf
    return values[0] + factor * (values - values[0])


def member_shifts(pdfname, values):
    # How a quantity values[member][point] moves along the eigenvectors, as
    # arrays [point][eigenvector]: up for theta_k > 0, down for theta_k < 0
    # and sym = (plus - minus) / 2 for the PDF uncertainty.
    n = neigen[pdfname]
    npoints = values.shape[1]
    up = np.zeros((npoints, n))
    down = np.zeros((npoints, n))
    sym = np.zeros((npoints, n))
    for k in range(n):
        if two_members[pdfname]:
            # members 1 and 2 belong to the first eigenvector, 3 and 4 to the second, ...
            plus = values[2 * k + 1]
            minus = values[2 * k + 2]
        else:
            # one member per eigenvector, the other side is its mirror image
            plus = values[k + 1]
            minus = 2 * values[0] - values[k + 1]
        up[:, k] = plus - values[0]
        down[:, k] = values[0] - minus
        sym[:, k] = (plus - minus) / 2
    return up, down, sym


def variation_part(pdfname, values):
    # The part of the PDF uncertainty from the variation members of ATLASpdf21
    # (model and parametrization). These are not fitted. Returns down, up,
    # zero for the other sets.
    pdfset = lhapdf.getPDFSet(pdfname)
    npoints = values.shape[1]
    down = np.zeros(npoints)
    up = np.zeros(npoints)
    for i in range(npoints):
        unc = pdfset.uncertainty(list(values[:, i]), -1)
        down[i] = unc.errminus_par
        up[i] = unc.errplus_par
    return down, up


def tolerances(pdfname):
    # tolerance of every eigenvector for theta_k > 0 and for theta_k < 0
    if pdfname == 'MSHT20nnlo_as118':
        return np.array(msht_tplus), np.array(msht_tminus)
    n = neigen[pdfname]
    if pdfname == 'CT18ANNLO' or pdfname == 'CT25NNLO':
        return ct_tolerance * np.ones(n), ct_tolerance * np.ones(n)
    return np.ones(n), np.ones(n)


def strange_sea(pdfname):
    # x (s + sbar) / 2 at Q = 5 GeV for every member of the set, array
    # [member][x], with the members at 68% CL
    members = lhapdf.getPDFSet(pdfname).mkPDFs()
    values = np.zeros((len(members), len(x_grid)))
    for m in range(len(members)):
        for i in range(len(x_grid)):
            # xfxQ is x times the PDF
            s = members[m].xfxQ(3, x_grid[i], q_strange)
            sbar = members[m].xfxQ(-3, x_grid[i], q_strange)
            values[m][i] = (s + sbar) / 2
    return to_68(pdfname, values)


# the FF directions

def read_ff_directions():
    # The two FF directions of tables/ff_directions/: the weights
    # w[direction][replica], z, the central z D(z) and the directions
    # e[direction][z]. phi_j = 1 is one standard deviation of the replicas
    # along direction j.
    w1 = []
    w2 = []
    f = open(os.path.join(ff_dir, 'weights.csv'))
    for row in csv.DictReader(f):
        w1.append(float(row['w1']))
        w2.append(float(row['w2']))
    f.close()

    z = []
    central = []
    e1 = []
    e2 = []
    f = open(os.path.join(ff_dir, 'curves.csv'))
    for row in csv.DictReader(f):
        z.append(float(row['z']))
        central.append(float(row['central']))
        e1.append(float(row['e1']))
        e2.append(float(row['e2']))
    f.close()
    return {'weights': np.array([w1, w2]), 'z': np.array(z), 'central': np.array(central),
            'e': np.array([e1, e2])}


def ff_shifts(table, replica_table, obs, weights):
    # The shift of the points of obs for the four FF parameters, array
    # [point][4]. For one direction B_j = sum_r w_jr * (t_r - average), where
    # t_r is the prediction with replica r. The points of D move with
    # phi1_D and phi2_D, the points of D* with phi1_Dstar and phi2_Dstar.
    values = []
    for replica in range(1, 101):
        values.append(chi2.theory_vector_replica(table, replica_table, replica, obs))
    values = np.array(values)
    centered = values - values.mean(axis=0)
    b = np.dot(centered.T, weights.T)       # [point][direction]

    species = chi2.species(obs)
    shifts = np.zeros((len(species), 4))
    for i in range(len(species)):
        if species[i] == 'D':
            shifts[i][0] = b[i][0]
            shifts[i][1] = b[i][1]
        else:
            shifts[i][2] = b[i][0]
            shifts[i][3] = b[i][1]
    return shifts


# the fit

def model(pdfname, table, replica_table, obs, weights):
    # Everything the fit needs for one PDF set and one data choice (obs), in
    # a dictionary: the data d and their covariance cov, the predictions of
    # the members, the shifts up, down, sym [point][parameter] and the
    # tolerances tplus, tminus.
    m = {}
    m['d'] = chi2.data_vector(obs)
    # the variation members of ATLASpdf21 are not fitted, they are added to
    # the covariance (zero for the other sets)
    m['cov'] = chi2.covariance(obs) + chi2.variation_covariance(pdfname, table, obs)

    values = []
    for member in range(pr.number_of_members(table)):
        values.append(chi2.theory_vector(table, member, obs))
    m['members'] = to_68(pdfname, np.array(values))
    m['t0'] = m['members'][0]
    up, down, sym = member_shifts(pdfname, m['members'])
    tplus, tminus = tolerances(pdfname)

    # the four FF parameters come after the PDF parameters. They have the
    # same shift on both sides and tolerance 1
    b = ff_shifts(table, replica_table, obs, weights)
    n = neigen[pdfname]
    npoints = len(m['d'])
    m['up'] = np.zeros((npoints, n + 4))
    m['up'][:, 0:n] = up
    m['up'][:, n:n + 4] = b
    m['down'] = np.zeros((npoints, n + 4))
    m['down'][:, 0:n] = down
    m['down'][:, n:n + 4] = b
    m['sym'] = np.zeros((npoints, n + 4))
    m['sym'][:, 0:n] = sym
    m['sym'][:, n:n + 4] = b
    m['tplus'] = np.concatenate([tplus, np.ones(4)])
    m['tminus'] = np.concatenate([tminus, np.ones(4)])

    m['npdf'] = n
    m['names'] = []
    for k in range(n):
        m['names'].append('theta' + str(k + 1))
    m['names'] = m['names'] + ff_names
    return m


def without_ff(m):
    # the same model with the PDF parameters only
    n = m['npdf']
    m_pdf = m.copy()
    m_pdf['up'] = m['up'][:, :n]
    m_pdf['down'] = m['down'][:, :n]
    m_pdf['sym'] = m['sym'][:, :n]
    m_pdf['tplus'] = m['tplus'][:n]
    m_pdf['tminus'] = m['tminus'][:n]
    m_pdf['names'] = m['names'][:n]
    return m_pdf


def side(theta, plus, minus):
    # for every parameter the value on its side of zero: plus where
    # theta_k >= 0 and minus where theta_k < 0. For the tolerances and for
    # the shifts [point][parameter]
    return np.where(theta >= 0, plus, minus)


def shifted(up, down, theta):
    # the change of a quantity for the parameters theta
    return np.dot(side(theta, up, down), theta)


def linear_fit(r, cov, s, t):
    # For fixed shifts s[point][parameter] and tolerances t the minimum of
    #   chi^2 = (r - s theta)^T C^-1 (r - s theta) + sum_k t_k^2 theta_k^2
    # is the solution of the linear equation
    #   (s^T C^-1 s + t^2) theta = s^T C^-1 r
    cinv_s = np.linalg.solve(cov, s)        # C^-1 s
    a = np.dot(s.T, cinv_s) + np.diag(t ** 2)
    b = np.dot(cinv_s.T, r)
    return np.linalg.solve(a, b)


def fit(m, fixed=-1, value=0.):
    # Minimizes chi^2. Returns the parameters and chi^2 at the minimum.
    # fixed, value: the parameter with number fixed is held at value (for the
    # scan), -1 means that all parameters are free.
    #
    # The shift and the tolerance of a parameter depend on its sign. So:
    # linear_fit with the shifts for the current signs, look at the new
    # signs, repeat until no sign changes anymore.
    keep = chi2.kept(len(m['d']))
    r = (m['d'] - m['t0'])[keep]
    cov = m['cov'][keep][:, keep]
    up = m['up'][keep]
    down = m['down'][keep]
    tplus = m['tplus']
    tminus = m['tminus']
    n = len(tplus)

    # start with the average of the two sides
    theta = linear_fit(r, cov, (up + down) / 2, (tplus + tminus) / 2)
    if fixed >= 0:
        theta[fixed] = value

    held = [False] * n      # parameters that are held at zero, see below
    flips = [0] * n         # how often the sign of a parameter has changed
    while True:
        s = side(theta, up, down)
        t = side(theta, tplus, tminus)

        # fit the parameters that are not fixed or held
        free = []
        for k in range(n):
            if k != fixed and not held[k]:
                free.append(k)
        rest = r
        new = np.zeros(n)
        if fixed >= 0:
            # the shift of the fixed parameter is taken off the data
            rest = r - s[:, fixed] * value
            new[fixed] = value
        new[free] = linear_fit(rest, cov, s[:, free], t[free])

        # A parameter whose sign changes for the second time jumps between
        # the two sides: the minimum is at zero, where the shift changes.
        # It is set to zero and held there
        changed = False
        for k in free:
            if (new[k] >= 0) != (theta[k] >= 0):
                changed = True
                flips[k] = flips[k] + 1
                if flips[k] >= 2:
                    held[k] = True
        theta = new
        if changed:
            continue

        # No sign has changed. A held parameter is set free again if chi^2
        # goes down when it leaves zero, with a small step to the better side
        res = r - shifted(up, down, theta)
        cinv_res = np.linalg.solve(cov, res)
        gain_plus = np.dot(up.T, cinv_res)
        gain_minus = -np.dot(down.T, cinv_res)
        released = False
        for k in range(n):
            if held[k] and (gain_plus[k] > 1e-12 or gain_minus[k] > 1e-12):
                if gain_plus[k] >= gain_minus[k]:
                    theta[k] = 1e-9
                else:
                    theta[k] = -1e-9
                held[k] = False
                released = True
        if not released:
            break

    t = side(theta, tplus, tminus)
    res = r - shifted(up, down, theta)
    chi2_data = float(np.dot(res, np.linalg.solve(cov, res)))
    penalty = float(np.sum(t ** 2 * theta ** 2))
    return theta, chi2_data + penalty


def covariance_after(m, theta):
    # Covariance matrix of the parameters after the fit, from the curvature of
    # chi^2 at the minimum. It is normalized such that it is the unit matrix
    # before the fit: the parameters are multiplied with their tolerances.
    keep = chi2.kept(len(m['d']))
    cov = m['cov'][keep][:, keep]
    s = side(theta, m['up'], m['down'])[keep]
    t = side(theta, m['tplus'], m['tminus'])
    v = np.linalg.inv(np.dot(s.T, np.linalg.solve(cov, s)) + np.diag(t ** 2))
    n = len(theta)
    for i in range(n):
        for j in range(n):
            v[i][j] = t[i] * v[i][j] * t[j]
    return v


def band(g, v):
    # Uncertainty of a quantity after the fit, sqrt(g^T v g) for every point.
    # g[point][parameter] are the shifts of the quantity that give its
    # uncertainty before the fit (sym), v is the matrix of covariance_after
    return np.sqrt(np.sum(np.dot(g, v) * g, axis=1))


# the uncertainty of one parameter

def rise(m, k, x, chi2_min):
    # Parameter k is held at x and the others are fitted again. Returns how
    # far chi^2 is above chi2_min + tolerance_k^2. Negative: x is inside the
    # interval of the parameter.
    theta, chi2_x = fit(m, k, x)
    if x >= 0:
        t = m['tplus'][k]
    else:
        t = m['tminus'][k]
    return chi2_x - chi2_min - t ** 2


def interval(m, k, theta, chi2_min):
    # Lower and upper end of the uncertainty of parameter k from a scan of
    # chi^2: the points where chi^2 has risen by tolerance_k^2 (by 1 for an
    # FF parameter). theta, chi2_min: the result of fit(m)
    ends = []
    for direction in [-1, 1]:
        # go outwards in steps of 0.05 until chi^2 is too high
        inside = theta[k]
        outside = theta[k] + direction * 0.05
        while rise(m, k, outside, chi2_min) < 0:
            inside = outside
            outside = outside + direction * 0.05
        # the end is between inside and outside, halve the distance 40 times
        for i in range(40):
            middle = (inside + outside) / 2
            if rise(m, k, middle, chi2_min) < 0:
                inside = middle
            else:
                outside = middle
        ends.append((inside + outside) / 2)
    return ends[0], ends[1]
