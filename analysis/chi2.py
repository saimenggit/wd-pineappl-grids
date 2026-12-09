# The ATLAS data points, their covariance matrix and the chi^2 for the fits.
#
# The data choices (obs):
#   eta          normalized |eta(l)| of the four channels (4 x 5 bins), then
#                Rc(D) and Rc(D*): 22 points
#   pt           the same with normalized pT(D): 22 points
#   eta+pt       the 22 points of eta, then the 20 normalized pT(D) bins: 42 points
#   eta-abs      absolute |eta(l)| in pb, 4 x 5 bins: 20 points
#   eta-abs+pt   the 20 points of eta-abs, then the 20 normalized pT(D) bins: 40 points
# The channels are always in the order dplus, dminus, dstarplus, dstarminus.
#
# The five normalized bins of a channel add up to one, so the last bin of each
# channel is left out of the chi^2. This leaves 18, 18, 34, 20 and 36 points.
#
# Covariance of the absolute bins:
#   |eta(l)|  built from the breakdown of the systematic uncertainties. Every
#             named source is fully correlated over all bins and channels where
#             it appears, with the size (plus - minus) / 2. The statistical part
#             is the statistical covariance of ATLAS.
#   pT(D)     there is no breakdown, so the total covariance of ATLAS for each
#             D species is used. D and D* are uncorrelated.
# For the normalized bins and Rc the covariance is propagated with the Jacobian.
# ATLAS gives no correlation between |eta(l)| and pT(D), so for eta+pt and
# eta-abs+pt the matrix has two blocks.
#
# Rc in the data: with |eta(l)| the published values of ATLAS (0.965 and 0.980),
# with pT(D) the ratio of the sums of the absolute pT(D) bins.

import numpy as np

import atlas_data as ad
import predictions as pr

channels = ['dplus', 'dminus', 'dstarplus', 'dstarminus']
# the HEPData tables with the breakdown of the |eta(l)| uncertainties
breakdown_files = {'dplus': 'dplus_minus.yaml', 'dminus': 'dplus_plus.yaml',
                   'dstarplus': 'dstar_minus.yaml', 'dstarminus': 'dstar_plus.yaml'}
npoints = {'eta': 22, 'pt': 22, 'eta+pt': 42, 'eta-abs': 20, 'eta-abs+pt': 40}

# the points that go into the chi^2: the last normalized bin of each channel is
# left out, Rc (20, 21) and the absolute bins are all kept
keep_22 = [0, 1, 2, 3,  5, 6, 7, 8,  10, 11, 12, 13,  15, 16, 17, 18,  20, 21]              # eta, pt
keep_42 = keep_22 + [22, 23, 24, 25,  27, 28, 29, 30,  32, 33, 34, 35,  37, 38, 39, 40]     # eta+pt
keep_20 = [0, 1, 2, 3, 4,  5, 6, 7, 8, 9,  10, 11, 12, 13, 14,  15, 16, 17, 18, 19]         # eta-abs
keep_40 = keep_20 + [20, 21, 22, 23,  25, 26, 27, 28,  30, 31, 32, 33,  35, 36, 37, 38]     # eta-abs+pt


def breakdown():
    # reads the four breakdown tables
    # returns the 20 absolute |eta(l)| bins and a dictionary source -> its shift of the 20 bins
    values = np.zeros(20)
    shifts = {}
    i = 0       # counts the 20 bins
    for channel in channels:
        table = ad.read_yaml(breakdown_files[channel])
        for entry in table['dependent_variables'][1]['values']:
            values[i] = entry['value']
            for err in entry['errors']:
                if err['label'] == 'stat':
                    continue    # the statistical part comes from the covariance of ATLAS
                if 'symerror' in err:
                    plus = err['symerror']
                    minus = -err['symerror']
                else:
                    plus = err['asymerror']['plus']
                    minus = err['asymerror']['minus']
                if err['label'] not in shifts:
                    shifts[err['label']] = np.zeros(20)
                shifts[err['label']][i] = (plus - minus) / 2
            i = i + 1
    return values, shifts


def points_from_absolute(a):
    # the 22 points (20 normalized bins, Rc(D), Rc(D*)) from the 20 absolute bins
    s1 = np.sum(a[0:5])         # W-D+
    s2 = np.sum(a[5:10])        # W+D-
    s3 = np.sum(a[10:15])       # W-D*+
    s4 = np.sum(a[15:20])       # W+D*-
    points = np.zeros(22)
    points[0:5] = a[0:5] / s1
    points[5:10] = a[5:10] / s2
    points[10:15] = a[10:15] / s3
    points[15:20] = a[15:20] / s4
    points[20] = s2 / s1        # Rc(D)
    points[21] = s4 / s3        # Rc(D*)
    return points


def jacobian(a):
    # d(22 points) / d(20 absolute bins), numerically with central differences
    eps = 1e-6
    jac = np.zeros((22, 20))
    for j in range(20):
        step = np.zeros(20)
        step[j] = eps * a[j]
        jac[:, j] = (points_from_absolute(a + step) - points_from_absolute(a - step)) / (2 * step[j])
    return jac


def absolute_values(obs):
    # the 20 absolute bins of ATLAS for obs = eta or pt, in pb
    values = []
    for channel in channels:
        values.append(ad.distribution(channel, obs)['abs'])
    return np.concatenate(values)


def species_matrices(obs, kind):
    # the covariance of ATLAS for D and for D* (kind = total or stat) as the two
    # blocks of a 20 x 20 matrix. Zero between D and D*, ATLAS gives no correlation
    cov = np.zeros((20, 20))
    cov[0:10, 0:10] = ad.covariance('dplus', obs, kind)
    cov[10:20, 10:20] = ad.covariance('dstar', obs, kind)
    return cov


def species(obs):
    # 'D' or 'Dstar' for each point of obs (for the fits with separate FF
    # parameters for D and D*)
    bins = ['D'] * 10 + ['Dstar'] * 10
    if obs == 'eta' or obs == 'pt':
        return bins + ['D', 'Dstar']        # the bins, then Rc(D), Rc(D*)
    if obs == 'eta+pt':
        return bins + ['D', 'Dstar'] + bins
    if obs == 'eta-abs':
        return bins
    if obs == 'eta-abs+pt':
        return bins + bins

def breakdown_covariance(shifts, part):
    # covariance of the 20 absolute |eta(l)| bins from the breakdown
    # part = 'both', 'syst' or 'stat'
    cov = np.zeros((20, 20))
    if part == 'both' or part == 'syst':
        syst = np.zeros((20, 20))
        for source in shifts:
            syst = syst + np.outer(shifts[source], shifts[source])
        cov = cov + syst
    if part == 'both' or part == 'stat':
        cov = cov + species_matrices('eta', 'stat')
    return cov


def covariance_eta_abs():
    # covariance of the 20 absolute |eta(l)| bins
    values, shifts = breakdown()
    return breakdown_covariance(shifts, 'both')


def covariance_eta(part='both'):
    # covariance of the 22 points of eta (normalized bins and Rc)
    values, shifts = breakdown()
    jac = jacobian(values)
    cov_abs = breakdown_covariance(shifts, part)
    return np.dot(np.dot(jac, cov_abs), jac.T)


def covariance_pt():
    # covariance of the 22 points of pt (normalized bins and Rc)
    values = absolute_values('pt')
    jac = jacobian(values)
    cov_abs = species_matrices('pt', 'total')
    return np.dot(np.dot(jac, cov_abs), jac.T)


def covariance(obs):
    # covariance matrix of the points of obs
    if obs == 'eta':
        return covariance_eta()
    if obs == 'pt':
        return covariance_pt()
    if obs == 'eta-abs':
        return covariance_eta_abs()
    if obs == 'eta+pt':
        cov = np.zeros((42, 42))
        cov[0:22, 0:22] = covariance_eta()
        cov[22:42, 22:42] = covariance_pt()[0:20, 0:20]     # without Rc
        return cov
    if obs == 'eta-abs+pt':
        cov = np.zeros((40, 40))
        cov[0:20, 0:20] = covariance_eta_abs()
        cov[20:40, 20:40] = covariance_pt()[0:20, 0:20]     # without Rc
        return cov

def data_vector(obs):
    # the data points of obs
    values = []

    # the |eta(l)| part
    if obs == 'eta' or obs == 'eta+pt':
        for channel in channels:
            values.append(ad.distribution(channel, 'eta')['norm'])
        sigma, rc = ad.summary()
        values.append(np.array([rc['dplus']['value'], rc['dstar']['value']]))   # the published Rc
    if obs == 'eta-abs' or obs == 'eta-abs+pt':
        values.append(absolute_values('eta'))

    # the pT(D) part
    if obs == 'pt':
        for channel in channels:
            values.append(ad.distribution(channel, 'pt')['norm'])
        values.append(points_from_absolute(absolute_values('pt'))[20:22])       # Rc from the pt bins
    if obs == 'eta+pt' or obs == 'eta-abs+pt':
        for channel in channels:
            values.append(ad.distribution(channel, 'pt')['norm'])
    return np.concatenate(values)


def theory_vector(table, member, obs, xi=pr.central_scale):
    # the NNLO prediction for the points of obs with one PDF member, at the
    # scale point xi = (xir, xif, xia)
    # table = predictions.read_table(...) of the set
    values = []

    # the |eta(l)| part
    if obs == 'eta' or obs == 'eta+pt':
        for channel in channels:
            values.append(pr.prediction(table, 'eta_norm', 'NNLO', channel, member, xi))
        values.append(pr.prediction(table, 'rc', 'NNLO', 'dplus', member, xi))          # Rc(D)
        values.append(pr.prediction(table, 'rc', 'NNLO', 'dstarplus', member, xi))      # Rc(D*)
    if obs == 'eta-abs' or obs == 'eta-abs+pt':
        for channel in channels:
            values.append(pr.prediction(table, 'eta', 'NNLO', channel, member, xi))

    # the pT(D) part
    if obs == 'pt':
        for channel in channels:
            values.append(pr.prediction(table, 'pt_norm', 'NNLO', channel, member, xi))
        values.append(pr.prediction(table, 'rc', 'NNLO', 'dplus', member, xi))
        values.append(pr.prediction(table, 'rc', 'NNLO', 'dstarplus', member, xi))
    if obs == 'eta+pt' or obs == 'eta-abs+pt':
        for channel in channels:
            values.append(pr.prediction(table, 'pt_norm', 'NNLO', channel, member, xi))
    return np.concatenate(values)


def theory_vector_replica(table, replica_table, replica, obs):
    # same as theory_vector() but for one FF replica (PDF member 0)
    # replica_table = predictions.read_replica_table(...) of the set
    values = []

    # the |eta(l)| part
    if obs == 'eta' or obs == 'eta+pt':
        for channel in channels:
            values.append(pr.prediction_replica(table, replica_table, 'eta_norm', 'NNLO', channel, replica))
        values.append(pr.prediction_replica(table, replica_table, 'rc', 'NNLO', 'dplus', replica))
        values.append(pr.prediction_replica(table, replica_table, 'rc', 'NNLO', 'dstarplus', replica))
    if obs == 'eta-abs' or obs == 'eta-abs+pt':
        for channel in channels:
            values.append(pr.prediction_replica(table, replica_table, 'eta', 'NNLO', channel, replica))

    # the pT(D) part
    if obs == 'pt':
        for channel in channels:
            values.append(pr.prediction_replica(table, replica_table, 'pt_norm', 'NNLO', channel, replica))
        values.append(pr.prediction_replica(table, replica_table, 'rc', 'NNLO', 'dplus', replica))
        values.append(pr.prediction_replica(table, replica_table, 'rc', 'NNLO', 'dstarplus', replica))
    if obs == 'eta+pt' or obs == 'eta-abs+pt':
        for channel in channels:
            values.append(pr.prediction_replica(table, replica_table, 'pt_norm', 'NNLO', channel, replica))
    return np.concatenate(values)


def variation_covariance(pdfname, table, obs):
    # covariance from the variation members of a PDF set on the points of obs
    # (ATLASpdf21: the members after the eigenvector pairs). Zero for a set
    # without such members
    n = npoints[obs]
    cov = np.zeros((n, n))
    if pdfname != 'ATLASpdf21_T1':
        return cov
    # the variations in the order of the .info file (q2min, mc, q20, mb, mt,
    # r0406, FuvDdbar): a pair of members or a single member
    variations = [[43, 44], [45], [46], [47, 48], [49, 50], [51], [52]]
    t0 = theory_vector(table, 0, obs)
    for v in variations:
        if len(v) == 1:
            d = theory_vector(table, v[0], obs) - t0
        else:
            d = (theory_vector(table, v[1], obs) - theory_vector(table, v[0], obs)) / 2
        cov = cov + np.outer(d, d)
    return cov


def kept(n):
    # the indices of the points that go into the chi^2, for a vector of n points
    if n == 22:
        return keep_22
    if n == 42:
        return keep_42
    if n == 20:
        return keep_20
    if n == 40:
        return keep_40

def chi2(d, t, cov):
    # chi^2 of the data d and the theory t with the covariance cov
    keep = kept(len(d))
    r = (d - t)[keep]
    small_cov = cov[keep][:, keep]
    return float(np.dot(r, np.linalg.solve(small_cov, r)))
