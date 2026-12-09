# Read the prediction tables in tables/predictions/ and build predictions
# and their uncertainties from them. Nothing is convolved here.
#
# channel:  dplus = W-D+, dminus = W+D-, dstarplus = W-D*+, dstarminus = W+D*-
# order:    LO, NLO, NNLO
# obs:      eta, pt             cross section per bin in pb
#           eta_norm, pt_norm   divided by the fiducial cross section
#           fid                 fiducial cross section in pb
#           rc                  sigma_fid(W+) / sigma_fid(W-)
#
# Things to know about the tables:
#  - the pieces LO, dNLO, dNNLO have to be added up
#  - the charm and the bottom FF are separate rows (column ff), they are added
#  - the W+ values are negative (OS-SS FFs), the sign is flipped here
#  - the fiducial cross section is the sum of the eta bins
#  - the last pt bin is pt > 80 GeV, in the tables it is written as 80 to 150

import csv
import os

import numpy as np
import lhapdf

lhapdf.setVerbosity(0)

here = os.path.dirname(os.path.abspath(__file__))
repo_dir = os.path.dirname(here)
table_dir = os.path.join(repo_dir, 'tables', 'predictions')

central_scale = (1.0, 1.0, 1.0)     # (xir, xif, xia)
pieces_of_order = {'LO': ['LO'], 'NLO': ['LO', 'dNLO'], 'NNLO': ['LO', 'dNLO', 'dNNLO']}
w_sign = {'dplus': 'Wm', 'dminus': 'Wp', 'dstarplus': 'Wm', 'dstarminus': 'Wp'}
meson = {'dplus': 'D', 'dminus': 'D', 'dstarplus': 'Dstar', 'dstarminus': 'Dstar'}

# column ff = member of the LHAPDF set DMesonFFs, [charm, bottom]
ff_members = {'D': [4, 5], 'Dstar': [2, 3]}     # SMSKA19 for D, SKM18 for D*

bin_edges = {'eta': [0., 0.5, 1., 1.5, 2., 2.5],
             'pt': [8., 12., 20., 40., 80., 150.]}  # last pt bin is open, HEPData puts 150


def read_table(pdfname, scales=True):
    # Reads members_<pdfname>.csv (all PDF members at the central scale) and
    # scales_<pdfname>.csv (member 0 at the 15 scale points).
    # Returns a dictionary, key = (member, ff, (xir, xif, xia), piece, sign, obs, bin)
    files = ['members_' + pdfname + '.csv']
    if scales:
        files.append('scales_' + pdfname + '.csv')
    table = {}
    for filename in files:
        f = open(os.path.join(table_dir, filename))
        for row in csv.DictReader(f):
            xi = (float(row['xir']), float(row['xif']), float(row['xia']))
            key = (int(row['member']), int(row['ff']), xi, row['piece'], row['sign'], row['obs'], int(row['bin']))
            table[key] = float(row['value'])
        f.close()
    return table


def number_of_members(table):
    biggest = 0
    for key in table:
        member = key[0]
        if member > biggest:
            biggest = member
    return biggest + 1


def scale_points(table):
    # list of the scale points (xir, xif, xia) in the table
    points = []
    for key in table:
        xi = key[2]
        if xi not in points:
            points.append(xi)
    points.sort()
    return points


def get_bins(table, order, sign, obs, member, xi, ffs):
    # the bins like they are in the table, with the pieces and the FF members
    # added up and the sign flipped for W+
    bins = np.zeros(5)
    for b in range(5):
        total = 0
        for piece in pieces_of_order[order]:
            for ff in ffs:
                total = total + table[(member, ff, xi, piece, sign, obs, b)]
        bins[b] = total
    if sign == 'Wp':
        bins = -1.0 * bins
    return bins


def prediction_with_ff(table, obs, order, sign, ffs, member, xi):
    # prediction for one W sign (Wm or Wp) with the FF members ffs = [charm, bottom]
    # obs = eta, pt, eta_norm, pt_norm or fid
    eta = get_bins(table, order, sign, 'eta', member, xi, ffs)
    fid = np.sum(eta)
    if obs == 'fid':
        return np.array([fid])
    if obs == 'eta':
        return eta
    if obs == 'eta_norm':
        return eta / fid
    if obs == 'pt' or obs == 'pt_norm':
        pt = get_bins(table, order, sign, 'pt', member, xi, ffs)
        if obs == 'pt':
            return pt
        return pt / fid


def prediction(table, obs, order, channel, member=0, xi=central_scale):
    # one prediction as numpy array over the bins
    ffs = ff_members[meson[channel]]
    if obs == 'rc':
        # fiducial cross section of W+ divided by the one of W-, same D species
        wplus = prediction_with_ff(table, 'fid', order, 'Wp', ffs, member, xi)
        wminus = prediction_with_ff(table, 'fid', order, 'Wm', ffs, member, xi)
        return wplus / wminus
    return prediction_with_ff(table, obs, order, w_sign[channel], ffs, member, xi)


def all_members(table, obs, order, channel):
    # the prediction for every PDF member, array [member][bin]
    values = []
    for member in range(number_of_members(table)):
        values.append(prediction(table, obs, order, channel, member))
    return np.array(values)


def add_in_quadrature(a, b):
    return np.sqrt(a ** 2 + b ** 2)


def pdf_uncertainty_lhapdf(pdfset, values):
    # PDF uncertainty at 68% CL from values[member][point] with LHAPDF.
    # errsymm_pdf is the symmetric error of the set. ATLASpdf21 has extra
    # members for model and parametrization variations, LHAPDF gives their
    # part separately and it is added in quadrature.
    npoints = values.shape[1]
    central = np.zeros(npoints)
    lower = np.zeros(npoints)
    upper = np.zeros(npoints)
    for i in range(npoints):
        unc = pdfset.uncertainty(list(values[:, i]))
        central[i] = unc.central
        lower[i] = unc.central - add_in_quadrature(unc.errsymm_pdf, unc.errminus_par)
        upper[i] = unc.central + add_in_quadrature(unc.errsymm_pdf, unc.errplus_par)
    return central, lower, upper


def pdf_uncertainty(pdfname, table, obs, order, channel):
    # returns central, lower, upper
    values = all_members(table, obs, order, channel)
    return pdf_uncertainty_lhapdf(lhapdf.getPDFSet(pdfname), values)


# FF replicas (for the PDF + FF fits)
#
# tables/predictions/SKM18/members_<pdfname>.csv has the 100 replicas of the
# D* FF with member 0 of the PDF set. There the column ff is the replica
# (0 = central) and the values are only the charm part of D*.
#   D*: charm part of the replica + bottom part from the normal table
#   D:  the D prediction is scaled with the relative change of D* for
#       this replica, bin by bin

def read_replica_table(pdfname):
    # returns a dictionary, key = (replica, piece, sign, obs, bin)
    replica_table = {}
    f = open(os.path.join(table_dir, 'SKM18', 'members_' + pdfname + '.csv'))
    for row in csv.DictReader(f):
        key = (int(row['ff']), row['piece'], row['sign'], row['obs'], int(row['bin']))
        replica_table[key] = float(row['value'])
    f.close()
    return replica_table


def get_bins_replica_dstar(table, replica_table, order, sign, obs, replica):
    # the D* bins for one FF replica:
    # charm part of the replica + bottom part from the normal table
    bottom = ff_members['Dstar'][1]
    bins = np.zeros(5)
    for b in range(5):
        total = 0
        for piece in pieces_of_order[order]:
            total = total + replica_table[(replica, piece, sign, obs, b)]
            total = total + table[(0, bottom, central_scale, piece, sign, obs, b)]
        bins[b] = total
    if sign == 'Wp':
        bins = -1.0 * bins
    return bins


def get_bins_replica_d(table, replica_table, order, sign, obs, replica):
    # the D bins for one FF replica: the normal D bins scaled with
    # D*(replica) / D*(central)
    dstar = get_bins_replica_dstar(table, replica_table, order, sign, obs, replica)
    dstar0 = get_bins_replica_dstar(table, replica_table, order, sign, obs, 0)
    d = get_bins(table, order, sign, obs, 0, central_scale, ff_members['D'])
    return d * (dstar / dstar0)


def get_bins_replica(table, replica_table, order, sign, obs, replica, meson_name):
    if meson_name == 'Dstar':
        return get_bins_replica_dstar(table, replica_table, order, sign, obs, replica)
    else:
        return get_bins_replica_d(table, replica_table, order, sign, obs, replica)


def prediction_replica(table, replica_table, obs, order, channel, replica):
    # same as prediction() but for one FF replica (PDF member 0, central scale)
    m = meson[channel]
    if obs == 'rc':
        wplus = np.sum(get_bins_replica(table, replica_table, order, 'Wp', 'eta', replica, m))
        wminus = np.sum(get_bins_replica(table, replica_table, order, 'Wm', 'eta', replica, m))
        return np.array([wplus / wminus])

    sign = w_sign[channel]
    eta = get_bins_replica(table, replica_table, order, sign, 'eta', replica, m)
    fid = np.sum(eta)
    if obs == 'fid':
        return np.array([fid])
    if obs == 'eta':
        return eta
    if obs == 'eta_norm':
        return eta / fid
    if obs == 'pt' or obs == 'pt_norm':
        pt = get_bins_replica(table, replica_table, order, sign, 'pt', replica, m)
        # the D bins are scaled bin by bin, so the last bin is set to what is
        # left of the fiducial cross section
        pt[4] = fid - np.sum(pt[0:4])
        if obs == 'pt':
            return pt
        return pt / fid
