# Read the ATLAS W+D(*) data at 13 TeV (arXiv:2302.00336) from the HEPData
# tables in tables/ATLAS/
#
# channel:  dplus = W-D+, dminus = W+D-, dstarplus = W-D*+, dstarminus = W+D*-
# species:  dplus = D+- (channels dplus and dminus), dstar = D*+-
# obs:      eta = |eta(l)|, bins 0-0.5-1-1.5-2-2.5
#           pt = pT(D), bins 8-12-20-40-80 GeV and above 80 GeV

import os

import numpy as np
import yaml

here = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(os.path.dirname(here), 'tables', 'ATLAS')


def read_yaml(filename):
    f = open(os.path.join(data_dir, filename))
    table = yaml.safe_load(f)
    f.close()
    return table


def read_values(depvar):
    # one "dependent variable" of a HEPData table
    # returns value, stat, syst up, syst down as arrays (errors all positive)
    value = []
    stat = []
    up = []
    down = []
    for entry in depvar['values']:
        value.append(entry['value'])
        for err in entry['errors']:
            if err['label'] == 'stat':
                stat.append(err['symerror'])
            if err['label'] == 'syst':
                if 'symerror' in err:       # the Rc table has a symmetric syst
                    up.append(err['symerror'])
                    down.append(err['symerror'])
                else:
                    up.append(err['asymerror']['plus'])
                    down.append(-err['asymerror']['minus'])     # HEPData stores the minus side negative
    return np.array(value, dtype=float), np.array(stat, dtype=float), np.array(up, dtype=float), np.array(down, dtype=float)


def distribution(channel, obs):
    # the table diff_<channel>_<obs>.yaml as a dictionary of arrays:
    # absolute values (pb per bin) and normalized values with their errors
    table = read_yaml('diff_' + channel + '_' + obs + '.yaml')
    # the first variable is the absolute one, the second the normalized one
    # (the eta files label the normalized one wrongly, so take them by position)
    absolute = table['dependent_variables'][0]
    normalized = table['dependent_variables'][1]

    d = {}
    d['abs'], d['abs_stat'], d['abs_syst_up'], d['abs_syst_down'] = read_values(absolute)
    d['norm'], d['norm_stat'], d['norm_syst_up'], d['norm_syst_down'] = read_values(normalized)
    return d


def covariance(species, obs, kind):
    # covariance (pb^2) of the absolute values of one D species as 10 x 10 array:
    # the five W- bins, then the five W+ bins
    # kind = 'total' (stat + syst) or 'stat'
    if kind == 'total':
        filename = 'Combined_Covariance_postfit_' + species + '_' + obs + '.yaml'
    else:
        filename = 'Covariance_statOnly_' + species + '_' + obs + '.yaml'
    table = read_yaml(filename)
    values = table['dependent_variables'][0]['values']

    # the file has the 100 entries row by row
    cov = np.zeros((10, 10))
    n = 0
    for i in range(10):
        for j in range(10):
            cov[i][j] = values[n]['value']
            n = n + 1
    return cov


def read_summary_table(filename, keys):
    # one of the two summary tables. keys: the name of an entry in the file -> our name
    # returns a dictionary, our name -> {'value', 'stat', 'syst_up', 'syst_down'}
    table = read_yaml(filename)
    value, stat, up, down = read_values(table['dependent_variables'][0])
    labels = table['independent_variables'][0]['values']
    result = {}
    for i in range(len(labels)):
        key = keys[labels[i]['value']]
        result[key] = {'value': float(value[i]), 'stat': float(stat[i]),
                       'syst_up': float(up[i]), 'syst_down': float(down[i])}
    return result


def summary():
    # the integrated results: fiducial cross sections (pb) and Rc
    sigma_keys = {'$W^{-}D^{+}$': 'dplus', '$W^{+}D^{-}$': 'dminus',
                  '$W^{-}D^{*+}$': 'dstarplus', '$W^{+}D^{*-}$': 'dstarminus'}
    rc_keys = {'$R_{c}(D^{+})$': 'dplus', '$R_{c}(D^{*+})$': 'dstar', '$R_{c}(D^{(*)})$': 'combined'}
    sigma = read_summary_table('summary_table.yaml', sigma_keys)
    rc = read_summary_table('summary_table_rc.yaml', rc_keys)
    return sigma, rc
