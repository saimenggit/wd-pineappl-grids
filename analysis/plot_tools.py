# Things that the figure scripts share: the look of the figures, the labels
# and colors of the PDF sets, the ATLAS points with their errors and the
# panels of the distribution figures.
# The figures are written to figures/

import math
import os

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import atlas_data as ad
import predictions as pr

plt.rcParams.update({'font.size': 13, 'axes.labelsize': 14, 'xtick.labelsize': 12, 'ytick.labelsize': 12,
                     'legend.fontsize': 12, 'axes.linewidth': 1.0, 'pdf.fonttype': 42})

figure_dir = os.path.join(pr.repo_dir, 'figures')

# the figures are made for D* and for D (species = Dstar, D)
channels = {'Dstar': ['dstarplus', 'dstarminus'], 'D': ['dplus', 'dminus']}
channel_title = {'dstarplus': r'W$^{-}$D$^{*+}$ (OS$-$SS)', 'dstarminus': r'W$^{+}$D$^{*-}$ (OS$-$SS)',
                 'dplus': r'W$^{-}$D$^{+}$ (OS$-$SS)', 'dminus': r'W$^{+}$D$^{-}$ (OS$-$SS)'}
rc_title = {'Dstar': r'$R_c(D^{*\pm})$', 'D': r'$R_c(D^{\pm})$'}

# labels and colors of the PDF sets (LHAPDF names)
set_label = {'MSHT20nnlo_as118': 'MSHT20', 'ATLASpdf21_T1': 'ATLASpdf21', 'ABMP16als118_5_nnlo': 'ABMP16',
             'NNPDF31_nnlo_as_0118': 'NNPDF3.1', 'NNPDF40_nnlo_as_01180': 'NNPDF4.0',
             'CT18ANNLO': 'CT18A', 'CT25NNLO': 'CT25',
             'NNPDF31_nnlo_as_0118_hessian': 'NNPDF3.1', 'NNPDF40_nnlo_as_01180_hessian': 'NNPDF4.0'}
set_color = {'MSHT20nnlo_as118': 'tab:red', 'ATLASpdf21_T1': 'tab:orange', 'ABMP16als118_5_nnlo': 'tab:brown',
             'NNPDF31_nnlo_as_0118': 'xkcd:soft green', 'NNPDF40_nnlo_as_01180': 'darkgreen',
             'CT18ANNLO': 'xkcd:pale purple', 'CT25NNLO': 'tab:cyan'}
# color of the uncertainty band of a set
band_color = {'MSHT20nnlo_as118': 'gold', 'ATLASpdf21_T1': 'tab:orange', 'ABMP16als118_5_nnlo': 'tab:brown',
              'NNPDF31_nnlo_as_0118': 'xkcd:soft green', 'NNPDF40_nnlo_as_01180': 'darkgreen',
              'CT18ANNLO': 'xkcd:pale purple', 'CT25NNLO': 'tab:cyan'}

# the x axis of the distributions (obs = eta, eta_norm, pt, pt_norm)
edges = {'eta': pr.bin_edges['eta'], 'eta_norm': pr.bin_edges['eta'],
         'pt': pr.bin_edges['pt'], 'pt_norm': pr.bin_edges['pt']}
xtick_labels = {'eta': ['0', '0.5', '1', '1.5', '2', '2.5'], 'eta_norm': ['0', '0.5', '1', '1.5', '2', '2.5'],
                'pt': ['8', '12', '20', '40', '80', '150'], 'pt_norm': ['8', '12', '20', '40', '80', '150']}
xlabel = {'eta': r'$|\eta(\ell)|$', 'eta_norm': r'$|\eta(\ell)|$',
          'pt': r'$p_T(D)$ [GeV]', 'pt_norm': r'$p_T(D)$ [GeV]'}
log_axis = {'eta': False, 'eta_norm': False, 'pt': True, 'pt_norm': True}


def save(fig, filename):
    os.makedirs(figure_dir, exist_ok=True)
    path = os.path.join(figure_dir, filename)
    fig.savefig(path)
    plt.close(fig)
    print('written', path)


def set_handle(name, linewidth, alpha):
    # legend entry of a PDF set: its band with its line on top
    band = Patch(color=band_color[name], alpha=alpha)
    line = Line2D([], [], color=set_color[name], lw=linewidth)
    return (band, line)


# the ATLAS points. The error is the total one, stat and syst added in quadrature

def atlas_distribution(obs, channel):
    # returns value, error down, error up
    if obs == 'eta' or obs == 'eta_norm':
        d = ad.distribution(channel, 'eta')
    else:
        d = ad.distribution(channel, 'pt')
    if obs == 'eta_norm' or obs == 'pt_norm':
        value = d['norm']
        down = pr.add_in_quadrature(d['norm_stat'], d['norm_syst_down'])
        up = pr.add_in_quadrature(d['norm_stat'], d['norm_syst_up'])
    else:
        value = d['abs']
        down = pr.add_in_quadrature(d['abs_stat'], d['abs_syst_down'])
        up = pr.add_in_quadrature(d['abs_stat'], d['abs_syst_up'])
    return value, down, up


def atlas_fiducial(channel):
    # fiducial cross section in pb: value, error down, error up
    sigma, rc = ad.summary()
    r = sigma[channel]
    return r['value'], pr.add_in_quadrature(r['stat'], r['syst_down']), pr.add_in_quadrature(r['stat'], r['syst_up'])


def atlas_rc(species):
    # Rc of D* or of D: value, error down, error up
    sigma, rc = ad.summary()
    if species == 'Dstar':
        r = rc['dstar']
    else:
        r = rc['dplus']
    return r['value'], pr.add_in_quadrature(r['stat'], r['syst_down']), pr.add_in_quadrature(r['stat'], r['syst_up'])


# the distribution figures: the two channels on top of each other. In every
# bin the PDF sets are next to each other with the ATLAS point in the middle

def two_panels():
    # figure with two panels on top of each other and room for the legend above
    height = 6.1
    fig, axes = plt.subplots(2, 1, figsize=(13, height), sharex=True)
    fig.subplots_adjust(top=1 - 0.9 / height, bottom=0.75 / height, left=0.09, right=0.98, hspace=0.12)
    return fig, axes


def slots(obs):
    # every bin is divided into seven slots: three PDF sets, ATLAS, three PDF
    # sets. returns cells[bin][slot] = (left, right)
    cells = []
    for b in range(5):
        lo = edges[obs][b]
        hi = edges[obs][b + 1]
        if log_axis[obs]:
            lo = math.log(lo)
            hi = math.log(hi)
        width = (hi - lo) / 7
        cells_of_bin = []
        for j in range(7):
            left = lo + (j + 0.1) * width
            right = lo + (j + 0.9) * width
            if log_axis[obs]:
                left = math.exp(left)
                right = math.exp(right)
            cells_of_bin.append((left, right))
        cells.append(cells_of_bin)
    return cells


def draw_atlas(ax, obs, value, down, up):
    # the ATLAS points with error bars in the middle slot of every bin
    cells = slots(obs)
    x = []
    for b in range(5):
        left, right = cells[b][3]
        if log_axis[obs]:
            x.append(math.sqrt(left * right))
        else:
            x.append((left + right) / 2)
    return ax.errorbar(x, value, yerr=[down, up], fmt='o', color='black', markersize=5, elinewidth=1.6,
                       capsize=4, capthick=1.6, zorder=6)


def finish_panel(ax, obs, channel):
    # the name of the channel in the upper left corner, ticks at the bin edges only
    ax.text(0.01, 0.96, channel_title[channel], transform=ax.transAxes, ha='left', va='top',
            fontsize=13, color='0.35')
    if log_axis[obs]:
        ax.set_xscale('log')
        ax.minorticks_off()
    ax.set_xticks(edges[obs])
    ax.set_xticklabels(xtick_labels[obs])
    ax.set_xlim(edges[obs][0], edges[obs][5])
    style(ax)


def style(ax):
    # no frame on top and on the right, light horizontal grid lines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', color='0.9', lw=0.8)
    ax.set_axisbelow(True)
