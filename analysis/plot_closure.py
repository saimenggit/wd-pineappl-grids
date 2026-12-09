# The closure test of the grids. The prediction from the grids with the PDF
# and the FF of the MC calculation is compared with the direct result of the
# MC calculation, at the 15 scale points. One figure for the LO, NLO and NNLO
# prediction of the |eta(l)| and the pT(D) distribution in the W- and the W+
# channel. Reads the table of MSHT20nnlo_as118 in tables/predictions/ and the
# XML files of the MC calculation in tables/direct/, writes
# figures/wd_closure_<order>_<sign>_<obs>.pdf
#
#   python3 analysis/plot_closure.py

import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import plot_tools as tools
import predictions as pr
from MeasurementTools import MeasurementTools

pdfname = 'MSHT20nnlo_as118'
color_mc = 'tab:blue'
color_grid = 'xkcd:rusty orange'
color_grid_band = 'bisque'

# the 15 scale points (xir, xif, xia) in the order of the XML files
scales = [(1., 1., 1.), (0.5, 0.5, 0.5), (0.5, 0.5, 1.), (0.5, 1., 0.5), (0.5, 1., 1.),
          (1., 0.5, 0.5), (1., 0.5, 1.), (1., 1., 0.5), (1., 1., 2.), (1., 2., 1.),
          (1., 2., 2.), (2., 1., 1.), (2., 1., 2.), (2., 2., 1.), (2., 2., 2.)]

# the two distributions: the name of the histogram in the XML files, the bin
# edges and the labels. pT(D) has the four bins up to 80 GeV here
histogram = {'eta': ' AbsPseudoRapidity ', 'pt': ' SmoothCutPT '}
bin_edges = {'eta': [0., 0.5, 1., 1.5, 2., 2.5], 'pt': [8., 12., 20., 40., 80.]}
xtick_labels = {'eta': ['0', '0.5', '1', '1.5', '2', '2.5'], 'pt': ['8', '12', '20', '40', '80']}
xlabel = {'eta': r'$|\eta_{\ell}|$', 'pt': r'$p_T(D)$ [GeV]'}
w_title = {'Wm': r'W$^{-}(\to\ell^{-}\bar\nu)$', 'Wp': r'W$^{+}(\to\ell^{+}\nu)$'}

table = pr.read_table(pdfname)
plt.rcParams.update({'axes.labelsize': 18, 'xtick.labelsize': 16, 'ytick.labelsize': 14, 'axes.linewidth': 1.1})

for order in ['LO', 'NLO', 'NNLO']:
    for sign in ['Wm', 'Wp']:
        for obs in ['eta', 'pt']:
            edges = bin_edges[obs]
            nbins = len(edges) - 1

            # the prediction from the grids, grid[scale point][bin]. The MC calculation
            # was run with the charm FF of D* only, that is ff = 2 in the tables
            grid = np.zeros((15, nbins))
            for s in range(15):
                grid[s] = pr.get_bins(table, order, sign, obs, 0, scales[s], [2])[0:nbins]

            # the direct result, direct[scale point][bin], read with MeasurementTools.py
            # LO, dNLO and dNNLO are three files. The ones of the order are added up,
            # their MC errors are added in quadrature
            mt = MeasurementTools()
            pieces = pr.pieces_of_order[order]
            direct = np.zeros((15, nbins))
            error2 = np.zeros(nbins)    # squared MC error at the central scale
            for i in range(len(pieces)):
                mt.loadxml(os.path.join(pr.repo_dir, 'tables', 'direct', 'WD_' + pieces[i] + '_' + sign + '.xml'))
                hist = mt.extractHistograms(i, histogram[obs])[0]
                # values[bin] is a list of numbers, the first 15 are the 15 scale points
                values = mt.histogramValues(hist)
                errors = mt.histogramErrors(hist)
                for s in range(15):
                    direct[s] = direct[s] + values[:, s]
                error2 = error2 + errors[:, 0]**2
            # the W+ values are negative, the sign is flipped as for the grid
            if sign == 'Wp':
                direct = -1.0 * direct

            # everything is divided by the direct result
            difference = np.abs(grid / direct - 1)
            central = difference[0]
            biggest = difference.max(axis=0)
            mc = np.sqrt(error2) / direct[0]

            # the y range, with room on top for the text
            low = min(central.min(), mc.min()) / 1.8
            high = max(biggest.max(), mc.max()) * 9

            fig, ax = plt.subplots(figsize=(8, 4.6), constrained_layout=True)
            ax.set_yscale('log')

            # the MC uncertainty, with a light band below the line
            ax.stairs(mc, edges, baseline=low, fill=True, color=color_mc, alpha=0.13, lw=0)
            ax.stairs(mc, edges, baseline=None, color=color_mc, lw=1.8, zorder=3)
            # the difference at the central scale, with a band that covers the blue one,
            # and the biggest difference at the 15 scale points (dashed)
            ax.stairs(central, edges, baseline=low, fill=True, color=color_grid_band, lw=0, zorder=4)
            ax.stairs(central, edges, baseline=None, color=color_grid, lw=1.8, zorder=5)
            ax.stairs(biggest, edges, baseline=None, color=color_grid, lw=1.3, ls='--', zorder=5)

            ax.set_xticks(edges)
            ax.set_xticklabels(xtick_labels[obs])
            ax.set_xlim(edges[0], edges[nbins])
            ax.set_yticks([0.000001, 0.00001, 0.0001, 0.001, 0.01])
            ax.set_yticklabels(['0.000001', '0.00001', '0.0001', '0.001', '0.01'])
            ax.set_ylim(low, high)
            tools.style(ax)
            ax.set_xlabel(xlabel[obs])
            ax.set_ylabel(r'$|\delta|$')
            ax.text(0.985, 0.97, w_title[sign] + ' + D (' + order + ')', transform=ax.transAxes, ha='right', va='top',
                    fontsize=13, color='0.40')
            ax.text(0.985, 0.89, pdfname, transform=ax.transAxes, ha='right', va='top', fontsize=10, color='0.40')

            handles = [Line2D([], [], color=color_grid, lw=1.8), Line2D([], [], color=color_grid, lw=1.3, ls='--'),
                       Line2D([], [], color=color_mc, lw=1.8)]
            labels = [r'|grid $-$ direct|, central scale', r'|grid $-$ direct|, max. over 15 scales', 'MC uncertainty']
            ax.legend(handles, labels, loc='lower left', bbox_to_anchor=(0.0, 1.01), ncol=2, frameon=False,
                      borderaxespad=0.0, columnspacing=1.6, handletextpad=0.6, fontsize=11.5)
            tools.save(fig, 'wd_closure_' + order + '_' + sign + '_' + obs + '.pdf')
