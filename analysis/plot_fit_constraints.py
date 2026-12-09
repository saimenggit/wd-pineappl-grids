# How much the fits of the PDFs and the FF reduce the uncertainties: the
# uncertainty after the fit divided by the uncertainty before, for every PDF
# set. Three panels: the strange sea x (s + sbar) / 2 at x = 0.1 and
# Q = 5 GeV and the two FF parameters of D* or of D. Reads
# results/fit_strange.csv and results/fit_parameters.csv (fit.py). Writes
# into figures/, with <species> = Dstar, D:
#   constraints_<species>.pdf            the three fits to the normalized distributions
#   constraints_absolute_<species>.pdf   the fits with the normalized and with the absolute |eta(l)|
#
#   python3 analysis/plot_fit_constraints.py

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import plot_tools as tools
import profiling as pf

strange_rows = pf.read_csv('fit_strange.csv')
parameter_rows = pf.read_csv('fit_parameters.csv')

# the two FF parameters of a species and its name in the labels
phi1_name = {'Dstar': 'phi1_Dstar', 'D': 'phi1_D'}
phi2_name = {'Dstar': 'phi2_Dstar', 'D': 'phi2_D'}
species_label = {'Dstar': r'D$^{*\pm}$', 'D': r'D$^{\pm}$'}

names = []
for name in pf.sets:
    names.append(tools.set_label[name])

for species in ['Dstar', 'D']:
    # ratio[(obs, set)] = uncertainty after the fit / uncertainty before, for
    # the strange sea, phi1 and phi2
    ratio = {}
    for obs in ['eta', 'pt', 'eta+pt', 'eta-abs', 'eta-abs+pt']:
        for name in pf.sets:
            # the width of the uncertainty band of the strange sea, at the point
            # of the x grid that is nearest to 0.1
            x = pf.column(strange_rows, obs, name, 'x')
            i = np.argmin(np.abs(x - 0.1))
            before_lower = pf.column(strange_rows, obs, name, 'before_lower')
            before_upper = pf.column(strange_rows, obs, name, 'before_upper')
            after_lower = pf.column(strange_rows, obs, name, 'after_lower')
            after_upper = pf.column(strange_rows, obs, name, 'after_upper')
            sea = (after_upper[i] - after_lower[i]) / (before_upper[i] - before_lower[i])
            # an FF parameter has the uncertainty 1 before the fit, after the fit
            # it is half of its interval
            value, lower, upper = pf.parameter(parameter_rows, obs, name, phi1_name[species])
            phi1 = (upper - lower) / 2
            value, lower, upper = pf.parameter(parameter_rows, obs, name, phi2_name[species])
            phi2 = (upper - lower) / 2
            ratio[(obs, name)] = [sea, phi1, phi2]

    texts = [r'PDF: $x\,(s + \bar{s})\,/\,2$ at $x$ = 0.1, $Q$ = 5 GeV', r'FF: $\phi_1$ of ' + species_label[species],
             r'FF: $\phi_2$ of ' + species_label[species]]

    for figure in ['constraints', 'constraints_absolute']:
        if figure == 'constraints':
            # the three fits to the normalized distributions, from left to right
            # for every PDF set
            fits = ['eta', 'pt', 'eta+pt']
            offsets = [-0.24, 0., 0.24]
            colors = ['black', 'tab:blue', 'xkcd:rusty orange']
            markers = ['o', 's', 'D']
            faces = ['black', 'tab:blue', 'xkcd:rusty orange']
            labels = [r'fit to $|\eta(\ell)|$', r'fit to $p_T(D)$', r'fit to $|\eta(\ell)|$ and $p_T(D)$']
            # the y axis of the three panels goes from here to 1.05
            if species == 'Dstar':
                lows = [0.7, 0.9, 0.85]
            else:
                lows = [0.7, 0.9, 0.8]
            head = 0.6                  # above the panels: the legend
            legend_columns = 3
        else:
            # the fits with the normalized |eta(l)| and the fits with the absolute |eta(l)|
            fits = ['eta', 'eta+pt', 'eta-abs', 'eta-abs+pt']
            offsets = [-0.27, -0.09, 0.09, 0.27]
            colors = ['black', 'xkcd:rusty orange', 'black', 'xkcd:rusty orange']
            markers = ['o', 'D', 'o', 'D']
            faces = ['none', 'none', 'black', 'xkcd:rusty orange']
            labels = [r'fit to normalized $|\eta(\ell)|$', r'fit to normalized $|\eta(\ell)|$ and $p_T(D)$',
                      r'fit to absolute $|\eta(\ell)|$', r'fit to absolute $|\eta(\ell)|$ and normalized $p_T(D)$']
            if species == 'Dstar':
                lows = [0.65, 0.55, 0.8]
            else:
                lows = [0.65, 0.65, 0.8]
            head = 0.85
            legend_columns = 2

        # three panels on top of each other, with the same scale on the y axis
        top = 1.05
        scale = 2.5 / (top - min(lows))
        heights = []
        for low in lows:
            heights.append(scale * (top - low))
        width = 8.25
        foot = 0.45
        gap = 0.24      # between the panels
        height = head + sum(heights) + 2 * gap + foot
        fig = plt.figure(figsize=(width, height))
        # the lower edges of the panels, the first panel is on top
        bottoms = [foot + heights[2] + gap + heights[1] + gap, foot + heights[2] + gap, foot]

        for p in range(3):
            ax = fig.add_axes([0.9 / width, bottoms[p] / height, (width - 1.1) / width, heights[p] / height])
            for k in range(len(fits)):
                for i in range(7):
                    value = ratio[(fits[k], pf.sets[i])][p]
                    ax.plot([i + offsets[k]], [value], ls='none', marker=markers[k], color=colors[k],
                            markerfacecolor=faces[k], markersize=7, zorder=3)
            ax.axhline(1, color='black', lw=0.8, ls=':', zorder=1)
            ax.grid(True, axis='y', color='0.88', lw=0.5, zorder=0)
            ax.set_yticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
            ax.set_ylim(lows[p], top)
            ax.text(0.01, 0.04, texts[p], transform=ax.transAxes, ha='left', va='bottom', fontsize=12, color='0.35')

            # the names of the sets below the last panel
            ax.set_xticks([0, 1, 2, 3, 4, 5, 6])
            ax.set_xlim(-0.6, 6.6)
            if p == 2:
                ax.set_xticklabels(names)
            else:
                ax.tick_params(labelbottom=False)

        # one label for the three y axes
        fig.text(0.25 / width, (foot + (height - head - foot) / 2) / height, 'Uncertainty after / before', rotation=90,
                 ha='center', va='center', fontsize=14)
        handles = []
        for k in range(len(fits)):
            handles.append(Line2D([], [], ls='none', marker=markers[k], color=colors[k], markerfacecolor=faces[k],
                                  markersize=7))
        fig.legend(handles, labels, loc='upper center', ncol=legend_columns, frameon=False, bbox_to_anchor=(0.5, 1.0))
        tools.save(fig, figure + '_' + species + '.pdf')
