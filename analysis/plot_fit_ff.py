# The FF after the fits of the PDFs and the FF. Reads results/fit_ff.csv and
# results/fit_parameters.csv (fit.py) and results/scales_ff.csv
# (fit_scales.py). Writes into figures/:
#   ff_ratio_<set>.pdf              the charm to D*+ FF after the three fits to the normalized
#                                   distributions, divided by the FF before the fit, and its
#                                   uncertainty in percent. One figure for every PDF set
#   pulls_ff_split_absolute.pdf     the FF parameters of D and D* after the two fits with the
#                                   absolute |eta(l)|, for every PDF set
#
#   python3 analysis/plot_fit_ff.py

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import plot_tools as tools
import profiling as pf

color_before = 'tab:blue'
color_after = 'tab:orange'
color_scale = 'tab:red'


# the FF figure, one for every PDF set: one column for every fit, with the
# ratio to the FF before the fit on top and the uncertainty in percent below

rows = pf.read_csv('fit_ff.csv')
fits = ['eta', 'pt', 'eta+pt']
titles = [r'fit to $|\eta(\ell)|$', r'fit to $p_T(D)$', r'fit to $|\eta(\ell)|$ and $p_T(D)$']

width = 11.
head = 1.3      # above the panels: the legend and the header
foot = 0.7
panel = 1.4     # height of a panel
height = head + 2 * panel + foot
w = (width - 1.1) / 3.5     # width of a column
for pdfname in pf.sets:
    fig = plt.figure(figsize=(width, height))

    for col in range(3):
        obs = fits[col]
        # the FF is shown from z = 0.2 on, below it is close to zero
        z = pf.column(rows, obs, pdfname, 'z')
        shown = z >= 0.2
        z = z[shown]
        before = pf.column(rows, obs, pdfname, 'before')[shown]
        before_lower = pf.column(rows, obs, pdfname, 'before_lower')[shown]
        before_upper = pf.column(rows, obs, pdfname, 'before_upper')[shown]
        after = pf.column(rows, obs, pdfname, 'after')[shown]
        after_lower = pf.column(rows, obs, pdfname, 'after_lower')[shown]
        after_upper = pf.column(rows, obs, pdfname, 'after_upper')[shown]

        left = 0.9 + 1.25 * w * col
        ax_ratio = fig.add_axes([left / width, (foot + panel) / height, w / width, panel / height])
        ax_unc = fig.add_axes([left / width, foot / height, w / width, panel / height])

        # ratio to the FF before the fit
        ax_ratio.fill_between(z, before_lower / before, before_upper / before, color=color_before, alpha=0.25, lw=0)
        ax_ratio.fill_between(z, after_lower / before, after_upper / before, color=color_after, alpha=0.25, lw=0)
        ax_ratio.plot(z, np.ones(len(z)), color=color_before, lw=2)
        ax_ratio.plot(z, after / before, color=color_after, lw=1.4)
        ax_ratio.set_yticks([0.8, 1.0, 1.2])
        ax_ratio.set_ylim(0.6, 1.4)
        ax_ratio.set_title(titles[col], fontsize=13, color='0.35')
        ax_ratio.tick_params(labelbottom=False)

        # the uncertainty is half of the width of the band
        unc_before = 100 * (before_upper - before_lower) / 2 / before
        unc_after = 100 * (after_upper - after_lower) / 2 / after
        ax_unc.fill_between(z, 0, unc_before, color=color_before, alpha=0.25, lw=0, zorder=1)
        ax_unc.plot(z, unc_before, color=color_before, lw=1.4, zorder=3)
        ax_unc.fill_between(z, 0, unc_after, color=color_after, alpha=0.25, lw=0, zorder=1)
        ax_unc.plot(z, unc_after, color=color_after, lw=1.4, zorder=3)
        ax_unc.set_yticks([0, 20, 40])
        ax_unc.set_ylim(0, 50)
        ax_unc.set_xlabel(r'$z$')

        for ax in [ax_ratio, ax_unc]:
            ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
            ax.set_xlim(0.2, 1.0)
            ax.grid(True, color='0.85', lw=0.5)
        ax_unc.set_xticklabels(['0.2', '0.4', '0.6', '0.8', '1'])
        if col == 0:
            ax_ratio.set_ylabel('Ratio')
            ax_unc.set_ylabel('FF unc. [%]')

    handles = [(Patch(color=color_before, alpha=0.25), Line2D([], [], color=color_before, lw=2)),
               (Patch(color=color_after, alpha=0.25), Line2D([], [], color=color_after, lw=1.4))]
    fig.legend(handles, ['SKM18 (FF)', 'Profiled (FF)'], loc='upper center', ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.0), handlelength=2.2)
    fig.text(0.5, 1 - 0.5 / height,
             r'charm $\to$ D$^{*+}$ at $\mu$ = 4.30 GeV, PDF + FF fits with ' + tools.set_label[pdfname],
             ha='center', va='top', fontsize=13, color='0.35')
    tools.save(fig, 'ff_ratio_' + pdfname + '.pdf')


# the figure with the FF parameters: phi1 in the upper panel, phi2 in the
# lower one. For every PDF set four points, from left to right: D and D* in
# the fit to the absolute |eta(l)|, then D and D* in the fit with pT(D)
fits = ['eta-abs', 'eta-abs', 'eta-abs+pt', 'eta-abs+pt']
parameters = [['phi1_D', 'phi1_Dstar', 'phi1_D', 'phi1_Dstar'],     # upper panel
              ['phi2_D', 'phi2_Dstar', 'phi2_D', 'phi2_Dstar']]     # lower panel
offsets = [-0.3, -0.1, 0.1, 0.3]
colors = ['tab:blue', 'xkcd:rusty orange', 'tab:blue', 'xkcd:rusty orange']
markers = ['o', 'o', 'D', 'D']
ylabels = [r'Post-fit $\phi_1$', r'Post-fit $\phi_2$']
texts = [r'FF direction 1, separate for D$^\pm$ and D$^{*\pm}$', r'FF direction 2, separate for D$^\pm$ and D$^{*\pm}$']

parameter_rows = pf.read_csv('fit_parameters.csv')
scale_rows = pf.read_csv('scales_ff.csv')

width = 8.25
head = 1.05     # above the panels: the legend
foot = 0.45
height = head + foot + 2.08 * 2.3
fig, axes = plt.subplots(2, 1, figsize=(width, height), sharex=True)
fig.subplots_adjust(top=1 - head / height, bottom=foot / height, left=0.9 / width, right=1 - 0.2 / width, hspace=0.08)

points = {}     # one point of every slot, for the legend
for j in range(2):
    ax = axes[j]
    ax.axhline(0, color='black', lw=0.8, zorder=0)
    ax.axhline(-1, color='black', lw=0.8, ls=':', zorder=0)
    ax.axhline(1, color='black', lw=0.8, ls=':', zorder=0)

    for s in range(4):
        name = parameters[j][s]
        for i in range(7):
            x = i + offsets[s]
            # the box is the range of the parameter over the 15 scale points
            at_scales = pf.column(scale_rows, fits[s], pf.sets[i], name)
            low = at_scales.min()
            high = at_scales.max()
            ax.fill_between([x - 0.08, x + 0.08], [low, low], [high, high], color=color_scale, alpha=0.25, lw=0,
                            zorder=1)
            # the parameter with its uncertainty
            value, lower, upper = pf.parameter(parameter_rows, fits[s], pf.sets[i], name)
            points[s] = ax.errorbar([x], [value], yerr=[[value - lower], [upper - value]], fmt=markers[s],
                                    color=colors[s], markersize=6, elinewidth=2, capsize=0, zorder=3)

    ax.set_ylim(-2.1, 2.1)
    ax.set_yticks([-2, -1, 0, 1, 2])
    ax.set_ylabel(ylabels[j])
    ax.text(0.01, 0.96, texts[j], transform=ax.transAxes, ha='left', va='top', fontsize=12, color='0.35')

# the names of the sets below the lower panel
names = []
for name in pf.sets:
    names.append(tools.set_label[name])
axes[1].set_xlim(-0.6, 6.6)
axes[1].set_xticks([0, 1, 2, 3, 4, 5, 6])
axes[1].set_xticklabels(names)

box = Patch(color=color_scale, alpha=0.25, lw=0)
handles = [points[0], points[1], box, points[2], points[3]]
labels = [r'D$^{\pm}$, fit to absolute $|\eta(\ell)|$', r'D$^{*\pm}$, fit to absolute $|\eta(\ell)|$',
          'range over the scales', r'D$^{\pm}$, fit to absolute $|\eta(\ell)|$ and normalized $p_T(D)$',
          r'D$^{*\pm}$, fit to absolute $|\eta(\ell)|$ and normalized $p_T(D)$']
fig.legend(handles, labels, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=11)
tools.save(fig, 'pulls_ff_split_absolute.pdf')
