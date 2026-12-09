# The predictions before and after the fit of the PDFs and the FF to both
# distributions, divided by the ATLAS data, for the two channels of D* or of
# D, and Rc. One figure for every PDF set and for D* and D. Reads
# results/fit_points.csv (fit.py), writes
# figures/data_eta+pt_<set>_<species>.pdf with <species> = Dstar, D
#
#   python3 analysis/plot_fit_data.py

import math

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import atlas_data as ad
import chi2
import plot_tools as tools
import profiling as pf

color_atlas = 'tab:blue'
color_before = 'tab:orange'
color_after = 'tab:green'

rows = pf.read_csv('fit_points.csv')

# the numbers of the points among the 42 points: the five bins of a channel
# in |eta(l)| and in pT(D), and Rc of a species
bins = {('eta', 'dplus'): [0, 1, 2, 3, 4], ('eta', 'dminus'): [5, 6, 7, 8, 9],
        ('eta', 'dstarplus'): [10, 11, 12, 13, 14], ('eta', 'dstarminus'): [15, 16, 17, 18, 19],
        ('pt', 'dplus'): [22, 23, 24, 25, 26], ('pt', 'dminus'): [27, 28, 29, 30, 31],
        ('pt', 'dstarplus'): [32, 33, 34, 35, 36], ('pt', 'dstarminus'): [37, 38, 39, 40, 41]}
rc_point = {'D': 20, 'Dstar': 21}
rc_label = {'D': r'$R_c(D)$', 'Dstar': r'$R_c(D^*)$'}
rc_channels = {'D': r'W$^{\pm}$D$^{\mp}$ (OS$-$SS)', 'Dstar': r'W$^{\pm}$D$^{*\mp}$ (OS$-$SS)'}

# the statistical and the systematic part of the covariance of the fit, for
# the errors of Rc of ATLAS
cov_stat = chi2.covariance_eta('stat')
cov_syst = chi2.covariance_eta('syst')

for pdfname in pf.sets:
    # the points of the fit to both distributions: the ATLAS value and the
    # prediction before and after the fit with the ends of its uncertainty
    atlas = pf.column(rows, 'eta+pt', pdfname, 'atlas')
    before = pf.column(rows, 'eta+pt', pdfname, 'before')
    before_lower = pf.column(rows, 'eta+pt', pdfname, 'before_lower')
    before_upper = pf.column(rows, 'eta+pt', pdfname, 'before_upper')
    after = pf.column(rows, 'eta+pt', pdfname, 'after')
    after_lower = pf.column(rows, 'eta+pt', pdfname, 'after_lower')
    after_upper = pf.column(rows, 'eta+pt', pdfname, 'after_upper')

    for species in ['Dstar', 'D']:
        rc = rc_point[species]

        # |eta(l)| on the left, pT(D) on the right, in both the two channels on top
        # of each other. Below them is the panel with Rc
        width = 15
        panel = 1.71            # height of a channel panel
        head = 0.77             # above the panels: the legend
        foot = 0.55
        height = 3.65 * panel + head + foot
        fig = plt.figure(figsize=(width, height))
        fig.subplots_adjust(top=1 - head / height, bottom=(foot + 1.65 * panel) / height, left=0.07, right=0.985,
                            hspace=0, wspace=0.22)
        panel_number = [[1, 2], [3, 4]]     # [row][col]

        for col in range(2):
            if col == 0:
                obs = 'eta'
            else:
                obs = 'pt'
            edges = tools.edges[obs]
            # the points are drawn in the middle of the bins
            centers = []
            for b in range(5):
                if tools.log_axis[obs]:
                    centers.append(math.sqrt(edges[b] * edges[b + 1]))
                else:
                    centers.append((edges[b] + edges[b + 1]) / 2)

            for row in range(2):
                channel = tools.channels[species][row]
                ax = fig.add_subplot(2, 2, panel_number[row][col])
                points = bins[(obs, channel)]
                data = atlas[points]

                # ATLAS is at 1. The band is its systematic uncertainty, the bars are
                # the statistical one
                table = ad.distribution(channel, obs)
                ax.fill_between(centers, 1 - table['norm_syst_down'] / table['norm'],
                                1 + table['norm_syst_up'] / table['norm'], color=color_atlas, alpha=0.3, lw=0, zorder=1)
                ax.errorbar(centers, [1, 1, 1, 1, 1], yerr=table['norm_stat'] / table['norm'], fmt='none',
                            ecolor=color_atlas, elinewidth=2, capsize=0, zorder=4)

                # the prediction before the fit with its uncertainty, then the one
                # after the fit
                ax.fill_between(centers, before_lower[points] / data, before_upper[points] / data, color=color_before,
                                alpha=0.3, lw=0, zorder=2)
                ax.plot(centers, before[points] / data, color=color_before, lw=1.6, zorder=3)
                ax.fill_between(centers, after_lower[points] / data, after_upper[points] / data, color=color_after,
                                alpha=0.3, lw=0, zorder=2)
                ax.plot(centers, after[points] / data, color=color_after, lw=1.6, zorder=3)
                ax.axhline(1, color='black', lw=0.6, ls=':', zorder=0)

                if tools.log_axis[obs]:
                    ax.set_xscale('log')
                    ax.minorticks_off()
                    ax.set_xticks(edges)
                    ax.set_xticklabels(tools.xtick_labels[obs])
                ax.set_xlim(edges[0], edges[5])
                ax.set_ylabel('Theory / Data')

                # more room on top for the name of the channel
                low, high = ax.get_ylim()
                high = high + 0.12 * (high - low)
                ax.set_ylim(low, high)
                # ticks every 0.05, but not close to the edges where the panels touch
                margin = 0.04 * (high - low)
                ticks = []
                labels = []
                for t in np.arange(0.5, 1.5, 0.05):
                    if t > low + margin and t < high - margin:
                        ticks.append(t)
                        labels.append('%.2f' % t)
                ax.set_yticks(ticks)
                ax.set_yticklabels(labels)

                ax.text(0.03, 0.92, tools.channel_title[channel], transform=ax.transAxes, ha='left', va='top',
                        fontsize=12)
                if row == 0:
                    ax.tick_params(labelbottom=False)
                else:
                    ax.set_xlabel(tools.xlabel[obs])

        # Rc, in the middle below the other panels. The band and the bar of
        # ATLAS are the systematic and the statistical error
        ax = fig.add_axes([6.4 / width, foot / height, 3.0 / width, 1.3 * panel / height])
        stat = math.sqrt(cov_stat[rc][rc])
        syst = math.sqrt(cov_syst[rc][rc])
        ax.fill_between([-0.4, 0.4], [atlas[rc] - syst, atlas[rc] - syst], [atlas[rc] + syst, atlas[rc] + syst],
                        color=color_atlas, alpha=0.3, lw=0, zorder=1)
        ax.fill_between([-0.4, 0.4], [before_lower[rc], before_lower[rc]], [before_upper[rc], before_upper[rc]],
                        color=color_before, alpha=0.3, lw=0, zorder=2)
        ax.plot([-0.4, 0.4], [before[rc], before[rc]], color=color_before, lw=1.6, zorder=3)
        ax.fill_between([-0.4, 0.4], [after_lower[rc], after_lower[rc]], [after_upper[rc], after_upper[rc]],
                        color=color_after, alpha=0.3, lw=0, zorder=2)
        ax.plot([-0.4, 0.4], [after[rc], after[rc]], color=color_after, lw=1.6, zorder=3)
        atlas_point = ax.errorbar([0], [atlas[rc]], yerr=[stat], fmt='o', color=color_atlas, markersize=6, elinewidth=2,
                                  capsize=0, zorder=4)
        low, high = ax.get_ylim()
        ax.set_ylim(low, high + 0.3 * (high - low))
        ax.set_xlim(-0.6, 0.6)
        ax.set_xticks([0])
        ax.set_xticklabels([rc_label[species]])
        ax.set_ylabel(r'$R_c$')
        ax.text(0.03, 0.92, rc_channels[species], transform=ax.transAxes, ha='left', va='top', fontsize=12)

        handles = [atlas_point, Patch(color=color_atlas, alpha=0.3),
                   (Patch(color=color_before, alpha=0.3), Line2D([], [], color=color_before, lw=1.6)),
                   (Patch(color=color_after, alpha=0.3), Line2D([], [], color=color_after, lw=1.6))]
        labels = ['ATLAS (stat.)', 'ATLAS (syst.)', pdfname + ' (PDF + FF)', 'Profiled (PDF + FF)']
        fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0),
                   handlelength=2.2)
        tools.save(fig, 'data_eta+pt_' + pdfname + '_' + species + '.pdf')
