# The strange sea x (s + sbar) / 2 at Q = 5 GeV after the fit of the PDFs and
# the FF to both distributions, divided by the strange sea before the fit.
# One panel for every PDF set, with the PDF uncertainty after the fit and the
# range over the 15 scale points. Reads results/fit_strange.csv (fit.py) and
# results/scales_strange.csv (fit_scales.py), writes
# figures/scale_check_strange_sea_eta+pt.pdf
#
#   python3 analysis/plot_fit_strange.py

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import plot_tools as tools
import profiling as pf

color_before = 'tab:blue'
color_after = 'tab:orange'
color_scale = 'tab:red'

rows = pf.read_csv('fit_strange.csv')
scale_rows = pf.read_csv('scales_strange.csv')

# figure with 2 x 4 panels, the last one stays empty
width = 13.6
head = 0.95     # above the panels: the legend and the header
foot = 0.65
height = head + 2 * 2.9 + foot
fig = plt.figure(figsize=(width, height))
fig.subplots_adjust(top=1 - head / height, bottom=foot / height, left=0.75 / width, right=1 - 0.15 / width,
                    hspace=0.08, wspace=0.28)

for i in range(7):
    name = pf.sets[i]
    ax = fig.add_subplot(2, 4, i + 1)
    x = pf.column(rows, 'eta+pt', name, 'x')
    before = pf.column(rows, 'eta+pt', name, 'before')
    after = pf.column(rows, 'eta+pt', name, 'after')
    lower = pf.column(rows, 'eta+pt', name, 'after_lower')
    upper = pf.column(rows, 'eta+pt', name, 'after_upper')

    # the strange sea after the fit at the 15 scale points. In the table the
    # scale points come one after the other, with the 100 x values each
    values = pf.column(scale_rows, 'eta+pt', name, 'after')
    at_scales = np.zeros((15, 100))
    for s in range(15):
        at_scales[s] = values[100 * s:100 * s + 100]
    at_scales = at_scales / before
    scale_low = at_scales.min(axis=0)
    scale_high = at_scales.max(axis=0)

    # the strange sea after the fit with its PDF uncertainty, the range over
    # the scales and the line at 1 for the strange sea before the fit
    ratio = after / before
    ratio_low = lower / before
    ratio_high = upper / before
    ax.fill_between(x, ratio_low, ratio_high, color=color_after, alpha=0.25, lw=0, zorder=1)
    ax.plot(x, ratio, color=color_after, lw=1.4, zorder=4)
    ax.fill_between(x, scale_low, scale_high, color=color_scale, alpha=0.30, lw=0, zorder=3)
    ax.plot(x, np.ones(100), color=color_before, lw=1.6, zorder=2)

    ax.set_xscale('log')
    ax.set_xlim(0.0001, x[-1])
    # every panel has its own y range, with room on top for the name of the set
    inside = (x >= 0.001) & (x <= 0.3)
    low = min(ratio_low[inside].min(), scale_low[inside].min(), 1.)
    high = max(ratio_high[inside].max(), scale_high[inside].max(), 1.)
    pad = 0.06 * (high - low)
    ax.set_ylim(low - pad, high + 2.5 * pad)

    ax.grid(True, color='0.88', lw=0.5)
    ax.set_xticks([0.0001, 0.001, 0.01, 0.1])
    if i >= 3:
        # no panel below this one
        ax.set_xticklabels(['0.0001', '0.001', '0.01', '0.1'])
        ax.set_xlabel(r'$x$')
    else:
        ax.tick_params(labelbottom=False)
    if i == 0 or i == 4:
        ax.set_ylabel('Ratio')
    ax.text(0.04, 0.95, tools.set_label[name], transform=ax.transAxes, ha='left', va='top', fontsize=12)

handles = [Line2D([], [], color=color_before, lw=1.6),
           (Patch(color=color_after, alpha=0.25), Line2D([], [], color=color_after, lw=1.4)),
           (Patch(color=color_scale, alpha=0.30), Line2D([], [], color=color_after, lw=1.4))]
labels = ['Before', 'Profiled (PDF + FF)', 'Profiled (scale)']
fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0),
           handlelength=2.2)
fig.text(0.5, 1 - 0.5 / height, r'$x\,(s + \bar{s})\,/\,2$ at $Q$ = 5 GeV, fit to $|\eta(\ell)|$ and $p_T(D)$',
         ha='center', va='top', fontsize=13, color='0.35')
tools.save(fig, 'scale_check_strange_sea_eta+pt.pdf')
