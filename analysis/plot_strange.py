# The strange-quark asymmetry A_s = x(s - sbar) and the ratio
# R_s = (s + sbar) / (ubar + dbar) of the seven PDF sets at Q = 5 GeV with
# their PDF uncertainties. Writes figures/strange_Q5GeV_no_xs.pdf
#
#   python3 analysis/plot_strange.py

import math

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import lhapdf

import plot_tools as tools
import predictions as pr

q = 5.      # GeV
x = np.logspace(-5, math.log10(0.7), 100)

# left column: the sets that fit s - sbar, right column: the sets with s = sbar
left_sets = ['MSHT20nnlo_as118', 'NNPDF31_nnlo_as_0118', 'NNPDF40_nnlo_as_01180']
right_sets = ['ATLASpdf21_T1', 'ABMP16als118_5_nnlo', 'CT18ANNLO', 'CT25NNLO']

# transparency of the bands
band_alpha = {'MSHT20nnlo_as118': 0.55, 'NNPDF31_nnlo_as_0118': 0.25, 'NNPDF40_nnlo_as_01180': 0.25,
              'ATLASpdf21_T1': 0.25, 'ABMP16als118_5_nnlo': 0.25, 'CT18ANNLO': 0.25, 'CT25NNLO': 0.25}

# A_s and R_s for every member of a set, then the PDF uncertainty:
# a_s[name] and r_s[name] are (central, lower, upper)
a_s = {}
r_s = {}
for name in left_sets + right_sets:
    pdfset = lhapdf.getPDFSet(name)
    members = pdfset.mkPDFs()
    a_s_members = np.zeros((len(members), len(x)))
    r_s_members = np.zeros((len(members), len(x)))
    for m in range(len(members)):
        for i in range(len(x)):
            # xfxQ is x times the PDF
            s = members[m].xfxQ(3, x[i], q)
            sbar = members[m].xfxQ(-3, x[i], q)
            ubar = members[m].xfxQ(-2, x[i], q)
            dbar = members[m].xfxQ(-1, x[i], q)
            a_s_members[m][i] = s - sbar
            r_s_members[m][i] = (s + sbar) / (ubar + dbar)
    a_s[name] = pr.pdf_uncertainty_lhapdf(pdfset, a_s_members)
    r_s[name] = pr.pdf_uncertainty_lhapdf(pdfset, r_s_members)

# figure with 2 x 2 panels
panel = 2.77            # height of a panel
head = 1.33             # above the panels: the legend and the scale
foot = 0.77
height = head + foot + 2.1 * panel
fig = plt.figure(figsize=(13, height))
fig.subplots_adjust(top=1 - head / height, bottom=foot / height, left=0.10, right=0.98, hspace=0.10, wspace=0.16)

inside = (x >= 0.0001) & (x <= 0.3)
panel_number = [[1, 2], [3, 4]]     # [row][col]

for col in range(2):
    if col == 0:
        names = left_sets
    else:
        names = right_sets
    for row in range(2):        # upper row A_s, lower row R_s
        ax = fig.add_subplot(2, 2, panel_number[row][col])
        lows = []
        highs = []
        for name in names:
            if row == 0:
                central, lower, upper = a_s[name]
            else:
                central, lower, upper = r_s[name]
            ax.fill_between(x, lower, upper, color=tools.band_color[name], alpha=band_alpha[name], lw=0, zorder=2)
            ax.plot(x, central, color=tools.set_color[name], lw=1.8, zorder=3)
            lows.append(central[inside].min())
            highs.append(central[inside].max())
        if row == 0:
            ax.axhline(0, color='0.6', lw=0.8, zorder=1)

        # every panel has its own y range
        low = min(lows)
        high = max(highs)
        span = max(high - low, 0.001)
        ax.set_ylim(low - 0.35 * span, high + 0.35 * span)

        ax.set_xscale('log')
        ax.set_xlim(x[0], x[-1])
        ax.set_xticks([0.00001, 0.0001, 0.001, 0.01, 0.1])
        if row == 0:
            ax.tick_params(labelbottom=False)
            if col == 0:
                ax.set_title(r'fitted $s - \bar{s}$', fontsize=13, color='0.35')
            else:
                ax.set_title(r'$s = \bar{s}$', fontsize=13, color='0.35')
        else:
            ax.set_xticklabels(['0.00001', '0.0001', '0.001', '0.01', '0.1'])
            ax.set_xlabel(r'$x$')
        if col == 0:
            if row == 0:
                ax.set_ylabel(r'$A_s = x(s - \bar{s})$')
            else:
                ax.set_ylabel(r'$R_s = (s + \bar{s}) / (\bar{u} + \bar{d})$')
        tools.style(ax)

names = ['MSHT20nnlo_as118', 'ATLASpdf21_T1', 'NNPDF31_nnlo_as_0118', 'ABMP16als118_5_nnlo',
         'NNPDF40_nnlo_as_01180', 'CT18ANNLO', 'empty', 'CT25NNLO']
handles = []
labels = []
for name in names:
    if name == 'empty':
        handles.append(Line2D([], [], alpha=0))
        labels.append('')
    else:
        handles.append(tools.set_handle(name, 1.8, band_alpha[name]))
        labels.append(tools.set_label[name])
fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1 - 0.07 / height),
           columnspacing=1.2)
fig.text(0.5, 1 - 1.05 / height, r'$Q$ = 5 GeV', ha='center', fontsize=14, color='0.35')
tools.save(fig, 'strange_Q5GeV_no_xs.pdf')
