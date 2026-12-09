# The dependence of the NNLO predictions on alpha_s(mZ) for six PDF families,
# for the two channels of D* and of D. Writes into figures/, with
# <species> = Dstar, D:
#   alphas_fiducial_rc_<species>.pdf                              the fiducial cross sections and Rc against alpha_s(mZ)
#   alphas_eta_<species>.pdf, alphas_pt_<species>.pdf             the distributions with their alpha_s uncertainty,
#   alphas_eta_norm_<species>.pdf, alphas_pt_norm_<species>.pdf   divided by MSHT20
#
# The alpha_s uncertainty of a prediction is the slope of a straight line
# through its values at the five alpha_s(mZ), times 0.001
#
#   python3 analysis/plot_alphas.py

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import plot_tools as tools
import predictions as pr

alphas = [0.116, 0.117, 0.118, 0.119, 0.120]
delta_alphas = 0.001        # uncertainty of alpha_s(mZ)

# the families are named by their set at alpha_s(mZ) = 0.118. For every
# family the table and the PDF member of the fit at each of the five alpha_s
families = ['MSHT20nnlo_as118', 'NNPDF31_nnlo_as_0118', 'NNPDF40_nnlo_as_01180',
            'ABMP16als118_5_nnlo', 'CT18ANNLO', 'CT25NNLO']
fits = {
    'MSHT20nnlo_as118': [('MSHT20nnlo_as_smallrange', 2), ('MSHT20nnlo_as_smallrange', 3), ('MSHT20nnlo_as118', 0),
                         ('MSHT20nnlo_as_smallrange', 4), ('MSHT20nnlo_as_smallrange', 5)],
    'NNPDF31_nnlo_as_0118': [('NNPDF31_nnlo_as_0116', 0), ('NNPDF31_nnlo_as_0117', 0), ('NNPDF31_nnlo_as_0118', 0),
                             ('NNPDF31_nnlo_as_0119', 0), ('NNPDF31_nnlo_as_0120', 0)],
    'NNPDF40_nnlo_as_01180': [('NNPDF40_nnlo_as_01160', 0), ('NNPDF40_nnlo_as_01170', 0), ('NNPDF40_nnlo_as_01180', 0),
                              ('NNPDF40_nnlo_as_01190', 0), ('NNPDF40_nnlo_as_01200', 0)],
    'ABMP16als118_5_nnlo': [('ABMP16als116_5_nnlo', 0), ('ABMP16als117_5_nnlo', 0), ('ABMP16als118_5_nnlo', 0),
                            ('ABMP16als119_5_nnlo', 0), ('ABMP16als120_5_nnlo', 0)],
    'CT18ANNLO': [('CT18ANNLO_as_0116', 0), ('CT18ANNLO_as_0117', 0), ('CT18ANNLO', 0),
                  ('CT18ANNLO_as_0119', 0), ('CT18ANNLO_as_0120', 0)],
    'CT25NNLO': [('CT25NNLO_as_relabelled', 7), ('CT25NNLO_as_relabelled', 8), ('CT25NNLO', 0),
                 ('CT25NNLO_as_relabelled', 9), ('CT25NNLO_as_relabelled', 10)]
}


tables = {}
for family in families:
    for name, member in fits[family]:
        if name not in tables:
            tables[name] = pr.read_table(name, scales=False)


def predictions_at_alphas(family, obs, channel):
    # the NNLO prediction at the five alpha_s, array [alpha_s][bin]
    values = []
    for name, member in fits[family]:
        values.append(pr.prediction(tables[name], obs, 'NNLO', channel, member))
    return np.array(values)


def alphas_uncertainty(values):
    # values[i][bin] = prediction at alphas[i]. In every bin: slope of a
    # straight line through the five points, times the uncertainty of alpha_s(mZ)
    nbins = values.shape[1]
    uncertainty = np.zeros(nbins)
    for b in range(nbins):
        slope, offset = np.polyfit(alphas, values[:, b], 1)
        uncertainty[b] = abs(slope) * delta_alphas
    return uncertainty


for species in ['Dstar', 'D']:
    channels = tools.channels[species]

    # the figure with the fiducial cross sections of the two channels and Rc
    # against alpha_s(mZ). Three panels, the two with the cross sections share
    # their y axis

    width = 11
    height = 4.8
    left_margin = 1.21
    right_margin = 0.22
    head = 1.16         # above the panels: the legend and the titles
    foot = 0.75
    gap = 0.08          # between the two cross section panels, in panel widths
    rc_gap = 1.05       # before the Rc panel
    w = (width - left_margin - right_margin - rc_gap) / (3 + gap)
    h = height - head - foot
    fig = plt.figure(figsize=(width, height))
    ax0 = fig.add_axes([left_margin / width, foot / height, w / width, h / height])
    ax1 = fig.add_axes([(left_margin + (1 + gap) * w) / width, foot / height, w / width, h / height], sharey=ax0)
    ax2 = fig.add_axes([(left_margin + (2 + gap) * w + rc_gap) / width, foot / height, w / width, h / height])
    axes = [ax0, ax1, ax2]

    lows = []       # lowest and highest point drawn in each of the three panels
    highs = []
    for i in range(3):
        ax = axes[i]
        if i == 0:
            obs = 'fid'
            channel = channels[0]
            value, down, up = tools.atlas_fiducial(channel)
            ax.set_title(tools.channel_title[channel], fontsize=13, color='0.35')
        if i == 1:
            obs = 'fid'
            channel = channels[1]
            value, down, up = tools.atlas_fiducial(channel)
            ax.set_title(tools.channel_title[channel], fontsize=13, color='0.35')
        if i == 2:
            obs = 'rc'
            channel = channels[0]
            value, down, up = tools.atlas_rc(species)
            ax.set_title(tools.rc_title[species], fontsize=13, color='0.35')

        # the ATLAS value does not depend on alpha_s: gray band with a line at its value
        ax.axhspan(value - down, value + up, color='0.88', lw=0, zorder=0)
        ax.axhline(value, color='black', lw=1.2, zorder=1)
        low = value - down
        high = value + up

        # the five fits of every family as dots joined by lines
        for family in families:
            values = predictions_at_alphas(family, obs, channel)[:, 0]      # fid and rc have one bin
            ax.plot(alphas, values, color=tools.set_color[family], lw=1.8, marker='o', markersize=5, zorder=3)
            low = min(low, values.min())
            high = max(high, values.max())
        lows.append(low)
        highs.append(high)

        tools.style(ax)
        ax.grid(axis='x', color='0.9', lw=0.8)
        ax.set_xlabel(r'$\alpha_s(m_Z)$')
        ax.set_xticks(alphas)
        ax.set_xticklabels(['0.116', '', '0.118', '', '0.120'])
        ax.set_xlim(0.1156, 0.1204)

    # the cross sections: the y range holds everything drawn in the two panels
    low = min(lows[0], lows[1])
    high = max(highs[0], highs[1])
    pad = 0.06 * (high - low)
    low = low - pad
    high = high + pad
    ax0.set_ylim(low, high)
    # Rc: the y range has the same relative width as the one of the cross
    # sections, so a change of one percent is equally tall in the three panels
    relative = (high - low) / ((high + low) / 2)
    middle = (lows[2] + highs[2]) / 2
    ax2.set_ylim(middle * (1 - relative / 2), middle * (1 + relative / 2))

    ax0.set_ylabel(r'$\sigma_{\rm fid}$ [pb]')
    ax1.tick_params(labelleft=False)
    ax2.set_ylabel(r'$R_c$')

    names = ['MSHT20nnlo_as118', 'ABMP16als118_5_nnlo', 'NNPDF31_nnlo_as_0118', 'CT18ANNLO',
             'NNPDF40_nnlo_as_01180', 'CT25NNLO']
    handles = []
    labels = []
    for name in names:
        handles.append(Line2D([], [], color=tools.set_color[name], lw=1.8, marker='o', markersize=5))
        labels.append(tools.set_label[name])
    atlas = (Patch(color='0.88'), Line2D([], [], color='black', lw=1.2))
    empty = Line2D([], [], alpha=0)
    handles = handles + [atlas, empty]
    labels = labels + ['ATLAS (stat ⊕ syst)', '']
    fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.2)
    tools.save(fig, 'alphas_fiducial_rc_' + species + '.pdf')

    # the four distribution figures. Everything is divided by MSHT20 at
    # alpha_s(mZ) = 0.118. For every family a line at its prediction at 0.118
    # and a box for the alpha_s uncertainty. The seven slots of a bin, from
    # left to right:
    in_slot = ['MSHT20nnlo_as118', 'NNPDF31_nnlo_as_0118', 'NNPDF40_nnlo_as_01180', 'ATLAS',
               'ABMP16als118_5_nnlo', 'CT18ANNLO', 'CT25NNLO']

    for obs in ['eta', 'pt', 'eta_norm', 'pt_norm']:
        edges = tools.edges[obs]
        cells = tools.slots(obs)
        fig, axes = tools.two_panels()
        lows = []       # lowest point of everything drawn in the two panels
        highs = []      # arrays with the highest point of every bin
        for i in range(2):
            ax = axes[i]
            channel = channels[i]
            ref = pr.prediction(tables['MSHT20nnlo_as118'], obs, 'NNLO', channel)

            ax.axhline(1., color='0.6', lw=1.0, zorder=1)
            # thin lines between the bins
            for b in [1, 2, 3, 4]:
                ax.axvline(edges[b], color='0.75', lw=0.8, zorder=1.5)

            for j in range(7):
                family = in_slot[j]
                if family == 'ATLAS':
                    continue
                values = predictions_at_alphas(family, obs, channel)
                central = values[2] / ref       # the fit at 0.118
                half = alphas_uncertainty(values) / ref
                for b in range(5):
                    left, right = cells[b][j]
                    ax.fill_between([left, right], [central[b] - half[b], central[b] - half[b]],
                                    [central[b] + half[b], central[b] + half[b]], lw=0,
                                    color=tools.band_color[family], alpha=0.55, zorder=3)
                    ax.plot([left, right], [central[b], central[b]], color=tools.set_color[family], lw=2.2,
                            solid_capstyle='butt', zorder=4)
                lows.append((central - half).min())
                highs.append(central + half)

            value, down, up = tools.atlas_distribution(obs, channel)
            points = tools.draw_atlas(ax, obs, value / ref, down / ref, up / ref)
            lows.append(((value - down) / ref).min())
            highs.append((value + up) / ref)

            tools.finish_panel(ax, obs, channel)
            ax.set_ylabel('Ratio to MSHT20')
        axes[1].set_xlabel(tools.xlabel[obs])

        # one y range for the two panels that holds everything drawn
        low = min(lows)
        highest = np.max(highs, axis=0)     # highest point of every bin
        pad = 0.06 * (highest.max() - low)
        bottom = low - pad
        if obs == 'pt' or obs == 'pt_norm':
            under_name = max(highest[0], highest[1])
        else:
            under_name = highest[0]
        top = max(highest.max() + pad, bottom + (under_name - bottom) / 0.84)
        axes[0].set_ylim(bottom, top)
        axes[1].set_ylim(bottom, top)

        names = ['MSHT20nnlo_as118', 'ABMP16als118_5_nnlo', 'NNPDF31_nnlo_as_0118', 'CT18ANNLO',
                 'NNPDF40_nnlo_as_01180', 'CT25NNLO']
        handles = []
        labels = []
        for name in names:
            handles.append(tools.set_handle(name, 2.2, 0.55))
            labels.append(tools.set_label[name])
        box = Patch(facecolor='white', edgecolor='0.25', lw=1.2)
        handles = handles + [points, box]
        labels = labels + ['ATLAS (stat ⊕ syst)', r'$\alpha_s$ uncertainty']
        fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0),
                   columnspacing=1.2)
        tools.save(fig, 'alphas_' + obs + '_' + species + '.pdf')
