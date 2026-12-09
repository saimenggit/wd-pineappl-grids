# The NNLO predictions of seven PDF sets with their PDF uncertainties and the
# ATLAS data, for the two channels of D* and of D. Writes into figures/, with
# <species> = Dstar, D:
#   sets_eta_<species>.pdf, sets_pt_<species>.pdf             the distributions, divided by MSHT20
#   sets_eta_norm_<species>.pdf, sets_pt_norm_<species>.pdf   the normalized distributions
#   sets_fiducial_rc_<species>.pdf                            the fiducial cross sections and Rc
#
#   python3 analysis/plot_sets.py

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import plot_tools as tools
import predictions as pr

sets = ['MSHT20nnlo_as118', 'ATLASpdf21_T1', 'ABMP16als118_5_nnlo', 'NNPDF31_nnlo_as_0118',
        'NNPDF40_nnlo_as_01180', 'CT18ANNLO', 'CT25NNLO']

# only the PDF members at the central scale are needed here
tables = {}
for name in sets:
    tables[name] = pr.read_table(name, scales=False)


# the four distribution figures. Everything is divided by the central value
# of MSHT20, which is drawn behind the other sets. The others are in the
# seven slots of a bin, from left to right:
reference = 'MSHT20nnlo_as118'
in_slot = ['ATLASpdf21_T1', 'NNPDF31_nnlo_as_0118', 'NNPDF40_nnlo_as_01180', 'ATLAS',
           'ABMP16als118_5_nnlo', 'CT18ANNLO', 'CT25NNLO']

for species in ['Dstar', 'D']:
    channels = tools.channels[species]

    for obs in ['eta', 'pt', 'eta_norm', 'pt_norm']:
        edges = tools.edges[obs]
        cells = tools.slots(obs)
        fig, axes = tools.two_panels()
        for i in range(2):
            ax = axes[i]
            channel = channels[i]

            # MSHT20: its PDF uncertainty is the yellow band over the whole bin,
            # its central value the red line at 1
            ref, lower, upper = pr.pdf_uncertainty(reference, tables[reference], obs, 'NNLO', channel)
            lower = lower / ref
            upper = upper / ref
            for b in range(5):
                ax.fill_between([edges[b], edges[b + 1]], [lower[b], lower[b]], [upper[b], upper[b]], lw=0,
                                color=tools.band_color[reference], alpha=0.55, zorder=1)
            ax.step(edges, [1, 1, 1, 1, 1, 1], where='post', color=tools.set_color[reference], lw=2.0, zorder=1.6)
            lows = [lower.min()]
            highs = [upper.max()]

            # thin lines between the bins
            for b in [1, 2, 3, 4]:
                ax.axvline(edges[b], color='0.75', lw=0.8, zorder=1.5)

            # the other sets: a box for the PDF uncertainty, a line for the central value
            for j in range(7):
                name = in_slot[j]
                if name == 'ATLAS':
                    continue
                central, lower, upper = pr.pdf_uncertainty(name, tables[name], obs, 'NNLO', channel)
                central = central / ref
                lower = lower / ref
                upper = upper / ref
                color = tools.set_color[name]
                for b in range(5):
                    left, right = cells[b][j]
                    # white below the box, otherwise the yellow band shines through
                    ax.fill_between([left, right], [lower[b], lower[b]], [upper[b], upper[b]], lw=0,
                                    color='white', zorder=2.5)
                    ax.fill_between([left, right], [lower[b], lower[b]], [upper[b], upper[b]], lw=0,
                                    color=color, alpha=0.55, zorder=3)
                    ax.plot([left, right], [central[b], central[b]], color=color, lw=2.2,
                            solid_capstyle='butt', zorder=4)
                lows.append(lower.min())
                highs.append(upper.max())

            value, down, up = tools.atlas_distribution(obs, channel)
            points = tools.draw_atlas(ax, obs, value / ref, down / ref, up / ref)

            if obs != 'pt_norm':
                lows.append(((value - down) / ref).min())
                highs.append(((value + up) / ref).max())
            low = min(lows)
            high = max(highs)
            pad = 0.06 * (high - low)
            ax.set_ylim(low - pad, high + pad + 0.28 * (high - low))

            tools.finish_panel(ax, obs, channel)
            ax.set_ylabel('Ratio to MSHT20')
        axes[1].set_xlabel(tools.xlabel[obs])

        names = ['MSHT20nnlo_as118', 'ABMP16als118_5_nnlo', 'ATLASpdf21_T1', 'CT18ANNLO',
                 'NNPDF31_nnlo_as_0118', 'CT25NNLO', 'NNPDF40_nnlo_as_01180']
        handles = []
        labels = []
        for name in names:
            handles.append(tools.set_handle(name, 2.2, 0.55))
            labels.append(tools.set_label[name])
        empty = Line2D([], [], alpha=0)
        handles = handles + [empty, points, empty]
        labels = labels + ['', 'ATLAS (stat ⊕ syst)', '']
        fig.legend(handles, labels, loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0),
                   columnspacing=1.2)
        tools.save(fig, 'sets_' + obs + '_' + species + '.pdf')

    # the figure with the fiducial cross sections of the two channels and Rc.
    # One row for every set with a dot for the central value and a bar for the
    # PDF uncertainty. ATLAS is the gray band with a line at its value

    height = 4.6
    fig, axes = plt.subplots(1, 3, figsize=(11, height), sharey=True)
    fig.subplots_adjust(top=1 - 0.8 / height, bottom=0.75 / height, left=0.17, right=0.97, wspace=0.10)
    for i in range(3):
        ax = axes[i]
        if i == 0:
            obs = 'fid'
            channel = channels[0]
            value, down, up = tools.atlas_fiducial(channel)
        if i == 1:
            obs = 'fid'
            channel = channels[1]
            value, down, up = tools.atlas_fiducial(channel)
        if i == 2:
            obs = 'rc'
            channel = channels[0]
            value, down, up = tools.atlas_rc(species)
        ax.axvspan(value - down, value + up, color='0.88', lw=0, zorder=0)
        ax.axvline(value, color='black', lw=1.2, zorder=1)

        # the sets from top to bottom at y = 0, -1, ..., -6
        for k in range(7):
            name = sets[k]
            central, lower, upper = pr.pdf_uncertainty(name, tables[name], obs, 'NNLO', channel)
            color = tools.band_color[name]
            ax.plot([lower[0], upper[0]], [-k, -k], color=color, lw=7, solid_capstyle='butt', zorder=3)
            ax.plot([central[0]], [-k], 'o', color=color, markersize=8, markeredgecolor='white', zorder=4)

        if obs == 'fid':
            ax.set_title(tools.channel_title[channel], fontsize=13, color='0.35')
            ax.set_xlabel(r'$\sigma_{\rm fid}$ [pb]')
        else:
            ax.set_title(tools.rc_title[species], fontsize=13, color='0.35')
            ax.set_xlabel(r'$R_c$')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(axis='x', color='0.9', lw=0.8)
        ax.set_axisbelow(True)

    # the names of the sets on the y axis
    names_on_axis = []
    for name in sets:
        names_on_axis.append(tools.set_label[name])
    axes[0].set_yticks([0, -1, -2, -3, -4, -5, -6])
    axes[0].set_yticklabels(names_on_axis)
    axes[0].set_ylim(-6.7, 0.7)
    axes[0].tick_params(axis='y', length=0)

    outline = (Patch(facecolor='white', edgecolor='0.25', lw=1.2),
               Line2D([], [], marker='o', markersize=8, markerfacecolor='white', markeredgecolor='0.25', ls='none'))
    atlas = (Patch(color='0.88'), Line2D([], [], color='black', lw=1.2))
    fig.legend([outline, atlas], ['NNLO (PDF)', 'ATLAS (stat ⊕ syst)'], loc='upper center', ncol=2,
               frameon=False, bbox_to_anchor=(0.57, 1.0), handlelength=3.0)
    tools.save(fig, 'sets_fiducial_rc_' + species + '.pdf')
