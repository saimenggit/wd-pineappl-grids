# W + D(*) grids at NNLO: demo, tables and analysis scripts

Scripts and tables for the paper "Simultaneous PDF and Fragmentation Function Grids at NNLO in QCD"
(arXiv:XXXX.XXXXX). The paper presents PineAPPL grids for pp -> W(-> l nu) + D(*) at 13 TeV for the
ATLAS measurement arXiv:2302.00336, computed with STRIPPER.
The grids are on Zenodo: https://doi.org/10.5281/zenodo.24684837

## Contents

```
demo.py                 gets a prediction from the grids with the pineappl command
analysis/               the fits and the figures of the paper, they start from the tables
make_tables/            the scripts that make the tables
tables/predictions/     the predictions from the grids for the PDF sets of the paper
tables/ATLAS/           the ATLAS data from HEPData, https://doi.org/10.17182/hepdata.136060.v1
tables/direct/          STRIPPER's direct results (XML files) for the closure test of the grids
tables/ff_directions/   the two directions of the FF that the fits vary
```

## Requirements

- LHAPDF with the PDF sets of the paper: `MSHT20nnlo_as118`, `ATLASpdf21_T1`, `ABMP16als118_5_nnlo`,
  `CT18ANNLO`, `CT25NNLO`, `NNPDF31_nnlo_as_0118`, `NNPDF40_nnlo_as_01180` and the two NNPDF sets with
  `_hessian`
- for the demo and `make_tables/` also the pineappl command (https://github.com/NNPDF/pineappl), the
  grids and the FF sets `DMesonFFs` and `SKM18` from the Zenodo record

All scripts are run from the top folder.

## The demo

```
python3 demo.py
```

It takes the grids from the folder `grids/`. Download them there, make a link with that name, or change
`grid_dir` in the script. The settings are at the top of the script: `order` (LO, NLO or NNLO), `obs`
(eta for |eta(l)|, pt for pT(D)), `pdf` (any PDF set of LHAPDF) and `ff`. It prints the pineappl
commands it runs and the cross section per bin in pb for W- and W+, at the central scale and the lowest
and the highest value of the 15 scale points.

The grids are named `WD_{LO,dNLO,dNNLO}_{Wm,Wp}_{eta,pt}.pineappl.lz4`, with Wm = W- and Wp = W+. LO
needs the two LO grids of the observable (40 to 50 MB each) and takes under a minute. NLO also needs the
dNLO grids (1.2 to 1.3 GB each) and takes about 6 minutes. NNLO also needs the dNNLO grids (7 to 8 GB
each, and about as much memory).

The plain command for one grid is:

```
pineappl convolve -i grids/WD_LO_Wm_eta.pineappl.lz4 MSHT20nnlo_as118,MSHT20nnlo_as118,DMesonFFs/2+f
```

- The grids have three convolutions: proton PDF, proton PDF, fragmentation function (FF). `+f` marks the
  third set as an FF; `/2` is the member.
- `-i` gives pb per bin, integrated over the bin.
- dNLO and dNNLO are the corrections alone: NLO = LO + dNLO, NNLO = LO + dNLO + dNNLO.
- The W+ grids give negative numbers. The demo flips the sign.
- A prediction adds the charm and the bottom part of the FF. These are two members of `DMesonFFs`, so two
  runs of the demo: `ff = 'DMesonFFs/2'` and `ff = 'DMesonFFs/3'` for D*.

The FF set `DMesonFFs`:

| member | FF                                        | use                    |
|--------|-------------------------------------------|------------------------|
| 0, 1   | AKSRV17, charm- and bottom-initiated part | D*+/-, alternative fit |
| 2, 3   | SKM18, charm- and bottom-initiated part   | D*+/-, default         |
| 4, 5   | SMSKA19, charm- and bottom-initiated part | D+/-                   |

More about the grids is in the README of the Zenodo record.

## The analysis

The scripts in `analysis/` read the tables. They do not need the grids. The numbers go to `results/` and
the figures to `figures/`.

```
python3 analysis/fit.py                    fits of the PDFs and the FF to the ATLAS data
python3 analysis/fit_scales.py             the same fits at the 15 scale points
python3 analysis/plot_sets.py              predictions of the seven PDF sets and the data
python3 analysis/plot_alphas.py            dependence of the predictions on alpha_s(mZ)
python3 analysis/plot_strange.py           the strange quark in the seven PDF sets
python3 analysis/plot_fit_data.py          predictions before and after the fit and the data
python3 analysis/plot_fit_strange.py       the strange sea after the fit
python3 analysis/plot_fit_constraints.py   how much the fits reduce the uncertainties
python3 analysis/plot_fit_ff.py            the FF after the fits
python3 analysis/plot_closure.py           the grids against STRIPPER's direct results
```

- `fit.py` and `fit_scales.py` have to run before the four `plot_fit` scripts.
- The chi^2 values are in `results/fit_chi2.csv`.
- Figures with `_Dstar` in the name are for D*+/-, as in the paper. The ones with `_D` are the same for
  D+/-.
- The other files in `analysis/` are tools used by these scripts.

## The prediction tables

```
tables/predictions/members_<set>.csv         all members of the PDF set at the central scale
tables/predictions/scales_<set>.csv          member 0 at the 15 scale points
tables/predictions/SKM18/members_<set>.csv   member 0 with 100 replicas of the D* FF
```

One row is one bin. The columns are `set`, `member`, `ff`, `xir`, `xif`, `xia`, `piece`, `sign`, `obs`,
`bin`, `low`, `high` and `value`. `value` is the cross section in the bin in pb.

- `piece` is LO, dNLO or dNNLO. The pieces have to be added.
- `ff` is the member of `DMesonFFs`. The charm and the bottom part are separate rows and have to be
  added. In `SKM18/` `ff` is the replica (0 is the central FF) and the rows are the charm part of D*.
- `sign` is Wm or Wp. The Wp values are negative.
- `obs` is eta or pt. The last pT(D) bin is pT(D) > 80 GeV. It is written as 80 to 150.
- `xir`, `xif`, `xia` are the factors of the renormalization, factorization and fragmentation scale.
- The tables of the sets with another alpha_s(mZ) have only the members that `plot_alphas.py` uses.

`analysis/predictions.py` reads the tables and does these steps.

## Making the tables from the grids

```
python3 make_tables/predictions.py
```

The settings are at the top of the script: `pdf`, `table` (members, scales or replicas) and `order`. It
runs pineappl once for every grid, PDF member, FF member and scale point and writes the table to
`results/predictions/`. With `order = 'NNLO'` it gives the tables in `tables/predictions/`. To use a new
table in the analysis, copy it to `tables/predictions/`.

This takes long. One call takes about a second with an LO grid, about 10 seconds with a dNLO grid and
20 seconds to a minute and a half with a dNNLO grid. The table of all members of `MSHT20nnlo_as118` needs
1048 calls per order. At NNLO it takes about 9 hours on one core.

`make_tables/ff_directions.py` makes `tables/ff_directions/` from the replicas of `SKM18`.

## Licence

Creative Commons Attribution 4.0 International (CC BY 4.0). Please cite the paper if you use the grids,
the tables or the scripts.
