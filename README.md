# Linking retraction reasons to individual papers

This review package accompanies *Recorded reasons vary within most mass retractions, and accountability depends on linking them to individual papers*. It contains Python analysis code, a notebook, 45 tables and four figure datasets. The archived tables describe Retraction Watch records with retraction dates in 2000–2025.

## Check the main findings offline

Extract the ZIP, open a terminal in the folder containing this file, and run the following with Python 3.12. Neither command needs third-party packages or network access.

```sh
python verify.py
python check_example.py
```

The first command checks the 49 CSV files against `SHA256SUMS`, joins 3,185 batches and recomputes the principal counts and the journal-weighted difference. The second uses the ten distinct profiles of the 17 papers in Figure 4a to show two ways of assigning issues that preserve all row and column totals.

| Check | Expected result |
| --- | ---: |
| Papers in batches of two or more | 25,066 |
| Batches of ten or more papers | 456 |
| Mass batches with different profiles | 322 (70.6%) |
| Mass batches with both shared and varying issues | 265 |
| Mass batches with multiple assignments under fixed totals | 194 (42.5%) |
| Minimum changes to entire profiles | 3,629 of 16,426 papers |
| Minimum changes to individual paper–issue links | 7,670 of 78,439 links |
| Matched difference in pairwise variation, large minus small | −3.56 percentage points |

The two minima address different questions. Giving every paper a modal profile minimizes the number of papers whose profiles change. Choosing each issue by strict majority minimizes the number of changed links. The exercise concerns hypothetical common lists. It cannot determine whether a published notice contains errors.

## Recompute the comparisons and redraw the figures

In a fresh Python 3.12 environment, install the pinned packages once. Either of the last two commands is sufficient.

```sh
python -m pip install -r requirements.txt
python reproduce.py --tables-only
python reproduce.py
```

The last command also writes `build/Figures.pdf`, separate PDF, SVG and PNG files in `build/figures/`, and the panel data in `build/figure_data/`. Both commands write new CSVs to `build/recomputed/`. Font selection follows Arial, Liberation Sans, then DejaVu Sans. The numerical checks allow for rounding in the archived CSV files. To use the notebook, open `Accountability.ipynb` from the same folder with a Jupyter kernel that has these packages.

| Article output | What the default run computes |
| --- | --- |
| Table 1 | All seven matched comparisons and 95% journal bootstrap intervals. The first contrast uses 85 journals and 105 journal–years. The interval is −8.20 to 0.99 percentage points. |
| Table 2 | Counts and separate minima for identical, nested and non-nested profiles. Sum the three rows for the total. |
| Table 3 | Links omitted, added and changed under three common lists. The last column, counting affected papers, requires the paper profiles for a complete recalculation. |
| Table 4 | Residual changes, percentages avoided and exact batches for budgets of three and five, using the saved fold results. |
| Figures 1–4 | Panels redrawn from the archived tables, including the observed profile frequencies for Figure 4a. |
| Sensitivity checks | Fixed-support thresholds, the sign-reversal test and joint tests. Additional checks are supplied as archived estimates. |

## Source records and scope

The primary source is the [Retraction Watch Database distributed by Crossref](https://gitlab.com/crossref/retraction-watch-data). The study used the [release dated 22 December 2026](https://gitlab.com/crossref/retraction-watch-data/-/blob/6b8c4dd25d8f588b5e7a77dc9938f9dc3afc408c/retraction_watch.csv), retrieved 23 December 2026. Select **Download** on that version of the file to obtain the corresponding CSV. The [live data](https://www.crossref.org/documentation/retrieve-metadata/retraction-watch/) change over time. With a local Crossref CSV, `python verify.py --rw-csv path/to/retraction_watch.csv` also checks the upstream count of retractions against 69,380. A matching count alone cannot identify a release.

[OpenAlex](https://arxiv.org/abs/2205.01833) supported identifier matching. The two PubPeer-derived lists from [Richardson et al. (2025), Dataset S2](https://doi.org/10.1073/pnas.2420092122) enter a supplementary diagnostic. They do not define the main sample.

This distribution begins at the batch level. It excludes the raw database snapshot and the linked paper-level tables. The default run therefore does not repeat identifier matching, record selection, construction of profiles, or training of field rankings. The [data dictionary](DATA_DICTIONARY.md) describes the source fields, matching logic and outputs.

## Optional run from prepared paper-level files

If you have the original prepared input, use a separate environment with the original package ranges. The study notebook recorded Python 3.14.11. Supply a ZIP or directory containing `evidence.parquet` and `papers.parquet`.

```sh
python -m pip install -r requirements-author.txt
python reproduce.py --input Retractions_OpenAlex_20261223.zip --out build-full
```

This path starts after record linkage and performs selection, grouping, profile construction and analysis. It also produces the last column of Table 3 in `build-full/recomputed/Table_3.csv`. The preparation of the linked input from the public database is outside this distribution. The review tests used the archived batch tables. Keep source files and generated output separate from `results/`.
