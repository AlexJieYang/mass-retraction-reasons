# Data, identifiers and calculations

## Archived inputs

The 49 UTF-8 CSV files in `results/` retain the bytes of the analysis exports, including byte-order marks. Treat DOI prefixes as text. Empty numerical cells indicate inapplicable results, for example a five-paper statistic for a batch with fewer than five papers. Percentages use a 0–100 scale. For percentages, a difference is in percentage points.

A batch is a normalized journal title and a recorded retraction date with at least two eligible papers. Two to nine papers constitute a small batch. Ten or more constitute a mass batch. Grouping by date does not establish a single editorial decision.

| File in `results/tables/` | Unit and fields |
| --- | --- |
| `flow.csv`, `years.csv`, `scope.csv`, `sizes.csv` | Record selection and summaries by year and batch size. After filtering, 40,823 papers remain, 15,757 on singleton dates and 25,066 in batches. |
| `codebook.csv` | One row per recorded label. Of 110 labels, 77 have `issue=True`. Dropping seven broad categories gives `narrow=True` for 70. Counts for singleton, small and mass groups are numbers of papers bearing each label. |
| `batches.csv` | One row per batch. `bid` and `jid` are internal batch and journal keys based on the minimum source row in the corresponding group. `event` is the recorded retraction date, `year` its year, `n` the paper count, `prefix` the most frequent original DOI prefix and `band` the size class. |
| `pair_types.csv` | One row per batch. `equal_count` covers pairs with equal issue counts, `equal_swap` covers equal counts with different sets, and `two_sided` covers pairs where each paper has an issue the other lacks. A positive two-sided share witnesses multiple assignments consistent with the margins. |
| `scope_days.csv` | One row per batch. `observed` counts paper–issue links. `all_codes` counts issues on every paper and `some_codes` counts issues present in the batch but absent from at least one paper. `exceptions` counts papers carrying any of the latter. |
| `paired.csv`, `by_title.csv`, `composition.csv` | Matched contrasts, components by journal and changes with weighting. The sign of `gap` is large minus small. `titles` counts journals and `strata` counts matched journal–years in the primary analysis. |
| `scope_totals.csv`, `scope_budget.csv`, `scope_contrasts.csv` | Costs of common lists, residual changes for a given issue budget, and comparisons within journals. |
| `transfer_folds.csv`, `transfer.csv`, `transfer_titles.csv`, `transfer_strata.csv`, `no_major.csv` | Target batches and training rules, aggregated by budget, journal or prefix. `base` counts link changes before retaining any issue separately. `remaining_3` and `remaining_5` give residual link changes. “Other prefixes” excludes the target journal and every batch sharing an original DOI prefix with the target. |

### Measures and related files

- A profile is a set of recorded issues. `D` is the percentage of unordered within-batch paper pairs with unequal profiles. `J` is 100 times mean Jaccard distance, with zero for identical sets. `tags` is the mean number of issues per paper. `modal` gives the percentage of papers sharing the most frequent profile. `K5` and `H5` are expected richness and scaled entropy in five-paper draws.
- For an issue found on *f* of *n* papers, the shared list omits *f* links if *f* is below *n*. The union adds *n − f* links if *f* is positive. The majority rule incurs the smaller of *f* and *n − f*, omitting ties. The corresponding totals are `core_miss`, `union_over` and `unavoidable = major_miss + major_over`. `per_work` divides the last total by *n*.
- `strict` requires separate, nonempty notice DOIs distinct from the original DOIs. Grouping checks use `notices`, `notice_support`, `uniformity`, `specifications`, `fixed_cutoffs`, `floor_check`, `pair_matching` and `richness`. The `reference` and `volume_reference` files describe constrained reassignment.
- `decomposition` and `label_shares` describe pair classes and contributions by label. `signals` and `signal_days` contain the independent list checks. Files beginning with `cross` and `concurrent` describe journals with common dates and prefix restrictions. `prefix_counts`, `influence`, `prefix_blocks` and `block_bootstrap` describe concentration and sensitivity.
- The four files in `results/figure_data/` cover prevalence by batch size, ranked specifications, ten observed profiles from batch 3373, and comparisons of field budgets. In `Fig4a_profiles.csv`, each row represents a distinct set, the first column is its frequency and the remaining seven columns are membership indicators.

### Estimation

For the primary comparison, average over batches of each size class within journal and year. Keep cells with both sizes. Average differences over eligible years in each journal, then over journals. In `src/py/contrast.py`, the bootstrap uses 9,999 journal draws with seed 20261223. The 19,999 sign reversals use seed 20261224 and the prefix bootstrap uses 20261225. The joint test in `resolution.py` uses 39,999 draws with seed 20261226. See `sign_test.csv`, `sign_draws.csv` and `joint_tests.csv`.

## Prepared input required for a separate run

The following two files are external inputs. The code reads these columns from Parquet. It expects normalized text keys, empty strings for absent identifiers, ISO calendar dates, and Boolean paper flags.

| File | Columns used |
| --- | --- |
| `evidence.parquet` | `source`, `label`, `source_row`, `rw_id`, `method`, `key`, `doi`, `journal`, `title`, `event_date`, `pmid`, `pub_date`, `reason`, `notice_doi` |
| `papers.parquet` | Unique work `key`, `rw_retraction`, `multi_rw_title`, `rw_reinstated` |

The primary event filter is `source == "rw"` and `label == "Retraction"`. The two supplementary lists use `source == "pnas"` with `pubpeer_image_sharing` or `pubpeer_paper_mill`. A DOI or a uniquely title-matched PMID supplies the linked work key, with a PMID-only fallback. The study reports 40,631 original DOIs, 160 OpenAlex-assisted matches and 32 PMID-only records among eligible papers. See Supplementary Section S1 for matching thresholds. Original article identifiers and notice identifiers serve different roles.

After linkage, `src/py/data.py` filters titles, flags, identifiers and dates, constructs sets from semicolon-delimited reasons and forms journal–date groups. `metrics.py` measures variation, `contrast.py` estimates differences, `scope.py` evaluates common lists and ranking budgets, and `plots.py` renders figures. For the steps requiring paper-level input, see `analysis.py` for the order of operations.
