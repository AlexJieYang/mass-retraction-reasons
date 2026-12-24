"""Recompute core results from the archived batch tables and draw Figures 1–4."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.py import run
from src.py.contrast import contrasts, diff_summary, matched, paired, fixed_cutoffs
from src.py.resolution import joint_test
from verify import ROOT, verify
from check_example import check_example, common_lists

ARCHIVE = ROOT / "results"


def compute(tables, folder, compare=True):
    """Rebuild numerical contrasts and profile summaries without paper-level identifiers."""
    folder.mkdir(parents=True, exist_ok=True)
    b = tables["batches"].copy()
    scope = tables["scope_days"]
    pairs = tables["pair_types"]
    b = b.merge(scope[["bid", "all_codes", "some_codes", "observed", "unavoidable",
                       "major_miss", "major_over", "core_miss", "union_over", "per_work"]],
                on="bid", validate="1:1")
    b = b.merge(pairs[["bid", "equal_count", "equal_swap", "two_sided"]], on="bid", validate="1:1")
    reestimated = contrasts(b)
    primary = reestimated["paired"].set_index("metric").loc["D"]
    pvalue = reestimated["sign_test"].p_two_sided.iat[0]
    b["unequal_count"] = 100 - b.equal_count
    b["changed_profile_pct"] = 100 - b.modal
    matched_batches = matched(b)
    metrics = ["D", "unequal_count", "equal_swap", "J", "tags", "changed_profile_pct", "per_work"]
    main = pd.DataFrame([dict(metric=k, **diff_summary(paired(matched_batches, k))) for k in metrics])
    mass = b.loc[b.n >= 10].copy()
    mass["changed_profiles"] = np.rint(mass.changed_profile_pct * mass.n / 100).astype(int)
    mass["shared"] = mass.all_codes.gt(0)
    mass["pattern"] = np.select([mass.some_codes.eq(0), mass.two_sided.eq(0)],
                                 ["Identical", "Different, nested"], default="Different, non-nested")
    patterns = (
        mass.groupby("pattern")
        .agg(batches=("bid", "size"), papers=("n", "sum"), shared=("shared", "sum"),
             min_profile_changes=("changed_profiles", "sum"), min_link_changes=("unavoidable", "sum"))
        .reindex(["Identical", "Different, nested", "Different, non-nested"]).reset_index()
    )
    costs = pd.DataFrame([
        ["Shared", mass.core_miss.sum(), 0],
        ["Majority", mass.major_miss.sum(), mass.major_over.sum()],
        ["Union", 0, mass.union_over.sum()],
    ], columns=["rule", "omitted", "added"])
    costs["total"] = costs.omitted + costs.added
    ranking = []
    for k in (3, 5):
        for name, g in tables["transfer_folds"].groupby("strategy", sort=False):
            residual = g[f"remaining_{k}"]
            ranking.append(dict(strategy=name, k=k, remaining=residual.sum(),
                                avoided_pct=100 * (1 - residual.sum() / g.base.sum()),
                                exact_batches=residual.eq(0).sum()))
    budgets = pd.DataFrame(ranking)
    combined = joint_test(reestimated["by_title"])
    thresholds = fixed_cutoffs(b)
    if compare:
        for key in ("paired", "composition", "sign_test"):
            for col in reestimated[key].select_dtypes("number"):
                np.testing.assert_allclose(reestimated[key][col], tables[key][col],
                                           atol=2e-6, rtol=1e-7, err_msg=key + "." + col)
        np.testing.assert_allclose(thresholds.gap, tables["fixed_cutoffs"].gap, atol=1e-6)
        np.testing.assert_allclose(combined.p_max, tables["joint_tests"].p_max, atol=0.0001)
        np.testing.assert_equal(patterns.batches.tolist(), [134, 128, 194])
        np.testing.assert_equal(patterns.min_profile_changes.tolist(), [0, 955, 2674])
        np.testing.assert_equal(patterns.min_link_changes.tolist(), [0, 1725, 5945])
        np.testing.assert_equal(costs.total.tolist(), [22934, 7670, 46225])
        archived = tables["transfer"].set_index(["strategy", "k"])
        for row in budgets.itertuples():
            ref = archived.loc[(row.strategy, row.k)]
            np.testing.assert_allclose([row.remaining, row.avoided_pct, row.exact_batches],
                                       [ref.residual, ref.saved, round(ref.complete * len(mass) / 100)],
                                       atol=1e-6)
    outputs = {"Table_1": main, "Table_2": patterns, "Table_3_link_counts": costs,
               "Table_4": budgets, "joint_tests": combined, "fixed_cutoffs": thresholds,
               "comparison": reestimated["composition"], "sign_test": reestimated["sign_test"]}
    for name, frame in outputs.items():
        frame.to_csv(folder / (name + ".csv"), index=False, float_format="%.10g")
    print(f"Journal-weighted difference {primary.gap:.2f} pp, 95% interval "
          f"[{primary.lo:.2f}, {primary.hi:.2f}], sign-flip p = {pvalue:.5f}")
    print("Recomputed tables:", folder)


def full_table_three(data, folder):
    """Recover the last column of Table 3 when individual issue sets are available."""
    from src.py.data import read_data

    _, papers, _, _ = read_data(data)
    groups = papers.loc[papers.n >= 10].groupby("bid")
    changes = np.sum([common_lists(g.issues.tolist()) for _, g in groups], axis=0)
    table = pd.read_csv(folder / "Table_3_link_counts.csv")
    table["papers_changed"] = changes
    table.to_csv(folder / "Table_3.csv", index=False)


def reproduce(data=None, out=ROOT / "build", tables_only=False):
    out = Path(out).resolve()
    if out == ARCHIVE or ARCHIVE in out.parents:
        raise ValueError("Choose a destination outside the archived results.")
    if data is None:
        verify()
        check_example()
        if tables_only:
            tables = {p.stem: pd.read_csv(p, dtype={"prefix": str})
                      for p in sorted((ARCHIVE / "tables").glob("*.csv"))}
            figures = []
        else:
            tables, figures = run(None, out=out)
    else:
        if tables_only:
            raise ValueError("--tables-only applies to the archived batch summaries.")
        print("Recomputing from the supplied linked Parquet input.")
        tables, figures = run(Path(data), out=out)
    compute(tables, out / "recomputed", compare=data is None)
    if data is not None:
        full_table_three(data, out / "recomputed")
    if figures:
        print("Figures:", out / "Figures.pdf")
    return tables, figures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--tables-only", action="store_true", help="Skip figure rendering")
    choice.add_argument("--input", type=Path, help="Prepared two-Parquet ZIP or directory")
    parser.add_argument("--out", type=Path, default=ROOT / "build", help="Output directory")
    args = parser.parse_args()
    reproduce(args.input, args.out, args.tables_only)
