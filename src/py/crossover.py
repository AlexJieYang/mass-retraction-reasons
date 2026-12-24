"""Comparison of two titles with opposite size order on two shared dates.

A specification diagnostic, not an experiment. Overlapping rectangles reuse observations.
"""

import numpy as np
import pandas as pd

from .contrast import CUTS


def rectangles(q, cut=10):
    keys = ["prefix", "year", "event"]
    # In the first join A is small and B is large.
    v = q[q.n < cut].merge(q[q.n >= cut], on=keys, suffixes=("_a", "_b"))
    # Find the reverse order for the same two titles within prefix and year.
    w = v.merge(
        v,
        left_on=["prefix", "year", "jid_a", "jid_b"],
        right_on=["prefix", "year", "jid_b", "jid_a"],
        suffixes=("_1", "_2"),
    )
    x = w.loc[w.event_1 < w.event_2].copy()
    # At t2, suffix b still means large. Its journal is now A.
    out = x[
        [
            "prefix",
            "year",
            "jid_a_1",
            "jid_b_1",
            "event_1",
            "event_2",
            "bid_a_1",
            "bid_b_1",
            "bid_b_2",
            "bid_a_2",
        ]
    ].copy()
    out.columns = ["prefix", "year", "A", "B", "date1", "date2", "A1", "B1", "A2", "B2"]
    for k in ["D", "J", "tags"]:
        out[k + "_small"] = (x[k + "_a_1"] + x[k + "_a_2"]) / 2
        out[k + "_large"] = (x[k + "_b_1"] + x[k + "_b_2"]) / 2
        out[k + "_gap"] = out[k + "_large"] - out[k + "_small"]
    out["lo_id"] = np.minimum(out.A, out.B)
    out["hi_id"] = np.maximum(out.A, out.B)
    return out.reset_index(drop=True)


def used(x):
    return set(x[["A1", "B1", "A2", "B2"]].to_numpy().ravel())


def crossing(d, t):
    valid = d.groupby("bid").prefix.nunique()
    z = t.loc[
        t.bid.isin(valid[valid == 1].index) & t.prefix.ne("No DOI"),
        ["jid", "event", "year", "prefix", "bid", "n", "D", "J", "tags"],
    ].copy()
    assert z.prefix.str.match(r"^10\.").all()
    rows = []
    for cut in CUTS:
        r = rectangles(z, cut)
        if r.empty:
            continue
        if cut == 10:
            main = r
        days = z[z.bid.isin(used(r))]
        dyad = r.groupby(["lo_id", "hi_id"]).D_gap.mean()
        dates = r.groupby(["date1", "date2"]).D_gap.mean()
        rows.append(
            dict(
                cut=cut,
                rectangles=len(r),
                dyads=len(dyad),
                date_pairs=len(dates),
                prefixes=days.prefix.nunique(),
                dates=days.event.nunique(),
                days=len(days),
                titles=days.jid.nunique(),
                works=days.n.sum(),
                small=r.D_small.mean(),
                large=r.D_large.mean(),
                gap=r.D_gap.mean(),
                equal_dyads=dyad.mean(),
                equal_dates=dates.mean(),
                J=r.J_gap.mean(),
                tags=r.tags_gap.mean(),
            )
        )
    overlaps = z[z.bid.isin(used(main))].copy()
    counts = pd.Series(main[["A1", "B1", "A2", "B2"]].to_numpy().ravel()).value_counts()
    overlaps["uses"] = overlaps.bid.map(counts)
    assert overlaps.uses.sum() == len(main) * 4
    influence = []
    for kind, cols, values in [
        ("date", ["date1", "date2"], overlaps.event.unique()),
        ("title", ["A", "B"], overlaps.jid.unique()),
    ]:
        for value in sorted(values):
            keep = main[~main[cols].eq(value).any(axis=1)]
            key = str(value)[:10] if kind == "date" else str(value)
            influence.append(
                dict(
                    kind=kind,
                    omitted=key,
                    removed=len(main) - len(keep),
                    remaining=len(keep),
                    gap=keep.D_gap.mean(),
                )
            )
    sync = (
        z.assign(mass=z.n.ge(10))
        .groupby(["prefix", "event", "mass"])[["D", "tags", "n"]]
        .mean()
        .unstack()
        .dropna()
    )
    sync.columns = ["_".join([k, "large" if b else "small"]) for k, b in sync.columns]
    sync["gap"] = sync.D_large - sync.D_small
    return dict(
        crossed=main,
        cross_sensitivity=pd.DataFrame(rows),
        cross_days=overlaps,
        cross_omissions=pd.DataFrame(influence),
        concurrent=sync.reset_index(),
    )
