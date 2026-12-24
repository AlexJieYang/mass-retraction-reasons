"""Controlled reconstruction exercise, benchmarked only against the archived binary matrix."""

from collections import Counter
from math import comb

import numpy as np
import pandas as pd

from .contrast import diff_summary, matched, paired, support


def one_batch(items):
    n = len(items)
    counts = Counter(t for row in items for t in row)
    common = sum(f == n for f in counts.values())
    total = sum(counts.values())
    varying = [v for v in counts.values() if v < n]
    cost = sorted((min(v, n - v) for v in varying), reverse=True)
    # If a strict majority is recorded, assign the label to everyone. A tie is omitted.
    over = sum(n - v for v in varying if v > n / 2)
    miss = sum(v for v in varying if v <= n / 2)
    assert sum(cost) == over + miss
    # Exact expected minimum disagreement in a five-paper subset.
    if n >= 5:
        m5 = sum(
            min(i, 5 - i) * comb(v, i) * comb(n - v, 5 - i) for v in varying for i in range(1, 5)
        ) / (5 * comb(n, 5))
    else:
        m5 = np.nan
    return dict(
        n=n,
        observed=total,
        all_codes=common,
        some_codes=len(varying),
        exceptions=sum(len(s) > common for s in items),
        core_miss=total - common * n,
        union_over=n * len(counts) - total,
        major_over=over,
        major_miss=miss,
        unavoidable=sum(cost),
        per_work=sum(cost) / n,
        cost5=m5,
    ), cost


def summarise(s, group):
    row = dict(group=group, days=len(s), papers=s.n.sum())
    for k in [
        "observed",
        "exceptions",
        "core_miss",
        "union_over",
        "major_over",
        "major_miss",
        "unavoidable",
    ]:
        row[k] = s[k].sum()
    row.update(
        heterogeneous=s.some_codes.gt(0).sum(),
        mean_cost=s.per_work.mean(),
        per100=100 * row["unavoidable"] / row["papers"],
    )
    return row


def reporting(d, t):
    rows = []
    costs = {}
    for bid, g in d[d.n.ge(2)].groupby("bid"):
        q, c = one_batch(g.issues.tolist())
        costs[bid] = c
        rows.append(dict(bid=bid, **q))
    days = t[["bid", "jid", "year", "band", "strict", "D"]].merge(
        pd.DataFrame(rows), on="bid", validate="1:1"
    )
    assert (days.D.eq(0) == days.some_codes.eq(0)).all()
    groups = [
        ("Small", days[days.n < 10]),
        ("Mass", days[days.n >= 10]),
        ("Strict mass", days[(days.n >= 10) & days.strict]),
        *days.groupby("band", observed=True),
    ]
    summary = pd.DataFrame([summarise(s, key) for key, s in groups])
    frontier = []
    max_k = int(days.some_codes.max())
    for key, s in groups:
        for k in range(max_k + 1):
            rem = sum(sum(costs[bid][k:]) for bid in s.bid)
            exact = s.some_codes.le(k)
            frontier.append(
                dict(
                    group=key,
                    k=k,
                    residual=rem,
                    per100=100 * rem / s.n.sum(),
                    saved=100 * (1 - rem / s.unavoidable.sum()),
                    exact_days=exact.sum(),
                    exact_works=s.loc[exact, "n"].sum(),
                    complete=100 * exact.mean(),
                    complete_variable=100
                    * (exact & s.some_codes.gt(0)).sum()
                    / s.some_codes.gt(0).sum(),
                )
            )
    comparisons = []
    for measure, lower in [("per_work", 2), ("per_work", 5), ("cost5", 5)]:
        x = matched(days, lower=lower)
        comparisons.append(
            dict(measure=measure, lower=lower, **support(x), **diff_summary(paired(x, measure)))
        )
    return dict(
        scope_days=days,
        scope_totals=summary,
        scope_budget=pd.DataFrame(frontier),
        scope_contrasts=pd.DataFrame(comparisons),
    )


def field_transfer(d, t, book):
    """What if article-specific columns are chosen outside the batch?
    Costs are label-paper mismatches, not the costs of real-world publication.
    """
    index = t.loc[t.n.ge(10), ["bid", "jid", "n"]].set_index("bid")
    tags = sorted(book.loc[book.issue, "tag"])
    raw = d[d.n >= 10]
    prefixes = raw.groupby("bid").prefix.agg(lambda p: frozenset(p)).reindex(index.index)
    positions = {tag: i for i, tag in enumerate(tags)}
    c = np.zeros((len(index), len(tags)), dtype=np.int64)
    for b in index.index:
        assert prefixes[b] and "No DOI" not in prefixes[b]
    for bid, g in raw.groupby("bid"):
        freq = Counter(t for row in g.issues for t in row)
        for item, f in freq.items():
            c[index.index.get_loc(bid), positions[item]] = min(f, len(g) - f)
    jid = index.jid.to_numpy()
    base = c.sum(1)
    strategies = ["Within batch", "Other journals", "Other prefixes"]
    pref = prefixes.to_list()
    allowed = {v: np.array([p.isdisjoint(v) for p in pref]) for v in set(pref)}

    def ranking(i, strategy, subset=None, equal=False):
        train = jid != jid[i]
        if subset is not None:
            train &= subset
        if strategy == "Within batch":
            train[:] = False
            scores = c[i]
        else:
            if strategy == "Other prefixes":
                train &= allowed[pref[i]]
            if equal:
                totals = pd.DataFrame(c[train]).groupby(jid[train]).sum()
                scores = totals.div(totals.sum(axis=1).replace(0, np.nan), axis=0).sum().to_numpy()
            else:
                scores = c[train].sum(axis=0)
        return np.argsort(-scores, kind="stable"), train

    details = []
    curves = []
    byfold = []
    for strategy in strategies:
        saved = np.zeros((len(index), len(tags) + 1), dtype=np.int64)
        for i, bid in enumerate(index.index):
            order, train = ranking(i, strategy)
            saved[i, 1:] = np.cumsum(c[i, order])
            byfold.append(
                dict(
                    bid=bid,
                    strategy=strategy,
                    train_days=train.sum(),
                    train_titles=len(set(jid[train])),
                    first=tags[order[0]],
                    second=tags[order[1]],
                    third=tags[order[2]],
                    base=base[i],
                    remaining_3=base[i] - saved[i, 3],
                    remaining_5=base[i] - saved[i, 5],
                )
            )
        assert np.array_equal(saved[:, -1], base)
        by_title = pd.DataFrame(base[:, None] - saved).groupby(jid).sum()
        by_title = by_title[by_title[0] > 0]
        total = base.sum()
        for k in range(len(tags) + 1):
            rem = base - saved[:, k]
            title = pd.DataFrame({"base": by_title[0], "left": by_title[k]})
            curves.append(
                dict(
                    strategy=strategy,
                    k=k,
                    base=total,
                    residual=rem.sum(),
                    saved=100 * (1 - rem.sum() / total),
                    complete=100 * (rem == 0).mean(),
                    improvable_titles=len(title),
                    title_saved=100 * (1 - (title.left / title.base).mean()),
                )
            )
            if k in (1, 3, 5):
                for j, r in title.iterrows():
                    details.append(
                        dict(
                            strategy=strategy,
                            k=k,
                            jid=j,
                            base=r.base,
                            residual=r.left,
                            saved=100 * (1 - r.left / r.base),
                        )
                    )
    folds = pd.DataFrame(byfold)
    has_major = prefixes.map(lambda x: "10.1155" in x)
    folds["has_1155"] = folds.bid.map(has_major)
    counts = (
        folds.groupby(["strategy", "has_1155"])
        .agg(
            days=("bid", "size"),
            base=("base", "sum"),
            left3=("remaining_3", "sum"),
            left5=("remaining_5", "sum"),
        )
        .reset_index()
    )
    for k in [3, 5]:
        counts[f"saved{k}"] = 100 * (1 - counts[f"left{k}"] / counts.base)
    # Remove this prefix from both training and evaluation sets and learn rankings anew.
    select = ~has_major.to_numpy()
    results = []
    for method in strategies:
        for equal in [False, True]:
            saved = np.zeros(5)
            for i in np.flatnonzero(select):
                rank, _ = ranking(i, method, select, equal)
                saved += np.cumsum(c[i, rank[:5]])
            total = base[select].sum()
            results.append(
                dict(
                    strategy=method,
                    equal_training_titles=equal,
                    days=select.sum(),
                    base=total,
                    saved3=100 * saved[2] / total,
                    saved5=100 * saved[4] / total,
                )
            )
    return dict(
        transfer=pd.DataFrame(curves),
        transfer_titles=pd.DataFrame(details),
        transfer_folds=folds,
        transfer_strata=counts,
        no_major=pd.DataFrame(results),
    )
