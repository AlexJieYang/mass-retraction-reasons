"""Finite-population measures. No smoothing or replacement of empty profiles."""

from collections import Counter
from functools import lru_cache
from math import comb, log

import numpy as np
import pandas as pd

BINS = ["2–4", "5–9", "10–24", "25–49", "50–99", "100+"]


def bands(n):
    return pd.cut(n, [1, 4, 9, 24, 49, 99, np.inf], labels=BINS)


def distinguish(counts):
    n = sum(counts)
    return 100 * (1 - sum(x * (x - 1) for x in counts) / (n * (n - 1)))


@lru_cache(maxsize=200000)
def distance(x, y):
    return 1 - len(x & y) / len(x | y) if x != y else 0.0


def dissimilarity(c):
    keys = list(c)
    tot = sum(c[x] * c[y] * distance(x, y) for i, x in enumerate(keys) for y in keys[:i])
    return 100 * tot / comb(sum(c.values()), 2)


@lru_cache(maxsize=25000)
def moments(n, f, k):
    """Expected contribution of one profile in a sample of k, without replacement."""
    q = comb(n, k)
    probs = [comb(f, i) * comb(n - f, k - i) / q for i in range(1, k + 1)]
    return sum(probs), -sum(p * i / k * log(i / k) for i, p in enumerate(probs, 1)) / log(k)


def rarefy(freq, k=5):
    n = sum(freq)
    if n < k:
        return np.nan, np.nan
    part = [moments(n, f, k) for f in freq]
    return sum(x for x, y in part), 100 * sum(y for x, y in part)


def components(c, n, k=5):
    """Per paper in a uniform k-subset: tags on all k, on 2..k-1, and on one."""
    if n < k:
        return (np.nan,) * 4
    tags = Counter()
    for profile, amount in c.items():
        for term in profile:
            tags[term] += amount
    q = comb(n, k)
    common = sum(comb(f, k) for f in tags.values()) / q
    one = sum(f * comb(n - f, k - 1) for f in tags.values()) / (k * q)
    avg = sum(tags.values()) / n
    same = 100 * sum(comb(f, k) for f in c.values()) / q
    return common, avg - common - one, one, same


def event_metrics(d):
    x = d[d.n >= 2]
    rows = []
    cols = [
        "bid",
        "issues",
        "full",
        "narrow",
        "notice_doi",
        "shared",
        "separate",
        "limited",
        "actor",
        "mill",
        "peer",
        "image",
        "data_flag",
        "first",
        "prefix",
    ]
    # Iterate over contiguous group slices, avoiding a large matrix of all pairs.
    arr = x[cols].sort_values("bid", kind="stable").to_numpy()
    bounds = np.r_[0, np.flatnonzero(arr[1:, 0] != arr[:-1, 0]) + 1, len(arr)]
    for left, right in zip(bounds[:-1], bounds[1:]):
        z = arr[left:right]
        b = z[0, 0]
        n = len(z)
        c = Counter(z[:, 1])
        row = dict(
            bid=b,
            D=distinguish(c.values()),
            tags=sum(len(k) * v for k, v in c.items()) / n,
            J=dissimilarity(c),
            modal=100 * max(c.values()) / n,
            full_D=distinguish(Counter(z[:, 2]).values()),
            narrow_D=distinguish(Counter(z[:, 3]).values()),
            all_tags=sum(map(len, z[:, 2])) / n,
            empty=100 * c[frozenset()] / n,
            limited=100 * sum(z[:, 7]) / n,
            actor=100 * sum(z[:, 8]) / n,
        )
        notice = set(z[:, 4])
        arch = (
            "Missing"
            if "" in notice
            else "One DOI"
            if len(notice) == 1
            else "Distinct"
            if len(notice) == n
            else "Mixed"
        )
        k, h = rarefy(tuple(c.values()))
        all5, some5, one5, same5 = components(c, n)
        row.update(
            common5=all5,
            some5=some5,
            unique5=one5,
            same5=same5,
            profiles=len(c),
            uniform=100 * int(len(c) == 1),
            entropy=-sum((f / n) * log(f / n) for f in c.values()) / log(n) * 100,
            K5=k,
            H5=h,
            arch=arch,
            shared=100 * sum(z[:, 5]) / n,
            strict=all(z[:, 6]),
            mill=100 * sum(z[:, 9]) / n,
            peer=100 * sum(z[:, 10]) / n,
            image=100 * sum(z[:, 11]) / n,
            data=100 * sum(z[:, 12]) / n,
            first=z[0, 13],
            prefix=Counter(z[:, 14]).most_common(1)[0][0],
        )
        assert -1e-6 <= row["J"] <= row["D"] + 1e-6
        rows.append(row)
    index = x.drop_duplicates("bid")[["bid", "jid", "year", "event", "n"]]
    t = index.merge(pd.DataFrame(rows), on="bid", validate="1:1")
    t["band"] = bands(t.n)
    return t


def summaries(d, t, book):
    table = catalog(d, t)
    rows = []
    cols = [
        "tags",
        "all_tags",
        "D",
        "J",
        "full_D",
        "narrow_D",
        "modal",
        "uniform",
        "empty",
        "limited",
        "actor",
        "shared",
        "mill",
        "peer",
        "data",
        "image",
        "K5",
        "H5",
        "common5",
        "some5",
        "unique5",
        "same5",
    ]
    for group, s in [
        ("All", t),
        ("Small", t[t.n < 10]),
        ("Mass", t[t.n >= 10]),
        *t.groupby("band", observed=True),
    ]:
        rows.append(
            dict(
                group=group,
                days=len(s),
                titles=s.jid.nunique(),
                papers=s.n.sum(),
                max_n=s.n.max(),
                **s[cols].mean().to_dict(),
                paper_D=np.average(s.D, weights=s.n),
                paper_tags=np.average(s.tags, weights=s.n),
                high_uniform=((s.tags >= 4) & s.D.eq(0)).sum(),
            )
        )
    table["sizes"] = pd.DataFrame(rows)
    table["years"] = (
        d.assign(multi=d.n >= 2, mass=d.n >= 10)
        .groupby("year")
        .agg(
            papers=("id", "size"),
            titles=("jid", "nunique"),
            days=("bid", "nunique"),
            multi=("multi", "sum"),
            mass=("mass", "sum"),
        )
        .reset_index()
    )
    code = book.copy()
    for group, s in [
        ("all", d),
        ("single", d[d.n == 1]),
        ("small", d[d.n.between(2, 9)]),
        ("mass", d[d.n >= 10]),
    ]:
        code[group] = code.tag.map(Counter(k for v in s.full for k in v)).fillna(0).astype(int)
    table["codebook"] = code
    table["notices"] = (
        t.assign(scale=np.where(t.n >= 10, "Mass", "Small"))
        .groupby(["scale", "arch"])
        .agg(
            days=("bid", "size"),
            papers=("n", "sum"),
            D=("D", "mean"),
            tags=("tags", "mean"),
            uniform=("uniform", "mean"),
        )
        .reset_index()
    )
    counts = d.issues.map(len)
    table["scope"] = (
        d.assign(
            scale=np.select([d.n == 1, d.n < 10], ["Single", "Small"], default="Mass"),
            issue_count=counts,
            all_tags=d.full.map(len),
            none=counts.eq(0),
        )
        .groupby("scale")
        .agg(
            n=("id", "size"),
            titles=("jid", "nunique"),
            days=("bid", "nunique"),
            issues=("issue_count", "mean"),
            all_tags=("all_tags", "mean"),
            no_issues=("none", "sum"),
            limited=("limited", "sum"),
            actor=("actor", "sum"),
        )
        .reset_index()
    )
    return table


def catalog(d, t):
    q = t[t.arch.isin(["Distinct", "One DOI"])]
    rows = []
    for keys in [["jid", "year", "band"], ["jid", "band"], ["jid", "year"]]:
        for label, z in [("All", q), ("Mass", q[q.n >= 10])]:
            a = z[z.groupby(keys, observed=True).arch.transform("nunique") == 2]
            rows.append(
                dict(
                    sample=label,
                    match=" + ".join(keys),
                    titles=a.jid.nunique(),
                    days=len(a),
                    works=a.n.sum(),
                    distinct=a.arch.eq("Distinct").sum(),
                    shared=a.arch.eq("One DOI").sum(),
                )
            )
    split = d.assign(scale=np.select([d.n == 1, d.n < 10], ["Single", "Small"], default="Mass"))
    stats = (
        split.groupby(["scale", "prefix"])
        .agg(papers=("id", "size"), days=("bid", "nunique"), titles=("jid", "nunique"))
        .reset_index()
    )
    uniform = (
        t.assign(scale=np.where(t.n >= 10, "Mass", "Small"), same=t.D.eq(0), four_plus=t.tags.ge(4))
        .groupby(["scale", "same", "four_plus", "strict"])
        .agg(days=("bid", "size"), papers=("n", "sum"))
        .reset_index()
    )
    return dict(uniformity=uniform, notice_support=pd.DataFrame(rows), prefix_counts=stats)
