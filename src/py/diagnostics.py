"""Conditional reference, matched article pairs and PubPeer-list checks."""

import re
from collections import Counter
from itertools import combinations_with_replacement
from math import comb, log

import numpy as np
import pandas as pd

from .contrast import diff_summary, interval, matched, paired


def conditional(d, t, *, volume=False):
    """Calculate exact expected separation with whole issue sets reassigned to constrained slots."""
    s = matched(t)
    x = d.loc[d.bid.isin(s.bid), ["bid", "jid", "year", "pub_year", "anchor", "issues_id"]].copy()
    a = paired(s, "D")
    rows = []
    settings = [
        ("Title-year", []),
        ("Publication year", ["pub_year"]),
        ("Issue flags", ["anchor"]),
        ("Both", ["pub_year", "anchor"]),
    ]
    if volume:
        x["count"] = d.loc[x.index, "issues"].map(len)
        settings = [
            ("Count", ["count"]),
            ("Count + publication year", ["count", "pub_year"]),
            ("Count + flags", ["count", "anchor"]),
            ("All three", ["count", "pub_year", "anchor"]),
        ]
    for label, cols in settings:
        z = x[["bid", "issues_id"]].assign(block=x.groupby(["jid", "year", *cols]).ngroup())
        blocks = z.groupby("block")
        freq = {k: Counter(group) for k, group in blocks.issues_id}
        size = blocks.size().to_dict()
        movable = (blocks.bid.nunique() > 1) & (blocks.issues_id.nunique() > 1)
        cache = {}
        expect = {}
        for bid, g in z.groupby("bid"):
            w = Counter(g.block)
            equal = 0.0
            for i, j in combinations_with_replacement(sorted(w), 2):
                k = comb(w[i], 2) if i == j else w[i] * w[j]
                if k == 0:
                    continue
                if (i, j) not in cache:
                    if i == j:
                        q = sum(f * (f - 1) for f in freq[i].values()) / (size[i] * (size[i] - 1))
                    else:
                        q = sum(f * freq[j][a] for a, f in freq[i].items()) / (size[i] * size[j])
                    cache[i, j] = q
                equal += k * cache[i, j]
            expect[bid] = 100 * (1 - equal / comb(len(g), 2))
        days = s.assign(E=s.bid.map(expect))
        b = paired(days, "E")
        resid = a - b
        rows.append(
            dict(
                fixed=label,
                blocks=len(freq),
                movable_blocks=movable.sum(),
                movable_papers=blocks.size()[movable].sum(),
                observed_small=a.small.mean(),
                observed_large=a.large.mean(),
                expected_small=b.small.mean(),
                expected_large=b.large.mean(),
                **{"resid_" + k: v for k, v in diff_summary(resid).items()},
            )
        )
    return pd.DataFrame(rows)


def close_pairs(d, t):
    """Compare within-day paper pairs after exact stratification.
    Avoid a full corpus-by-corpus similarity matrix. Words are only topic proxies.
    """
    s = matched(t)
    x = d[d.bid.isin(s.bid)].copy()
    # Binary TF times IDF, cosine on Unicode tokens, punctuation removed.
    tok = x.title.fillna("").str.casefold().map(lambda v: set(re.findall(r"[^\W_]{2,}", v)))
    df = Counter(w for row in tok for w in row)
    idf2 = {w: (1 + log((len(x) + 1) / (f + 1))) ** 2 for w, f in df.items()}
    x["tok"] = tok
    x["norm"] = tok.map(lambda v: sum(idf2[w] for w in sorted(v)) ** 0.5)
    out = []
    for bid, g in x.groupby("bid"):
        n = len(g)
        i, j = np.triu_indices(n, 1)
        vec = g.tok.tolist()
        norms = g.norm.to_numpy()
        cos = np.fromiter(
            (sum(idf2[w] for w in sorted(vec[a] & vec[b])) for a, b in zip(i, j)), float
        ) / np.maximum(1e-12, norms[i] * norms[j])
        year = g.pub_year.to_numpy()
        a = g.anchor.to_numpy()
        q = g.issues_id.to_numpy()
        left = np.minimum(a[i], a[j])
        right = np.maximum(a[i], a[j])
        out.append(
            pd.DataFrame(
                dict(
                    jid=g.jid.iat[0],
                    year=g.year.iat[0],
                    bid=bid,
                    mass=n >= 10,
                    sim=np.digitize(cos, [1e-10, 0.05, 0.15, 0.30]),
                    age=np.digitize(abs(year[i] - year[j]), [1, 3]),
                    flags=left * 16 + right,
                    identical=(left == right) & (left > 0),
                    D=100.0 * (q[i] != q[j]),
                )
            )
        )
    z = pd.concat(out, ignore_index=True)
    rows = []
    for name, extra, restrict in [
        ("All pairs", [], False),
        ("Title similarity and year gap", ["sim", "age"], False),
        ("Flag pair", ["flags"], False),
        ("All constraints", ["sim", "age", "flags"], False),
        ("Same nonzero flags", ["flags"], True),
        ("Same flags and text bins", ["sim", "age", "flags"], True),
    ]:
        g = z[z.identical] if restrict else z
        keys = ["jid", "year", *extra]
        cell = g.groupby(keys + ["mass"]).D.agg(["mean", "size"]).unstack("mass").dropna()
        means = cell["mean"].rename(columns={False: "small", True: "large"})
        p = means.groupby(level=[0, 1]).mean().groupby(level=0).mean()
        rows.append(
            dict(
                match=name,
                strata=len(cell),
                small_pairs=int(cell["size"][False].sum()),
                large_pairs=int(cell["size"][True].sum()),
                **diff_summary(p),
            )
        )
    return pd.DataFrame(rows)


def outside(d):
    """Do RW tags separate records with and without another recorded signal in the same batch?
    List absence is NOT a verified negative. No classification accuracy is inferred."""
    rows = []
    direct = d[(d.n >= 2) & d.doi.ne("") & (d.id_source == "Direct DOI")]
    for signal, flag, kind in [("pp_image", "image", "Image"), ("pp_mill", "mill", "Mill")]:
        z = direct[direct.groupby("bid")[signal].transform("nunique") > 1]
        for bid, g in z.groupby("bid"):
            a = g.loc[g[signal], flag]
            b = g.loc[~g[signal], flag]
            rows.append(
                dict(
                    kind=kind,
                    bid=bid,
                    jid=g.jid.iat[0],
                    year=g.year.iat[0],
                    n=g.n.iat[0],
                    listed=len(a),
                    unlisted=len(b),
                    tagged_listed=a.sum(),
                    tagged_unlisted=b.sum(),
                    yes=100 * a.mean(),
                    no=100 * b.mean(),
                    gap=100 * (a.mean() - b.mean()),
                    constant=g[flag].nunique() == 1,
                )
            )
    detail = pd.DataFrame(rows)
    tab = []
    for kind, z in detail.groupby("kind"):
        for scale, g in [("Small", z[z.n < 10]), ("Mass", z[z.n >= 10])]:
            m = g.groupby("jid")[["yes", "no", "gap", "constant"]].mean()
            lo, hi = interval(m.gap)
            tab.append(
                dict(
                    kind=kind,
                    scale=scale,
                    titles=len(m),
                    days=len(g),
                    listed=g.listed.sum(),
                    unlisted=g.unlisted.sum(),
                    listed_pct=m.yes.mean(),
                    unlisted_pct=m.no.mean(),
                    gap=m.gap.mean(),
                    lo=lo,
                    hi=hi,
                    constant_pct=100 * m.constant.mean(),
                )
            )
    return detail, pd.DataFrame(tab)


def diagnostics(d, t):
    a, b = outside(d)
    return dict(
        reference=conditional(d, t),
        volume_reference=conditional(d, t, volume=True),
        pair_matching=close_pairs(d, t),
        signal_days=a,
        signals=b,
    )
