"""What kind of distinction survives? All table entries refer to recorded issue sets."""

from collections import Counter
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd

from .contrast import SEED, diff_summary, matched, paired, support
from .metrics import rarefy

PARTS = ["one_empty", "one_extra", "many_extra", "equal_swap", "unequal_swap"]


def classify(a, b):
    """Exhaustive classes for different sets. Empty profiles are separated first."""
    if a == b:
        return "same"
    if not a or not b:
        return "one_empty"
    if a < b or b < a:
        return "one_extra" if len(a ^ b) == 1 else "many_extra"
    return "equal_swap" if len(a) == len(b) else "unequal_swap"


def pair_profile(counts):
    """Compress identical profiles first, then enumerate unique combinations."""
    n = sum(counts.values())
    denom = comb(n, 2)
    types = Counter()
    credits = Counter()
    for (a, u), (b, v) in combinations(counts.items(), 2):
        mass = u * v
        types[classify(a, b)] += mass
        # A differing pair contributes one unit in total. No ordering of codes is assumed.
        different = a ^ b
        for tag in different:
            credits[tag] += mass / len(different)
    part = {key: 100 * types[key] / denom for key in PARTS}
    part["nested"] = part["one_extra"] + part["many_extra"]
    part["two_sided"] = part["equal_swap"] + part["unequal_swap"]
    part["equal_count"] = 100 * sum(comb(v, 2) for v in _size_counts(counts).values()) / denom
    return part, {key: 100 * v / denom for key, v in credits.items()}


def _size_counts(counts):
    sizes = Counter()
    for profile, f in counts.items():
        sizes[len(profile)] += f
    return sizes


def component_tables(t, profiles, book):
    rows = []
    credits = []
    for bid, c in profiles.items():
        a, v = pair_profile(c)
        rows.append(dict(bid=bid, **a))
        credits.append(dict(bid=bid, **v))
    days = t.merge(pd.DataFrame(rows), on="bid", validate="1:1")
    tags = sorted(book.loc[book.issue, "tag"])
    per_tag = pd.DataFrame(credits).reindex(columns=["bid", *tags]).fillna(0)
    all_days = days.merge(per_tag, on="bid", validate="1:1")
    np.testing.assert_allclose(days[PARTS].sum(axis=1), days.D, atol=1e-9)
    np.testing.assert_allclose(all_days[tags].sum(axis=1), all_days.D, atol=1e-9)
    sample = matched(all_days)
    bounds = []
    for k in [*PARTS, "nested", "two_sided", "equal_count", "D"]:
        bounds.append(
            dict(
                component=k,
                raw_small=days.loc[days.n < 10, k].mean(),
                raw_large=days.loc[days.n >= 10, k].mean(),
                **diff_summary(paired(sample, k)),
            )
        )
    attrib = []
    for tag in tags:
        p = paired(sample, tag)
        attrib.append(dict(tag=tag, **diff_summary(p)))
    attribution = pd.DataFrame(attrib).sort_values(["gap", "tag"])
    assert np.isclose(attribution.gap.sum(), bounds[-1]["gap"])
    return dict(
        pair_types=days[["bid", "n", "D", *PARTS, "nested", "two_sided", "equal_count"]],
        decomposition=pd.DataFrame(bounds),
        label_shares=attribution,
    )


def richness_curve(t, profiles):
    """Hold the contributing title-years AND actual batches fixed for every k in a series."""
    rows = []
    for floor in (5, 7, 9):
        s = matched(t, lower=floor)
        vals = [tuple(profiles[i].values()) for i in s.bid]
        sample_size = support(s)
        for k in range(2, floor + 1):
            s[["K", "H"]] = np.asarray([rarefy(freq, k) for freq in vals])
            for measure in ["K", "H"]:
                rows.append(
                    dict(
                        floor=floor,
                        k=k,
                        measure=measure,
                        **sample_size,
                        **diff_summary(paired(s, measure)),
                    )
                )
    return pd.DataFrame(rows)


def joint_test(by_title, draws=39999):
    """Sign symmetry of the entire within-title vector, with zeros off support.
    Synchronize the signs across estimands. Max-|T| is an exploratory family reference.
    """
    cols = ["D", "J", "K5", "H5"]
    p = by_title.pivot(index="jid", columns="metric", values="gap")[cols]
    x = p.fillna(0).to_numpy()
    norm = np.linalg.norm(x, axis=0)
    if (norm == 0).any():
        raise ValueError("Degenerate vector of differences")
    obs = x.sum(axis=0) / norm
    rng = np.random.default_rng(SEED + 3)
    signs = rng.choice([-1.0, 1.0], size=(draws, len(x)))
    sim = np.abs(signs @ x / norm)
    peak = sim.max(axis=1, keepdims=True)

    def tail(vals):
        return (1 + np.sum(vals >= np.abs(obs) - 1e-10, axis=0)) / (1 + draws)

    return pd.DataFrame(
        dict(
            metric=cols,
            titles=p.count().to_numpy(),
            gap=p.mean().to_numpy(),
            score=obs,
            draws=draws,
            p_single=tail(sim),
            p_max=tail(peak),
        )
    )


def resolution(d, t, book, by_title):
    profiles = {bid: Counter(g.issues) for bid, g in d[d.n.ge(2)].groupby("bid")}
    return dict(
        **component_tables(t, profiles, book),
        richness=richness_curve(t, profiles),
        joint_tests=joint_test(by_title),
    )
