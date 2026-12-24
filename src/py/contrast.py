"""Compare days inside a title-year, then give every contributing title equal weight."""

import numpy as np
import pandas as pd

from .data import assign

SEED = 20261223
BOOT = 9999
CUTS = (5, 8, 10, 15, 20, 25, 30, 50, 100)
MAIN = ["D", "J", "tags", "all_tags", "full_D", "narrow_D", "modal", "empty", "limited", "actor"]


def interval(a, draws=BOOT):
    x = np.asarray(a, float)
    rng = np.random.default_rng(SEED)
    sims = np.concatenate(
        [
            x[rng.integers(0, len(x), (min(500, draws - i), len(x)))].mean(1)
            for i in range(0, draws, 500)
        ]
    )
    return tuple(np.quantile(sims, [0.025, 0.975]))


def matched(t, cut=10, lower=2, keys=("jid", "year")):
    z = t[t.n >= lower].copy()
    z["mass"] = z.n >= cut
    return z[z.groupby(list(keys)).mass.transform("nunique") == 2].copy()


def paired(s, metric, keys=("jid", "year"), weight="days"):
    """Average within cells, then within title, before differencing."""
    z = s[["mass", *keys, "n", metric]].copy()
    z["w"] = z.n if weight == "papers" else 1
    z["wx"] = z.w * z[metric]
    g = z.groupby([*keys, "mass"])[["w", "wx"]].sum()
    p = (g.wx / g.w).unstack("mass").rename(columns={False: "small", True: "large"})
    assert p.notna().all().all()
    return p.groupby(level="jid").mean() if len(keys) > 1 else p


def diff_summary(p):
    v = p.large - p.small
    lo, hi = interval(v)
    return dict(
        titles=len(p),
        small=p.small.mean(),
        large=p.large.mean(),
        gap=v.mean(),
        lo=lo,
        hi=hi,
        negative=(v < -1e-8).sum(),
        zero=(v.abs() <= 1e-8).sum(),
        positive=(v > 1e-8).sum(),
    )


def support(s, keys=("jid", "year")):
    return dict(
        strata=s.groupby(list(keys)).ngroups,
        small_days=(~s.mass).sum(),
        large_days=s.mass.sum(),
        small_n=s.loc[~s.mass, "n"].sum(),
        large_n=s.loc[s.mass, "n"].sum(),
    )


def contrasts(t):
    s = matched(t)
    rows = []
    bytitle = []
    five = matched(t, lower=5)
    for z, metrics in [(s, MAIN), (five, ["K5", "H5", "common5", "some5", "unique5", "same5"])]:
        sizes = support(z)
        for metric in metrics:
            p = paired(z, metric)
            rows.append(dict(metric=metric, **sizes, **diff_summary(p)))
            bytitle.append(p.assign(gap=p.large - p.small, metric=metric).reset_index())
    # Symmetry reference conditional on absolute journal differences.
    v = bytitle[0].gap.to_numpy()
    rng = np.random.default_rng(SEED + 1)
    ref = (rng.choice([-1, 1], size=(19999, len(v))) * v).mean(axis=1)
    flips = pd.DataFrame(
        [
            dict(
                observed=v.mean(),
                draws=len(ref),
                p_two_sided=(1 + (np.abs(ref) >= abs(v.mean()) - 1e-12).sum()) / (1 + len(ref)),
                ref_low=np.quantile(ref, 0.025),
                ref_high=np.quantile(ref, 0.975),
            )
        ]
    )
    ways = []
    for lab, z in [("All days", t), ("Shared support", s)]:
        for mass, g in z.groupby(z.n.ge(10)):
            ways.append(
                dict(
                    scope=lab,
                    large=mass,
                    days=len(g),
                    n=g.n.sum(),
                    D=g.D.mean(),
                    tags=g.tags.mean(),
                    J=g.J.mean(),
                )
            )
    cells = {
        mass: g.groupby(["jid", "year"])[["D", "tags", "J"]].mean() for mass, g in s.groupby("mass")
    }
    for lab in ["Equal title-years", "Equal titles"]:
        for mass, g in s.groupby("mass"):
            cell = cells[mass]
            if lab == "Equal titles":
                cell = cell.groupby(level=0).mean()
            ways.append(
                dict(scope=lab, large=mass, days=len(g), n=g.n.sum(), **cell.mean().to_dict())
            )
    return dict(
        paired=pd.DataFrame(rows),
        by_title=pd.concat(bytitle, ignore_index=True),
        sign_test=flips,
        sign_draws=pd.DataFrame({"gap": ref}),
        composition=pd.DataFrame(ways),
    )


def checks(history, d, t):
    rows = []

    def add(label, z, cut=10, lower=2, keys=("jid", "year"), weight="days", metric="D"):
        s = matched(z, cut, lower, keys)
        rows.append(
            dict(
                setting=label,
                cut=cut,
                lower=lower,
                metric=metric,
                **support(s, keys),
                **diff_summary(paired(s, metric, keys, weight)),
            )
        )

    add("Primary", t)
    for lower in [3, 5, 7]:
        add("Min " + str(lower), t, lower=lower)
    for cut in CUTS:
        if cut != 10:
            add(f"Cut {cut}", t, cut=cut)
    add("Title only", t, keys=("jid",))
    add("Two-year blocks", t.assign(two=t.year // 2), keys=("jid", "two"))
    add("Quarter", t.assign(q=t.event.dt.quarter), keys=("jid", "year", "q"))
    add("Paper weights", t, weight="papers")
    add("Full profile", t, metric="full_D")
    add("Narrow profile", t, metric="narrow_D")
    add("Unique notices", t[t.arch == "Distinct"])
    add("Strict notices", t[t.strict])
    add("No empty profiles", t[t["empty"] == 0])
    add("No 2023", t[t.year != 2023])
    add("No 100+", t[t.n < 100])
    add("From 2016", t[t.year >= 2016])
    add("From 2020", t[t.year >= 2020])

    def recount(label, g, by="venue", when="event"):
        # D needs only within-batch profile frequencies, not the full outcome set.
        fields = list(dict.fromkeys(["id", by, when, "year", "issues_id"]))
        x = assign(g[fields], by, when)
        x = x.loc[x.n >= 2]
        counts = x.groupby(["bid", "issues_id"]).size()
        same = (counts * (counts - 1)).groupby(level="bid").sum()
        groups = x.drop_duplicates("bid")[["bid", "jid", "year", "n"]].copy()
        groups["D"] = 100 * (1 - groups.bid.map(same) / (groups.n * (groups.n - 1)))
        add(label, groups)

    valid = history[~history.uncertain]
    recount("Include day 1", valid[valid.year.between(2000, 2025)])
    recount("All date codes", history[history.year.between(2000, 2025)])
    recount("Add partial 2026", valid[valid.year.between(2000, 2026) & ~valid["first"]])
    recount("All years", valid[~valid["first"]])
    recount("Direct DOI", d[d.id_source == "Direct DOI"])
    recount("Literal name", d, by="raw_name")
    recount("Title and prefix", d.assign(split=d.venue + " | " + d.prefix), by="split")
    for prefix in ["10.1155", "10.1007", "10.1016", "10.3233"]:
        recount("No " + prefix, d[d.prefix != prefix])
    recount("No mill tag", d[~d.mill])
    recount("No review tag", d[~d.peer])
    recount("No shared notice", d[~d.shared])
    recount(
        "Calendar week",
        d.assign(w=d.event.dt.to_period("W-SUN").astype(str) + "-" + d.year.astype(str)),
        when="w",
    )
    recount("Calendar month", d.assign(m=d.event.dt.to_period("M")), when="m")
    out = pd.DataFrame(rows)
    out["spec_rank"] = out.gap.where(out.metric.eq("D")).rank(method="first").astype("Int64")
    title = paired(matched(t), "D")
    diff = title.large - title.small
    omit = pd.DataFrame(
        {"title_gap": diff, "without_title": (diff.sum() - diff) / (len(diff) - 1)}
    ).reset_index()
    return {"specifications": out, "influence": omit}


def fixed_cutoffs(t):
    """Hold years and titles fixed when moving the mass threshold."""
    rows = []
    g = t.groupby(["jid", "year"]).n
    small, largest = g.transform("min") < 5, g.transform("max")
    for maxcut in [20, 50, 100]:
        subset = t[small & (largest >= maxcut)]
        for cut in CUTS:
            if cut > maxcut or subset.empty:
                continue
            s = matched(subset, cut)
            rows.append(dict(maxcut=maxcut, cut=cut, **support(s), **diff_summary(paired(s, "D"))))
    return pd.DataFrame(rows)


def floor_check(t):
    """Separate the changing pool of titles from the changing set of small days."""
    rows = []
    for lower in [3, 5, 7]:
        # Keep title-years eligible at the higher floor, then restore all smaller days.
        base = matched(t, lower=lower)
        eligible = base[["jid", "year"]].drop_duplicates()
        full = matched(t.merge(eligible, on=["jid", "year"], validate="m:1"))
        for minimum, z in [(2, full), (lower, base)]:
            rows.append(
                dict(required=lower, included=minimum, **support(z), **diff_summary(paired(z, "D")))
            )
    return pd.DataFrame(rows)


def prefix_check(d, t):
    """Sensitivity to dependence among journals using the same main DOI prefix."""
    s = matched(t)
    pp = d[d.bid.isin(s.bid)].groupby("jid").prefix.agg(lambda x: x.mode().iat[0])
    p = paired(s, "D")
    diff = (p.large - p.small).rename("delta")
    stats = diff.groupby(pp).agg(["size", "sum", "mean"]).reset_index()
    stats["without_block"] = (diff.sum() - stats["sum"]) / (len(diff) - stats["size"])
    rng = np.random.default_rng(SEED + 2)
    idx = rng.integers(0, len(stats), size=(BOOT, len(stats)))
    sims = stats["sum"].to_numpy()[idx].sum(1) / stats["size"].to_numpy()[idx].sum(1)
    lo, hi = np.quantile(sims, [0.025, 0.975])
    overall = dict(
        blocks=len(stats),
        titles=len(diff),
        max_titles=stats["size"].max(),
        gap=diff.mean(),
        lo=lo,
        hi=hi,
        draws=BOOT,
    )
    return dict(prefix_blocks=stats, block_bootstrap=pd.DataFrame([overall]))
