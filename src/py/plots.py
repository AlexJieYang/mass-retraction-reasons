"""Compact journal plates. The layout is in typographic points, measured from the top left."""

import os
from io import BytesIO
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

W = 1072
SIZE = 17
INK = "#162D40"
MUTED = "#506779"
RULE = "#AEC0CA"
GRID = "#DCE5EA"
MIST = "#F0F5F7"
BLUE = "#285C95"
RED = "#CB512D"
TEAL = "#00796F"
PALE = "#BDD3E3"


def style():
    folder = os.environ.get("AIR_FONT_DIR")
    if folder:
        for file in Path(folder).iterdir():
            if file.suffix.lower() in {".ttf", ".otf"}:
                fm.fontManager.addfont(file)
    # Use the original faces where present and a portable fallback otherwise.
    # Selecting another family affects text metrics only.
    def available(name):
        for weight in ("normal", "bold"):
            try:
                prop = fm.FontProperties(family=name, weight=weight)
                face = fm.get_font(fm.findfont(prop, fallback_to_default=False))
            except ValueError:
                return False
            if face.family_name != name or ("bold" in face.style_name.lower()) != (weight == "bold"):
                return False
        return True

    family = next((n for n in ("Arial", "Liberation Sans") if available(n)), "DejaVu Sans")
    mpl.rcdefaults()
    mpl.rcParams.update(
        {
            "font.family": family,
            "font.size": SIZE,
            "font.weight": "normal",
            "axes.labelsize": SIZE,
            "axes.labelweight": "normal",
            "axes.labelcolor": INK,
            "xtick.labelsize": SIZE,
            "ytick.labelsize": SIZE,
            "legend.fontsize": SIZE,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "axes.edgecolor": RULE,
            "axes.linewidth": 1,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "axes.labelpad": 5,
            "legend.frameon": False,
            "lines.linewidth": 2.3,
            "axes.unicode_minus": True,
            "pdf.fonttype": 42,
            "svg.fonttype": "path",
            "pdf.compression": 8,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "figure.dpi": 108,
        }
    )


def plate(h):
    f = Figure(figsize=(W / 72, h / 72), dpi=108)
    FigureCanvasAgg(f)
    return f


def ax(f, x, y, w, h):
    H = f.get_figheight() * 72
    return f.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def label(f, x, y, txt, *, color=INK, ha="left", bold=False, **kw):
    return f.text(
        x / W,
        1 - y / (72 * f.get_figheight()),
        txt,
        ha=ha,
        va="center",
        color=color,
        weight="bold" if bold else "normal",
        **kw,
    )


def letters(f, *coords):
    for k, (x, y) in enumerate(coords):
        label(f, x, y, chr(97 + k), bold=True)


def tickgrid(a, axis="y"):
    a.grid(axis=axis, color=GRID, lw=0.85)
    a.tick_params(axis="both", pad=5)
    a.spines[["top", "right"]].set_visible(False)


def hrows(a):
    a.spines[["left", "right", "top"]].set_visible(False)
    a.tick_params(axis="y", length=0, pad=9)
    a.tick_params(axis="x", pad=5)


def mark(a, x, y, text, **kw):
    return a.text(x, y, text, ha=kw.pop("ha", "center"), va=kw.pop("va", "center"), **kw)


def fmt(v, digits=2):
    return f"{v:+.{digits}f}".replace("-", "−")


def key(a, items, loc="upper left", xy=None, ncol=None):
    handles = []
    for col, m, name in items:
        if m == "bar":
            h = Patch(facecolor=col, edgecolor="none", label=name)
        else:
            h = Line2D([], [], ls="none", color=col, marker=m, ms=9, label=name)
        handles.append(h)
    return a.legend(
        handles=handles,
        loc=loc,
        bbox_to_anchor=xy,
        ncols=ncol or len(handles),
        handlelength=1.0,
        handletextpad=0.38,
        columnspacing=1.1,
        borderaxespad=0.2,
        labelspacing=0.4,
        borderpad=0.1,
    )


def prevalence_profiles(f, v):
    """Connected profiles and a grouped lollipop plot use the same ordered size categories."""
    upper = ax(f, 547, 13, 338, 146)
    lower = ax(f, 547, 170, 338, 102)
    label(f, 490, 143, "Mean share of papers (%)", ha="center", rotation=90)
    upper.set(ylim=(0, 105), yticks=[0, 25, 50, 75, 100], xticks=[])
    lower.set(ylim=(-2.6, 37), yticks=[0, 10, 20, 30], xlabel="Papers per batch")
    lower.set_xticks(range(len(v)), list(v.index))
    for b in (upper, lower):
        b.set_xlim(-0.36, 5.29)
        tickgrid(b)
    lower.spines["bottom"].set_visible(False)
    lower.tick_params(axis="x", length=0)
    # Vertical leader endpoints are annotations. They do not change point locations.
    profiles = [
        (upper, "peer", "Peer review", TEAL, "o", 0, 99.6),
        (upper, "mill", "Paper mill", BLUE, "s", 0, 65.7),
        (upper, "data", "Data", RED, "D", 0, 48.0),
        (lower, "actor", "Actor", BLUE, "s", -0.215, 20.3),
        (lower, "image", "Image", TEAL, "o", 0, 10.8),
        (lower, "empty", "No issue", RED, "D", 0.215, 1.3),
    ]
    x = np.arange(len(v), dtype=float)
    for b, name, text, colour, marker, dx, ly in profiles:
        values = v[name].to_numpy(float)
        px = x + dx
        if b is upper:
            b.plot(px, values, color=colour, lw=2.35)
        else:
            b.vlines(px, 0, values, color=colour, lw=2.65, alpha=0.83)
        b.scatter(
            px,
            values,
            color=colour,
            marker=marker,
            ec="white",
            lw=0.85,
            s=81 if marker == "o" else 68,
            zorder=4,
        )
        b.plot([px[-1] + 0.07, 5.6], [values[-1], ly], lw=1.1, color=colour, clip_on=False)
        mark(b, 5.68, ly, text, ha="left", color=colour, clip_on=False)
        mark(b, 8.19, ly, f"{values[-1]:.1f}%", ha="right", color=colour, clip_on=False)


def overview(t):
    f = plate(710)
    letters(f, (9, 17), (460, 17), (9, 352), (534, 352))
    x = t["sizes"].set_index("group")
    v = x.iloc[3:]
    # Two margins of the same population. Ribbon thickness is a share on each side.
    a = ax(f, 37, 17, 401, 255)
    a.set(xlim=(0, 1), ylim=(0, 1))
    a.axis("off")
    s = x.loc["Mass"]
    l, r = s.days / x.loc["All", "days"], s.papers / x.loc["All", "papers"]
    u = np.linspace(0, 1, 301)
    bend = (1 - np.cos(np.pi * np.clip((u - 0.12) / 0.76, 0, 1))) / 2
    split = l + (r - l) * bend
    for low, high, col, txt in [(split, 1, BLUE, "2–9 papers"), (0, split, RED, "10+ papers")]:
        a.fill_between(u, low, high, color=col, alpha=0.205, lw=0)
        a.plot(u, split, color="white", lw=2.6)
        for pos, value in [(0, l), (1, r)]:
            num = x.loc["Small" if col == BLUE else "Mass", "days" if pos == 0 else "papers"]
            bottom, top = (value, 1) if col == BLUE else (0, value)
            a.add_patch(
                Rectangle((0 if pos == 0 else 0.966, bottom), 0.034, top - bottom, color=col, lw=0)
            )
            mark(
                a,
                0.064 if pos == 0 else 0.936,
                (bottom + top) / 2,
                f"{int(num):,} ({100 * (top - bottom):.1f}%)",
                ha="left" if pos == 0 else "right",
                color=col,
            )
        mark(a, 0.5, 0.70 if col == BLUE else 0.204, txt, color=INK)
    label(f, 37, 296, f"{int(x.loc['All', 'days']):,} batches")
    label(f, 438, 296, f"{int(x.loc['All', 'papers']):,} papers", ha="right")
    prevalence_profiles(f, v)
    # Aligned size bands in the two lower plots.
    c = ax(f, 92, 344, 403, 306)
    y = np.arange(6)
    c.barh(y, v.tags, color=TEAL, height=0.64, zorder=2)
    c.barh(y, v.all_tags - v.tags, left=v.tags, color=PALE, height=0.64, zorder=2)
    for j, (a1, a2) in enumerate(zip(v.tags, v.all_tags)):
        mark(c, a1 / 2, j, f"{a1:.2f}", color="white")
        mark(c, a2 + 0.12, j, f"{a2:.2f}", ha="left")
    c.set_yticks(y, list(v.index))
    c.set_xticks([0, 2, 4, 6, 8])
    c.set(xlim=(0, 8.65), ylim=(5.55, -1.25), xlabel="Mean labels per paper")
    key(c, [(TEAL, "bar", "Issue"), (PALE, "bar", "Context")])
    hrows(c)
    for tick in [0, 2, 4, 6, 8]:
        c.axvline(tick, ymax=0.875, color=GRID, lw=0.9, zorder=0)
    d = ax(f, 615, 344, 437, 306)
    d.set(xlim=(-3, 117), ylim=(5.55, -1.25), xlabel="Pairs with different issue sets (%)")
    d.set_yticks(y, list(v.index))
    d.set_xticks([0, 25, 50, 75, 100])
    for tick in d.get_xticks():
        d.axvline(tick, ymax=0.875, color=GRID, lw=0.9, zorder=0)
    hrows(d)
    for j, (name, row) in enumerate(v.iterrows()):
        col = BLUE if j < 2 else RED
        q = t["batches"].loc[t["batches"].band == name, "D"].to_numpy()
        # Frequency in five-point bins, scaled to the modal bin in the same row.
        # Rounding stabilizes bin edges at exact 5% multiples after a CSV round trip.
        freq, edges = np.histogram(np.round(q, 7), bins=np.arange(0, 101, 5))
        d.bar(
            edges[:-1] + 2.5,
            -0.63 * freq / freq.max(),
            bottom=j + 0.23,
            width=4.50,
            color=col,
            lw=0,
            alpha=0.49,
            zorder=1,
        )
        q1, q3 = np.quantile(q, [0.25, 0.75])
        d.plot([0, 100], [j + 0.23] * 2, lw=0.9, color=RULE)
        d.plot([q1, q3], [j + 0.23] * 2, color=col, lw=5, solid_capstyle="butt")
        d.scatter(
            row.D,
            j + 0.23,
            s=90,
            marker="D",
            facecolors=INK,
            edgecolors="white",
            lw=0.9,
            zorder=4,
        )
        mark(d, 116, j + 0.06, f"{row.D:.1f}", color=col, ha="right")
    key(d, [(INK, "D", "Mean"), (MUTED, "bar", "Interquartile range")])
    return f


def comparisons(t):
    f = plate(733)
    letters(f, (9, 17), (591, 17), (9, 335), (518, 335))
    v = t["composition"]
    v1 = v[~v.large]
    v2 = v[v.large]
    a = ax(f, 168, 9, 392, 249)
    b = ax(f, 633, 9, 402, 249)
    for n, (p, k, x0, x1, ticks, xlab) in enumerate(
        [
            (a, "D", 29, 60.6, [30, 35, 40, 45, 50, 55], "Pairs with different issue sets (%)"),
            (b, "tags", 2.38, 5.52, [2.5, 3, 3.5, 4, 4.5, 5], "Mean issues per paper"),
        ]
    ):
        y = np.arange(4)
        left = v1[k].to_numpy()
        right = v2[k].to_numpy()
        p.set_ylim(3.52, -1.12)
        p.set_xlim(x0, x1)
        p.set_xticks(ticks)
        p.set_yticks(
            y,
            ["All batches", "Overlap only", "Equal title–years", "Equal titles"]
            if not n
            else [""] * 4,
        )
        hrows(p)
        p.set_xlabel(xlab)
        p.axhspan(2.56, 3.47, color="#E7F3F2", zorder=0)
        for j, (s, h) in enumerate(zip(left, right)):
            p.plot([x0, x1], [j, j], color=GRID, lw=0.85, zorder=1)
            p.plot([s, h], [j, j], color=RULE, lw=4.5, solid_capstyle="round", zorder=2)
            # Slight vertical separation for nearly coincident values.
            off = 0.14 if abs(s - h) < (x1 - x0) * 0.04 else 0
            p.scatter(s, j - off, s=111, color=BLUE, ec="white", lw=1, zorder=4)
            p.scatter(h, j + off, s=100, marker="D", color=RED, ec="white", lw=1, zorder=4)
            mark(
                p,
                x1 - 0.02 * (x1 - x0),
                j,
                fmt(h - s, 3 if n else 2),
                ha="right",
                color=TEAL if j == 3 else INK,
                bbox=dict(fc="#E7F3F2" if j == 3 else "white", pad=1.4, ec="none"),
            )
        mark(
            p,
            x1 - 0.02 * (x1 - x0),
            -0.82,
            "Gap (pp)" if not n else "Gap",
            ha="right",
            color=MUTED,
        )
        key(p, [(BLUE, "o", "2–9"), (RED, "D", "10+")])
    # Margins use identical bin edges in percentage units. Coincident titles stay at their true coordinates.
    g = t["by_title"].query("metric=='D'")
    c = ax(f, 79, 373, 349, 301)
    c.set(
        xlim=(-4, 104),
        ylim=(-4, 104),
        xticks=[0, 25, 50, 75, 100],
        yticks=[0, 25, 50, 75, 100],
        xlabel="Different sets in batches of 2–9 (%)",
        ylabel="Different sets in batches of 10+ (%)",
    )
    tickgrid(c)
    c.plot([0, 100], [0, 100], color=MUTED, lw=1.5, ls=(0, (3, 3)))
    groups = g.groupby(["small", "large"]).size().reset_index(name="n")
    direction = np.sign(groups.large - groups.small)
    c.scatter(
        groups.small,
        groups.large,
        s=75 * np.sqrt(groups.n),
        c=np.select([direction < 0, direction > 0], [RED, TEAL], default=MUTED),
        alpha=0.87,
        edgecolors="white",
        linewidths=0.85,
        zorder=4,
    )
    c.scatter(
        g.small.mean(), g.large.mean(), s=145, c=INK, marker="D", ec="white", lw=1.4, zorder=5
    )
    mark(c, 0.5, 94, f"{(g.gap > 1e-8).sum()} higher", ha="left", color=TEAL)
    mark(c, 0.5, 85, f"{(g.gap.abs() <= 1e-8).sum()} tied", ha="left", color=MUTED)
    mark(c, 100, 6, f"{(g.gap < -1e-8).sum()} lower", ha="right", color=RED)
    top = ax(f, 79, 328, 349, 39)
    side = ax(f, 434, 373, 47, 301)
    bins = np.arange(0, 101, 10)
    for panel, var, orientation, clr in [
        (top, "small", "vertical", BLUE),
        (side, "large", "horizontal", RED),
    ]:
        panel.hist(
            g[var], bins=bins, orientation=orientation, color=clr, rwidth=0.88, lw=0, alpha=0.83
        )
        panel.axis("off")
    top.set_xlim(c.get_xlim())
    side.set_ylim(c.get_ylim())
    # Effect estimates share units, inclusion rules and paired title weights.
    d = ax(f, 711, 337, 274, 337)
    metrics = t["paired"].set_index("metric")
    types = t["decomposition"].set_index("component")
    terms = [
        ("Issue sets", "D"),
        ("All labels", "full_D"),
        ("Narrow sets", "narrow_D"),
        ("Jaccard distance", "J"),
        ("Nested sets", "nested"),
        ("Two-sided", "two_sided"),
        ("Different counts", "equal_count"),
        ("Same count,\ndifferent sets", "equal_swap"),
    ]
    y = np.array([0, 1, 2, 3, 4.35, 5.35, 6.7, 7.95])
    d.set(
        xticks=[-8, -6, -4, -2, 0, 2],
        xlim=(-9.6, 2.85),
        ylim=(8.64, -1.35),
        xlabel="Large − small (pp)",
    )
    d.set_yticks(y, [v for v, k in terms])
    hrows(d)
    d.axvline(0, color=MUTED, ls=":", lw=1.4)
    d.axhspan(-0.49, 0.49, color="#E7F3F2")
    for sep in [3.68, 6.025]:
        d.axhline(sep, color=GRID, xmin=-0.54, xmax=1.22, clip_on=False, lw=1.1)
    for pos, (_, name) in zip(y, terms):
        q = metrics.loc[name] if name in metrics.index else types.loc[name]
        value, lo, hi = q.gap, q.lo, q.hi
        if name == "equal_count":
            value, lo, hi = -value, -hi, -lo
        col = TEAL if name == "D" else (BLUE if pos < 4 else INK)
        d.plot([lo, hi], [pos] * 2, c=col, lw=2.3, solid_capstyle="round")
        d.scatter(
            value,
            pos,
            s=108 if name == "D" else 76,
            marker="D" if name == "D" else "o",
            color=col,
            ec="white",
            lw=1,
            zorder=4,
        )
        mark(
            d,
            6.23,
            pos,
            fmt(value, 3 if name == "equal_swap" else 2),
            color=col,
            ha="right",
            clip_on=False,
        )
    mark(d, -9.4, -0.98, "95% interval", color=MUTED, ha="left")
    mark(d, 6.23, -0.98, "Gap", ha="right", color=MUTED, clip_on=False)
    return f


def spec_family(setting):
    if setting == "Primary":
        return "Primary"
    if setting.startswith("Cut "):
        return "Mass cutoff"
    if setting.startswith("Min "):
        return "Lower limit"
    if setting in ["Title only", "Two-year blocks", "Quarter", "Paper weights"]:
        return "Matching"
    if setting in ["Strict notices", "Unique notices", "No shared notice"]:
        return "Notice DOI"
    if setting in ["No empty profiles", "No mill tag", "No review tag", "No 100+"]:
        return "Case mix"
    if setting in ["Calendar week", "Calendar month", "Include day 1", "All date codes"]:
        return "Date rules"
    if setting.startswith("From ") or setting in ["No 2023", "Add partial 2026", "All years"]:
        return "Years"
    if setting.startswith("No 10.") or setting in [
        "Literal name",
        "Title and prefix",
        "Direct DOI",
    ]:
        return "Source"
    raise ValueError(setting)


def sensitivity(t):
    f = plate(824)
    letters(f, (9, 17), (9, 475), (537, 475))
    s = t["specifications"]
    q = s[s.metric == "D"].sort_values("spec_rank")
    # Align the estimate plot and the event raster by specification rank.
    x = q.spec_rank.to_numpy(int)
    i = int(q.loc[q.setting == "Primary", "spec_rank"].iloc[0])
    a = ax(f, 147, 10, 906, 203)
    a.set(
        xlim=(0.4, len(x) + 0.6),
        ylim=(-16, 20),
        xticks=[],
        yticks=[-15, -10, -5, 0, 5, 10, 15],
        ylabel="Large − small (pp)",
    )
    tickgrid(a)
    a.spines["bottom"].set_visible(False)
    a.axhline(0, c=MUTED, lw=1.3, ls=(0, (3, 3)))
    a.axvspan(i - 0.52, i + 0.52, color="#FCE9E0", zorder=0)
    a.vlines(x, q.lo, q.hi, lw=2.65, color=PALE)
    a.plot(x, q.gap, lw=1.3, color=BLUE)
    a.scatter(x, q.gap, s=54, edgecolors="white", lw=0.75, color=BLUE, zorder=3)
    p = q[q.setting == "Primary"].iloc[0]
    a.vlines(i, p.lo, p.hi, color=RED, lw=3)
    a.scatter(i, p.gap, s=108, marker="D", edgecolors="white", lw=1, color=RED, zorder=4)
    a.plot([1, 2.3], [17.4] * 2, c=BLUE, lw=1.3)
    a.scatter(1.65, 17.4, c=BLUE, s=55)
    mark(a, 2.75, 17.4, "39 estimates", ha="left", color=MUTED)
    a.vlines(1.65, 10.9, 14.1, color=PALE, lw=3)
    mark(a, 2.75, 12.5, "95% intervals", ha="left", color=MUTED)
    mark(a, i, 17.4, f"Primary  {fmt(p.gap)} pp", color=RED)
    a.plot([i, i], [12.8, 2.4], lw=1, c=RED)
    # The final two specifications have unusually high cutoffs.
    high = q.loc[q.gap.idxmax()]
    r = high.spec_rank
    mark(a, r - 2.05, 12.9, f"Cutoff {int(high.cut)}", ha="right", color=BLUE)
    a.plot([r - 1.9, r - 0.32], [12.9, high.gap + 0.45], lw=1, c=BLUE)
    families = [
        "Lower limit",
        "Mass cutoff",
        "Matching",
        "Case mix",
        "Years",
        "Date rules",
        "Source",
        "Notice DOI",
    ]
    choices = q.setting.map(spec_family).to_numpy()
    sub = ax(f, 147, 220, 906, 174)
    sub.set(xlim=a.get_xlim(), ylim=(len(families) - 0.5, -0.5))
    sub.set_yticks(range(len(families)), families)
    sub.set_xticks([1, 5, 10, 15, 20, 25, 30, 35, 39])
    sub.set_xlabel("Specification rank")
    hrows(sub)
    # Each vertical event mark identifies the changed design feature at that rank.
    for j, row in enumerate(families):
        selected = x[choices == row]
        sub.axhline(j, color=GRID, lw=0.95, zorder=0)
        sub.vlines(selected, j - 0.34, j + 0.34, color=TEAL, lw=4.8, zorder=3)
    for pos in sub.get_xticks():
        sub.axvline(pos, color=GRID, lw=0.65, ls=(0, (2, 3)), zorder=0)
    sub.axvspan(i - 0.52, i + 0.52, color="#FCE9E0", zorder=2)
    sub.axvline(i, color=RED, lw=1, zorder=3)
    # Thresholds are categorical. The fixed sample is defined before comparing its gaps.
    b = ax(f, 76, 463, 435, 300)
    cut = s[(s.setting == "Primary") | s.setting.str.startswith("Cut ")].sort_values("cut")
    other = t["fixed_cutoffs"].query("maxcut==50").sort_values("cut")
    z = np.arange(len(cut))
    b.axhline(0, color=MUTED, ls=(0, (3, 3)), lw=1.2)
    for frame, col, shape, off in [(cut, BLUE, "o", 0.08), (other, RED, "D", -0.08)]:
        u = z[: len(frame)] + off
        b.vlines(u, frame.lo, frame.hi, color=col, alpha=0.46, lw=1.7)
        b.plot(u, frame.gap, c=col, marker=shape, ms=8, mec="white", mew=0.7, lw=2)
    b.set_xticks(z, cut.cut.to_numpy(int))
    b.set(
        xlim=(-0.49, 8.46),
        ylim=(-11, 27),
        yticks=[-10, 0, 10, 20],
        xlabel="Minimum large-batch size",
        ylabel="Large − small (pp)",
    )
    tickgrid(b)
    key(b, [(BLUE, "o", "Changing sample"), (RED, "D", "Fixed 20 titles")], "upper right")
    # Preserve estimated uncertainty at each level of restriction.
    c = ax(f, 722, 463, 331, 300)
    c.axvline(0, ymax=0.88, color=MUTED, ls=(0, (3, 3)), lw=1.5)
    for j in [0, 2]:
        c.axhspan(j - 0.46, j + 0.46, color=MIST, zorder=0)
    for table, col, marker, off in [
        ("reference", BLUE, "o", -0.145),
        ("volume_reference", TEAL, "D", 0.145),
    ]:
        g = t[table]
        y = np.arange(4) + off
        c.hlines(y, g.resid_lo, g.resid_hi, color=col, lw=2.2)
        c.scatter(g.resid_gap, y, marker=marker, s=93, color=col, ec="white", lw=0.95, zorder=4)
    c.set_yticks(range(4), ["Title and year", "+ Publication year", "+ Issue flags", "+ Both"])
    c.set(
        xlim=(-8.9, 4),
        xticks=[-8, -6, -4, -2, 0, 2, 4],
        ylim=(3.57, -1.08),
        xlabel="Residual gap (pp)",
    )
    hrows(c)
    key(c, [(BLUE, "o", "Free count"), (TEAL, "D", "Fixed count")])
    return f


def issue_profiles(f, frame):
    """UpSet plot. Each article contributes to exactly one of the intersections."""
    names = frame.columns[1:].tolist()
    flags = frame[names].to_numpy()
    freq = frame["papers"].to_numpy()
    totals = freq @ flags
    x = np.arange(len(freq))
    n = len(names)
    all_papers = totals == freq.sum()
    # Intersection cardinalities above, observed sets below.
    top = ax(f, 299, 10, 247, 80)
    top.set(xlim=(-0.5, len(x) - 0.5), ylim=(0, 5.7))
    top.axis("off")
    top.bar(x, freq, width=0.66, color=BLUE, lw=0)
    top.axhline(0, lw=1, color=RULE)
    for j, v in enumerate(freq):
        mark(top, j, v + 0.85, str(v), color=BLUE)
    a = ax(f, 299, 95, 247, 202)
    a.set(xlim=top.get_xlim(), ylim=(n - 0.5, -0.5))
    a.axis("off")
    for i in range(n):
        a.axhline(i, color=GRID, lw=0.75, zorder=0)
    for j, profile in enumerate(flags):
        used = np.flatnonzero(profile)
        a.vlines(j, used.min(), used.max(), color=MUTED, lw=2.2, zorder=1)
        a.scatter(
            [j] * len(used),
            used,
            color=np.where(all_papers[used], TEAL, BLUE),
            s=125,
            zorder=3,
            lw=0.75,
            ec="white",
        )
        # Explicit holes keep the connectors from implying membership.
        missing = np.flatnonzero(profile == 0)
        a.scatter([j] * len(missing), missing, color="white", ec=RULE, lw=1.1, s=48, zorder=4)
    side = ax(f, 186, 95, 107, 202)
    side.set(xlim=(0, 24), ylim=a.get_ylim(), xticks=[])
    side.spines[:].set_visible(False)
    side.set_yticks(np.arange(n), names)
    side.tick_params(length=0, pad=8)
    for i, total in enumerate(totals):
        colour = TEAL if all_papers[i] else BLUE
        side.barh(i, total, height=0.43, color=colour, linewidth=0)
        mark(side, 22.2, i, str(total), ha="right", color=colour)
    label(f, 39, 22, f"{int(freq.sum())} papers · {len(freq)} profiles")
    for yy, colour, txt in [(49, TEAL, "All papers"), (74, BLUE, "Some papers")]:
        f.add_artist(
            Line2D(
                [43 / W],
                [1 - yy / (72 * f.get_figheight())],
                marker="o",
                ms=10,
                ls="none",
                transform=f.transFigure,
                color=colour,
            )
        )
        label(f, 57, yy, txt)
    label(f, 422.5, 309, "Issue combinations", ha="center")


def budget_values(t):
    """Estimates for the same sample and strategy belong on a single line."""
    rows = []
    for name, _, _ in STRATEGIES:
        p = t["transfer"].loc[lambda v: v.strategy.eq(name)].set_index("k")
        q = t["no_major"].loc[lambda v: v.strategy.eq(name)].set_index("equal_training_titles")
        rows.append(("All batches", name, p.at[3, "saved"], p.at[5, "saved"]))
        for z, label_ in [(False, "No 10.1155"), (True, "Equal weight")]:
            rows.append((label_, name, q.at[z, "saved3"], q.at[z, "saved5"]))
    return pd.DataFrame(rows, columns=["sample", "strategy", "saved3_pct", "saved5_pct"])


def field_pairs(f, frame):
    """Paired estimates by strategy, sample and field budget, on a common percentage axis."""
    d = ax(f, 709, 345, 350, 306)
    d.set(
        xlim=(-11, 105),
        ylim=(9.86, -1.64),
        xticks=[0, 25, 50, 75, 100],
        xlabel="Disagreements removed (%)",
    )
    hrows(d)
    d.set_yticks([1, 4.5, 8], frame["sample"].unique())
    for tick in d.get_xticks():
        d.axvline(tick, ymax=0.885, color=GRID, lw=0.9, zorder=0)
    for row in [2.75, 6.25]:
        d.plot([-46, 105], [row, row], color=RULE, lw=0.85, clip_on=False)
    for j, (name, col, m) in enumerate(STRATEGIES):
        pairs = frame.loc[frame.strategy.eq(name), ["saved3_pct", "saved5_pct"]]
        for i, (low, high) in enumerate(pairs.to_numpy()):
            y = i * 3.5 + j
            d.plot([low, high], [y, y], lw=2.5, c=col, zorder=2)
            for value, face, dx, ha in [
                (low, "white", -3.65, "right"),
                (high, col, 3.65, "left"),
            ]:
                d.scatter(
                    value,
                    y,
                    s=55 if m == "D" else 78,
                    marker=m,
                    fc=face,
                    ec=col,
                    lw=1.8,
                    zorder=3,
                )
                mark(
                    d,
                    value + dx,
                    y,
                    f"{value:.1f}",
                    ha=ha,
                    color=col,
                    clip_on=False,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.3),
                )
    markers = [
        Line2D([], [], ls="none", marker="o", ms=9, mec=INK, mew=1.9, mfc=fill, label=lab)
        for fill, lab in [("white", "3 fields"), (INK, "5 fields")]
    ]
    d.legend(
        handles=markers,
        loc="upper center",
        ncols=2,
        handlelength=1,
        handletextpad=0.42,
        borderaxespad=0.10,
        borderpad=0.1,
    )


STRATEGIES = [
    ("Within batch", TEAL, "o"),
    ("Other journals", BLUE, "s"),
    ("Other prefixes", RED, "D"),
]


def scope(t, panel_data):
    f = plate(711)
    letters(f, (9, 17), (562, 17), (9, 342), (582, 342))
    issue_profiles(f, panel_data["Fig4a_profiles"])
    b = ax(f, 702, 10, 348, 254)
    p = t["scope_totals"].loc[t["scope_totals"].group == "Mass"].iloc[0]
    neg = np.array([p.core_miss, p.major_miss, 0], float) / 1000
    pos = np.array([0, p.major_over, p.union_over], float) / 1000
    b.barh(np.arange(3), -neg, color=BLUE, height=0.54)
    b.barh(np.arange(3), pos, color=RED, height=0.54)
    b.axvline(0, ymax=0.8, lw=1.1, c=INK)
    b.set_yticks(range(3), ["Shared only", "Majority", "Union"])
    for direction, values, colour in [(-1, neg, BLUE), (1, pos, RED)]:
        for idx, v in enumerate(values):
            if not v:
                continue
            inside = v > 15
            mark(
                b,
                direction * (v / 2 if inside else v + 1.4),
                idx,
                f"{v:.1f}",
                color="white" if inside else colour,
                ha="center" if inside else ("right" if direction < 0 else "left"),
            )
    b.set_xticks([-20, 0, 20, 40], ["20", "0", "20", "40"])
    b.set(xlim=(-26, 49), ylim=(2.46, -0.98), xlabel="Paper–issue links (thousands)")
    hrows(b)
    key(b, [(BLUE, "bar", "Omitted"), (RED, "bar", "Added")], loc="upper center", xy=(0.5, 0.96))
    c = ax(f, 77, 345, 490, 306)
    tr = t["transfer"]
    c.axvspan(2.78, 3.22, zorder=0, color="#E0E9EE")
    for strategy, col, m in STRATEGIES:
        z = tr[(tr.strategy == strategy) & (tr.k <= 16)]
        val = z.loc[z.k.eq(3), "saved"].iloc[0]
        c.plot(z.k, z.saved, color=col, marker=m, ms=6.7, lw=2.45, mec="white", mew=0.65)
        c.scatter(3, val, c=col, marker=m, s=107, ec="white", lw=1, zorder=4)
        if col == TEAL:
            mark(c, 3.6, val - 6, f"{val:.1f}%", ha="left", va="top", color=col)
        elif col == BLUE:
            mark(c, 3.47, val - 6.8, f"{val:.1f}%", ha="left", color=col)
        else:
            mark(c, 3.53, val + 9, f"{val:.1f}%", color=col, ha="left")
    c.set(
        xlim=(-0.25, 16.43),
        ylim=(-3.5, 107),
        xticks=[0, 3, 6, 9, 12, 16],
        yticks=[0, 25, 50, 75, 100],
        xlabel="Article-specific fields per batch",
        ylabel="Disagreements removed (%)",
    )
    tickgrid(c)
    key(
        c,
        [(TEAL, "o", "Local"), (BLUE, "s", "Journals"), (RED, "D", "Prefixes")],
        "lower right",
        xy=(1, 0.020),
        ncol=1,
    )
    field_pairs(f, panel_data["Fig4d_field_budgets"])
    return f


def panel_data(tables, profiles):
    """Coordinates and counts for individual panels."""
    v = tables["sizes"].iloc[3:][
        ["group", "days", "papers", "peer", "mill", "data", "actor", "image", "empty"]
    ]
    v = v.rename(
        columns={
            "group": "papers_per_batch",
            "days": "batches",
            "peer": "peer_review_pct",
            "mill": "paper_mill_pct",
            "data": "data_pct",
            "actor": "actor_pct",
            "image": "image_pct",
            "empty": "no_issue_pct",
        }
    )
    s = tables["specifications"]
    q = (
        s.loc[s.metric.eq("D"), ["spec_rank", "setting", "gap", "lo", "hi"]]
        .sort_values("spec_rank")
        .copy()
    )
    q["family"] = q.setting.map(spec_family)
    q["spec_rank"] = q.spec_rank.astype(int)
    return {
        "Fig1b_prevalence": v,
        "Fig3a_specifications": q,
        "Fig4a_profiles": profiles,
        "Fig4d_field_budgets": budget_values(tables),
    }


def render(tables, coordinates, out):
    """Write the publication figures and return compact inline images."""
    dest = out / "figures"
    dest.mkdir(exist_ok=True, parents=True)
    jobs = [
        ("Fig1_scale", overview),
        ("Fig2_comparison", comparisons),
        ("Fig3_sensitivity", sensitivity),
        ("Fig4_scope", scope),
    ]
    previews = []
    with PdfPages(out / "Figures.pdf") as pdf:
        for slug, draw in jobs:
            fig = draw(tables, coordinates) if draw is scope else draw(tables)
            pdf.savefig(fig, dpi=450)
            for ext in ("pdf", "svg", "png"):
                fig.savefig(dest / f"{slug}.{ext}", dpi=450)
            with BytesIO() as image:
                fig.savefig(image, format="png", dpi=148)
                previews.append(image.getvalue())
            fig.clear()
    return previews
