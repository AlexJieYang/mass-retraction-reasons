"""Batch summaries, comparisons and scope of recorded issues."""

from pathlib import Path

import matplotlib as mpl
import pandas as pd

from . import plots
from .contrast import checks, contrasts, fixed_cutoffs, floor_check, prefix_check
from .crossover import crossing
from .data import read_data
from .diagnostics import diagnostics
from .metrics import event_metrics, summaries
from .resolution import resolution
from .scope import field_transfer, reporting


def example_profiles(papers, bid=3373):
    """Count the exact issue combinations for the illustrative batch in Fig. 4a."""
    names = {
        "Compromised Peer Review": "Review compromised",
        "Concerns/Issues about Article": "Article concern",
        "Concerns/Issues about Peer Review": "Review concern",
        "Concerns/Issues about Referencing/Attributions": "References",
        "Concerns/Issues about Results and/or Conclusions": "Results concern",
        "Rogue Editor": "Rogue editor",
        "Unreliable Results and/or Conclusions": "Results unreliable",
    }
    issues = papers.loc[papers.bid == bid, "issues"]
    codes = set().union(*issues)
    if not codes:
        raise ValueError(f"Batch {bid} has no issue codes.")
    counts = {code: issues.map(lambda row: int(code in row)) for code in sorted(codes)}
    columns = pd.DataFrame(counts)
    order = columns.sum().sort_values(ascending=False, kind="stable").index
    frame = columns[order].value_counts().reset_index(name="papers")
    frame = frame[["papers", *order]].sort_values(["papers", *order], ascending=False)
    return frame.rename(columns=names).reset_index(drop=True)


def analyze(data):
    history, papers, flow, book = read_data(data)
    batches = event_metrics(papers)
    tables = dict(flow=flow, batches=batches)
    tables.update(summaries(papers, batches, book))
    tables.update(contrasts(batches))
    tables.update(checks(history, papers, batches))
    tables.update(prefix_check(papers, batches))
    tables.update(fixed_cutoffs=fixed_cutoffs(batches), floor_check=floor_check(batches))
    tables.update(diagnostics(papers, batches))
    tables.update(resolution(papers, batches, book, tables["by_title"]))
    tables.update(crossing(papers, batches))
    tables.update(reporting(papers, batches))
    tables.update(field_transfer(papers, batches, book))
    return tables, example_profiles(papers)


def save_csv(frames, folder):
    folder.mkdir(exist_ok=True, parents=True)
    for name, frame in frames.items():
        frame.to_csv(
            folder / f"{name}.csv", index=False, encoding="utf-8-sig", float_format="%.10g"
        )


def run(data=None, out="build", *, source_dir=None):
    """Compute from the local input or draw from saved tables when data is None."""
    out = Path(out)
    archive = (Path(source_dir) if source_dir is not None
               else Path(__file__).resolve().parents[2] / "results")
    if out.resolve() == archive.resolve() or archive.resolve() in out.resolve().parents:
        raise ValueError("Choose an output directory outside the archived results.")
    folder = out / "tables"
    source = out / "figure_data"
    with mpl.rc_context():
        plots.style()
        if data is None:
            tables = {
                f.stem: pd.read_csv(f, dtype={"prefix": str})
                for f in sorted((archive / "tables").glob("*.csv"))
            }
            profiles = pd.read_csv(archive / "figure_data" / "Fig4a_profiles.csv")
        else:
            tables, profiles = analyze(data)
            save_csv(tables, folder)
        panels = plots.panel_data(tables, profiles)
        save_csv(panels, source)
        figures = plots.render(tables, panels, out)
    return tables, figures
