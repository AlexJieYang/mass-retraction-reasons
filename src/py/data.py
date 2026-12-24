"""Input, source classification and article identifiers."""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

NAME = "Retractions_OpenAlex_20261223.zip"

COLS = [
    "source",
    "label",
    "source_row",
    "rw_id",
    "method",
    "key",
    "doi",
    "journal",
    "title",
    "event_date",
    "pmid",
    "pub_date",
    "reason",
    "notice_doi",
]
NONJOURNAL = (
    r"\b(?:conference|conferences|proceedings(?! of the national academy of sciences)"
    r"|workshop|symposium|congress|preprints?|biorxiv|arxiv|medrxiv|ssrn|research square"
    r"|book|thesis|dissertation|abstracts|meeting|convention|posted content|piageng)\b"
)


def find_data():
    """Find the local archive or its two extracted input tables."""
    for root in (Path.cwd(), Path(__file__).resolve().parents[2]):
        for folder in (root, root / "data", root / Path(NAME).stem):
            if (folder / NAME).is_file():
                return folder / NAME
            if all((folder / name).is_file() for name in ("evidence.parquet", "papers.parquet")):
                return folder
    return None


def read_data(path):
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError("The requested prepared input does not exist: " + str(path))
    if path.is_file() and path.suffix.lower() != ".zip":
        raise ValueError("Supply the prepared two-table ZIP or a directory of Parquet files. "
                         "Use verify.py --rw-csv for an upstream Retraction Watch export.")

    def load(name, columns):
        if path.is_dir():
            return pd.read_parquet(path / name, columns=columns)
        with ZipFile(path) as z:
            matches = [entry for entry in z.namelist() if Path(entry).name == name]
            if len(matches) != 1:
                raise ValueError(f"Expected one {name} in {path.name}")
            return pd.read_parquet(BytesIO(z.read(matches[0])), columns=columns)

    e = load("evidence.parquet", COLS)
    p = load("papers.parquet", ["key", "rw_retraction", "multi_rw_title", "rw_reinstated"])
    r = e.loc[e.source.eq("rw") & e.label.eq("Retraction")].copy()
    assert r.rw_id.is_unique and r.source_row.is_unique and p.key.is_unique
    assert set(r.key.dropna()) - {""} == set(p.loc[p.rw_retraction, "key"])
    # Two separately compiled PubPeer lists, used for descriptive checks only.
    for short, label in [
        ("pp_image", "pubpeer_image_sharing"),
        ("pp_mill", "pubpeer_paper_mill"),
    ]:
        keys = e.loc[e.source.eq("pnas") & e.label.eq(label) & e.key.ne(""), "key"]
        r[short] = r.key.isin(keys)
    r["review"] = r.key.isin(p.loc[p.multi_rw_title | p.rw_reinstated, "key"])
    r["event"] = pd.to_datetime(r.event_date, format="%Y-%m-%d", errors="coerce")
    r["raw_name"] = (
        r.journal.fillna("")
        .str.normalize("NFKC")
        .str.casefold()
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )
    r["venue"] = (
        r.raw_name.str.replace(r"^the ", "", regex=True)
        .str.replace("&", " and ", regex=False)
        .str.replace(r"\s+", " ", regex=True)
    )
    r["uncertain"] = r.reason.str.contains(
        "Date of Article and/or Notice Unknown", regex=False, na=False
    )
    r["nonjournal"] = r.venue.str.contains(NONJOURNAL) | r.doi.str.contains(
        r"^10\.\d+/(?:b?97[89][0-9-])", na=False
    )
    r["prefix"] = r.doi.str.split("/", n=1).str[0].replace("", "No DOI")
    r["year"] = r.event.dt.year
    r["id_source"] = np.select(
        [
            r.method.eq("source_doi"),
            r.method.eq("pmid_title"),
            r.pmid.str.fullmatch(r"[1-9][0-9]*"),
        ],
        ["Direct DOI", "PMID-linked key", "PMID alone"],
        default="No identifier",
    )
    r["work"] = r.key.where(
        r.key.ne(""), ("PMID:" + r.pmid).where(r.id_source.eq("PMID alone"), "")
    )
    # Journal series whose names otherwise match the proceedings exclusion.
    serial = r.venue.str.match(
        r"^(?:proceedings of the (?:institution of mechanical engineers|royal society [ab]\b|nutrition society\b|society for experimental biology and medicine\b)|iee proceedings b\b)"
    )
    r["excluded_source"] = (r.nonjournal & ~serial) | r.venue.str.contains(
        r"\b(?:ieee eurocon|industrial applications colloquium)\b"
    )
    r["pub_year"] = pd.to_numeric(r.pub_date.str[:4], errors="coerce").fillna(-1).astype(int)
    r["pub"] = pd.to_datetime(r.pub_date, format="%Y-%m-%d", errors="coerce")
    flow = [["All RW retraction records", 0, len(r)]]

    def keep(label, mask):
        nonlocal r
        n = len(r)
        r = r.loc[mask].copy()
        flow.append([label, n - len(r), len(r)])

    keep("Journal-like source", r.venue.ne("") & ~r.excluded_source)
    keep("No multiple title or reinstatement flag", ~r.review)
    keep("Usable identifier", r.work.ne(""))
    keep(
        "Unique work and PMID across years",
        ~r.work.duplicated(False) & ~(r.pmid.ne("") & r.pmid.duplicated(False)),
    )
    keep("Ordered dates", r.pub.le(r.event))
    r["shared"] = r.notice_doi.ne("") & r.notice_doi.duplicated(False)
    r["separate"] = r.doi.ne("") & r.notice_doi.ne("") & ~r.shared & r.notice_doi.ne(r.doi)
    r["first"] = r.event.dt.day.eq(1)
    r = r.rename(columns={"source_row": "id"})
    r, book = profiles(r)
    history = r[["id", "venue", "event", "year", "uncertain", "first", "issues_id"]]
    keep("Notice year 2000–2025", r.year.between(2000, 2025))
    keep("No unknown-date code", ~r.uncertain)
    keep("Notice day other than first of month", ~r["first"])
    d = assign(
        r.drop(
            columns=[
                "source",
                "label",
                "rw_id",
                "method",
                "key",
                "pmid",
                "journal",
                "event_date",
                "pub_date",
                "reason",
                "review",
                "uncertain",
                "nonjournal",
                "excluded_source",
                "work",
                "pub",
            ]
        )
    )
    flow.extend([["At least two works on title-date", int(d.n.eq(1).sum()), int(d.n.ge(2).sum())]])
    return history, d, pd.DataFrame(flow, columns=["criterion", "removed", "retained"]), book


def assign(x, by="venue", when="event"):
    """Define group sizes anew for every alternative sample."""
    x = x.copy()
    x["jid"] = x.groupby(by).id.transform("min")
    x["bid"] = x.groupby(["jid", when]).id.transform("min")
    x["n"] = x.groupby("bid").id.transform("size")
    return x


# Context, procedural history and notice wording are not paper-specific issues.
CONTEXT = (
    "Investigation by ",
    "Notice -",
    "Objections by ",
    "Complaints about ",
    "Date of Article",
    "Euphemisms for ",
    "Misconduct - Official",
    "Updated to ",
    "Upgrade/Update",
    "Withdrawn to Publish",
    "Withdrawn as Out",
    "Author Unresponsive",
    "Civil Proceedings",
    "Criminal Proceedings",
    "Legal Reasons",
    "Publishing Ban",
    "Temporary Removal",
    "Removed",
    "Retract and Replace",
    "No Further Action",
    "Doing the Right Thing",
)
GENERAL = {
    "Unreliable Results and/or Conclusions",
    "Concerns/Issues about Results and/or Conclusions",
    "Concerns/Issues about Article",
    "Breach of Policy by Author",
    "Ethical Violations by Author",
    "Concerns/Issues about Data",
    "Concerns/Issues about Referencing/Attributions",
}
# Exact strings for focal flags. "Original Data and/or Images..." alone is not evidence of image reuse.
IMAGE = {
    "Duplication of/in Image",
    "Manipulation of Images",
    "Falsification/Fabrication of Image",
    "Plagiarism of Image",
    "Concerns/Issues about Image",
    "Error in Image",
    "Unreliable Image",
}


def profiles(r):
    sets = r.reason.fillna("").map(
        lambda s: frozenset(i.strip() for i in s.split(";") if i.strip())
    )
    terms = sorted(set().union(*sets))
    content = {s for s in terms if not s.startswith(CONTEXT)}
    book = pd.DataFrame(
        {
            "tag": terms,
            "issue": [s in content for s in terms],
            "narrow": [s in content - GENERAL for s in terms],
        }
    )
    r["full"] = sets
    r["issues"] = sets.map(lambda s: s & content)
    r["narrow"] = r.issues.map(lambda s: s - GENERAL)
    r["image"] = sets.map(lambda s: bool(s & IMAGE))
    r["mill"] = sets.map(lambda s: "Paper Mill" in s)
    r["peer"] = sets.map(
        lambda s: bool({"Compromised Peer Review", "Concerns/Issues about Peer Review"} & s)
    )
    r["data_flag"] = sets.map(lambda s: any(t.endswith(" Data") for t in s))
    r["anchor"] = (
        r.mill.astype(int) * 8
        + r.peer.astype(int) * 4
        + r.image.astype(int) * 2
        + r.data_flag.astype(int)
    )
    r["limited"] = sets.map(lambda s: "Notice - Limited or No Information" in s)
    r["actor"] = sets.map(
        lambda s: any(
            t.startswith(
                ("Misconduct by ", "Error by ", "Ethical Violations by ", "Breach of Policy by ")
            )
            or t == "Duplication of Content through Error by Journal/Publisher"
            for t in s
        )
    )
    r["issues_id"] = pd.factorize(r.issues, sort=False)[0]
    return r, book
