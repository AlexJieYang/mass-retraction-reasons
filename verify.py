"""Offline checks of the deposited tables. Python standard library only."""
import argparse
import csv
from collections import Counter, defaultdict
from hashlib import sha256
from math import isclose
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "results" / "tables"


def require(test, note):
    if not test:
        raise ValueError(note)


def rows(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def by_batch(name):
    records = rows(TABLES / (name + ".csv"))
    keyed = {r["bid"]: r for r in records}
    require(len(records) == len(keyed), "Duplicate batch in " + name)
    return keyed


def verify():
    manifest = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    require(len(manifest) == 49, "Expected 49 archived CSVs.")
    for line in manifest:
        digest, name = line.split("  ", 1)
        require(sha256((ROOT / name).read_bytes()).hexdigest() == digest, "File changed: " + name)
    flow = rows(TABLES / "flow.csv")
    require(int(flow[0]["retained"]) == 69380, "Source count")
    for prev, cur in zip(flow, flow[1:]):
        require(int(prev["retained"]) - int(cur["removed"]) == int(cur["retained"]), cur["criterion"])
    book = rows(TABLES / "codebook.csv")
    require(len({r["tag"] for r in book}) == 110, "Source vocabulary")
    issues = [r for r in book if r["issue"] == "True"]
    require(len(issues) == 77 and sum(r["narrow"] == "True" for r in book) == 70, "Code sets")
    batches, pairs, scope = map(by_batch, ("batches", "pair_types", "scope_days"))
    require(batches.keys() == pairs.keys() == scope.keys(), "Batch identifiers")
    require(len(batches) == 3185, "Batch count")
    papers = sum(int(r["n"]) for r in batches.values())
    require(papers == int(flow[-1]["retained"]) == 25066, "Paper count")
    totals = Counter()
    cells = defaultdict(lambda: [[], []])
    for bid, b in batches.items():
        p, s = pairs[bid], scope[bid]
        n, d = int(b["n"]), float(b["D"])
        require(b["n"] == p["n"] == s["n"] and b["D"] == p["D"] == s["D"], "Join: " + bid)
        components = ("one_empty", "one_extra", "many_extra", "equal_swap", "unequal_swap")
        require(isclose(sum(float(p[k]) for k in components), d, abs_tol=1e-6), "Pair classes: " + bid)
        require(isclose(float(p["two_sided"]), float(p["equal_swap"]) + float(p["unequal_swap"]),
                        abs_tol=1e-6), "Two-sided pairs: " + bid)
        cells[b["jid"], b["year"]][n >= 10].append(d)
        if n < 10:
            continue
        varying = int(s["some_codes"]) > 0
        require(varying == (d > 0), "Issue variation: " + bid)
        changes = n * (1 - float(b["modal"]) / 100)
        require(abs(changes - round(changes)) < 1e-5, "Rounding of modal share: " + bid)
        loss = int(s["major_over"]) + int(s["major_miss"])
        require(loss == int(s["unavoidable"]), "Link loss: " + bid)
        totals.update(batches=1, papers=n, varying=int(varying),
                      shared_varying=int(varying and int(s["all_codes"]) > 0),
                      ambiguous=int(float(p["two_sided"]) > 0), changed=round(changes),
                      links=int(s["observed"]), losses=loss)
    require(dict(totals) == dict(batches=456, papers=16426, varying=322, shared_varying=265,
                                 ambiguous=194, changed=3629, links=78439, losses=7670),
            "Mass-batch totals: " + str(totals))
    require(sum(int(r["mass"]) for r in issues) == totals["links"], "Codebook link count")
    # Equal weight over batches in each class, then years in each journal, then journals.
    contrasts = defaultdict(list)
    for (jid, _), (small, large) in cells.items():
        if small and large:
            contrasts[jid].append(fmean(large) - fmean(small))
    gap = fmean(fmean(years) for years in contrasts.values())
    require((len(contrasts), sum(map(len, contrasts.values()))) == (85, 105), "Matched support")
    require(isclose(gap, -3.56013091, abs_tol=1e-6), "Journal-weighted comparison")
    print("Verified 49 archived CSVs, 3,185 batches and 25,066 papers.")
    print(f"Varying profiles: {totals['varying']}/456 ({totals['varying']/456:.1%})")
    print(f"Shared plus varying: {totals['shared_varying']} batches")
    print(f"Ambiguous assignments: {totals['ambiguous']}/456 ({totals['ambiguous']/456:.1%})")
    print(f"Minimum profile changes: {totals['changed']:,}/16,426 ({totals['changed']/16426:.2%})")
    print(f"Minimum link changes: {totals['losses']:,} (separate objective)")
    print(f"Matched gap across 85 journals and 105 journal-years: {gap:.4f} percentage points")
    print("Starting point: archived batch summaries. Record linkage and filtering were not rerun.")


def inspect_source(path):
    """Compare a user-supplied Crossref export to the reported upstream count."""
    csv.field_size_limit(32 * 1024 * 1024)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        require("RetractionNature" in (reader.fieldnames or []), "Missing RetractionNature")
        counts = Counter(r["RetractionNature"].strip() for r in reader)
    count = counts["Retraction"]
    print(f"Retraction Watch source check: {count:,} retractions (study release: 69,380).")
    print("An equal count cannot establish snapshot identity. The source CSV is not the linked analysis input.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rw-csv", type=Path, help="Optional local Crossref CSV for a source count check")
    options = cli.parse_args()
    verify()
    if options.rw_csv:
        inspect_source(options.rw_csv)
