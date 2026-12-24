"""Check Figure 4a from its ten distinct profiles. Uses the standard library only."""
from collections import Counter
from itertools import combinations
from math import comb, isclose

from verify import ROOT, by_batch, require, rows


def common_lists(profiles):
    """Count how many papers each of three common lists would change."""
    freq = Counter(i for paper in profiles for i in paper)
    common = {i for i, count in freq.items() if count == len(profiles)}
    majority = {i for i, count in freq.items() if 2 * count > len(profiles)}
    return [sum(paper != chosen for paper in profiles) for chosen in (common, majority, set(freq))]


def check_example():
    source = rows(ROOT / "results" / "figure_data" / "Fig4a_profiles.csv")
    papers = []
    for row in source:
        n = int(row.pop("papers"))
        require(set(row.values()) <= {"0", "1"}, "Profiles must be binary")
        papers.extend([frozenset(k for k, flag in row.items() if flag == "1")] * n)
    n = len(papers)
    require(n == 17 and len(set(papers)) == 10, "Illustration counts")
    batch = by_batch("batches")["3373"]
    scope = by_batch("scope_days")["3373"]
    freq = Counter(t for s in papers for t in s)
    d = 100 * sum(a != b for a, b in combinations(papers, 2)) / comb(n, 2)
    require(isclose(d, float(batch["D"])), "Pair difference")
    require(freq["References"] == 17 and freq["Review compromised"] == 10, "Issue frequencies")
    require(sum(freq.values()) == int(scope["observed"]), "Link count")
    loss = sum(min(x, n - x) for x in freq.values())
    require(loss == int(scope["unavoidable"]), "Link loss")
    changed = common_lists(papers)
    require(changed[0] == int(scope["exceptions"]), "Shared-list changes")
    require(common_lists([{"a"}, {"b"}]) == [2, 2, 2], "Strict majority at a tie")
    # Exhibit a pair for which exchanging two issues preserves all row and column totals.
    i, j = next((i, j) for i, j in combinations(range(n), 2)
                if papers[i] - papers[j] == {"Results unreliable"}
                and papers[j] - papers[i] == {"Review concern"}
                and len(papers[i]) == len(papers[j]) == 5)
    swapped = papers.copy()
    swapped[i], swapped[j] = papers[j], papers[i]
    require(swapped != papers and list(map(len, swapped)) == list(map(len, papers))
            and Counter(t for s in swapped for t in s) == freq, "Ambiguity witness")
    print(f"Figure 4a: {n} papers, {len(freq)} issues, {sum(freq.values())} links, D = {d:.2f}%.")
    print(f"Minimum link changes = {loss}. Profiles changed by shared, majority and union lists: {changed}.")
    print("Verified a second assignment with the same totals for every paper and issue.")


if __name__ == "__main__":
    check_example()
