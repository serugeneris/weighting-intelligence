"""Tabulate BP results against the original donor, including the critical same-decade split."""

import csv
from collections import defaultdict

from scripts.unwritten import ROOT


def summarize(path):
    groups = defaultdict(list)
    with path.open() as f:
        for row in csv.DictReader(f):
            groups[row["method"]].append(row)
    for method, rows in groups.items():

        def hits(subset):
            return sum(int(r["top_correct"]) for r in subset)

        yield [
            path.stem[7:],
            method,
            len(rows),
            hits(rows),
            hits(r for r in rows if r["number"] == "35"),
            hits(r for r in rows if abs(int(r["number"]) - int(r["cut"])) == 1),
            hits(r for r in rows if int(r["cut"]) == int(r["number"]) // 10 * 10 + 4),
            sum(float(r["margin"]) * (2 * int(r["yes"]) - 1) > 0 for r in rows),
        ]


if __name__ == "__main__":
    with (ROOT / "summary.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["source", "method", "trials", "top", "top35", "adjacent", "split", "restricted"])
        for path in sorted(ROOT.glob("scores_*.csv")):
            w.writerows(summarize(path))
