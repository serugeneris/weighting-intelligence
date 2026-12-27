"""Inspect paired prompts without conflating bigger margins with reversals."""

import csv
from collections import defaultdict

from scripts.writing import ROOT, WORDS


def report():
    with (ROOT / "summary.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["size", "context", "task", "phrasing", "tokenization", "block", *WORDS])
        for size in (2, 4):
            groups = defaultdict(dict)
            with (ROOT / f"writing_{size}.csv").open() as src:
                for row in csv.DictReader(src):
                    key = tuple(row[k] for k in ("context", "task", "phrasing", "tokenization", "block"))
                    groups[key][row["word"]] = row["margin"]
            for k, r in groups.items():
                w.writerow([size, *k, *[r[word] for word in WORDS]])


if __name__ == "__main__":
    report()
