"""Aggregate over all dictionary assignments for each fixed donor."""

import csv
from collections import defaultdict

from scripts.dictionary import ROOT


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["arm"], r["block"]].append(r)
    for (arm, k), data in groups.items():
        expected = {"source": "donor", "recipient": "original", "translate": "translation"}.get(arm, "target")
        unique = [r for r in data if r["target"] not in (r["original"], r["donor"])]

        def count(subset, key):
            return sum(r["pred"] == r[key] for r in subset)

        by_base = defaultdict(list)
        for r in data:
            by_base[r["v"], r["b"]].append(r)
        complete = sum(len(g) == 6 and count(g, expected) == 6 for g in by_base.values())
        yield [
            arm,
            k,
            len(data),
            count(data, expected),
            complete,
            len(unique),
            count(unique, expected),
            count(unique, "original") if arm != "translate" else "",
            count(unique, "donor") if arm != "translate" else "",
            sum(r["pred"] == "-1" for r in unique),
        ]


def run():
    with (ROOT / "summary.csv").open("w") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(
            [
                "size",
                "layout",
                "arm",
                "block",
                "n",
                "correct",
                "six_of_six",
                "distinct_n",
                "distinct_correct",
                "distinct_original",
                "distinct_donor",
                "distinct_ties",
            ]
        )
        for size in (4, 2):
            for layout in (0, 1):
                with (ROOT / f"trials_{size}_{layout}.csv").open() as f:
                    for row in summarize(csv.DictReader(f)):
                        w.writerow([size, layout, *row])


if __name__ == "__main__":
    run()
