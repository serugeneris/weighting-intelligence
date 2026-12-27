"""Summarize BO and check the written-key control on paired queries."""

import csv
from collections import defaultdict

from scripts.competition import ROOT


def run():
    groups = defaultdict(list)
    with (ROOT / "scores.csv").open() as f:
        for r in csv.DictReader(f):
            groups[r["n"], r["style"], r["method"]].append(r)
    with (ROOT / "summary.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "n",
                "style",
                "method",
                "count",
                "source",
                "nearest",
                "endpoint",
                "top",
                "eligible",
                "eligible_correct",
            ]
        )
        for (n, style, method), rows in groups.items():
            written = {r["id"] for r in groups[n, style, "written"] if r["correct"] == "True"}
            valid = [r for r in rows if r["id"] in written and r["source_ok"] == "True"]
            w.writerow(
                [
                    n,
                    style,
                    method,
                    len(rows),
                    *[
                        sum(r[k] == "True" for r in rows)
                        for k in ("source_ok", "nearest", "correct", "top_correct")
                    ],
                    len(valid),
                    sum(r["correct"] == "True" for r in valid),
                ]
            )


if __name__ == "__main__":
    run()
