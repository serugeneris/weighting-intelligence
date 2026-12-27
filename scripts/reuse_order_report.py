"""Require all four answers to match either the value or its reversal."""

import csv
from collections import defaultdict

from scripts.reuse_order import ROOT, reverse


def classify(group, arm):
    v = int(group[0]["v"])
    assert {int(r["cut"]) for r in group} == {v - 1, v, reverse(v) - 1, reverse(v)}
    for name, n in (("value", v), ("reversal", reverse(v))):
        if all(float(r[arm]) * (1 if n > int(r["cut"]) else -1) > 0 for r in group):
            return name
    return "other"


def run():
    groups = defaultdict(list)
    with (ROOT / "scores.csv").open() as f:
        for r in csv.DictReader(f):
            groups[r["arm"], r["block"], r["recipient"], r["v"]].append(r)
    with (ROOT / "summary.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        columns = ["de", "en", "digits", "reverse", "edited"]
        w.writerow(["arm", "block", "recipient", "v", *columns])
        for key, rows in groups.items():
            w.writerow([*key, *[classify(rows, col) for col in columns]])


if __name__ == "__main__":
    run()
