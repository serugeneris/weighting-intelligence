"""Count original, donor and recomposed predictions after interchange."""

import csv
from collections import Counter, defaultdict

from scripts.chains import ROOT


def summarize():
    totals = defaultdict(Counter)
    with (ROOT / "interchange.csv").open() as f:
        for r in csv.DictReader(f):
            c = totals[r["arm"], r["block"]]
            c["n"] += 1
            c["clean"] += r["clean"] == r["original"]
            c["sham"] += r["sham"] == r["original"]
            for kind in ["hybrid", "source", "original"]:
                c[kind] += r["edit"] == r[kind]
            c["tie"] += r["edit"] == "-1"
            c["strict"] += r["edit"] == r["hybrid"] and r["clean"] == r["sham"] == r["original"]
    return totals


def run():
    fields = ["n", "clean", "sham", "original", "source", "hybrid", "tie", "strict"]
    with (ROOT / "effects.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["arm", "block", *fields])
        for k, c in summarize().items():
            w.writerow([*k, *[c[field] for field in fields]])


if __name__ == "__main__":
    run()
