"""Compare outcomes conditional on donor and recipient control accuracy."""

import csv
from collections import Counter, defaultdict

from scripts.chains import ROOT


def run():
    data = defaultdict(Counter)
    with (ROOT / "arrow.csv").open() as f:
        for r in csv.DictReader(f):
            c = data[r["rename"], r["arm"], r["block"]]
            c["n"] += 1
            eligible = r["clean"] == r["original"] and r["donor_clean"] == r["source"]
            c["eligible"] += eligible
            for key in ("original", "source", "hybrid"):
                c[key] += r["pred"] == r[key]
                c["valid_" + key] += eligible and r["pred"] == r[key]
            c["ties"] += r["pred"] == "-1"
    with (ROOT / "arrow_summary.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        cols = [
            "n",
            "eligible",
            "original",
            "source",
            "hybrid",
            "ties",
            "valid_original",
            "valid_source",
            "valid_hybrid",
        ]
        w.writerow(["rename", "arm", "block", *cols])
        for key, c in sorted(data.items()):
            w.writerow([*key, *[c[k] for k in cols]])


if __name__ == "__main__":
    run()
