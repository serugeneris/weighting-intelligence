"""All three rotations distinguish a line-following response from a stable answer."""

import csv
from collections import Counter, defaultdict

from scripts.chains import ROOT


def run(mode):
    sets = defaultdict(list)
    with (ROOT / f"{mode}.csv").open() as f:
        for r in csv.DictReader(f):
            sets[tuple(r[k] for k in ("block", "v", "a", "b", "start"))].append(r)
    counts = defaultdict(Counter)
    fields = [
        "n",
        "eligible",
        "original",
        "source",
        "hybrid",
        "position",
        "position_trials",
        "hybrid_trials",
        "source_trials",
    ]
    for key, group in sets.items():
        if len(group) != 3:
            continue
        c = counts[int(key[0])]
        c["n"] += 1
        c["eligible"] += all(r["clean"] == r["original"] and r["donor_clean"] == r["source"] for r in group)
        for label in ("original", "source", "hybrid", "position"):
            c[label] += all(r[label] == r["pred"] for r in group)
            c[label + "_trials"] += sum(r[label] == r["pred"] for r in group)
    with (ROOT / f"{mode}_summary.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["block", *fields])
        for k, c in sorted(counts.items()):
            w.writerow([k, *[c[x] for x in fields]])


if __name__ == "__main__":
    for mode in ("position", "aligned", "renamed", "matched"):
        run(mode)
