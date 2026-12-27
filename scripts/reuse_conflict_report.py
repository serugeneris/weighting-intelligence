"""Count exact disagreements, with and without the German baseline filter."""

import csv
from collections import Counter, defaultdict

from scripts.reuse_order import ROOT


def signed(r):
    return float(r["margin"]) * (1 if int(r["v"]) > int(r["cut"]) else -1)


def run():
    with (ROOT / "translation.csv").open() as f:
        clean = {(r["v"], r["cut"]) for r in csv.DictReader(f) if r["arm"] == "direct" and signed(r) > 0}
    totals = defaultdict(Counter)
    with (ROOT / "conflict.csv").open() as f:
        for r in csv.DictReader(f):
            v, d, c = [int(r[col]) for col in ("v", "digit", "cut")]
            if r["agreement"] == "different" and (v > c) == (d > c):
                continue
            for subset in ["all", "de_correct"]:
                if subset == "de_correct" and (str(v), str(c)) not in clean:
                    continue
                s = signed(r)
                totals[r["lang"], r["order"], r["agreement"], subset][
                    "word" if s > 0 else "opposite" if s < 0 else "tie"
                ] += 1
    with (ROOT / "conflict_summary.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["lang", "order", "agreement", "subset", "word", "opposite", "tie"])
        for key, cnt in sorted(totals.items()):
            w.writerow([*key, cnt["word"], cnt["opposite"], cnt["tie"]])


if __name__ == "__main__":
    run()
