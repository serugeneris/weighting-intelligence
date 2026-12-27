"""Evaluate directed change only on pairs requiring an answer change."""

import csv
from collections import Counter, defaultdict

from scripts.city_transfer import EN, ROOT, ZH


def classify(r):
    q = r["question"]
    i, j = int(r["recipient"]), int(r["donor"])
    if q == "copy":
        choices = {v: float(r[v]) for v in [*EN, *ZH, "X"]}
        names = [v for v in choices if choices[v] == max(choices.values())]
        if len(names) != 1:
            return "other"
        if names[0] in (EN[j], ZH[j]):
            return "donor"
        return "original" if names[0] in (EN[i], ZH[i]) else "other"

    def label(n):
        return n < 2 if q in ("country", "france") else n % 2 == 0

    if i != j and label(i) == label(j):
        return None
    a, b = ("France", "Italy") if q == "country" else ("yes", "no")
    delta = (float(r[a]) - float(r[b])) * (1 if label(j) else -1)
    return "donor" if delta > 0 else "original" if delta < 0 else "other"


def run():
    counts = defaultdict(Counter)
    for size in (2, 4):
        with (ROOT / f"controls_{size}.csv").open() as f:
            for r in csv.DictReader(f):
                c = classify(r)
                if c:
                    key = (size, r["source"], r["question"], r["block"])
                    if r["recipient"] == r["donor"]:
                        counts[key]["same"] += int(c == "donor")
                    else:
                        counts[key][c] += 1
    with (ROOT / "controls.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        cols = ["same", "donor", "original", "other"]
        w.writerow(["size", "source", "question", "block", *cols])
        for key, c in counts.items():
            w.writerow([*key, *[c[k] for k in cols]])


if __name__ == "__main__":
    run()
