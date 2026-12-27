"""Summarize strict successes. Ties fail both checks."""

import csv
from collections import defaultdict

from scripts.reuse import ROOT, truth


def summarize(name="scores"):
    groups = defaultdict(list)
    with (ROOT / f"{name}.csv").open() as f:
        for r in csv.DictReader(f):
            task = r["task"]
            key = (task, r["source"], r["role"], r["site"], r["block"], r.get("change", "both"))
            a, b = [2 * truth(task, int(r[col])) - 1 for col in ("recipient", "donor")]
            x, y, z = [float(r[col]) for col in ("clean", "same", "changed")]
            groups[key].append(
                (a * x > 0, a * y > 0, b * z > 0, a * x > 0 and a * y > 0 and b * z > 0, b * (z - y))
            )
    with (ROOT / f"{name}_summary.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "task",
                "source",
                "role",
                "site",
                "block",
                "change",
                "n",
                "clean",
                "same",
                "changed",
                "joint",
                "mean_shift",
            ]
        )
        for key, rows in sorted(groups.items()):
            *counts, shift = map(sum, zip(*rows))
            w.writerow([*key, len(rows), *counts, shift / len(rows)])


if __name__ == "__main__":
    summarize()
    summarize("factorial")
