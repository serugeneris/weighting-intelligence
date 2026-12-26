"""Aggregate each manipulation separately, keeping exact ties."""

import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path("docs/reviews/residue")
HEADER = ["run", "block", "condition", "measure", "n", "count", "ties"]


def summary():
    groups = defaultdict(list)
    for run in ("interventions", "scalar", "relabel", "readout", "joint"):
        with (ROOT / f"{run}.csv").open() as f:
            for r in csv.DictReader(f):
                k = int(r.get("block", 19))
                if run == "joint":
                    assert float(r["clean"]) > 0
                    flip = float(r["edited"]) < 0
                    for name in ["before", "after"]:
                        groups[run, k, r["slot"], name + "_correct"].append(
                            int(r[name] == r["digit"]) * 2 - 1
                        )
                    groups[run, k, r["slot"], "flip"].append(-float(r["edited"]))
                    for name, ok in [
                        ("flip_and_correct", flip and r["after"] == r["digit"]),
                        ("flip_and_both_correct", flip and r["before"] == r["after"] == r["digit"]),
                        ("donor_digit", r["after"] == r["donor"]),
                    ]:
                        groups[run, k, r["slot"], name].append(1 if ok else -1)
                elif run == "readout":
                    cond = "_".join(r[x] for x in ("task", "slot", "site"))
                    groups[run, k, cond, "correct"].append(
                        0 if r["prediction"] == "-1" else 1 if r["prediction"] == r["x"] else -1
                    )
                else:
                    cond = r["arm"] if run == "interventions" else r["mask"]
                    groups[run, k, cond, "flip"].append(-float(r["margin"]))
    for group, values in sorted(groups.items()):
        yield [*group, len(values), sum(x > 0 for x in values), values.count(0)]


if __name__ == "__main__":
    with (ROOT / "summary.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(HEADER)
        w.writerows(summary())
