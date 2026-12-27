"""Pair each predicted intermediate with the trace continuation it selects."""

import csv
from collections import Counter, defaultdict

from scripts.chains import PERMS, ROOT


def summarize(size):
    groups = defaultdict(dict)
    with (ROOT / f"paths_{size}.csv").open() as f:
        for r in csv.DictReader(f):
            key = tuple(int(r[k]) for k in ("vocab", "order", "a", "b", "start"))
            groups[key][r["arm"], int(r["supplied"])] = r
    totals = defaultdict(Counter)
    for (v, order, a, b, start), rows in groups.items():
        counts = totals[v, order]
        ids = list(map(int, (ROOT / f"tokens_{size}_{v}.txt").read_text().split()))
        mid = PERMS[a][start]
        end = PERMS[b][mid]
        direct = rows["direct", -1]
        step = rows["middle", -1]
        guess = int(step["pred"])
        trace = rows["trace", guess] if guess >= 0 else None
        counts["n"] += 1
        counts["direct"] += int(direct["pred"]) == end
        counts["direct_top"] += int(direct["top"]) == ids[6 + end]
        counts["mid"] += guess == mid
        counts["mid_top"] += int(step["top"]) == ids[3 + mid]
        counts["traced"] += trace is not None and int(trace["pred"]) == end
        counts["path"] += guess == mid and int(trace["pred"]) == end
        counts["path_top"] += (
            int(step["top"]) == ids[3 + mid] and int(rows["trace", mid]["top"]) == ids[6 + end]
        )
        counts["oracle"] += int(rows["trace", mid]["pred"]) == end
        for j in range(3):
            if j != mid:
                pred = int(rows["trace", j]["pred"])
                counts["redirect"] += pred == PERMS[b][j]
                counts["resist"] += pred == end
    return totals


def run():
    fields = [
        "n",
        "direct",
        "direct_top",
        "mid",
        "mid_top",
        "traced",
        "path",
        "path_top",
        "oracle",
        "redirect",
        "resist",
    ]
    with (ROOT / "summary.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["size", "vocab", "order", *fields])
        for size in (4, 2):
            for (v, order), counts in summarize(size).items():
                w.writerow([size, v, order, *[counts[k] for k in fields]])


if __name__ == "__main__":
    run()
