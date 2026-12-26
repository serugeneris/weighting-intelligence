"""Score post-number interventions, retaining ties and paired order controls."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path("docs/reviews/judgment")
HEADER = [
    "stage",
    "block",
    "arm",
    "n",
    "flipped",
    "retained",
    "ties",
    "mean_original_margin",
    "mean_abs_change",
    "both_orders_flipped",
    "both_orders_retained",
    "same_tens_flips",
    "different_tens_flips",
    "en",
    "es",
    "fr",
]


def read(path):
    groups = defaultdict(dict)
    with path.open() as f:
        for r in csv.DictReader(f):
            lang, i, d, rev, a, b, key, k = map(
                int, [r[x] for x in ("lang", "pair", "rule", "reversed", "a", "b", "key", "block")]
            )
            assert a != b and int(a > b) == rev and lang == i // 4
            assert int(bool(d) == (a < b)) == key
            ix = (i, d, rev, a // 10 == b // 10)
            g = groups[k, r["arm"]]
            assert ix not in g
            g[ix] = (float(r["logitA"]) - float(r["logitB"])) * (1 - 2 * key)
    return groups


def summarize(path):
    groups = read(path)
    base = groups[-1, "clean"]
    assert len(base) == 48 and min(base.values()) > 0
    for (k, arm), g in groups.items():
        assert g.keys() == base.keys()
        neg = [x for x, v in g.items() if v < 0]
        pairs = defaultdict(list)
        for x, v in g.items():
            pairs[x[:2]].append(v)
        assert len(pairs) == 24 and all(len(v) == 2 for v in pairs.values())
        yield [
            path.stem,
            k,
            arm,
            len(g),
            len(neg),
            sum(v > 0 for v in g.values()),
            sum(v == 0 for v in g.values()),
            round(mean(g.values()), 4),
            round(mean(abs(g[x] - base[x]) for x in g), 4),
            sum(max(p) < 0 for p in pairs.values()),
            sum(min(p) > 0 for p in pairs.values()),
            sum(x[-1] for x in neg),
            sum(not x[-1] for x in neg),
            *(sum(x[0] // 4 == l for x in neg) for l in range(3)),
        ]


def threshold(rows, arm, col):
    counts = {r[1]: r[col] for r in rows if r[0] == "sweep" and r[2] == arm}
    assert set(counts) == set(range(-1, 32))
    return next((k for k in range(32) if min(counts[j] for j in range(k, 32)) >= 44), None)


if __name__ == "__main__":
    data = [
        r
        for stage in ("sweep", "transfer", "labels", "confirm", "refine")
        for r in summarize(ROOT / (stage + ".csv"))
    ]
    with (ROOT / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(HEADER)
        w.writerows(data)
    for arm in ("direct", "digits", "prefix", "suffix", "last"):
        print(arm, threshold(data, arm, 5 if arm in ("direct", "digits", "prefix") else 4))
