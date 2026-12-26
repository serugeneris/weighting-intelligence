"""Reproduce AW/AY intervention counts from archived logits, without GPU access."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path("docs/reviews/aw-ay")
FILES = (
    "native4",
    "mapped4",
    "native2",
    "noun",
    "short",
    "routes4",
    "routesAY",
    "detail4",
    "detailAY",
    "joint4",
    "jointAY",
    "markers4",
    "markersAY",
    "colon",
    "equals",
    "paren",
    "colonAY",
)
HEADER = [
    "run",
    "op",
    "layer",
    "region",
    "rows",
    "base_correct",
    "flips",
    "ties",
    "strict_both_orders",
    "margin",
    "EN_flips",
    "ES_flips",
    "FR_flips",
]


def summarize(path):
    by_condition = defaultdict(dict)
    with path.open() as f:
        for r in csv.DictReader(f):
            i, order, d, lang, key = [int(r[k]) for k in ("pair", "order", "rule", "lang", "key")]
            assert key == int((int(r["a"]) < int(r["b"])) == bool(d))
            idx = lang, i, order, d
            condition = r["op"], int(r["layer"]), r["region"]
            group = by_condition[condition]
            assert idx not in group
            group[idx] = (float(r["logitA"]) - float(r["logitB"])) * (1 - 2 * key)
    baseline = by_condition["baseline", 0, "none"]
    assert len(baseline) == 48
    for (op, k, z), scores in by_condition.items():
        assert scores.keys() == baseline.keys()
        changed = {idx for idx, x in scores.items() if baseline[idx] > 0 and x < 0}
        pairs = {(l, i, d) for l, i, _, d in baseline}
        robust = sum(all((l, i, o, d) in changed for o in (0, 1)) for l, i, d in pairs)
        yield [
            path.stem,
            op,
            k,
            z,
            len(scores),
            sum(x > 0 for x in baseline.values()),
            len(changed),
            sum(x == 0 for x in scores.values()),
            robust,
            round(mean(scores.values()), 4),
            *(sum(idx[0] == lang for idx in changed) for lang in range(3)),
        ]


if __name__ == "__main__":
    records = [r for name in FILES for r in summarize(ROOT / (name + ".csv"))]
    with (ROOT / "summary.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(records)
