"""Match intervened endpoints to fixed inputs across all six dictionaries."""

import csv
from collections import defaultdict

from scripts.bypass import ROOT
from scripts.dictionary import design


def load_ids():
    # The tokenizer is shared. Read endpoint IDs from the earlier runs.
    return [
        [int(t) for t in (ROOT.parent / "chains" / f"tokens_4_{i}.txt").read_text().split()][6:]
        for i in range(2)
    ]


def summarize(rows):
    ids = load_ids()
    groups = defaultdict(list)
    for r in rows:
        groups[r["split"], r["method"]].append(r)
    for (split, method), g in groups.items():
        matched = defaultdict(list)
        source = clean = forced = top = exact = flip = eligible = 0
        for r in g:
            v, b, p = (int(r[k]) for k in ("v", "b", "p"))
            original = design(v, b, p)[3]
            valid = int(r["clean"]) == original
            correct = r["expected"] == r["pred"]
            source += r["source"] == r["symbol"]
            clean += valid
            forced += correct
            top += int(r["top"]) == ids[v][int(r["expected"])]
            exact += r["nearest"] == r["symbol"]
            if valid and int(r["expected"]) != original:
                eligible += 1
                flip += correct
            matched[v, b].append(correct)
        yield [
            split,
            method,
            len(g),
            source,
            clean,
            forced,
            top,
            exact,
            eligible,
            flip,
            sum(len(a) == 6 and all(a) for a in matched.values()),
        ]


def run():
    with (ROOT / "summary.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "size",
                "split",
                "method",
                "n",
                "source",
                "clean",
                "endpoint",
                "full_vocab",
                "nearest",
                "eligible",
                "flips",
                "all_six",
            ]
        )
        for size in (4, 2):
            with (ROOT / f"scores_{size}.csv").open() as src:
                for row in summarize(csv.DictReader(src)):
                    w.writerow([size, *row])


def validation():
    by_method = defaultdict(list)
    ids = load_ids()
    with (ROOT / "validation.csv").open() as f:
        for r in csv.DictReader(f):
            by_method[r["method"]].append(r)
    with (ROOT / "validation_summary.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "method",
                "vectors",
                "nearest",
                "local",
                "source",
                "trials",
                "endpoint",
                "full_vocab",
                "all_three",
            ]
        )
        for name, data in by_method.items():
            base = [r for r in data if r["rule"] == "0"]
            groups = defaultdict(list)
            for r in data:
                groups[r["label"]].append(r["pred"] == r["expected"])
            w.writerow(
                [
                    name,
                    len(base),
                    sum(r["nearest"] == r["token"] for r in base),
                    sum(r["local"] == r["index"] for r in base),
                    sum(r["source"] == r["token"] for r in base),
                    len(data),
                    sum(r["pred"] == r["expected"] for r in data),
                    sum(int(r["top"]) == ids[int(r["v"])][int(r["expected"])] for r in data),
                    sum(len(x) == 3 and all(x) for x in groups.values()),
                ]
            )


if __name__ == "__main__":
    run()
    validation()
