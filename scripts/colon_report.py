"""Analyze paired choice changes, treating tied logits as undecided."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import correlation, mean

ROOT = Path("docs/reviews/colon")
HEADER = [
    "run",
    "layer",
    "arm",
    "n",
    "clean_ok",
    "flips",
    "ties",
    "below",
    "between",
    "above",
    "outside_only",
    "all_three_flipped",
    "middle_only",
    "margin",
    "below_margin",
    "between_margin",
    "above_margin",
    "en",
    "es",
    "fr",
]


def read(path):
    groups = defaultdict(dict)
    with path.open() as f:
        for r in csv.DictReader(f):
            i, l, d, j, t, a, b, key, k = [
                int(r[c]) for c in ("family", "lang", "rule", "side", "rank", "a", "b", "key", "layer")
            ]
            assert key == int((a < b) == bool(d)) and a != b
            group = groups[k, r["arm"]]
            idx = i, l, d, j, t
            assert idx not in group
            group[idx] = (float(r["logitA"]) - float(r["logitB"])) * (1 - 2 * key)
    return groups


def summarize(path):
    groups = read(path)
    for (k, arm), g in groups.items():
        base = groups[k, "clean"]
        assert len(g) == (96 if path.stem == "depth" else 288) and g.keys() == base.keys()
        byrank = [[v for idx, v in g.items() if idx[-1] == t] for t in range(3)]
        flips = {idx for idx in g if g[idx] < 0 < base[idx]}
        families = {idx[:-1] for idx in g}
        assert len(families) == len(g) // 3

        def pattern(expect, base=base, g=g, families=families):
            return sum(
                all(base[(*f, t)] > 0 and g[(*f, t)] * sign > 0 for t, sign in enumerate(expect))
                for f in families
            )

        yield [
            path.stem,
            k,
            arm,
            len(g),
            sum(x > 0 for x in base.values()),
            len(flips),
            sum(x == 0 for x in g.values()),
            *(sum(idx[-1] == t for idx in flips) for t in range(3)),
            pattern([-1, 1, -1]),
            pattern([-1, -1, -1]),
            pattern([1, -1, 1]),
            round(mean(g.values()), 4),
            *(round(mean(v), 4) for v in byrank),
            *(sum(idx[1] == lang for idx in flips) for lang in range(3)),
        ]


def probes(path):
    other = defaultdict(list)
    groups = defaultdict(list)
    with path.open() as f:
        for r in csv.DictReader(f):
            other[int(r["layer"]), r["site"]].append(abs(int(r["a"]) - float(r["other_rule_a"])))
            groups[int(r["layer"]), r["site"]].append(
                (int(r["a"]), int(r["rule"]), float(r["rule_score"]), float(r["inferred_a"]))
            )
    assert len(groups) == 24
    for (k, name), rows in sorted(groups.items()):
        assert len(rows) == 96
        # Overall explained variance relative to a constant set to the test mean.
        ybar = mean(a for a, _, _, _ in rows)
        sse = sum((a - v) ** 2 for a, _, _, v in rows)
        sst = sum((a - ybar) ** 2 for a, _, _, _ in rows)
        yield [
            k,
            name,
            len(rows),
            sum((2 * d - 1) * s > 0 for _, d, s, _ in rows),
            round(mean(abs(a - v) for a, _, _, v in rows), 3),
            round(1 - sse / sst, 4),
            sum(round(v) == a for a, _, _, v in rows),
            round(mean(other[k, name]), 3),
        ]


def calibration(path):
    groups = defaultdict(list)
    with path.open() as f:
        for r in csv.DictReader(f):
            if int(r["layer"]) == 8:
                groups[r["site"], r["lang"], r["rule"]].append(r)
    for (site, l, d), rows in sorted(groups.items()):
        assert len(rows) == 16
        a = [int(r["a"]) for r in rows]
        for field in ("inferred_a", "other_rule_a"):
            values = [float(r[field]) for r in rows]
            assert all(x < y for x, y in zip(a[::2], a[1::2]))
            yield [
                site,
                l,
                d,
                field,
                round(mean(x - y for x, y in zip(values, a)), 4),
                round(correlation(values, a), 4) if len(set(values)) > 1 else "",
                sum(x < y for x, y in zip(values[::2], values[1::2])),
            ]


def differences(path):
    g = read(path)
    for a, b in [
        ("000", "001"),
        ("010", "011"),
        ("100", "101"),
        ("110", "111"),
        ("000", "010"),
        ("100", "110"),
        ("first-tail", "110"),
        ("000", "digits"),
    ]:
        left, right = g[8, a], g[8, b]
        for rank in range(3):
            delta = [(left[i], right[i]) for i in left if i[-1] == rank]
            assert len(delta) == 96
            yield [
                path.stem,
                a,
                b,
                rank,
                sum(x * y < 0 for x, y in delta),
                sum(x * y == 0 for x, y in delta),
                round(mean(x - y for x, y in delta), 4),
                round(mean(abs(x - y) for x, y in delta), 4),
            ]


def save(name, header, rows):
    with (ROOT / name).open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


if __name__ == "__main__":
    save(
        "summary.csv",
        HEADER,
        [
            row
            for name in ("native", "mapped", "compose", "depth")
            for row in summarize(ROOT / (name + ".csv"))
        ],
    )
    save(
        "readout.csv",
        ["layer", "site", "n", "rule_correct", "value_mae", "value_r2", "rounded_exact", "other_rule_mae"],
        probes(ROOT / "probes.csv"),
    )
    save(
        "calibration.csv",
        ["site", "lang", "rule", "training", "bias", "correlation", "ordered_of_8"],
        calibration(ROOT / "probes.csv"),
    )
    save(
        "contrasts.csv",
        ["run", "from", "to", "rank", "opposing_winners", "ties", "mean_drop", "mean_absolute_change"],
        [r for name in ("native", "mapped") for r in differences(ROOT / (name + ".csv"))],
    )
