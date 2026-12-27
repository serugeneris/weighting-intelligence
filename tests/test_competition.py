import csv
from collections import Counter, defaultdict

from scripts.competition import ROOT, SIZES


def read(name):
    with (ROOT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def test_tables():
    targets = defaultdict(set)
    slots = defaultdict(Counter)
    rows = read("tables")
    assert len(rows) == 192
    for r in rows:
        n = int(r["n"])
        keys, answers = r["keys"].split(), r["answers"].split()
        order, mapping = [list(map(int, r[k].split())) for k in ("order", "mapping")]
        assert sorted(order) == sorted(mapping) == list(range(n))
        assert len(set(keys + answers)) == 2 * n
        targets[r["id"]].add((keys[0], answers[mapping[0]]))
        for field, pos in [("row", order.index(0)), ("answer", mapping[0])]:
            slots[n, r["style"], field][pos] += 1
    assert len(targets) == 24 and all(len(t) == 1 for t in targets.values())
    for (n, _, _), c in slots.items():
        assert len(c) == n and set(c.values()) == {24 // n}


def test_competition_scores():
    rows = read("scores")
    assert len(rows) == 960
    summary = read("summary")
    assert len(summary) == len(SIZES) * 2 * 5
    for s in summary:
        group = [r for r in rows if all(r[k] == s[k] for k in ("style", "method", "n"))]
        assert len({r["id"] for r in group}) == len(group) == 24
        assert sum(float(r["margin"]) > 0 for r in group) == int(s["endpoint"])
        assert sum(r["top_correct"] == "True" for r in group) == int(s["top"])
        assert all(r["source_ok"] == "True" for r in group)
