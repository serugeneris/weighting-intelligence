import csv
from collections import defaultdict

from scripts.reuse import ROOT, truth


def read(name):
    with (ROOT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def correct(row, arm):
    return float(row[arm]) * (1 if int(row["target"]) > int(row["cut"]) else -1) > 0


def test_transfer():
    rows = read("factorial")
    assert len(rows) == 3 * 3 * 5 * 3 * 8
    for r in rows:
        v, d = int(r["recipient"]), int(r["donor"])
        assert (v // 10 != d // 10) == (r["change"] != "units")
        assert (v % 10 != d % 10) == (r["change"] != "tens")
        if r["block"] == "4" and r["source"] == "words":
            assert float(r["changed"]) * (1 if truth(r["task"], d) else -1) > 0
    pilot = [r for r in read("scores") if r["task"] == "size" and r["block"] == "19" and r["site"] == "cue"]
    assert len(pilot) == 40
    for r in pilot:
        assert (float(r["clean"]) * float(r["changed"]) < 0) == (r["source"] == "natural")


def test_compose():
    groups = defaultdict(list)
    for r in read("compose"):
        assert int(r["left"]) // 10 * 10 + int(r["right"]) % 10 == int(r["target"])
        assert correct(r, "whole")
        groups[r["recipient"], r["role"], r["target"]].append(r)
    assert len(groups) == 32 and all(len(g) == 4 for g in groups.values())
    for arm, n in [("left_pair", 0), ("right_pair", 0), ("tens", 0), ("units", 0), ("composed", 6)]:
        assert sum(all(correct(r, arm) for r in g) for g in groups.values()) == n


def test_recipient_control():
    a, b = read("boundary"), read("recipient")
    assert len(a) == len(b) == 160
    for x, y in zip(a, b):
        assert int(x["recipient"]) + int(y["recipient"]) == 100
        for k in ["source", "block", "opp", "cut", "left", "right", "target"]:
            assert x[k] == y[k]
        for row in (x, y):
            assert correct(row, "whole")
            if row["block"] == "0":
                assert correct(row, "cross")
