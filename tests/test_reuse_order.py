import csv
from collections import Counter, defaultdict

from scripts.reuse_conflict_report import signed
from scripts.reuse_order import ROOT
from scripts.reuse_order_report import classify


def read(name):
    with (ROOT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def test_order():
    keys = ["arm", "block", "recipient", "v"]
    groups = defaultdict(list)
    for r in read("scores"):
        groups[tuple(r[k] for k in keys)].append(r)
    assert len(groups) == 448
    for r in read("summary"):
        group = groups[tuple(r[k] for k in keys)]
        assert len(group) == 4
        for col in ["de", "en", "digits", "reverse", "edited"]:
            assert classify(group, col) == r[col]


def test_conversion():
    rows = read("translation")
    assert len(rows) == 320 and all(r["free"] == "True" for r in rows)
    assert len({r["v"] for r in rows if r["v"] == r["generated"]}) == 5
    counts = Counter(r["arm"] for r in rows if signed(r) > 0)
    assert counts == {
        "direct": 28,
        "english": 40,
        "digits": 40,
        "generated": 35,
        "only": 35,
        "wrong": 18,
        "blank": 32,
        "oracle": 40,
    }


def test_matched_conflict():
    rows = read("conflict")
    assert len(rows) == 320
    clean = {(r["v"], r["cut"]) for r in read("translation") if r["arm"] == "direct" and signed(r) > 0}
    for s in read("conflict_summary"):
        group = [
            r
            for r in rows
            if all(r[k] == s[k] for k in ["lang", "order", "agreement"])
            and (s["subset"] == "all" or (r["v"], r["cut"]) in clean)
            and (
                s["agreement"] == "same" or (int(r["v"]) > int(r["cut"])) != (int(r["digit"]) > int(r["cut"]))
            )
        ]
        assert sum(signed(r) > 0 for r in group) == int(s["word"])
        assert sum(signed(r) < 0 for r in group) == int(s["opposite"])
        assert sum(signed(r) == 0 for r in group) == int(s["tie"])
