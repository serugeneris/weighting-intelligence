import csv

from scripts.bf_bg import ROOT, bf, bg, key
from scripts.bf_bg_report import flags


def read(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


def test_digit_splits():
    seen = []
    for train, test in bf.folds():
        shared = bf.matched(train, test)
        seen.extend(test)
        for op in (lambda v: v // 10, lambda v: v % 10):
            assert set(map(op, train)).isdisjoint(map(op, test))
            assert set(map(op, test)) <= set(map(op, shared))
        assert not set(shared) & set(test)
        assert len(shared) == len(test) == len(train) == 12
    assert sorted(seen) == bf.VALUES


def test_role_labels():
    bg.check_balance()
    for slot, x, y, ref in bg.contexts():
        role, selected = flags("bg", ("words", slot, x, y, ref))
        assert selected == (role == y)
        for row in bf.pairs(bf.VALUES, slot, x, ("low", "high")[y], bool(ref)):
            assert (key(*row) == slot) == flags("bf", ("words", slot, x, y, ref))[1]


def test_retrieval_counts():
    for task in ("bf", "bg"):
        assert len(read(f"{task}_scores.csv")) == 1536
        counts = read(f"{task}_counts.csv")
        summary = read(f"{task}_summary.csv")
        for r in summary:
            relevant = [
                x for x in counts if all(r[k] == x[k] for k in ("split", "role_change", "selection_change"))
            ]
            for method, column in [("translate", "aligned"), ("raw", "raw")]:
                if r[column]:
                    data = [x for x in relevant if x["method"] == method]
                    assert sum(int(x["n"]) for x in data) == int(r["n"])
                    assert sum(int(x["correct"]) for x in data) == int(r[column])
        assert sum(int(r["n"]) for r in summary if r["split"] == "disjoint") == 6144
