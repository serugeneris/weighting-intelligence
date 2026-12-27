import csv
from collections import Counter

from scripts.chains import PERMS, ROOT, VOCABS, cases, path
from scripts.chains_arrow import select
from scripts.chains_interchange import rows, swap
from scripts.chains_report import summarize


def read(file):
    with (ROOT / file).open() as f:
        return list(csv.DictReader(f))


def test_composition_and_balance():
    assert len(set(VOCABS[0] + VOCABS[1])) == 18
    assert len(cases()) == 108
    for drop in (0, 1, 2):
        counts = Counter((r[:drop] + r[drop + 1 :], path(r)[1]) for r in cases())
        assert set(counts.values()) == ({1} if drop == 2 else {2})
    for size in (2, 4):
        assert len(read(f"paths_{size}.csv")) == 2160
        total = sum(summarize(size).values(), Counter())
        assert total["n"] == total["mid"] == 432
        assert (total["direct"], total["path"], total["redirect"]) == {
            4: (176, 431, 841),
            2: (200, 432, 862),
        }[size]


def test_interchange():
    data = read("interchange.csv")
    assert len(data) == 720
    for r in data:
        row = tuple(int(r[k]) for k in ("a", "b", "start"))
        donor = swap(row, int(r["v"]))
        assert path(donor)[1] == int(r["source"])
        assert PERMS[row[1]][path(donor)[0]] == int(r["hybrid"])
        assert len({r[k] for k in ("source", "original", "hybrid")}) == 3
        if r["arm"] == "explicit" and int(r["block"]) <= 12:
            assert r["clean"] == r["sham"] == r["original"]
            assert r["edit"] == r["hybrid"]


def test_arrow():
    for v in range(2):
        for _, b, s in rows(v):
            r = 5 - v, b, s
            for arm in ("order", "same_mid", "same_end", "distinct"):
                donor = select(r, v, arm)
                assert (path(r)[0] == path(donor)[0]) == (arm in ("same_mid", "order"))
                assert (path(r)[1] == path(donor)[1]) == (arm in ("same_end", "order"))
    data = read("arrow.csv")
    assert len(data) == 1152
    assert all(len({r["hybrid"], r["source"], r["original"]}) == 3 for r in data if r["arm"] == "distinct")


def test_rotations():
    from scripts.chains import ORDERS, prompt
    from scripts.chains_position import rotate

    for v in range(2):
        for row in rows(v):
            text = prompt(v, 1, row, "middle")
            for r in range(3):
                changed = rotate(text, r)
                assert sorted(text.splitlines()) == sorted(changed.splitlines())
                for i in range(3):
                    j = ORDERS[1].index(3 + (i + r) % 3)
                    assert changed.splitlines()[2 + j] == text.splitlines()[2 + ORDERS[1].index(3 + i)]
    for mode, n in (("position", 648), ("aligned", 324), ("renamed", 324), ("matched", 324)):
        records = read(f"{mode}.csv")
        assert len(records) == n
        for r in records:
            assert len({r["original"], r["source"], r["hybrid"]}) == 3
            assert (r["position"] == r["hybrid"]) == (r["rotation"] == "0")
