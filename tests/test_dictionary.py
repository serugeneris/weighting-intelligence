import csv
from collections import Counter
from itertools import product

from scripts.dictionary import PERMS, ROOT, design
from scripts.dictionary_report import summarize


def read(name):
    with (ROOT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def test_mapping_balance():
    for v, b in product(range(2), range(6)):
        rows = [design(v, b, p) for p in range(6)]
        assert (
            len({(foreign, local, original, source) for foreign, local, _, original, source, _ in rows}) == 1
        )
        assert Counter(x[-1] for x in rows) == {0: 2, 1: 2, 2: 2}
        for p, (foreign, local, middle, original, source, target) in enumerate(rows):
            assert original != source
            assert PERMS[b][PERMS[p][foreign]] == target
            assert PERMS[b][local] == original
            assert PERMS[b][middle] == target


def test_scores():
    summary = read("summary")
    for size, layout in product((4, 2), range(2)):
        rows = read(f"trials_{size}_{layout}")
        assert len(rows) == 1008
        assert [list(map(str, r)) for r in summarize(rows)] == [
            list(r.values())[2:] for r in summary if int(r["size"]) == size and int(r["layout"]) == layout
        ]
        for r in rows:
            assert list(
                map(int, [r[k] for k in ("foreign", "local", "translation", "original", "donor", "target")])
            ) == list(design(int(r["v"]), int(r["b"]), int(r["p"])))
            if r["arm"] == "written":
                assert r["pred"] == r["target"]


def test_format():
    data = read("format")
    assert len(data) == 576
    assert Counter(r["arm"] for r in data) == {a: 144 for a in ("direct", "blank", "written", "wrong")}
    assert all(r["target"] != r["alternative"] for r in data)


def test_bridge():
    for name in ("bridge", "options"):
        rows = read(name)
        assert len(rows) == 1296
        for r in rows:
            scores = [float(r[k]) for k in ("m0", "m1", "m2", "y0", "y1", "y2")]
            for values, col in [(scores, "six_pred"), (scores[3:], "endpoint_pred")]:
                best = max(values)
                assert int(r[col]) == (values.index(best) if values.count(best) == 1 else -1)


def test_greedy_and_controls():
    data = read("greedy")
    assert len({(r["layout"], r["v"], r["b"], r["p"]) for r in data}) == 144
    assert sum(r["mid_id"] == r["first"] for r in data) == 139
    assert sum(r["end_id"] == r["first"] for r in data) == 3
    assert sum(int(r["path"]) for r in data) == 136
    assert all(not int(r["path"]) or (r["first"] == r["mid_id"] and r["third"] == r["end_id"]) for r in data)
    checks = [r for r in read("options") if r["block"] == "12"]
    assert all(
        r["source_pred"] == r["middle"] and r["clean"] == r["original"] and r["visible_pred"] == r["expected"]
        for r in checks
    )
    assert Counter(r["site"] for r in checks if r["endpoint_pred"] == r["expected"]) == {
        "visible": 72,
        "cue": 24,
        "input": 26,
    }
