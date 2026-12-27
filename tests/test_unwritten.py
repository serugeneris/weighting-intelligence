import csv
from itertools import product

from scripts.unwritten import CUTS, HEAD, ROOT, TEST, TRAIN, donor, tail
from scripts.unwritten_report import summarize


def test_no_visible_target():
    assert len(TRAIN) == 66
    assert not set(TEST).intersection(TRAIN + CUTS)
    for n in TEST:
        for addend in (None, 18, 16):
            assert str(n) not in donor(n, addend)
        for op, cut in product(["greater", "less"], CUTS):
            assert str(n) not in HEAD + tail(op, cut)


def test_unwritten_scores():
    rows = []
    for path in sorted(ROOT.glob("scores_*.csv")):
        results = list(summarize(path))
        assert all(r[2] == 108 for r in results)
        rows.extend(results)
        with path.open() as f:
            keys = set()
            for r in csv.DictReader(f):
                n, c = int(r["number"]), int(r["cut"])
                keys.add((r["method"], n, c, r["op"]))
                assert int(r["yes"]) == (n > c if r["op"] == "greater" else n < c)
                if path.name == "scores_4.csv" and r["method"] == "swap_units":
                    partner = TEST[TEST.index(n) ^ 1]
                    assert int(r["top_correct"]) == ((n > c) == (partner > c))
        assert keys == set(product([r[1] for r in results], TEST, CUTS, ["greater", "less"]))
    assert ["4", "mapped", 108, 108, 18, 24, 12, 108] in rows
    with (ROOT / "summary.csv").open() as f:
        assert list(csv.reader(f))[1:] == [list(map(str, row)) for row in rows]


def test_donor_continuations():
    with (ROOT / "continuations_4.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 18
    assert all(r["correct"] == "1" for r in rows)
