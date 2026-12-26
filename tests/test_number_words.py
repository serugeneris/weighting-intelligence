import csv
from itertools import product

import torch

from scripts.number_words import GRID, ROOT, cases, key, render
from scripts.number_words_choice import PAIRS, TRAIN, rows_for
from scripts.number_words_report import alignment, center
from scripts.number_words_sum import decompositions


def test_grid_and_choice():
    assert render(35, "words") == "thirty-five"
    assert render(54, "words") == "fifty-four"
    for v in GRID:
        pairs = decompositions(v)
        assert len(set(pairs)) == 2
        for a, b in pairs:
            assert a + b == v and set(str(v)).isdisjoint(f"{a:02}{b:02}")
    assert {v for pair in TRAIN for v in pair}.isdisjoint(GRID)
    labels = [key(*x) for x in rows_for(PAIRS)]
    for i, y in enumerate(labels):
        assert labels[i ^ 1] == labels[i ^ 2] != y


def test_role_factorization():
    for s, d, c in product(range(2), range(2), range(4)):
        rows = list(cases(s, d, c))
        assert [r[1 + s] for r in rows] == GRID
        assert all((key(*r) == s) == (d != c % 2) for r in rows)
        if c >= 2:
            assert len({abs(a - b) for _, a, b in rows}) == 1


def test_interaction_removes_additive_code():
    t = torch.arange(12).reshape(4, 1, 3).float()
    x = (t + t.transpose(0, 1)).reshape(16, 3)
    assert not center(x, True).any()
    x[2, 1] += 4
    h = center(x, True).reshape(4, 4, 3)
    assert h.any() and not h.sum(0).any() and not h.sum(1).any()
    p = alignment()
    assert torch.equal(p[0], torch.arange(16))
    assert len(p.unique(dim=0)) == 576


def test_recorded_choices_and_roles():
    with (ROOT / "choice.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["block"] == "19" and r["recipient"] != r["donor"]]
    assert len(rows) == 192
    assert all(float(r["clean"]) > 0 and float(r["donor_clean"]) > 0 for r in rows)
    assert all(float(r["margin"]) * (1 if r["arm"] == "same" else -1) > 0 for r in rows)
    for name, totals in [("gap_positions", [61, 551]), ("fresh_positions", [84, 674])]:
        counts = [0, 0]
        with (ROOT / f"{name}.csv").open() as f:
            for r in csv.DictReader(f):
                if r["block"] == "19":
                    counts[int(r["change_rule"] == r["change_side"])] += int(r["exact"])
        assert counts == totals
