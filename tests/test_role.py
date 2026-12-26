import csv
from itertools import product

import torch

from scripts.role import GRID, ROOT, TRAIN, key, rows, winner
from scripts.role_report import center, fit, transform


def test_role_and_splits():
    assert len(set(TRAIN)) == 32 and set(TRAIN).isdisjoint(GRID)
    for values, pair in ((TRAIN, (21, 89)), (GRID, (21, 83)), (GRID, (26, 97))):
        for s, d, c in product(range(2), repeat=3):
            for row in rows(values, s, d, pair[c]):
                assert key(*row) == winner(s, d, c)
                assert (key(*row) == s) == bool(d ^ c)


def test_projection_and_alignment():
    g = torch.Generator().manual_seed(4)
    x = center(torch.randn(9, 15, generator=g, dtype=torch.double))
    q, _ = torch.linalg.qr(torch.randn(15, 15, generator=g, dtype=torch.double))
    y = x @ q
    fitted = fit(x, y)
    for method in ("project", "translate"):
        torch.testing.assert_close(
            transform(x, 0, method, fitted, None), transform(y, 1, method, fitted, None)
        )
    torch.testing.assert_close(
        transform(x, 0, "project", fitted, None), transform(x, 1, "project", fitted, None)
    )
    torch.testing.assert_close(transform(x, 0, "reflect", fitted, None).norm(), x.norm())


def test_role_results():
    with (ROOT / "scores.csv").open() as f:
        r = list(csv.DictReader(f))
    assert len(r) == 1024 and all(float(x["margin"]) > 0 for x in r)
    assert sum(float(x["patched"]) < 0 for x in r if x["split"] == "test") == 256
    with (ROOT / "summary.csv").open() as f:
        summary = {(x["query"], x["method"], x["opposite"]): x for x in csv.DictReader(f)}
    with (ROOT / "matches.csv").open() as f:
        groups = {}
        for row in csv.DictReader(f):
            k = row["query"], row["method"], str(int(row["flip_rule"]) ^ int(row["flip_side"]))
            groups.setdefault(k, []).append(row)
    assert groups.keys() == summary.keys()
    for k, rows_ in groups.items():
        assert len(rows_) * len(GRID) == int(summary[k]["n"]) == 1024
        assert sum(int(row[str(n)]) == n for n in GRID for row in rows_) == int(summary[k]["exact"])
        assert sum(row["35"] == "35" for row in rows_) == int(summary[k]["exact35"])
    with (ROOT / "numeric.csv").open() as f:
        trials = list(csv.DictReader(f))
    assert len(trials) == 512 and all(int(x["recipient"]) % 10 == int(x["pred"]) for x in trials)
