import csv
from collections import defaultdict

import torch

from scripts.bypass import ROOT, N, weights
from scripts.bypass_report import summarize


def read(name):
    with (ROOT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def test_dual_ridge():
    g = torch.Generator().manual_seed(18)
    x = torch.randn(16, 9, generator=g, dtype=torch.float64)
    y = torch.randn(16, 7, generator=g, dtype=torch.float64)
    query = torch.randn(4, 9, generator=g, dtype=torch.float64)
    z = x - x.mean(0)
    penalty = 0.01 * z.square().sum() / len(z)
    coef = torch.linalg.solve(z.T @ z + torch.eye(9, dtype=x.dtype) * penalty, z.T @ (y - y.mean(0)))
    torch.testing.assert_close(weights(x, query) @ (y - y.mean(0)), (query - x.mean(0)) @ coef)


def test_unseen_symbols_and_counts():
    summary = read("summary")
    for size in (4, 2):
        train = {r["token"] for r in read(f"labels_{size}")}
        assert len(train) == N
        rows = read(f"scores_{size}")
        assert len(rows) == 2 * 72 * 11
        for split, n in [("prior", 6), ("fresh", 36)]:
            symbols = {r["symbol"] for r in rows if r["split"] == split}
            assert len(symbols) == n and symbols.isdisjoint(train)
        expected = [list(r.values())[1:] for r in summary if int(r["size"]) == size]
        assert [list(map(str, r)) for r in summarize(rows)] == expected
        fresh = [r for r in rows if r["split"] == "fresh" and r["method"] == "ridge19"]
        assert sum(r["pred"] == r["expected"] for r in fresh) == 63
        assert all(r["symbol"] != r["nearest"] for r in fresh)


def test_confirmation_uses_three_incompatible_maps():
    excluded = {r["symbol"] for r in read("scores_4")} | {r["token"] for r in read("labels_4")}
    groups = defaultdict(list)
    for r in read("validation"):
        assert r["token"] not in excluded
        groups[r["token"], r["method"]].append(r)
    assert len(groups) == 36 * 8
    for rows in groups.values():
        assert len(rows) == 3
        assert {r["expected"] for r in rows} == {"0", "1", "2"}
        for k in ("norm", "local", "nearest", "source"):
            assert len({r[k] for r in rows}) == 1


def test_local_identity_and_global_ranking():
    data = [r for r in read("validation") if r["method"] == "ridge19"]
    assert len(data) == 108
    assert all(r["index"] == r["local"] and r["nearest"] != r["token"] for r in data)
    assert sum(r["pred"] == r["expected"] for r in data) == 93
