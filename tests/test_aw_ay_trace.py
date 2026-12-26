import csv
from collections import Counter

import torch

from scripts import trace_aw_ay as trace
from scripts.report_aw_ay import FILES, HEADER, ROOT, summarize


def test_crossed_directions_and_labels():
    for cases in (trace.cases(), trace.crossed_cases(14899)):
        rows = list(cases)
        assert len(rows) == 48
        assert Counter((x[3], x[2], x[1]) for x in rows) == {
            (l, d, o): 4 for l in range(3) for d in range(2) for o in range(2)
        }
        for a, b in zip(rows[::2], rows[1::2]):
            assert a[2] == 0 and b[2] == 1 and a[3:] == b[3:] and a[3] != a[4]


def test_masks_and_fixed_prompt(monkeypatch):
    # Stand-in tokenizer with one code per character and one distinct code per adjective.
    def encode(text):
        for j, adj in enumerate(("smaller", "larger", "menor", "mayor", "petit", "grand")):
            text = text.replace(adj, chr(200 + j))
        return list(map(ord, text))

    for name, value in (
        ("ids", encode),
        ("device", "cpu"),
        ("sep", encode(trace.e.SEP)),
        ("tok", type("Pad", (), {"pad_token_id": 0})),
    ):
        monkeypatch.setattr(trace.e, name, value, raising=False)
    for mapped in (True, False):
        kw, m, keys = trace.batch(list(trace.cases()), mapped)
        assert torch.equal(m["tail"] | m["separator"] | m["options"] | m["response"], m["after"])
        assert torch.equal(m["whole"], m["word"] | m["after"])
        assert torch.equal(m["markers"] | m["digits"], m["options"])
        assert torch.equal(m["period"] | m["noun"], m["tail"])
        assert all(a != b for a, b in zip(keys[::2], keys[1::2]))
        assert torch.equal(kw["input_ids"][::2], kw["input_ids"][1::2]) == mapped


def test_archive_and_controls():
    rows = [row for name in FILES for row in summarize(ROOT / (name + ".csv"))]
    with (ROOT / "summary.csv").open() as f:
        assert list(csv.reader(f)) == [HEADER] + [list(map(str, row)) for row in rows]
    for name, op, layer, region, n, good, flips, ties, *rest in rows:
        assert n == good == 48
        if region == "whole":
            assert flips == 48
        if region == "before":
            assert flips == 0
        assert sum(rest[-3:]) == flips
    for name in ("routes4", "routesAY"):
        results = {r[3]: r[9] for r in rows if r[0] == name and r[1] in ("route", "baseline")}
        assert results["local"] + results["memory"] - results["both"] - results["none"] > 3
