import csv
from collections import defaultdict

import torch

from scripts.city_report import score
from scripts.city_transfer import ROOT


def read(name):
    with (ROOT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def test_names_and_choices():
    rows = read("transfer_4")
    assert len(rows) == 4896
    summary = read("summary_4")
    assert [list(map(str, r)) for r in score(rows)] == [list(r.values()) for r in summary]
    for r in summary:
        if r["dest"] == "named" and r["source"] in ("en_birth", "en_trip", "zh_birth", "zh_trip"):
            assert int(r["same"]) == 4
            if r["block"] in ("0", "4"):
                assert int(r["joint"]) == 12
            if int(r["block"]) >= 12:
                assert int(r["original"]) == int(r["english"]) == 12


def test_controls():
    rows = read("controls")
    assert len(rows) == 120
    for r in rows:
        if r["source"] == "zh_birth" and r["block"] == "12" and r["question"] != "capital":
            assert int(r["same"]) == 4
            if r["question"] == "copy":
                assert int(r["donor"]) == 12
            else:
                assert int(r["original"]) == 8


def test_geometry():
    groups = defaultdict(list)
    for size in ("2", "4"):
        for r in read(f"geometry_{size}"):
            groups[size + r["lang"], r["site"], r["block"]].append(float(r["cosine"]))
    assert len(groups) == 40
    for r in read("geometry"):
        x = torch.tensor([groups[r[k], r["site"], r["block"]] for k in ("left", "right")])
        assert x.shape == (2, 91)
        assert abs(float(torch.corrcoef(x)[0, 1]) - float(r["r"])) < 1e-5
        assert 1 <= int(r["country_ge_128"]) <= 128
