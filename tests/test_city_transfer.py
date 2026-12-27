import csv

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
